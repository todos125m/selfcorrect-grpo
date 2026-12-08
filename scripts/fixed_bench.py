"""Fixed-attempt correction benchmark: every state revises the SAME first attempts, so first-attempt variance disappears.

    python scripts/fixed_bench.py make --out runs/fixed_bench
    python scripts/fixed_bench.py eval --out runs/fixed_bench --state base=none --state sft=runs/sft_v1/adapter --state final_only=...
    python scripts/fixed_bench.py report --out runs/fixed_bench

Items come from the MBPP VALIDATION split (never used for SFT/GRPO training) or, with ``--dataset humaneval``, from HumanEval
(160 problems, see selfcorrect/humaneval.py; a fresh problem set, never trained on). First attempts are sampled from the BASE
model (T=0.7); each is scored with the sandbox:
    wrong_public  fails the public test (informative real feedback)            -> measures fix-rate
    wrong_hidden  passes the public test, fails a hidden one (feedback "all passed") -> measures fix-rate with uninformative feedback
    right         passes everything                                             -> measures break-rate
Every state then writes ONE revision per item at T=0.2 (the same protocol as the main evaluation) and 4 more samples at
T=0.7 (fix@4: can the policy fix it at all). Hidden tests are never shown. The report adds exact paired tests against base.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from selfcorrect.data import load_mbpp
from selfcorrect.evaluator import extract_code
from selfcorrect.sft_format import prompt_messages


# Sharing the GPU with the user's own programs (all optional, environment variables; none changes what is measured):
#   SC_GPU_MEM_FRACTION  cap on this process's GPU memory incl. PyTorch's cache, e.g. 0.75 of 8 GB -> ~6 GB
#   SC_EVAL_BATCH        problems per generate() call (default 8; the batch only changes the random stream, not the protocol)
#   SC_EVAL_BATCH_HIGH   the same for the k samples at T=0.7 (default = SC_EVAL_BATCH). Measured worst case on the HumanEval
#                        bench (8 longest prompts, 384 new tokens): batch 8 x k=4 peaks at 7.3 GiB, batch 4 x k=4 at 5.0 GiB,
#                        T=0.2 batch 8 at 4.0 GiB -- so with a 0.75 cap (~6 GiB) use SC_EVAL_BATCH_HIGH=4
#   SC_GPU_YIELD         after each generate() call, sleep this fraction of its duration so other programs get GPU time
GPU_MEM_FRACTION = float(os.environ.get("SC_GPU_MEM_FRACTION", "0") or 0)
EVAL_BATCH = int(os.environ.get("SC_EVAL_BATCH", "8") or 8)
EVAL_BATCH_HIGH = int(os.environ.get("SC_EVAL_BATCH_HIGH", "0") or 0) or EVAL_BATCH
GPU_YIELD = float(os.environ.get("SC_GPU_YIELD", "0") or 0)


def load_model(model_id, adapter):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if GPU_MEM_FRACTION and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(GPU_MEM_FRACTION)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32)
    if adapter and adapter != "none":
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    return tok, model.to("cuda" if torch.cuda.is_available() else "cpu").eval()


def make_sampler(tok, model, evaluator, max_new):
    from selfcorrect.evaluation import _shim
    from selfcorrect.rollout import RolloutConfig, TaskRegistry, TwoStageRollout

    ro = TwoStageRollout(TaskRegistry([]), evaluator, RolloutConfig(max_new_tokens_y1=max_new))
    shim = _shim(model, tok)

    def sample(messages_list, n, temperature, batch=None):
        import torch

        batch = batch or (EVAL_BATCH if n == 1 else EVAL_BATCH_HIGH)
        out = []
        ro.cfg.temperature = temperature
        flat = []
        for msgs in messages_list:
            ids = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), add_special_tokens=False)["input_ids"]
            flat += [ids] * n
        for b in range(0, len(flat), batch * n):
            t0 = time.time()
            out += ro._sample(shim, flat[b:b + batch * n], max_new)
            if GPU_YIELD:
                torch.cuda.empty_cache()  # hand the KV-cache memory back between batches, then leave the GPU idle a while
                time.sleep(GPU_YIELD * (time.time() - t0))
        return [[tok.decode(g, skip_special_tokens=True) if e else None for g, e in out[i * n:(i + 1) * n]] for i in range(len(messages_list))]

    return sample


def combine_setup(setup, code):
    """setup_code + the model's code; `from __future__` lines of the model's code are hoisted so the combination compiles."""
    if not setup or code is None:
        return code
    lines = code.split("\n")
    future = [l for l in lines if l.startswith("from __future__ import")]
    rest = [l for l in lines if not l.startswith("from __future__ import")]
    return "\n".join(future + [setup] + rest)


def run_tests(ev, setup, code, tests, feedback=False):
    return ev.evaluate(combine_setup(setup, code), tests, want_feedback=feedback)


def sandbox_selftest(ev):
    probe = ev.evaluate("def f():\n    return 1", ["assert f() == 1"])  # fail fast: a dead sandbox must never produce 'scores'
    if probe.rate != 1.0:
        raise SystemExit(f"sandbox self-test failed ({probe.status}: {probe.feedback}); is Docker Desktop running?")


def cmd_make(a):
    import torch
    from selfcorrect.sandbox import DockerEvaluator

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ev = DockerEvaluator(timeout_s=5.0)
    sandbox_selftest(ev)
    if a.dataset == "mbpp":
        recs = load_mbpp("validation", seed=a.seed, public_k=1)
    else:
        from selfcorrect.humaneval import load_humaneval

        recs = load_humaneval(public_k=1)
    if a.limit:
        recs = recs[:a.limit]
    tok, model = load_model(a.model, None)
    torch.manual_seed(a.seed)
    sample = make_sampler(tok, model, ev, a.max_new)
    texts = sample([r["prompt"] for r in recs], a.per_problem, a.temperature)
    cand = {"wrong_public": [], "wrong_hidden": [], "right": []}
    seen = set()
    for r, ts in zip(recs, texts):
        for t in ts:
            code = extract_code(t) if t else None
            if code is None or (r["task_id"], code) in seen:
                continue
            seen.add((r["task_id"], code))
            pub = run_tests(ev, r["setup_code"], code, r["public_tests"], True)
            priv = run_tests(ev, r["setup_code"], code, r["private_tests"])
            if "infra_error" in (pub.status, priv.status) or pub.status == "timeout":
                continue
            if any(e in (pub.feedback + " ".join(pub.failures)) for e in ("NameError", "SyntaxError", "ImportError", "ModuleNotFoundError")):
                continue  # cheap errors: not informative feedback
            kind = "wrong_public" if pub.rate < 1 else ("right" if priv.rate == 1 else "wrong_hidden")
            cand[kind].append(dict(task_id=r["task_id"], kind=kind, problem=r["prompt"][0]["content"], initial_text=t,
                                   feedback=pub.feedback, setup_code=r["setup_code"], private_tests=r["private_tests"],
                                   rho1=priv.rate))
    rng = random.Random(a.seed)
    items = []
    for kind, cap in (("wrong_public", None), ("wrong_hidden", a.max_hidden), ("right", a.max_right)):
        rng.shuffle(cand[kind])
        items += cand[kind][:cap] if cap else cand[kind]
    for i, it in enumerate(items):
        it["id"] = f"v{i:03d}"
    if not cand["wrong_public"] or not cand["right"]:
        raise SystemExit(f"refusing to write an item set without wrong_public and right items: {({k: len(v) for k, v in cand.items()})}")
    (out / "items.json").write_text(json.dumps(items, indent=1), encoding="utf-8")
    meta = dict(dataset=a.dataset, model=a.model, seed=a.seed, per_problem=a.per_problem, temperature=a.temperature,
                max_new=a.max_new, max_hidden=a.max_hidden, max_right=a.max_right, limit=a.limit,
                counts={k: sum(1 for it in items if it["kind"] == k) for k in cand},
                problems=len({it["task_id"] for it in items}), candidates={k: len(v) for k, v in cand.items()})
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(meta["counts"], "items from", meta["problems"], "problems; candidates before caps:", meta["candidates"])
    ev.close()


def cmd_eval(a):
    import torch
    from selfcorrect.sandbox import DockerEvaluator

    out = Path(a.out)
    items = json.loads((out / "items.json").read_text(encoding="utf-8"))
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8")) if (out / "meta.json").exists() else {}
    max_new = a.max_new or meta.get("max_new", 256)  # the revision budget follows the bench's first attempts, for every state
    ev = DockerEvaluator(timeout_s=5.0)
    sandbox_selftest(ev)
    for spec in a.state:
        name, path = spec.split("=", 1)
        f = out / f"state_{name}.json"
        if f.exists():
            print("skip (done):", name)
            continue
        t0 = time.time()
        tok, model = load_model(a.model, path)
        torch.manual_seed(a.seed)
        sample = make_sampler(tok, model, ev, max_new)
        msgs = [prompt_messages(it["problem"], it["initial_text"], it["feedback"]) for it in items]
        low = sample(msgs, 1, 0.2)       # primary: same protocol as the main evaluation
        high = sample(msgs, a.k, 0.7)    # ceiling: fix@k
        res = []
        for it, l, h in zip(items, low, high):
            def rho(t):
                code = extract_code(t) if t else None
                if not code:
                    return 0.0
                r = run_tests(ev, it["setup_code"], code, it["private_tests"]).rate
                if r != r:  # NaN = infrastructure error, never a score
                    raise RuntimeError("sandbox infrastructure error while scoring; aborting this state without saving it")
                return r
            r_low = rho(l[0])
            r_high = [rho(t) for t in h]
            res.append(dict(id=it["id"], rho_low=r_low, rho_high=r_high, changed=(extract_code(l[0] or "") or "").strip() != (extract_code(it["initial_text"]) or "").strip()))
        (out / f"protocol_{name}.json").write_text(json.dumps(dict(adapter=path, max_new=max_new, k=a.k, seed=a.seed, batch=EVAL_BATCH, batch_high=EVAL_BATCH_HIGH,
                                                               mem_fraction=GPU_MEM_FRACTION, gpu_yield=GPU_YIELD)), encoding="utf-8")
        f.write_text(json.dumps(res), encoding="utf-8")
        print(f"[{name}] done in {time.time() - t0:.0f}s (max_new={max_new}, k={a.k})", flush=True)
        del sample, model  # the sampler closure holds the model: drop both before the next state loads
        torch.cuda.empty_cache()
    ev.close()


def exact_paired_p(b, c):
    """Two-sided exact McNemar/sign test for discordant counts b (state better) and c (base better)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def boot_ci(vals, n_boot=2000, seed=0):
    rng = random.Random(seed)
    ms = sorted(sum(rng.choice(vals) for _ in vals) / len(vals) for _ in range(n_boot)) if vals else [math.nan, math.nan]
    return ms[int(0.025 * len(ms))], ms[int(0.975 * len(ms)) - 1]


def cmd_report(a):
    out = Path(a.out)
    items = {it["id"]: it for it in json.loads((out / "items.json").read_text(encoding="utf-8"))}
    states = {p.stem[6:]: {r["id"]: r for r in json.loads(p.read_text(encoding="utf-8"))} for p in sorted(out.glob("state_*.json"))}
    kinds = {k: sum(1 for it in items.values() if it["kind"] == k) for k in ("wrong_public", "wrong_hidden", "right")}
    print("items:", kinds, "\n")
    for name, st in list(states.items()):
        bad = sum(1 for r in st.values() if r["rho_low"] != r["rho_low"])
        if bad:
            print(f"!! state {name}: {bad}/{len(st)} NaN scores (sandbox failure) -> INVALID, excluded; delete its state file and re-run")
            del states[name]
    base = states.get("base")
    hdr = f"{'state':14s} {'fix(wrong_public)':>20s} {'fix(wrong_hidden)':>19s} {'break(right)':>14s} {'fix@4 (T=.7, wrong_public)':>28s} {'changed code':>13s}"
    print(hdr)
    for name, st in states.items():
        def fixes(kind, key="rho_low"):
            ids = [i for i, it in items.items() if it["kind"] == kind]
            return [1.0 if (st[i][key] >= 1.0 if key == "rho_low" else max(st[i][key]) >= 1.0) else 0.0 for i in ids]
        fp, fh = fixes("wrong_public"), fixes("wrong_hidden")
        right = [i for i, it in items.items() if it["kind"] == "right"]
        br = [1.0 if st[i]["rho_low"] < 1.0 else 0.0 for i in right]
        f4 = fixes("wrong_public", "rho_high")
        ch = sum(1 for i in items if st[i]["changed"]) / len(items)
        ci = lambda v: boot_ci(v)
        fmt = lambda v: f"{sum(v):.0f}/{len(v)} ({sum(v) / max(len(v), 1):.2f}) [{ci(v)[0]:.2f},{ci(v)[1]:.2f}]" if v else "n/a"
        print(f"{name:14s} {fmt(fp):>20s} {fmt(fh):>19s} {fmt(br):>14s} {fmt(f4):>28s} {ch:>13.2f}")
    if base:
        print("\npaired exact tests vs base (same items; b = state fixes where base fails, c = base fixes where state fails):")
        for name, st in states.items():
            if name == "base":
                continue
            row = []
            for kind in ("wrong_public", "wrong_hidden"):
                ids = [i for i, it in items.items() if it["kind"] == kind]
                b = sum(1 for i in ids if st[i]["rho_low"] >= 1.0 and base[i]["rho_low"] < 1.0)
                c = sum(1 for i in ids if base[i]["rho_low"] >= 1.0 and st[i]["rho_low"] < 1.0)
                row.append(f"{kind}: b={b} c={c} p={exact_paired_p(b, c):.3f}")
            ids = [i for i, it in items.items() if it["kind"] == "right"]
            b = sum(1 for i in ids if st[i]["rho_low"] < 1.0 and base[i]["rho_low"] >= 1.0)
            c = sum(1 for i in ids if base[i]["rho_low"] < 1.0 and st[i]["rho_low"] >= 1.0)
            row.append(f"right (more breaks b / fewer c): b={b} c={c} p={exact_paired_p(b, c):.3f}")
            print(f"  {name:14s} " + " | ".join(row))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "eval", "report"])
    ap.add_argument("--out", default="runs/fixed_bench")
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--state", action="append", default=[])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-problem", type=int, default=3, help="first attempts sampled per validation problem (make)")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-hidden", type=int, default=25)
    ap.add_argument("--max-right", type=int, default=40)
    ap.add_argument("--max-new", type=int, default=None, help="generation budget; make: default 256, eval: default = the bench's make value")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--dataset", choices=["mbpp", "humaneval"], default="mbpp", help="make: problem source (mbpp = its validation split)")
    ap.add_argument("--limit", type=int, default=0, help="make: only the first N problems (smoke tests)")
    a = ap.parse_args()
    if a.cmd == "make" and a.max_new is None:
        a.max_new = 256
    {"make": cmd_make, "eval": cmd_eval, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
