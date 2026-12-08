"""Feedback-gated revision on the fixed-attempt benches (protocol and decision rules: PREREG_GATE.md).

    python scripts/gate_bench.py run --state sft=runs/sft_v1/adapter --state base=none
    python scripts/gate_bench.py report

Only wrong_public items are generated (the public test failed, so an unchanged answer is certainly wrong). Each state gets up
to R attempts per item from the same revision prompt: attempt 1 at T=0.2, the rest at T=0.7, stopping at the first attempt
that passes the public test. Three decoding rules are read off that one stream:
    U  ungated       attempt 1
    A  forced edit   first attempt that is a valid edit (code extracted and different from the first attempt's code)
    B  verified gate first attempt that passes the public test, else rule A's choice
Success = full fix: the chosen revision passes the public test and every hidden test.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fixed_bench import EVAL_BATCH, GPU_MEM_FRACTION, GPU_YIELD, load_model, make_sampler, run_tests, sandbox_selftest  # noqa: E402
from fixed_bench_pooled import arm_seed, boot, seed_mean  # noqa: E402
from selfcorrect.evaluator import extract_code  # noqa: E402
from selfcorrect.sft_format import prompt_messages  # noqa: E402

RULES = ("U", "A", "B")
PHASE1 = ("sft", "base")
GRPO_ARMS = ("final_only", "delta_sign", "naive_delta")
MARGIN = 0.04


def select(attempts):
    """Index of the attempt each rule returns (None = the rule has nothing to return, i.e. a failure)."""
    first_edit = next((i for i, a in enumerate(attempts) if a["valid_edit"]), None)
    first_pass = next((i for i, a in enumerate(attempts) if a["valid_edit"] and a["pub"] >= 1.0), None)
    return {"U": 0 if attempts else None, "A": first_edit, "B": first_pass if first_pass is not None else first_edit}


def success(attempts, rule, metric="full"):
    """1.0 if the attempt chosen by ``rule`` is a full fix (public + hidden) or, with metric='hidden', passes the hidden tests."""
    i = select(attempts)[rule]
    if i is None:
        return 0.0
    a = attempts[i]
    if metric == "hidden":
        return 1.0 if a["hid"] >= 1.0 else 0.0
    return 1.0 if (a["valid_edit"] and a["pub"] >= 1.0 and a["hid"] >= 1.0) else 0.0


def norm(code):
    return (code or "").strip()


def score(ev, it, text):
    """One attempt -> dict(code, valid_edit, pub, hid). NaN from the sandbox is an infrastructure error, never a score."""
    code = extract_code(text) if text else None
    if not code:
        return dict(code=None, valid_edit=False, pub=0.0, hid=0.0)
    if norm(code) == norm(extract_code(it["initial_text"])):
        return dict(code=code, valid_edit=False, pub=0.0, hid=it["rho1"])  # unchanged: fails the public test by construction
    pub = run_tests(ev, it["setup_code"], code, it["public_tests"]).rate
    hid = run_tests(ev, it["setup_code"], code, it["private_tests"]).rate
    if pub != pub or hid != hid:
        raise RuntimeError("sandbox infrastructure error while scoring; aborting this state without saving it")
    return dict(code=code, valid_edit=True, pub=pub, hid=hid)


def bench_items(bench: Path, ev=None):
    """wrong_public items of a fixed bench, each with its public tests (recovered from the dataset and verified once)."""
    items = [it for it in json.loads((bench / "items.json").read_text(encoding="utf-8")) if it["kind"] == "wrong_public"]
    meta = json.loads((bench / "meta.json").read_text(encoding="utf-8")) if (bench / "meta.json").exists() else {}
    cache = bench / "gate_public.json"
    if cache.exists():
        pub = json.loads(cache.read_text(encoding="utf-8"))
    else:
        if meta.get("dataset", "mbpp") == "humaneval":
            from selfcorrect.humaneval import load_humaneval

            recs = load_humaneval(public_k=1)
        else:
            from selfcorrect.data import load_mbpp

            recs = load_mbpp("validation", seed=meta.get("seed", 0), public_k=1)
        by_prompt = {r["prompt"][0]["content"]: r for r in recs}
        pub = {}
        for it in items:
            r = by_prompt.get(it["problem"])
            if r is None or r["private_tests"] != it["private_tests"]:
                raise SystemExit(f"{bench.name}/{it['id']}: cannot recover the public test (prompt or hidden tests do not match the dataset)")
            res = run_tests(ev, it["setup_code"], extract_code(it["initial_text"]), r["public_tests"])
            if not res.rate < 1.0:  # also catches NaN
                raise SystemExit(f"{bench.name}/{it['id']}: the first attempt does not fail its public test in the sandbox (rate={res.rate}, {res.status})")
            pub[it["id"]] = r["public_tests"]
        cache.write_text(json.dumps(pub), encoding="utf-8")
    for it in items:
        it["public_tests"] = pub[it["id"]]
    return items, meta.get("max_new", 256)


def cmd_run(a):
    import torch
    from selfcorrect.sandbox import DockerEvaluator

    ev = DockerEvaluator(timeout_s=5.0)
    sandbox_selftest(ev)
    benches = []
    for b in a.bench:
        items, max_new = bench_items(Path(b), ev)
        if a.limit:
            items = items[:a.limit]
        benches.append((Path(b).name, items, max_new))
        print(f"{Path(b).name}: {len(items)} wrong_public items, max_new={max_new}", flush=True)
    out = Path(a.out)
    for spec in a.state:
        name, path = spec.split("=", 1)
        todo = [b for b in benches if not (out / b[0] / f"state_{name}.json").exists()]
        if not todo:
            print("skip (done):", name)
            continue
        tok, model = load_model(a.model, path)
        for label, items, max_new in todo:
            t0 = time.time()
            torch.manual_seed(a.seed)
            sample = make_sampler(tok, model, ev, max_new)
            msgs = [prompt_messages(it["problem"], it["initial_text"], it["feedback"]) for it in items]
            attempts = [[] for _ in items]
            active = list(range(len(items)))
            for r in range(a.max_attempts):
                texts = sample([msgs[i] for i in active], 1, a.temperature if r == 0 else a.retry_temperature)
                still = []
                for i, t in zip(active, texts):
                    rec = score(ev, items[i], t[0])
                    attempts[i].append(rec)
                    if not (rec["valid_edit"] and rec["pub"] >= 1.0):
                        still.append(i)
                active = still
                if not active:
                    break
            (out / label).mkdir(parents=True, exist_ok=True)
            (out / label / f"protocol_{name}.json").write_text(json.dumps(dict(
                adapter=path, max_new=max_new, max_attempts=a.max_attempts, temperature=a.temperature, retry_temperature=a.retry_temperature,
                seed=a.seed, batch=EVAL_BATCH, mem_fraction=GPU_MEM_FRACTION, gpu_yield=GPU_YIELD, limit=a.limit)), encoding="utf-8")
            (out / label / f"state_{name}.json").write_text(json.dumps([dict(id=it["id"], attempts=att) for it, att in zip(items, attempts)]), encoding="utf-8")
            print(f"[{name}] {label} done in {time.time() - t0:.0f}s ({sum(len(x) for x in attempts)} attempts for {len(items)} items)", flush=True)
            del sample  # the sampler closure holds the model
        del model
        torch.cuda.empty_cache()
    ev.close()


def load_results(out: Path, benches):
    """arm -> seed -> {'<bench>/<id>': attempts}; clusters; ordered item keys. Arms must be complete on every bench."""
    keys, cluster, arms = [], {}, {}
    for b in benches:
        label = Path(b).name
        for it in json.loads((Path(b) / "items.json").read_text(encoding="utf-8")):
            if it["kind"] == "wrong_public":
                keys.append(f"{label}/{it['id']}")
                cluster[keys[-1]] = (label, it["task_id"])
        for p in sorted((out / label).glob("state_*.json")):
            arm, seed = arm_seed(p.stem[6:])
            for r in json.loads(p.read_text(encoding="utf-8")):
                arms.setdefault(arm, {}).setdefault(seed, {})[f"{label}/{r['id']}"] = r["attempts"]
    complete = {arm: {s: d for s, d in by_seed.items() if set(d) == set(keys)} for arm, by_seed in arms.items()}
    return keys, cluster, {arm: s for arm, s in complete.items() if s}


def matrix(by_seed, keys, rule, metric="full"):
    return np.array([[success(by_seed[s][k], rule, metric) for s in sorted(by_seed)] for k in keys])


def cmd_report(a):
    out = Path(a.out)
    keys, cluster, arms = load_results(out, a.bench)
    if a.phase == 1:
        arms = {k: v for k, v in arms.items() if k in PHASE1}
    else:
        missing = [f"{arm}_s{s}" for arm in GRPO_ARMS for s in (0, 1, 2) if s not in arms.get(arm, {})]
        if missing:
            raise SystemExit(f"phase 2 is not opened before all nine GRPO states exist; missing: {missing} (use --phase 1)")
    rng = np.random.default_rng(a.seed)
    labels = sorted({k.split("/")[0] for k in keys})
    scopes = [(lab, [n for n, k in enumerate(keys) if k.startswith(lab + "/")]) for lab in labels] + [("COMBINED", list(range(len(keys))))]

    def clusters(idx):
        d = {}
        for pos, n in enumerate(idx):
            d.setdefault(cluster[keys[n]], []).append(pos)
        return [np.array(v) for v in d.values()]

    M = {arm: {(r, m): matrix(s, keys, r, m) for r in RULES for m in ("full", "hidden")} for arm, s in arms.items()}
    order = [x for x in ("base", "sft") + GRPO_ARMS if x in arms]
    for scope, idx in scopes:
        cl = clusters(idx)
        print(f"\n########## {scope}: {len(idx)} wrong_public items, {len(cl)} problems")
        print(f"{'arm':12s} {'seeds':>5s}  " + "  ".join(f"{'full fix ' + r + ' [95% cluster CI]':>28s}" for r in RULES) + "   hidden-only U/A/B   attempts/item  edit@1  no-edit")
        for arm in order:
            cells = []
            for r in RULES:
                X = M[arm][(r, "full")][idx]
                lo, hi = boot(rng, X, None, cl, a.n_boot, 0.05)
                cells.append(f"{seed_mean(X).mean():.3f} [{lo:.3f},{hi:.3f}]")
            hid = "/".join(f"{seed_mean(M[arm][(r, 'hidden')][idx]).mean():.3f}" for r in RULES)
            att = [arms[arm][s][keys[n]] for s in arms[arm] for n in idx]
            n_att = np.mean([len(x) for x in att])
            edit1 = np.mean([x[0]["valid_edit"] for x in att])
            noedit = np.mean([select(x)["A"] is None for x in att])
            print(f"{arm:12s} {len(arms[arm]):>5d}  " + "  ".join(f"{c:>28s}" for c in cells) + f"   {hid:>17s}   {n_att:>13.2f}  {edit1:>6.3f}  {noedit:>7.3f}")

    def diff(xa, ra, xb, rb, idx, seeds):
        A, B = M[xa][(ra, "full")][idx], M[xb][(rb, "full")][idx]
        d = seed_mean(A).mean() - seed_mean(B).mean()
        lo, hi = boot(rng, A, B, clusters(idx), a.n_boot, 0.05, seeds=seeds)
        return d, lo, hi

    if "sft" in arms:
        print("\n===== P1 (primary): sft, rule A vs U, full fix")
        per = {}
        for scope, idx in scopes:
            d, lo, hi = diff("sft", "A", "sft", "U", idx, False)
            per[scope] = (seed_mean(M["sft"][("A", "full")][idx]).mean(), d, lo, hi)
            print(f"  {scope:16s} A={per[scope][0]:.3f}   A-U={d:+.3f} [{lo:+.3f},{hi:+.3f}]")
        rate, d, lo, hi = per["COMBINED"]
        both = all(per[lab][1] > 0 for lab in labels)
        verdict = "HOLDS" if (rate >= 0.15 and lo > 0 and both) else ("DEAD" if d < 0.02 else "PARTIAL")
        print(f"  verdict: {verdict}   (holds: A>=0.15, CI lower bound>0, A-U>0 on each bench; dead: A-U<0.02)")
        print("\n===== P2 (secondary): sft, rule B vs A, full fix")
        for scope, idx in scopes:
            d, lo, hi = diff("sft", "B", "sft", "A", idx, False)
            print(f"  {scope:16s} B={seed_mean(M['sft'][('B', 'full')][idx]).mean():.3f}   B-A={d:+.3f} [{lo:+.3f},{hi:+.3f}]")
    pairs = [("sft", "base")] + [(g, "sft") for g in GRPO_ARMS] + [("delta_sign", "final_only"), ("naive_delta", "final_only")]
    pairs = [(x, y) for x, y in pairs if x in arms and y in arms]
    if pairs:
        print(f"\n===== P3 (secondary, descriptive): rule B, full fix, COMBINED; labels use the cluster+seed interval and margin {MARGIN}")
        idx = scopes[-1][1]
        for x, y in pairs:
            d, lo1, hi1 = diff(x, "B", y, "B", idx, False)
            _, lo2, hi2 = diff(x, "B", y, "B", idx, True)
            label = "differs" if (lo2 > 0 or hi2 < 0) else ("indistinguishable at +-%.2f" % MARGIN if (lo2 > -MARGIN and hi2 < MARGIN) else "inconclusive")
            print(f"  {x + ' - ' + y:26s} {d:+.3f}  cluster [{lo1:+.3f},{hi1:+.3f}]  cluster+seed [{lo2:+.3f},{hi2:+.3f}]  -> {label}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--out", default="runs/gate")
    ap.add_argument("--bench", action="append", default=[])
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--state", action="append", default=[])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-attempts", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--retry-temperature", type=float, default=0.7)
    ap.add_argument("--limit", type=int, default=0, help="run: only the first N items per bench (smoke tests; use another --out)")
    ap.add_argument("--phase", type=int, choices=[1, 2], default=2, help="report: 1 = sft and base only; 2 = everything (needs all nine GRPO states)")
    ap.add_argument("--n-boot", type=int, default=5000)
    a = ap.parse_args()
    a.bench = a.bench or ["runs/fixed_bench", "runs/fixed_bench_he"]
    {"run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
