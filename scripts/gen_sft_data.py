"""Generate SFT warm-up data: problem -> initial code -> REAL feedback -> corrected code (resumable, sandboxed).

    python scripts/gen_sft_data.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct --split train_sft --out data/sft_v1 --sandbox docker

Initial attempts come from two sources (both recorded in the provenance fields):
  * model_sample : natural errors of the Instruct model (temperature sampling), kept only if they fail a feedback test
  * mutation     : single-site AST mutants of the verified MBPP reference solution (see selfcorrect/mutate.py)
Correction targets:
  * for mutants           : the normalised reference solution (minimal, verified edit)
  * for model_sample      : first of --self-correct-tries model revisions (given the real feedback) that passes ALL tests;
                            optionally (--reference-fallback) the reference solution when none does.
Acceptance of a record: initial fails >=1 public (feedback) test in an informative way AND corrected passes public+verify
tests AND corrected differs from initial AND the example fits --max-length tokens.
Feedback is produced by executing code in the sandbox; the model never writes feedback.
Outputs in --out:  <split>.jsonl (accepted), <split>.rejected.jsonl, <split>.errors.jsonl, <split>.done (processed ids),
                   <split>.report.json.  Re-running resumes: processed problems are skipped, duplicate ids are never rewritten.
"""

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from selfcorrect.data import make_record
from selfcorrect.evaluator import EvalResult, SubprocessEvaluator, extract_code
from selfcorrect.mutate import candidate_mutants, informative_failure, normalize
from selfcorrect.sft_format import GEN_VERSION, code_block, fits, prompt_messages, record_id
from selfcorrect.splits import MBPP_CONFIG, MBPP_REPO, MBPP_REVISION, build_splits, ids_in_split, load_splits, save_splits


def summarize(r: EvalResult) -> dict:
    return {"passed": r.passed, "total": r.total, "status": r.status}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--split", default="train_sft", choices=["train_sft", "train_rl"])
    ap.add_argument("--splits-file", default="data/splits.json")
    ap.add_argument("--out", default="data/sft_v1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-problems", type=int, default=None, help="limit (first N ids of the split) for smoke runs")
    ap.add_argument("--n-mutants", type=int, default=2)
    ap.add_argument("--n-natural", type=int, default=4, help="model samples per problem")
    ap.add_argument("--max-natural-kept", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--self-correct-tries", type=int, default=4)
    ap.add_argument("--reference-fallback", action="store_true")
    ap.add_argument("--no-model", action="store_true", help="mutation-only data (no GPU)")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=6, help="problems per generation batch")
    ap.add_argument("--sandbox", choices=["docker", "subprocess"], default="docker")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not Path(a.splits_file).exists():
        save_splits(build_splits(a.seed), a.splits_file)
    splits = load_splits(a.splits_file)
    ids = ids_in_split(splits, a.split)
    if a.n_problems:
        ids = ids[: a.n_problems]

    from datasets import load_dataset

    rows, idset = {}, set(ids)
    for off in ("train", "validation", "test"):
        for r in load_dataset(MBPP_REPO, MBPP_CONFIG, split=off, revision=MBPP_REVISION):
            if int(r["task_id"]) in idset:
                rows[int(r["task_id"])] = r
    if a.sandbox == "docker":
        from selfcorrect.sandbox import DEFAULT_IMAGE, DockerEvaluator

        ev, image = DockerEvaluator(timeout_s=5.0), DEFAULT_IMAGE
    else:
        ev, image = SubprocessEvaluator(timeout_s=5.0), "subprocess(NOT isolated)"

    main_f, rej_f, err_f = (out / f"{a.split}.jsonl", out / f"{a.split}.rejected.jsonl", out / f"{a.split}.errors.jsonl")
    done_f = out / f"{a.split}.done"
    done = set(done_f.read_text().split()) if done_f.exists() else set()
    seen_ids = set()
    for f in (main_f, rej_f):
        if f.exists():
            seen_ids |= {json.loads(l)["id"] for l in f.read_text(encoding="utf-8").splitlines() if l.strip()}
    stats = Counter()

    tok = model = ro = shim = None
    if not a.no_model:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from selfcorrect.evaluation import _shim
        from selfcorrect.rollout import RolloutConfig, TaskRegistry, TwoStageRollout

        tok = AutoTokenizer.from_pretrained(a.model)
        model = AutoModelForCausalLM.from_pretrained(
            a.model, dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32).to(
            "cuda" if torch.cuda.is_available() else "cpu").eval()
        torch.manual_seed(a.seed)
        ro = TwoStageRollout(TaskRegistry([]), ev, RolloutConfig(temperature=a.temperature, max_new_tokens_y1=a.max_new))
        shim = _shim(model, tok)

    def emit(f: Path, rec: dict):
        with f.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def base_meta():
        return {"dataset_revision": MBPP_REVISION, "gen_version": GEN_VERSION, "sandbox_image": image,
                "created": time.strftime("%Y-%m-%dT%H:%M:%S")}

    def sample(contexts, temperature):
        ro.cfg.temperature = temperature
        return ro._sample(shim, contexts, a.max_new)

    def ctx_ids(messages):
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return tok(text, add_special_tokens=False)["input_ids"]

    todo = [t for t in ids if str(t) not in done]
    for b in range(0, len(todo), a.batch):
        batch_ids = todo[b:b + a.batch]
        probs = {}
        for tid in batch_ids:
            try:
                rec = make_record(rows[tid], public_k=1)
                if rec is None:
                    stats["skip_no_private_test"] += 1
                    done_f.open("a").write(f"{tid}\n")
                    continue
                ref = normalize(rows[tid]["code"])
                setup = rec["setup_code"]
                full = (setup + "\n" + ref) if setup else ref
                verify_all = rec["public_tests"] + rec["private_tests"]
                if ev.evaluate(full, verify_all).rate != 1.0:
                    stats["skip_bad_reference"] += 1
                    done_f.open("a").write(f"{tid}\n")
                    continue
                probs[tid] = dict(rec=rec, ref=ref, setup=setup, verify=rec["private_tests"], pub=rec["public_tests"])
            except Exception as exc:
                emit(err_f, {"task_id": tid, "stage": "prepare", "error": f"{type(exc).__name__}: {exc}"})
                stats["errors"] += 1

        def run(p, code, tests, fb=False):
            c = (p["setup"] + "\n" + code) if p["setup"] else code
            return ev.evaluate(c, tests, want_feedback=fb)

        def finalize(tid, p, kind, init_text, init_code, init_origin, corr_code, corr_origin, pub_i, ver_i):
            rid = record_id(tid, kind, init_code)
            if rid in seen_ids:
                stats["dup_skipped"] += 1
                return
            seen_ids.add(rid)
            corr_text = code_block(corr_code)
            pub_c, ver_c = run(p, corr_code, p["pub"]), run(p, corr_code, p["verify"])
            rec = {"id": rid, "task_id": tid, "split": a.split, "problem": p["rec"]["prompt"][0]["content"],
                   "initial_text": init_text, "initial_code": init_code, "feedback": pub_i.feedback,
                   "corrected_text": corr_text, "corrected_code": corr_code,
                   "initial_exec": {"public": summarize(pub_i), "verify": summarize(ver_i)},
                   "corrected_exec": {"public": summarize(pub_c), "verify": summarize(ver_c)},
                   "initial_origin": init_origin, "corrected_origin": corr_origin, "meta": base_meta()}
            reason = None
            if pub_c.rate != 1.0 or ver_c.rate != 1.0:
                reason = "correction_fails_tests"
            elif normalize(corr_code) == normalize(init_code):
                reason = "correction_identical_to_initial"
            else:
                ok, n = fits(tok, {"prompt": prompt_messages(rec["problem"], init_text, rec["feedback"]),
                                   "completion": [{"role": "assistant", "content": corr_text}]}, a.max_length) if tok else (True, 0)
                rec["n_tokens"] = n
                if not ok:
                    reason = "too_long"
            if reason:
                rec["reject_reason"] = reason
                emit(rej_f, rec)
                stats[f"rejected:{reason}"] += 1
            else:
                emit(main_f, rec)
                stats[f"accepted:{kind}:{corr_origin['kind']}"] += 1

        # ---- controlled mutants -------------------------------------------------------------------------------
        for tid, p in probs.items():
            kept = 0
            for mu in candidate_mutants(p["ref"], limit=a.n_mutants * 6, seed=a.seed * 1_000_003 + tid):
                if kept >= a.n_mutants:
                    break
                stats["mutants_tried"] += 1
                pub = run(p, mu.code, p["pub"], fb=True)
                if not informative_failure(pub):
                    stats[f"mutant_filtered:{pub.status if pub.rate < 1 else 'passes_public'}"] += 1
                    continue
                ver = run(p, mu.code, p["verify"])
                finalize(tid, p, "mutation", code_block(mu.code), mu.code,
                         {"kind": "mutation", "op": mu.op, "lineno": mu.lineno, "desc": mu.desc},
                         p["ref"], {"kind": "reference"}, pub, ver)
                kept += 1

        # ---- natural model errors --------------------------------------------------------------------------------
        if not a.no_model and probs:
            order = list(probs)
            ctxs, owners = [], []
            for tid in order:
                c = ctx_ids(probs[tid]["rec"]["prompt"])
                ctxs += [c] * a.n_natural
                owners += [tid] * a.n_natural
            gens = sample(ctxs, a.temperature)
            cands = {tid: [] for tid in order}
            for tid, (gen, ended) in zip(owners, gens):
                p = probs[tid]
                text = tok.decode(gen, skip_special_tokens=True)
                stats["natural_sampled"] += 1
                code = extract_code(text) if ended else None
                if code is None:
                    stats["natural_filtered:truncated_or_no_code"] += 1
                    continue
                pub = run(p, code, p["pub"], fb=True)
                if not informative_failure(pub):
                    stats[f"natural_filtered:{'passes_public' if pub.rate >= 1 else pub.status}"] += 1
                    continue
                if normalize_safe(code) == p["ref"]:
                    continue
                cands[tid].append((text, code, pub, run(p, code, p["verify"])))
            # self-correction attempts (batched)
            jobs = []
            for tid in order:
                seen_codes = set()
                for text, code, pub, ver in cands[tid]:
                    if code in seen_codes or len(seen_codes) >= a.max_natural_kept:
                        continue
                    seen_codes.add(code)
                    jobs.append((tid, text, code, pub, ver))
            fixes = {}
            if jobs and a.self_correct_tries > 0:
                ctxs2 = []
                for tid, text, code, pub, ver in jobs:
                    c = ctx_ids(prompt_messages(probs[tid]["rec"]["prompt"][0]["content"], text, pub.feedback))
                    ctxs2 += [c] * a.self_correct_tries
                outs2 = sample(ctxs2, 0.7)
                for j, (tid, text, code, pub, ver) in enumerate(jobs):
                    for gen, ended in outs2[j * a.self_correct_tries:(j + 1) * a.self_correct_tries]:
                        t2 = tok.decode(gen, skip_special_tokens=True)
                        c2 = extract_code(t2) if ended else None
                        if c2 is None:
                            continue
                        if run(probs[tid], c2, probs[tid]["pub"] + probs[tid]["verify"]).rate == 1.0:
                            fixes[j] = c2
                            break
            for j, (tid, text, code, pub, ver) in enumerate(jobs):
                p = probs[tid]
                origin = {"kind": "model_sample", "model": a.model, "temperature": a.temperature, "seed": a.seed}
                if j in fixes:
                    finalize(tid, p, "natural", text, code, origin, fixes[j],
                             {"kind": "self_rejection", "model": a.model, "tries": a.self_correct_tries}, pub, ver)
                elif a.reference_fallback:
                    finalize(tid, p, "natural", text, code, origin, p["ref"], {"kind": "reference"}, pub, ver)
                else:
                    stats["natural_no_correction_found"] += 1

        with done_f.open("a") as fh:
            for tid in probs:
                fh.write(f"{tid}\n")
        stats["problems_done"] += len(probs)
        print(f"[{min(b + a.batch, len(todo))}/{len(todo)} problems] " + json.dumps(dict(stats)), flush=True)

    report = {"split": a.split, "args": vars(a), "stats": dict(stats), "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    n_acc = sum(v for k, v in stats.items() if k.startswith("accepted"))
    n_rej = sum(v for k, v in stats.items() if k.startswith("rejected"))
    report["acceptance_rate_among_finalized"] = n_acc / max(n_acc + n_rej, 1)
    (out / f"{a.split}.report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["stats"], indent=1))
    if hasattr(ev, "close"):
        ev.close()


def normalize_safe(code: str) -> str:
    try:
        return normalize(code)
    except SyntaxError:
        return code


if __name__ == "__main__":
    main()
