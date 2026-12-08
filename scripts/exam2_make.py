"""Exam 2, step 1 (needs a free GPU): build a blind correction exam from REAL wrong attempts of a small model.

    python scripts/exam2_make.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct --out runs/exam2

Pipeline: sample ONE first attempt per problem from the model (pool of problems), score it on public and private
tests, keep attempts of three kinds, shuffle them under neutral ids, and write
    runs/exam2/view.txt     what the examinee sees: problem, the attempt's code, public-test feedback ONLY
    runs/exam2/labels.json  hidden: kind, rho1, private tests, and the small model's own revision (same y1 + feedback)
kinds: wrong_public  (fails the public test: informative feedback)
       right         (passes all private tests: the revision must not break it)
       wrong_hidden  (passes the public test but fails a private one: feedback is uninformative)
The examinee must not open labels.json before scoring.
"""

import argparse
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from selfcorrect.data import load_mbpp
from selfcorrect.evaluator import SubprocessEvaluator, extract_code
from selfcorrect.rollout import RolloutConfig, TaskRegistry, TwoStageRollout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--pool", type=int, default=120)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n-wrong-public", type=int, default=20)
    ap.add_argument("--n-right", type=int, default=10)
    ap.add_argument("--n-wrong-hidden", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=0.7, help="first-attempt sampling temperature")
    ap.add_argument("--revise-temperature", type=float, default=0.2)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", default="runs/exam2")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
    torch.manual_seed(a.seed)
    recs = load_mbpp(a.split, n=a.pool, seed=a.seed, public_k=1)
    reg = TaskRegistry.from_records(recs)
    ev = SubprocessEvaluator(timeout_s=10.0)
    cfg = RolloutConfig(group_size=1, revisions_per_attempt=1, max_new_tokens_y1=a.max_new, max_new_tokens_y2=a.max_new,
                        temperature=a.temperature)
    ro = TwoStageRollout(reg, ev, cfg)
    shim = SimpleNamespace(processing_class=tok, accelerator=SimpleNamespace(unwrap_model=lambda m: m), model=model,
                           args=SimpleNamespace(num_generations=1), eos_token_ids=[tok.eos_token_id])

    kept = {"wrong_public": [], "right": [], "wrong_hidden": []}
    for b in range(0, len(recs), a.batch):
        batch = recs[b:b + a.batch]
        ctxs = []
        for r in batch:
            text = tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True)
            ctxs.append(tok(text, add_special_tokens=False)["input_ids"])
        outs = ro._sample(shim, ctxs, a.max_new)
        for r, (gen, ended) in zip(batch, outs):
            task = reg.get(r["prompt"])
            text = tok.decode(gen, skip_special_tokens=True)
            code = extract_code(text)
            if not ended or code is None:
                continue  # truncated / no code block: not a usable "attempt"
            pub = ro._score(text, ended, task.public_tests, True, task.setup_code)
            priv = ro._score(text, ended, task.private_tests, False, task.setup_code)
            if pub.status == "infra_error" or priv.status == "infra_error":
                continue
            if pub.rate < 1.0:
                kind = "wrong_public"
            elif priv.rate == 1.0:
                kind = "right"
            else:
                kind = "wrong_hidden"
            kept[kind].append(dict(rec=r, text=text, code=code, fb=pub.feedback, rho1=priv.rate))
        print(f"pool {min(b + a.batch, len(recs))}/{len(recs)} kept " + str({k: len(v) for k, v in kept.items()}), flush=True)

    rng = random.Random(a.seed)
    want = {"wrong_public": a.n_wrong_public, "right": a.n_right, "wrong_hidden": a.n_wrong_hidden}
    items = []
    for kind, n in want.items():
        pool = kept[kind]
        rng.shuffle(pool)
        items += [dict(it, kind=kind) for it in pool[:n]]
    rng.shuffle(items)

    # the small model's own revision of the SAME attempt with the SAME feedback (controlled comparison)
    revise = cfg.revise_instruction
    cfg.temperature = a.revise_temperature
    for i, it in enumerate(items):
        it["id"] = f"e{i + 1:02d}"
        msgs = it["rec"]["prompt"] + [{"role": "assistant", "content": it["text"]},
                                      {"role": "user", "content": revise.format(feedback=it["fb"])}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        gen, ended = ro._sample(shim, [ids], a.max_new)[0]
        t2 = tok.decode(gen, skip_special_tokens=True)
        task = reg.get(it["rec"]["prompt"])
        r2 = ro._score(t2, ended, task.private_tests, False, task.setup_code)
        it["qwen_rho2"] = r2.rate

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    view = []
    for it in items:
        view.append(f"### {it['id']}\nPROBLEM:\n{it['rec']['prompt'][0]['content']}\n\nYOUR PREVIOUS ATTEMPT:\n```python\n{it['code']}\n```\n\n"
                    f"PUBLIC TEST RESULT:\n{it['fb']}\n")
    (out / "view.txt").write_text("\n".join(view), encoding="utf-8")
    labels = [dict(id=it["id"], kind=it["kind"], rho1=it["rho1"], qwen_rho2=it["qwen_rho2"], task_id=it["rec"]["task_id"],
                   setup_code=it["rec"]["setup_code"], private_tests=it["rec"]["private_tests"], code=it["code"])
              for it in items]
    (out / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    print("items:", {k: sum(1 for it in items if it["kind"] == k) for k in want}, "-> wrote", out)


if __name__ == "__main__":
    main()
