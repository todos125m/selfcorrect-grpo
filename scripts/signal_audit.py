"""Estimate learning signal of a (G, K, public_k, temperature) setting from the base policy, BEFORE training.

    python scripts/signal_audit.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct --split train --n 30 --G0 4 --K0 4 --public-k 1 --out runs/audit_pk1.json
    python scripts/signal_audit.py ... --public-k 2 --out runs/audit_pk2.json

Samples G0 first attempts and K0 revisions each per problem at the training temperature, then reports for nested
sub-settings how many groups would carry non-zero advantage (see selfcorrect/audit.py for definitions).
GPU time is large: roughly (G0 + G0*K0) generations of up to --max-new tokens per problem.
Run it when the GPU is idle (it will compete with training/evaluation otherwise).
"""

import argparse
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from selfcorrect.audit import audit_table
from selfcorrect.data import load_mbpp
from selfcorrect.evaluator import SubprocessEvaluator
from selfcorrect.rollout import RolloutConfig, TaskRegistry, TwoStageRollout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--split", default="train", choices=["train", "train_rl", "validation"])
    ap.add_argument("--signal-ids-out", default=None, help="write the task_ids whose sampled groups carried any stage-1/stage-2 variance")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--G0", type=int, default=4)
    ap.add_argument("--K0", type=int, default=4)
    ap.add_argument("--public-k", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16 if dev == "cuda" else torch.float32)
    if a.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, a.adapter)
    model.to(dev).eval()
    torch.manual_seed(a.seed)

    if a.split == "train_rl":  # problem-level split decided before generation (selfcorrect/splits.py)
        from selfcorrect.splits import ids_in_split, load_splits

        keep = set(ids_in_split(load_splits("data/splits.json"), "train_rl"))
        recs = [r for r in load_mbpp("train", n=None, public_k=a.public_k) if r["task_id"] in keep]
        if a.n and a.n < len(recs):
            import random

            recs = random.Random(a.seed).sample(recs, a.n)
    else:
        recs = load_mbpp(a.split, n=a.n, seed=a.seed, public_k=a.public_k)
    M = a.G0 * a.K0
    ro = TwoStageRollout(TaskRegistry.from_records(recs), SubprocessEvaluator(timeout_s=5.0),
                         RolloutConfig(group_size=a.G0, revisions_per_attempt=a.K0, max_new_tokens_y1=a.max_new,
                                       max_new_tokens_y2=a.max_new, temperature=a.temperature))
    shim = SimpleNamespace(processing_class=tok, accelerator=SimpleNamespace(unwrap_model=lambda m: m), model=model,
                           args=SimpleNamespace(num_generations=M), eos_token_ids=[tok.eos_token_id])
    rho1, rho2 = [], []
    for i, rec in enumerate(recs):
        out = ro([rec["prompt"]] * M, shim)
        r1 = [None] * a.G0
        r2 = [[None] * a.K0 for _ in range(a.G0)]
        for row in range(M):
            g, k = out["g"][row], out["k"][row]
            r1[g] = out["rho1"][row]
            r2[g][k] = out["rho2"][row]
        rho1.append(r1)
        rho2.append(r2)
        print(f"[{i + 1}/{len(recs)}] mean rho1={sum(r1) / len(r1):.2f}", flush=True)

    settings = sorted({(g, k) for g in (2, a.G0) for k in (2, a.K0) if g <= a.G0 and k <= a.K0})
    table = audit_table(rho1, rho2, settings)
    res = {"args": vars(a), "table": table, "rho1": rho1, "rho2": rho2}
    print(f"\n{'G':>2} {'K':>2} {'stage1':>7} {'s2/prefix':>9} {'s2/pooled':>9} {'any':>6} {'fix_opp':>8} {'break_opp':>9}")
    f = lambda x: "  n/a" if (isinstance(x, float) and math.isnan(x)) else f"{x:5.2f}"
    for r in table:
        print(f"{r['G']:>2} {r['K']:>2} {f(r['stage1_var']):>7} {f(r['stage2_prefix']):>9} {f(r['stage2_pooled']):>9} "
              f"{f(r['any_signal']):>6} {f(r['fix_opp']):>8} {f(r['break_opp']):>9}")
    if a.signal_ids_out:
        from selfcorrect.audit import problems_with_signal

        ids = problems_with_signal([r["task_id"] for r in recs], rho1, rho2, G=2, K=min(2, a.K0))
        Path(a.signal_ids_out).write_text(json.dumps(ids), encoding="utf-8")
        print(f"{len(ids)}/{len(recs)} problems carry signal at (G=2, K={min(2, a.K0)}) -> {a.signal_ids_out}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
