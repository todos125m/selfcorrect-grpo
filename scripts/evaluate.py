"""Evaluate a base model or a LoRA adapter on held-out MBPP: correction metrics vs matched-budget resampling.

    python scripts/evaluate.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct --split validation --n 90 --out runs/eval_base.json
    python scripts/evaluate.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct --adapter runs/mars_s0 --split test --out runs/eval_mars_s0.json

Report the SAME problems/seeds for every arm. Report the "test" split only once, after choosing the arm on "validation".
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from selfcorrect.data import load_mbpp
from selfcorrect.evaluation import evaluate_policy
from selfcorrect.evaluator import SubprocessEvaluator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None, help="LoRA adapter directory saved by run_pilot.py")
    ap.add_argument("--split", default="validation", choices=["train", "validation", "test"])
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--resample-n", type=int, default=2)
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
    recs = load_mbpp(a.split, n=a.n, seed=a.seed)
    res = evaluate_policy(model, tok, recs, SubprocessEvaluator(timeout_s=5.0), temperature=a.temperature,
                          max_new=a.max_new, resample_n=a.resample_n, seed=a.seed)
    res["args"] = vars(a)
    text = json.dumps(res, indent=2, default=float)
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
