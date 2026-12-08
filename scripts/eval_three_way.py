"""Same-protocol comparison of several policies on the same problems: base / SFT / SFT+GRPO (and GRPO ablation arms).

    python scripts/eval_three_way.py --split validation --n 90 --out runs/eval3 ^
        --state base=none --state sft=runs/sft_v1/adapter --state sft_grpo=runs/grpo_v1/delta_sign_s0

Identical for every state: problems, seed, temperature, max_new tokens, ONE revision turn, feedback = public test only (real
execution, same evaluator), same resampling budget. A state is a LoRA adapter on the SAME base model; the GRPO adapter was
trained by continuing the SFT adapter (run_pilot.py --init-adapter), so it already contains the SFT weights.
Cost columns: generated tokens per problem, wall time, peak CUDA memory (reset per state).
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from selfcorrect.data import load_mbpp
from selfcorrect.evaluation import evaluate_policy
from selfcorrect.report import format_table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--state", action="append", required=True, help="name=adapter_dir | name=none")
    ap.add_argument("--split", default="validation", choices=["train", "validation", "test"])
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--resample-n", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sandbox", choices=["docker", "subprocess"], default="docker")
    ap.add_argument("--out", default="runs/eval3")
    a = ap.parse_args()

    if a.split == "test":
        print("NOTE: report the test split once, after choosing the final state on validation.")
    if a.sandbox == "docker":
        from selfcorrect.sandbox import DockerEvaluator

        ev = DockerEvaluator(timeout_s=5.0)
    else:
        from selfcorrect.evaluator import SubprocessEvaluator

        ev = SubprocessEvaluator(timeout_s=5.0)
    recs = load_mbpp(a.split, n=a.n, seed=a.seed)
    tok = AutoTokenizer.from_pretrained(a.model)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    results = {}
    for spec in a.state:
        name, path = spec.split("=", 1)
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16 if dev == "cuda" else torch.float32)
        if path != "none":
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, path)
        model.to(dev).eval()
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        res = evaluate_policy(model, tok, recs, ev, temperature=a.temperature, max_new=a.max_new, resample_n=a.resample_n, seed=a.seed)
        res["wall_s"] = time.time() - t0
        if dev == "cuda":
            res["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 1024**3
            res["peak_vram_reserved_gb"] = torch.cuda.max_memory_reserved() / 1024**3
        res["adapter"] = path
        results[name] = res
        del model
        if dev == "cuda":
            torch.cuda.empty_cache()
        print(f"[{name}] acc1={res['correction']['acc1']:.3f} acc2={res['correction']['acc2']:.3f}", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"args": vars(a), "results": results}, indent=1, default=float), encoding="utf-8")
    table = format_table(results)
    (out / "table.md").write_text(table, encoding="utf-8")
    print(table)
    if hasattr(ev, "close"):
        ev.close()


if __name__ == "__main__":
    main()
