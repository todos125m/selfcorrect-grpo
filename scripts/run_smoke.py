"""Tiny end-to-end run: real TwoStageGRPOTrainer + real SubprocessEvaluator on toy tasks.

    python scripts/run_smoke.py --model trl-internal-testing/tiny-Qwen2ForCausalLM-2.5 --steps 2

With the random tiny model no answer contains code, so every reward is 0 and all groups have zero variance
(advantages are exactly 0): this checks that the pipeline (generation -> feedback -> second generation ->
subprocess evaluation -> per-token advantages -> TRL loss) runs, NOT that anything is learned.
For a real pilot pass e.g. --model Qwen/Qwen2.5-Coder-1.5B-Instruct (pin the revision you use) and a real dataset.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig

from selfcorrect.advantages import RewardConfig
from selfcorrect.evaluator import SubprocessEvaluator
from selfcorrect.rollout import RolloutConfig, TaskRegistry, TwoStageRollout
from selfcorrect.trainer import TwoStageGRPOTrainer

FORMAT = "Answer with a single ```python code block."


def toy_records(n: int = 8) -> list[dict]:
    recs = []
    for i in range(n):
        recs.append({
            "prompt": [{"role": "user", "content": f"Write a function f{i}(a, b) returning a + b + {i}. {FORMAT}"}],
            "public_tests": [f"assert f{i}(1, 2) == {3 + i}"],
            "private_tests": [f"assert f{i}(0, 0) == {i}", f"assert f{i}(5, 7) == {12 + i}", f"assert f{i}(-3, 3) == {i}"],
        })
    return recs


def rho2_reward(rho2, **kwargs):  # logged by TRL; the training signal comes from the stage-wise advantages
    return [None if r != r else float(r) for r in rho2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--group-size", type=int, default=2)
    ap.add_argument("--revisions", type=int, default=2)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--delta-mode", default="sign", choices=["linear", "sign"])
    ap.add_argument("--baseline", default="per_prefix", choices=["per_prefix", "pooled"])
    ap.add_argument("--out", default="runs/smoke")
    ap.add_argument("--cpu", action="store_true", default=not torch.cuda.is_available())
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32 if a.cpu else torch.bfloat16)
    recs = toy_records()
    M = a.group_size * a.revisions
    rollout = TwoStageRollout(
        TaskRegistry.from_records(recs), SubprocessEvaluator(timeout_s=5.0),
        RolloutConfig(group_size=a.group_size, revisions_per_attempt=a.revisions,
                      max_new_tokens_y1=a.max_new, max_new_tokens_y2=a.max_new))
    args = GRPOConfig(
        output_dir=a.out, per_device_train_batch_size=M, gradient_accumulation_steps=2, num_generations=M,
        max_steps=a.steps, learning_rate=1e-6, beta=0.02, report_to="none", use_cpu=a.cpu,
        save_strategy="no", logging_steps=1, seed=0)
    trainer = TwoStageGRPOTrainer(
        model=model, reward_funcs=rho2_reward, args=args, train_dataset=Dataset.from_list(recs),
        processing_class=tok, rollout=rollout,
        reward_cfg=RewardConfig(alpha=a.alpha, delta_mode=a.delta_mode, stage2_baseline=a.baseline))
    trainer.train()
    print("evaluator calls:", rollout.n_exec)
    print({k: v for k, v in trainer.state.log_history[-2].items() if k.startswith("selfcorrect/")})


if __name__ == "__main__":
    main()
