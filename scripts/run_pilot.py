"""LoRA pilot on MBPP for one (arm, seed). Defaults come from configs/pilot_mbpp_qwen25coder15b_lora.json.

    python scripts/run_pilot.py --arm delta_sign --seed 0
    python scripts/run_pilot.py --arm mars --seed 0 --model trl-internal-testing/tiny-Qwen2ForCausalLM-2.5 --train-n 8 --max-steps 1 --cpu   # wiring dry-run

STATUS: the wiring was exercised on CPU with the tiny random model only. It has NOT been run on a GPU with a real
model. Memory/time numbers in the config are estimates. Gradient checkpointing + LoRA is a documented-but-untested
combination here; if TRL complains about inputs requiring grad, call model.enable_input_require_grads() before training.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig

from selfcorrect.arms import ARMS, arm_config
from selfcorrect.callbacks import PeakMemoryCallback
from selfcorrect.data import load_mbpp
from selfcorrect.evaluator import SubprocessEvaluator
from selfcorrect.rollout import RolloutConfig, TaskRegistry, TwoStageRollout
from selfcorrect.trainer import TwoStageGRPOTrainer

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "pilot_mbpp_qwen25coder15b_lora.json"


def rho2_reward(rho2, **kwargs):  # logged by TRL; the training signal comes from the stage-wise advantages
    return [None if r != r else float(r) for r in rho2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model")
    ap.add_argument("--train-n", type=int)
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--max-new", type=int)
    ap.add_argument("--out-root", default="runs")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--G", type=int, default=None, help="first attempts per problem (overrides config)")
    ap.add_argument("--K", type=int, default=None, help="revisions per first attempt (overrides config)")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--beta", type=float, default=None)
    ap.add_argument("--save-steps", type=int, default=10, help="checkpoint every N optimizer steps (0 = never)")
    ap.add_argument("--only-ids", default=None, help="JSON file with a list of task_ids to train on (e.g. problems that carried signal in the audit); same list for every arm")
    ap.add_argument("--resume", action="store_true", help="continue from the newest checkpoint in the run directory")
    ap.add_argument("--microbatch", type=int, default=None, help="rows per forward/backward pass (default G*K). The generation batch (4 problems x G*K rows) stays the same; lower this to cut peak VRAM")
    ap.add_argument("--init-adapter", default=None, help="continue training this LoRA adapter (e.g. the SFT adapter); the reference policy for KL becomes a frozen copy of it")
    a = ap.parse_args()

    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    for key, val in (("model", a.model), ("train_n", a.train_n), ("max_steps", a.max_steps)):
        if val is not None:
            cfg[key] = val
    for key, val in (("group_size", a.G), ("revisions_per_attempt", a.K), ("learning_rate", a.lr), ("beta", a.beta)):
        if val is not None:
            cfg[key] = val
    if a.max_new is not None:
        cfg["max_new_tokens_y1"] = cfg["max_new_tokens_y2"] = a.max_new
    use_cuda = torch.cuda.is_available() and not a.cpu
    G, K = cfg["group_size"], cfg["revisions_per_attempt"]
    M = G * K
    micro = a.microbatch or cfg.get('microbatch') or M
    if (cfg["grad_accum"] * M) % micro:
        raise SystemExit("microbatch must divide grad_accum * G * K")
    out = Path(a.out_root) / f"{a.arm}_s{a.seed}"

    if cfg["train_split"] in ("train_rl", "train_sft"):  # problem-level split decided before any generation (selfcorrect/splits.py)
        from selfcorrect.splits import ids_in_split, load_splits

        keep = set(ids_in_split(load_splits(cfg.get("splits_file", "data/splits.json")), cfg["train_split"]))
        recs = [r for r in load_mbpp("train", n=None, public_k=cfg["public_k"]) if r["task_id"] in keep]
        if cfg["train_n"] and cfg["train_n"] < len(recs):
            import random

            recs = random.Random(a.seed).sample(recs, cfg["train_n"])
    else:
        recs = load_mbpp(cfg["train_split"], n=cfg["train_n"], seed=a.seed, public_k=cfg["public_k"])
    if a.only_ids:
        keep_ids = set(json.loads(Path(a.only_ids).read_text(encoding="utf-8")))
        recs = [r for r in recs if r["task_id"] in keep_ids]
        print(f"--only-ids: {len(recs)} problems")
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=torch.bfloat16 if use_cuda else torch.float32)
    lora = cfg["lora"]
    peft_config = LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                             target_modules=lora["target_modules"], task_type="CAUSAL_LM")
    if a.init_adapter:
        # TRL 1.16.0 (grpo_trainer.py ~l.478): a PeftModel with a pretrained adapter + beta != 0 gets a frozen "ref" copy of the
        # adapter as the KL reference, so the KL anchors to the SFT policy, not to the base model.
        from peft import PeftModel

        if cfg["beta"] == 0:
            raise SystemExit("--init-adapter needs beta > 0 so that the reference is the SFT policy")
        model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
        peft_config = None
    rollout = TwoStageRollout(
        TaskRegistry.from_records(recs), SubprocessEvaluator(timeout_s=5.0),
        RolloutConfig(group_size=G, revisions_per_attempt=K, max_new_tokens_y1=cfg["max_new_tokens_y1"],
                      max_new_tokens_y2=cfg["max_new_tokens_y2"], temperature=cfg["temperature"],
                      truncated_policy=cfg["truncated_policy"]))
    args = GRPOConfig(
        output_dir=str(out), per_device_train_batch_size=micro, gradient_accumulation_steps=cfg["grad_accum"] * M // micro,
        num_generations=M, max_steps=cfg["max_steps"], learning_rate=cfg["learning_rate"], beta=cfg["beta"],
        epsilon=cfg["epsilon"], loss_type=cfg["loss_type"], gradient_checkpointing=cfg["gradient_checkpointing"] and use_cuda,
        bf16=use_cuda, use_cpu=not use_cuda, report_to="none", save_strategy="steps" if a.save_steps else "no", save_steps=max(a.save_steps, 1),
        save_total_limit=2, logging_steps=1, seed=a.seed)
    trainer = TwoStageGRPOTrainer(
        model=model, reward_funcs=rho2_reward, args=args, train_dataset=Dataset.from_list(recs),
        processing_class=tok, rollout=rollout, reward_cfg=arm_config(a.arm), peft_config=peft_config,
        callbacks=[PeakMemoryCallback()])
    ckpt = bool(a.resume and any(out.glob("checkpoint-*")))
    trainer.train(resume_from_checkpoint=True if ckpt else None)
    trainer.save_model(str(out))  # LoRA adapter
    (out / "run_config.json").write_text(json.dumps({"arm": a.arm, "seed": a.seed, "config": cfg}, indent=2), encoding="utf-8")
    (out / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=2, default=float), encoding="utf-8")
    print("saved adapter + logs to", out, "| evaluator calls:", rollout.n_exec)


if __name__ == "__main__":
    main()
