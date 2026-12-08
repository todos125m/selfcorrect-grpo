"""SFT warm-up with TRL SFTTrainer + LoRA on the generated correction data (TRL 1.16.0).

    python scripts/train_sft.py --train data/sft_v1/train_sft.jsonl --val data/sft_v1/validation.jsonl --out runs/sft_v1
    python scripts/train_sft.py ... --resume                       # continue from the newest checkpoint in --out
    python scripts/train_sft.py ... --max-steps 3 --smoke          # VRAM smoke test (prints peak memory)

Loss placement (verified by tests/test_sft_masking.py with the real Qwen2.5 tokenizer/template and SFTTrainer):
    prompt     = [user: problem][assistant: initial code][user: REAL feedback + instruction]   -> context only, labels = -100
    completion = [assistant: corrected code] + <|im_end|>                                       -> the only supervised tokens
Over-long examples are DROPPED (never truncated: truncation would cut the target's tail/EOS). No packing (it needs
flash-attention for padding-free batches, which is not available on this Windows setup).
Model choice: the INSTRUCT checkpoint, because the RL/eval pipeline uses its chat template and the same two-turn message format.
LoRA vs QLoRA: bf16 weights of a 1.5B model are ~3.1 GB, so plain LoRA is used. QLoRA (bitsandbytes) is not installed here and
was not tested.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from selfcorrect.callbacks import PeakMemoryCallback
from selfcorrect.sft_format import fits, to_training_example


def load_examples(path, tok, max_length, only_split=None):
    recs, seen = [], set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if only_split and r["split"] != only_split:
            raise SystemExit(f"{path}: record {r['id']} has split {r['split']!r}, expected {only_split!r} (split leakage guard)")
        if r["id"] in seen:
            continue
        seen.add(r["id"])
        ex = to_training_example(r)
        ok, n = fits(tok, ex, max_length)
        if ok:
            recs.append(dict(ex, task_id=r["task_id"]))
    dropped = len(seen) - len(recs)
    return recs, dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", default=None, help="JSONL of the validation split (loss only). Default: 8%% problem-level holdout of --train")
    ap.add_argument("--out", default="runs/sft_v1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=1, help="measured: 1x1024 tokens peaks at 5.1 GB, 2x1024 at 7.2-7.3 GB (spills on WDDM)")
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny logging interval, no checkpoints; for VRAM measurement")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    train, dropped = load_examples(a.train, tok, a.max_length, "train_sft")
    if a.val:
        val, dropped_v = load_examples(a.val, tok, a.max_length, "validation")
    else:  # problem-level holdout (never splits the versions of one problem)
        is_val = lambda t: int(hashlib.sha256(f"{a.seed}:val:{t}".encode()).hexdigest(), 16) % 100 < 8
        val = [r for r in train if is_val(r["task_id"])]
        train = [r for r in train if not is_val(r["task_id"])]
    print(f"train={len(train)} val={len(val)} dropped_too_long={dropped}")
    strip = lambda rs: [{"prompt": r["prompt"], "completion": r["completion"]} for r in rs]
    train_ds, val_ds = Dataset.from_list(strip(train)), (Dataset.from_list(strip(val)) if val else None)

    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16)
    peft_config = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout, target_modules="all-linear",
                             task_type="CAUSAL_LM")
    steps_per_epoch = max(len(train) // (a.batch * a.grad_accum), 1)
    cfg = SFTConfig(
        output_dir=a.out, seed=a.seed, max_length=a.max_length, packing=False, padding_free=False,
        per_device_train_batch_size=a.batch, per_device_eval_batch_size=a.batch, gradient_accumulation_steps=a.grad_accum,
        num_train_epochs=a.epochs, max_steps=a.max_steps, learning_rate=a.lr, lr_scheduler_type="cosine", warmup_steps=0.05,
        weight_decay=0.0, optim="adamw_torch", bf16=True, gradient_checkpointing=True,
        logging_steps=1 if a.smoke else 5, report_to="none", dataset_num_proc=1,
        eval_strategy="no" if (a.smoke or val_ds is None) else "steps", eval_steps=max(steps_per_epoch, 1),
        save_strategy="no" if a.smoke else "steps", save_steps=max(steps_per_epoch, 1), save_total_limit=2,
    )
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=train_ds, eval_dataset=val_ds, processing_class=tok,
                         peft_config=peft_config, callbacks=[PeakMemoryCallback()])
    ckpt = bool(a.resume and any(Path(a.out).glob("checkpoint-*")))
    trainer.train(resume_from_checkpoint=True if ckpt else None)
    trainer.save_model(str(Path(a.out) / "adapter"))
    (Path(a.out) / "run_config.json").write_text(json.dumps(vars(a) | {"n_train": len(train), "n_val": len(val)}, indent=1))
    print("saved adapter to", Path(a.out) / "adapter")


if __name__ == "__main__":
    main()
