"""Worst-case VRAM probe for LoRA SFT: one optimizer step with synthetic full-length batches.

    python scripts/vram_probe.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct --configs 1x1024 2x1024 4x1024
Reports peak allocated/reserved memory per (batch x length). Use it to pick --batch/--grad-accum/--max-length BEFORE a
long run; OOM is reported instead of crashing. Synthetic tokens: the numbers depend on shapes, not on content.
"""
import argparse
import gc

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
ap.add_argument("--configs", nargs="+", default=["1x1024", "2x1024", "4x1024"])
ap.add_argument("--rank", type=int, default=16)
a = ap.parse_args()

model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).cuda()
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, target_modules="all-linear", task_type="CAUSAL_LM"))
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
base = torch.cuda.memory_allocated() / 1024**3
print(f"weights+LoRA resident: {base:.2f} GB; device total {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
model.train()
for cfg in a.configs:
    bs, L = map(int, cfg.split("x"))
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    try:
        ids = torch.randint(1000, 100000, (bs, L), device="cuda")
        out = model(input_ids=ids, labels=ids)
        out.loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        print(f"{cfg:>9}: peak allocated {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB, reserved {torch.cuda.max_memory_reserved() / 1024**3:.2f} GB")
    except torch.cuda.OutOfMemoryError:
        print(f"{cfg:>9}: OOM")
        opt.zero_grad(set_to_none=True)
