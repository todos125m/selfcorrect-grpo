"""Training callbacks shared by SFT and GRPO scripts."""

from __future__ import annotations

import torch
from transformers import TrainerCallback


class PeakMemoryCallback(TrainerCallback):
    """Adds the CUDA peak memory (GB) since the last log to every logged dict and prints the run maximum at the end.

    ``peak_vram_gb``          = torch.cuda.max_memory_allocated (tensors actually allocated)
    ``peak_vram_reserved_gb`` = torch.cuda.max_memory_reserved  (what the caching allocator took from the driver; closer to
                                 what nvidia-smi shows and to what decides OOM)
    """

    def __init__(self):
        self.max_alloc = 0.0
        self.max_reserved = 0.0
        self.enabled = torch.cuda.is_available()

    def on_train_begin(self, args, state, control, **kw):
        if self.enabled:
            torch.cuda.reset_peak_memory_stats()

    def on_log(self, args, state, control, logs=None, **kw):
        if not self.enabled or logs is None:
            return
        a = torch.cuda.max_memory_allocated() / 1024**3
        r = torch.cuda.max_memory_reserved() / 1024**3
        self.max_alloc, self.max_reserved = max(self.max_alloc, a), max(self.max_reserved, r)
        logs["peak_vram_gb"] = round(a, 3)
        logs["peak_vram_reserved_gb"] = round(r, 3)

    def on_train_end(self, args, state, control, **kw):
        if self.enabled:
            print(f"[peak VRAM] allocated={self.max_alloc:.2f} GB  reserved={self.max_reserved:.2f} GB "
                  f"(device total {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB)")
