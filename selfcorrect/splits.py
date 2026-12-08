"""Problem-level data splits, decided BEFORE any sample is generated.

Unit of splitting: MBPP ``task_id``. Every generated sample (natural attempt, mutant, correction) inherits the split of
its problem, so versions of one problem can never straddle splits.

    official MBPP split   ->  ours
    train      (374)      ->  train_sft  /  train_rl   (seeded 50/50 hash of task_id: SFT never sees RL problems)
    validation (90)       ->  validation               (model/arm selection, early stopping)
    test       (500)      ->  test                     (final report only; never used for training or selection)
    prompt     (10)       ->  excluded                 (MBPP's few-shot prompt problems)

Known limitation: the split is by ID, not by semantic similarity; near-duplicate problems (e.g. two variants of the same
function) may sit in different splits.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

MBPP_REPO = "google-research-datasets/mbpp"
MBPP_CONFIG = "full"
MBPP_REVISION = "4bb6404fdc6cacfda99d4ac4205087b89d32030c"  # commit sha (HF dataset_info, last modified 2024-01-04)
SPLITS = ("train_sft", "train_rl", "validation", "test", "excluded")


def hash_bucket(task_id: int, seed: int, n: int = 2) -> int:
    h = hashlib.sha256(f"{seed}:{task_id}".encode()).hexdigest()
    return int(h, 16) % n


def assign_split(official: str, task_id: int, seed: int) -> str:
    if official == "train":
        return "train_sft" if hash_bucket(task_id, seed) == 0 else "train_rl"
    return {"validation": "validation", "test": "test", "prompt": "excluded"}[official]


def build_splits(seed: int = 0, official_ids: dict[str, list[int]] | None = None) -> dict:
    """Return {"meta": {...}, "task_split": {task_id: split}}. ``official_ids`` maps official split -> task ids
    (loaded from the pinned dataset revision when omitted)."""
    if official_ids is None:
        from datasets import load_dataset

        official_ids = {sp: [int(x) for x in load_dataset(MBPP_REPO, MBPP_CONFIG, split=sp, revision=MBPP_REVISION)["task_id"]]
                        for sp in ("train", "validation", "test", "prompt")}
    task_split: dict[int, str] = {}
    for off, ids in official_ids.items():
        for tid in ids:
            if tid in task_split:
                raise ValueError(f"task_id {tid} appears in more than one official split")
            task_split[tid] = assign_split(off, tid, seed)
    counts = {sp: sum(1 for v in task_split.values() if v == sp) for sp in SPLITS}
    return {"meta": {"dataset": MBPP_REPO, "config": MBPP_CONFIG, "revision": MBPP_REVISION, "seed": seed, "counts": counts},
            "task_split": {str(k): v for k, v in sorted(task_split.items())}}


def save_splits(obj: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1), encoding="utf-8")


def load_splits(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def ids_in_split(obj: dict, split: str) -> list[int]:
    return sorted(int(t) for t, s in obj["task_split"].items() if s == split)
