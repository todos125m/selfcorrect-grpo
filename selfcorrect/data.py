"""Small real dataset: MBPP (google-research-datasets/mbpp, config "full") -> TwoStageRollout task records.

Public/private split (MBPP gives 3 asserts per problem):
    public  = the first ``public_k`` asserts (default 1): shown in the prompt (they fix the function name and
              signature) and used for execution feedback;
    private = the remaining asserts + ``challenge_test_list``: NEVER shown to the model; used for rewards/eval.
So rho takes values in {0, 1/2, 1} for most problems: a coarse signal. That coarseness is a property of MBPP,
not a design choice; use a dataset with more tests per problem for a serious study.

Splits are MBPP's own (train 374 / validation 90 / test 500 / prompt 10). Train on "train", tune on
"validation", report on "test". Pre-training contamination of MBPP in code models cannot be ruled out here.
"""

from __future__ import annotations

import random

FORMAT_INSTRUCTION = "Answer with the complete solution in a single ```python code block."


def make_record(row: dict, public_k: int = 1) -> dict | None:
    """Returns None when no private test remains after removing exact duplicates of public tests.

    (Real MBPP data repeats an assert in a few problems; leaving a duplicate in the private list would leak
    a test that the prompt already shows.)
    """
    tests = [t.strip() for t in row["test_list"]]
    if not 0 < public_k < len(tests):
        raise ValueError(f"task {row['task_id']}: need 0 < public_k < {len(tests)}")
    public = tests[:public_k]
    private = []
    for t in tests[public_k:] + [t.strip() for t in row.get("challenge_test_list", [])]:
        if t not in public and t not in private:
            private.append(t)
    if not private:
        return None
    text = row["text"].strip()
    shown = "\n".join(public)
    content = f"{text}\nYour code should pass this test:\n{shown}\n{FORMAT_INSTRUCTION}"
    return {
        "prompt": [{"role": "user", "content": content}],
        "public_tests": public,
        "private_tests": private,
        "setup_code": (row.get("test_setup_code") or "").replace("\r\n", "\n"),
        "task_id": int(row["task_id"]),
    }


def load_mbpp(split: str = "train", n: int | None = None, seed: int = 0, public_k: int = 1) -> list[dict]:
    """Load MBPP records (needs the `datasets` cache or network). ``n`` takes a seeded random subset."""
    from datasets import load_dataset

    ds = load_dataset("google-research-datasets/mbpp", "full", split=split)
    rows = [r for r in (make_record(r, public_k) for r in ds) if r is not None]
    seen, unique = set(), []
    for r in rows:  # TaskRegistry identifies tasks by prompt text
        key = r["prompt"][0]["content"]
        if key not in seen:
            seen.add(key)
            unique.append(r)
    if n is not None and n < len(unique):
        unique = random.Random(seed).sample(unique, n)
    return unique
