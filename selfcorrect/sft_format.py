"""SFT record schema and conversion to TRL's conversational prompt-completion format.

Record (one JSON object per line):
{
  "id": sha1(task_id|kind|normalized initial code)[:16],   "task_id": int,   "split": "train_sft",
  "problem": str,                       # the user message shown in the first turn (contains ONLY the public test)
  "initial_text": str,                  # the assistant message of turn 1 exactly as shown to the model
  "initial_code": str,                  # code extracted/normalised from it
  "feedback": str,                      # REAL execution feedback from the sandbox (public test only)
  "corrected_text": str,                # supervised target (assistant message of turn 2)
  "corrected_code": str,
  "initial_exec": {"public": {...}, "verify": {...}},   # {"passed","total","status"} per test group
  "corrected_exec": {"public": {...}, "verify": {...}},
  "initial_origin": {"kind": "model_sample"|"mutation", ...},   # model/temperature/seed  |  op/lineno/desc
  "corrected_origin": {"kind": "reference"|"self_rejection", ...},
  "meta": {"dataset_revision", "gen_version", "sandbox_image", "created"}
}
Test roles: ``public`` = shown in the problem text and used for feedback; ``verify`` = hidden train-time tests used ONLY to
accept a correction (never shown); the final-evaluation tests of the validation/test splits never enter this file.

Training view: prompt = [user: problem][assistant: initial_text][user: revise_instruction(feedback)],
               completion = [assistant: corrected_text].   Loss is computed on the completion tokens only (incl. EOS).
"""

from __future__ import annotations

import hashlib

from .rollout import RolloutConfig

REVISE_INSTRUCTION = RolloutConfig().revise_instruction  # single source of truth: same wording as the RL/eval pipeline
GEN_VERSION = "sft-data-v1"


def code_block(code: str) -> str:
    return f"```python\n{code.rstrip()}\n```"


def record_id(task_id: int, kind: str, initial_code: str) -> str:
    return hashlib.sha1(f"{task_id}|{kind}|{initial_code}".encode()).hexdigest()[:16]


def prompt_messages(problem: str, initial_text: str, feedback: str) -> list[dict]:
    return [
        {"role": "user", "content": problem},
        {"role": "assistant", "content": initial_text},
        {"role": "user", "content": REVISE_INSTRUCTION.format(feedback=feedback)},
    ]


def to_training_example(rec: dict) -> dict:
    return {"prompt": prompt_messages(rec["problem"], rec["initial_text"], rec["feedback"]),
            "completion": [{"role": "assistant", "content": rec["corrected_text"]}]}


def fits(tokenizer, example: dict, max_length: int) -> tuple[bool, int]:
    """Token length of prompt+completion under the model's chat template (truncation is NOT allowed: it would cut the
    target's tail / EOS, so over-long examples are dropped instead)."""
    text = tokenizer.apply_chat_template(example["prompt"] + example["completion"], tokenize=False)
    n = len(tokenizer(text, add_special_tokens=False)["input_ids"])
    return n <= max_length, n
