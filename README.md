# selfcorrect-grpo

Does a progress reward (the change between a first attempt and its revision) help a small code model revise its code?
SFT followed by GRPO on `Qwen2.5-Coder-1.5B-Instruct` with LoRA, on an 8 GB laptop GPU, with execution feedback from a Docker sandbox.

**Status: work in progress.** This repository holds the code, tests and pre-registered analysis plans. It does not report conclusions yet.

## What is here
- `selfcorrect/`: sandboxed evaluator, data splits, custom GRPO advantages and trainer, evaluation
- `scripts/`: data generation, training and evaluation entry points
- `tests/`: unit tests (sandbox tests need Docker)
- `PREREG_HUMANEVAL.md`, `PREREG_GATE.md`: analysis plans written before the results
- `DESIGN.md`, `DESIGN_V2.md`, `PLAN_GRPO.md`: design notes (Persian)

## Setup
Pinned versions are in `requirements.txt` (TRL internals are version-specific).

```
pip install -r requirements.txt
pytest
```
