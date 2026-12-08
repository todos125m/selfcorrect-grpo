import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

TINY_MODEL = os.environ.get("SC_TEST_MODEL", "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5")


@pytest.fixture(scope="session")
def model_dir():
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(TINY_MODEL, local_files_only=True)
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"{TINY_MODEL} is not in the local HF cache: {exc}")


@pytest.fixture(scope="session")
def tokenizer(model_dir):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_dir)


@pytest.fixture()
def tiny_model(model_dir):
    import torch
    from transformers import AutoModelForCausalLM

    torch.manual_seed(0)
    return AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)


class ScriptedEvaluator:
    """Deterministic fake evaluator: cycles through scripted pass rates, ignoring the code."""

    def __init__(self, rates=(0.0, 1.0, 0.5, 1.0, 0.0, 0.5, 1.0, 0.0)):
        self.rates = list(rates)
        self.i = 0
        self.calls = []

    def evaluate(self, code, tests, *, want_feedback=False, feedback_max_chars=600):
        from selfcorrect.evaluator import EvalResult

        r = self.rates[self.i % len(self.rates)]
        self.i += 1
        total = len(tests)
        passed = round(r * total)
        self.calls.append((code, tuple(tests), want_feedback))
        fb = f"{passed}/{total} public tests passed." if want_feedback else ""
        return EvalResult(passed, total, "ok", fb)
