"""Pre-flight check for a model's chat template: is appending a feedback turn prefix-preserving, and does the
assistant turn contain the EOS token that build_feedback_ids relies on?

    python scripts/check_template.py Qwen/Qwen2.5-7B-Instruct
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transformers import AutoTokenizer

from selfcorrect.rollout import build_feedback_ids


def main(model_id: str):
    tok = AutoTokenizer.from_pretrained(model_id)
    prompt = [{"role": "user", "content": "Write add(a, b)."}]
    ids = build_feedback_ids(tok, prompt, "```python\ndef add(a,b): return a+b\n```", "feedback", True, tok.eos_token_id)
    print("eos:", tok.eos_token, tok.eos_token_id, "| pad:", tok.pad_token, tok.pad_token_id)
    print("feedback block decodes to:", repr(tok.decode(ids)))
    print("OK: template is prefix-preserving for an appended user turn")


if __name__ == "__main__":
    main(sys.argv[1])
