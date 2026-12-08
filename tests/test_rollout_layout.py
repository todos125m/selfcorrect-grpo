"""1. Token / mask alignment of the two-stage rollout (uses the real Qwen2.5 tokenizer + template, tiny weights)."""
from types import SimpleNamespace

import pytest
import torch

from conftest import ScriptedEvaluator
from selfcorrect.rollout import RolloutConfig, Task, TaskRegistry, TwoStageRollout, build_feedback_ids

PROMPT = [{"role": "user", "content": "Write add(a, b). Answer in a ```python block."}]
TASK = Task(PROMPT, ["assert add(1, 2) == 3"], ["assert add(0, 0) == 0", "assert add(2, 2) == 4"])
FB = "Public tests: 0/1 passed."


def fake_trainer(tok, model, M):
    acc = SimpleNamespace(unwrap_model=lambda m: m)
    return SimpleNamespace(processing_class=tok, accelerator=acc, model=model,
                           args=SimpleNamespace(num_generations=M), eos_token_ids=[tok.eos_token_id])


def test_feedback_ids_are_exactly_the_template_continuation(tokenizer):
    tok, eos = tokenizer, tokenizer.eos_token_id
    y1 = "```python\ndef add(a, b):\n    return a - b\n```"
    prompt_text = tok.apply_chat_template(PROMPT, tokenize=False, add_generation_prompt=True)
    prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
    y1_ids = tok(y1, add_special_tokens=False)["input_ids"] + [eos]

    fb_ids = build_feedback_ids(tok, PROMPT, y1, FB, y1_ended_with_eos=True, eos_id=eos)
    assert tok.decode(fb_ids) == f"\n<|im_start|>user\n{FB}<|im_end|>\n<|im_start|>assistant\n"

    full_text = tok.apply_chat_template(
        PROMPT + [{"role": "assistant", "content": y1}, {"role": "user", "content": FB}],
        tokenize=False, add_generation_prompt=True)
    assert tok(full_text, add_special_tokens=False)["input_ids"] == prompt_ids + y1_ids + fb_ids

    cut = build_feedback_ids(tok, PROMPT, y1, FB, y1_ended_with_eos=False, eos_id=eos)
    assert cut[0] == eos and cut[1:] == fb_ids  # a missing EOS is supplied as an (unmasked-out) external token


def test_rollout_layout_masks_logprobs_and_extras(tokenizer, tiny_model):
    tok, model = tokenizer, tiny_model
    eos = tok.eos_token_id
    G, K = 2, 2
    cfg = RolloutConfig(group_size=G, revisions_per_attempt=K, max_new_tokens_y1=5, max_new_tokens_y2=4, temperature=1.0)
    ev = ScriptedEvaluator()
    ro = TwoStageRollout(TaskRegistry([TASK]), ev, cfg)
    trainer = fake_trainer(tok, model, G * K)

    # script the sampler: y1[0] ends with EOS, y1[1] is truncated; both y2 per prefix: one ended, one truncated
    y_ids = tok("ab cd", add_special_tokens=False)["input_ids"]
    script = iter([
        [(y_ids + [eos], True), (y_ids[:2], False)],  # stage-1
        [(y_ids[:1] + [eos], True), (y_ids[:3], False), (y_ids[1:3] + [eos], True), (y_ids[:2], False)],  # stage-2
    ])
    ro._sample = lambda trainer_, contexts, max_new: next(script)

    out = ro([PROMPT] * (G * K), trainer)
    B = G * K
    assert all(len(out[k]) == B for k in ("prompt_ids", "completion_ids", "logprobs", "env_mask", "rho1", "rho2"))

    prompt_ids = out["prompt_ids"][0]
    for i in range(B):
        g, k = out["g"][i], out["k"][i]
        l1, lf, l2 = out["len_y1"][i], out["len_fb"][i], out["len_y2"][i]
        comp, mask, lp = out["completion_ids"][i], out["env_mask"][i], out["logprobs"][i]
        assert (g, k) == (i // K, i % K)
        assert len(comp) == len(mask) == len(lp) == l1 + lf + l2
        # env_mask: y1 only through k == 0, feedback never, y2 always
        assert mask[:l1] == [1 if k == 0 else 0] * l1
        assert mask[l1:l1 + lf] == [0] * lf
        assert mask[l1 + lf:] == [1] * l2
        # y1 tokens identical across the K revisions of one first attempt
        assert comp[:l1] == out["completion_ids"][g * K][:out["len_y1"][g * K]]
        # an un-ended y1 gets its EOS from the external (masked) feedback block
        if not out["y1_ended"][i]:
            assert comp[l1] == eos
        # feedback text is exactly the template continuation
        text_fb = tok.decode(comp[l1:l1 + lf])
        assert text_fb.endswith("<|im_start|>assistant\n") and "<|im_start|>user\n" in text_fb
        assert lp[l1:l1 + lf] == [0.0] * lf

    # sampling-time logprobs == one full forward over the concatenated training sequence
    model.eval()
    for i in range(B):
        seq = torch.tensor([out["prompt_ids"][i] + out["completion_ids"][i]])
        with torch.no_grad():
            lp_full = torch.log_softmax(model(input_ids=seq).logits[0].float(), -1)
        P = len(out["prompt_ids"][i])
        for t, (tok_id, m) in enumerate(zip(out["completion_ids"][i], out["env_mask"][i])):
            ref = lp_full[P + t - 1, tok_id].item()
            if t < out["len_y1"][i] or t >= out["len_y1"][i] + out["len_fb"][i]:  # y1 or y2 position
                assert out["logprobs"][i][t] == pytest.approx(ref, abs=1e-4), (i, t)

    # rho: first-attempt value shared by the K rows of a prefix; unscorable never silently 0
    assert out["rho1"][0] == out["rho1"][1] and out["rho1"][2] == out["rho1"][3]
    assert out["status1"][1] == "ok" or out["status1"][1] == "truncated"
    # the truncated y1 (g = 1) is scored 0 under truncated_policy="fail" without calling the evaluator
    assert out["rho1"][2] == 0.0 and out["status1"][2] == "truncated"


def test_group_with_mismatched_prompts_is_rejected(tokenizer, tiny_model):
    ro = TwoStageRollout(TaskRegistry([TASK]), ScriptedEvaluator(), RolloutConfig(group_size=1, revisions_per_attempt=2))
    other = [{"role": "user", "content": "different"}]
    with pytest.raises(ValueError):
        ro([PROMPT, other], fake_trainer(tokenizer, tiny_model, 2))


def test_wrong_num_generations_is_rejected(tokenizer, tiny_model):
    ro = TwoStageRollout(TaskRegistry([TASK]), ScriptedEvaluator(), RolloutConfig(group_size=2, revisions_per_attempt=2))
    with pytest.raises(ValueError):
        ro([PROMPT] * 3, fake_trainer(tokenizer, tiny_model, 3))
