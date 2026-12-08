"""Real MBPP loader (needs the local `datasets` cache) and LoRA wiring on the tiny model."""
import pytest
import torch

from selfcorrect.advantages import RewardConfig
from selfcorrect.data import load_mbpp, make_record
from selfcorrect.evaluator import SubprocessEvaluator, extract_code
from selfcorrect.rollout import TaskRegistry
from test_trainer_integration import CapturingTrainer, build


def test_make_record_splits_public_and_private_without_leaking():
    row = {"task_id": 1, "text": "Add numbers.", "test_list": ["assert f(1)==1", "assert f(2)==2", "assert f(3)==3"],
           "test_setup_code": "", "challenge_test_list": ["assert f(4)==4"]}
    r = make_record(row, public_k=1)
    assert r["public_tests"] == ["assert f(1)==1"]
    assert r["private_tests"] == ["assert f(2)==2", "assert f(3)==3", "assert f(4)==4"]
    shown = r["prompt"][0]["content"]
    assert "f(1)==1" in shown and not any(p in shown for p in ("f(2)==2", "f(3)==3", "f(4)==4"))
    with pytest.raises(ValueError):
        make_record(row, public_k=3)
    dup = dict(row, test_list=["assert f(1)==1", "assert f(1)==1", "assert f(2)==2"], challenge_test_list=[])
    assert make_record(dup)["private_tests"] == ["assert f(2)==2"]  # duplicate of a public test is not private
    assert make_record(dict(row, test_list=["assert f(1)==1", "assert f(1)==1"], challenge_test_list=[])) is None


@pytest.fixture(scope="module")
def mbpp():
    try:
        return {s: load_mbpp(s) for s in ("train", "validation", "test")}
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"MBPP not in the local datasets cache: {exc}")


def test_mbpp_splits_are_disjoint_registrable_and_never_leak_private_tests(mbpp):
    ids = {s: {r["task_id"] for r in rs} for s, rs in mbpp.items()}
    assert not (ids["train"] & ids["test"]) and not (ids["train"] & ids["validation"]) and not (ids["validation"] & ids["test"])
    for rs in mbpp.values():
        TaskRegistry.from_records(rs)  # unique prompts, otherwise this raises
        for r in rs:
            shown = r["prompt"][0]["content"]
            assert r["public_tests"] and r["private_tests"]
            assert all(p not in shown for p in r["private_tests"])


def test_mbpp_reference_solutions_pass_the_evaluator_on_a_sample(mbpp):
    """End-to-end data path check: reference code + setup_code + evaluator gives rho = 1 (so rho = 0 later is the model's)."""
    from datasets import load_dataset

    ds = {r["task_id"]: r for r in load_dataset("google-research-datasets/mbpp", "full", split="train")}
    ev = SubprocessEvaluator(timeout_s=10.0)
    ok = 0
    sample = mbpp["train"][:25]
    for r in sample:
        code = ds[r["task_id"]]["code"].replace("\r\n", "\n")
        res = ev.evaluate((r["setup_code"] + "\n" + code) if r["setup_code"] else code, r["private_tests"])
        ok += res.rate == 1.0
    assert ok >= 23, f"only {ok}/25 reference solutions pass: split/setup handling is probably wrong"


def test_lora_only_adapter_weights_train_and_advantage_placement_is_unchanged(tokenizer, tiny_model, tmp_path):
    from peft import LoraConfig

    peft_config = LoraConfig(r=4, lora_alpha=8, target_modules="all-linear", task_type="CAUSAL_LM")
    tr = build(tokenizer, tiny_model, tmp_path, reward_cfg=RewardConfig(alpha=0.5, delta_mode="sign"),
               trainer_kw={"peft_config": peft_config}, beta=0.02, learning_rate=5e-2)
    before = {n: p.detach().clone() for n, p in tr.model.named_parameters()}
    tr.train()
    changed = {n for n, p in tr.model.named_parameters() if not torch.equal(p, before[n])}
    assert changed and all("lora_" in n for n in changed), "only LoRA weights may change"
    trainable = {n for n, p in tr.model.named_parameters() if p.requires_grad}
    assert trainable and all("lora_" in n for n in trainable)
    # the stage-wise (B, T) advantages are still built per span with PEFT + KL (reference = adapter disabled)
    inputs, out = CapturingTrainer.captured[0]
    adv = out["advantages"]
    for i, inp in enumerate(inputs):
        l1, lf, l2 = inp["len_y1"], inp["len_fb"], inp["len_y2"]
        assert (adv[i, l1:l1 + lf] == 0).all() and (adv[i, l1 + lf + l2:] == 0).all()
    logged = {k for h in tr.state.log_history for k in h}
    assert "kl" in logged
