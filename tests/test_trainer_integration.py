"""Real GRPOTrainer (TRL 1.16.0) on CPU with the tiny Qwen2 model and a scripted evaluator.

These tests verify the IMPLEMENTATION (wiring, masks, advantage placement, loss locality). They say nothing
about whether the method improves self-correction.
"""
import copy

import pytest
import torch
from datasets import Dataset
from trl import GRPOConfig

from conftest import ScriptedEvaluator
from selfcorrect.advantages import RewardConfig
from selfcorrect.rollout import RolloutConfig, TaskRegistry, TwoStageRollout
from selfcorrect.trainer import TwoStageGRPOTrainer

G, K = 2, 2


def records(n=4):
    return [
        {
            "prompt": [{"role": "user", "content": f"Task {i}: write f{i}(a, b). Answer in a ```python block."}],
            "public_tests": [f"assert f{i}(1, 2) == 3"],
            "private_tests": [f"assert f{i}(0, 0) == 0", f"assert f{i}(2, 2) == 4", f"assert f{i}(5, 1) == 6"],
        }
        for i in range(n)
    ]


class ForcedEosRollout(TwoStageRollout):
    """Test double: a random tiny model essentially never emits EOS, so close every generation with EOS to
    exercise the 'ended' path (the EOS logprob is still computed by the real model)."""

    def _sample(self, trainer, contexts, max_new):
        eos = trainer.processing_class.eos_token_id
        return [(g if ended else g + [eos], True) for g, ended in super()._sample(trainer, contexts, max_new)]


class CapturingTrainer(TwoStageGRPOTrainer):
    captured: list = []

    def _generate_and_score_completions(self, inputs):
        out = super()._generate_and_score_completions(inputs)
        type(self).captured.append(([dict(i) for i in inputs], {k: (v.clone() if torch.is_tensor(v) else v) for k, v in out.items()}))
        return out


def rho2_reward(rho2, **kwargs):  # base-class reward (only used for logging); NaN -> unscorable
    return [None if r != r else float(r) for r in rho2]


def build(tokenizer, model, tmp_path, reward_cfg=None, trainer_kw=None, **cfg_kw):
    recs = records()
    ro = ForcedEosRollout(TaskRegistry.from_records(recs), ScriptedEvaluator(),
                          RolloutConfig(group_size=G, revisions_per_attempt=K, max_new_tokens_y1=6, max_new_tokens_y2=6))
    cfg = dict(output_dir=str(tmp_path), per_device_train_batch_size=G * K, gradient_accumulation_steps=2,
               num_generations=G * K, max_steps=2, learning_rate=1e-2, report_to="none", use_cpu=True, bf16=False,
               save_strategy="no", logging_steps=1, beta=0.0, seed=0)
    cfg.update(cfg_kw)
    args = GRPOConfig(**cfg)
    CapturingTrainer.captured = []
    tr = CapturingTrainer(model=model, reward_funcs=rho2_reward, args=args, train_dataset=Dataset.from_list(recs),
                          processing_class=tokenizer, rollout=ro, reward_cfg=reward_cfg or RewardConfig(alpha=0.5, delta_mode="sign"),
                          **(trainer_kw or {}))
    return tr


@pytest.fixture()
def trained(tokenizer, tiny_model, tmp_path):
    tr = build(tokenizer, tiny_model, tmp_path)
    before = {n: p.detach().clone() for n, p in tr.model.named_parameters()}
    tr.train()
    return tr, before


def test_training_runs_and_updates_parameters(trained):
    tr, before = trained
    assert len(CapturingTrainer.captured) >= 1
    changed = any(not torch.equal(p, before[n]) for n, p in tr.model.named_parameters())
    assert changed
    assert all(torch.isfinite(p).all() for p in tr.model.parameters())
    logged = {k for h in tr.state.log_history for k in h}
    assert {"selfcorrect/acc1", "selfcorrect/acc2", "selfcorrect/frac_unscorable"} <= logged


def test_each_advantage_sits_only_on_its_own_token_span(trained):
    inputs, out = CapturingTrainer.captured[0]
    adv, cm, tm = out["advantages"], out["completion_mask"], out["tool_mask"]
    B, C = out["completion_ids"].shape
    assert adv.shape == (B, C) and adv.dtype == torch.float32
    seen_nonzero = False
    for i, inp in enumerate(inputs):
        l1, lf, l2 = inp["len_y1"], inp["len_fb"], inp["len_y2"]
        assert int(cm[i].sum()) == l1 + lf + l2
        a1, a2 = adv[i, :l1], adv[i, l1 + lf:l1 + lf + l2]
        assert (a1 == a1[0]).all() and (a2 == a2[0]).all()  # one constant per span
        assert (adv[i, l1:l1 + lf] == 0).all() and (adv[i, l1 + lf + l2:] == 0).all()
        # loss mask = completion_mask * tool_mask: feedback never trained, y1 only via k == 0, y2 always
        lm = (cm[i] * tm[i]).tolist()
        assert lm[:l1] == [1 if inp["k"] == 0 else 0] * l1
        assert lm[l1:l1 + lf] == [0] * lf and lm[l1 + lf:l1 + lf + l2] == [1] * l2
        seen_nonzero |= bool(a1[0] != 0 or a2[0] != 0)
    assert seen_nonzero, "scripted evaluator should create reward variance"


def test_trainer_assigns_the_right_stage_advantage_to_the_right_row(trained):
    """Independent recomputation of A1/A2 from the logged rewards, compared with what the trainer produced."""
    from selfcorrect.advantages import two_stage_advantages

    tr, _ = trained
    inputs, out = CapturingTrainer.captured[0]
    adv = out["advantages"]
    rc = tr._rollout.cfg
    by_x = {}
    for i, inp in enumerate(inputs):
        by_x.setdefault(inp["x_index"], {})[(inp["g"], inp["k"])] = i
    checked = 0
    for x, grid in by_x.items():
        rho1 = torch.tensor([inputs[grid[(g, 0)]]["rho1"] for g in range(G)], dtype=torch.float64)
        rho2 = torch.tensor([[inputs[grid[(g, k)]]["rho2"] for k in range(K)] for g in range(G)], dtype=torch.float64)
        len2 = torch.tensor([[inputs[grid[(g, k)]]["len_y2"] for k in range(K)] for g in range(G)], dtype=torch.float64)
        a1, a2 = two_stage_advantages(rho1, rho2, len2, float(rc.max_new_tokens_y2), tr.reward_cfg)
        for (g, k), i in grid.items():
            l1, lf = inputs[i]["len_y1"], inputs[i]["len_fb"]
            assert adv[i, 0].item() == pytest.approx(float(a1[g]), abs=1e-6)
            assert adv[i, l1 + lf].item() == pytest.approx(float(a2[g, k]), abs=1e-6)
            checked += 1
    assert checked == len(inputs)


def test_advantage_changes_the_loss_only_through_trained_positions(trained):
    """Closed-form check through TRL's real _compute_loss: at ratio 1, loss(a) = -sum(a * mask) / D."""
    tr, _ = trained
    inputs, out = CapturingTrainer.captured[0]
    B, C = out["completion_ids"].shape
    mask = out["completion_mask"] * out["tool_mask"]
    tr.model.train()

    def loss_of(adv):
        o = dict(out)
        o["advantages"] = adv
        with torch.no_grad():
            return tr._compute_loss(tr.model, o).item()

    unit = torch.ones(B, C)
    D = -mask.sum().item() / loss_of(unit)  # normaliser implied by TRL
    assert D > 0

    def span_adv(selector, value=3.0):
        a = torch.zeros(B, C)
        for i, inp in enumerate(inputs):
            l1, lf, l2 = inp["len_y1"], inp["len_fb"], inp["len_y2"]
            sl = selector(inp, l1, lf, l2)
            if sl is not None:
                a[i, sl] = value
        return a

    y1 = span_adv(lambda inp, l1, lf, l2: slice(0, l1))
    fb = span_adv(lambda inp, l1, lf, l2: slice(l1, l1 + lf))
    y2 = span_adv(lambda inp, l1, lf, l2: slice(l1 + lf, l1 + lf + l2))
    pad = span_adv(lambda inp, l1, lf, l2: slice(l1 + lf + l2, C))
    y1_dup = span_adv(lambda inp, l1, lf, l2: slice(0, l1) if inp["k"] > 0 else None)

    assert loss_of(fb) == pytest.approx(0.0, abs=1e-7)       # feedback tokens are not trained
    assert loss_of(pad) == pytest.approx(0.0, abs=1e-7)      # padding is not trained
    assert loss_of(y1_dup) == pytest.approx(0.0, abs=1e-7)   # duplicated y1 copies (k > 0) are not trained
    for a in (y1, y2):
        assert loss_of(a) == pytest.approx(-(a * mask).sum().item() / D, rel=1e-4)
    assert loss_of(y1) != 0 and loss_of(y2) != 0
    assert loss_of(y1 + y2) == pytest.approx(loss_of(y1) + loss_of(y2), rel=1e-4)


def test_pooled_and_downstream_variants_construct_and_run(tokenizer, tiny_model, tmp_path):
    cfg = RewardConfig(alpha=0.5, delta_mode="linear", stage2_baseline="pooled", stage1_downstream_weight=0.3, c_len=0.1)
    tr = build(tokenizer, tiny_model, tmp_path, reward_cfg=cfg)
    tr.train()
    adv = CapturingTrainer.captured[0][1]["advantages"]
    assert torch.isfinite(adv).all()


def test_misconfiguration_is_rejected(tokenizer, tiny_model, tmp_path):
    with pytest.raises(ValueError):
        build(tokenizer, tiny_model, tmp_path, mask_truncated_completions=True)


def test_revision_only_variant_never_puts_first_turn_tokens_in_the_loss(tokenizer, tiny_model, tmp_path):
    from selfcorrect.arms import arm_config

    tr = build(tokenizer, tiny_model, tmp_path, reward_cfg=arm_config("revision_only_delta_sign"))
    tr.train()
    inputs, out = CapturingTrainer.captured[0]
    adv, cm, tm = out["advantages"], out["completion_mask"], out["tool_mask"]
    for i, inp in enumerate(inputs):
        l1, lf, l2 = inp["len_y1"], inp["len_fb"], inp["len_y2"]
        lm = (cm[i] * tm[i]).tolist()
        assert lm[:l1] == [0] * l1                      # y1: context only, for every row (also k == 0)
        assert lm[l1:l1 + lf] == [0] * lf               # environment feedback: never trained
        assert lm[l1 + lf:l1 + lf + l2] == [1] * l2     # y2: trained
        assert (adv[i, :l1] == 0).all()


def test_component_and_status_metrics_are_logged(trained):
    tr, _ = trained
    logged = {k for h in tr.state.log_history for k in h}
    assert {"reward_component/correctness", "reward_component/delta_term", "reward_component/length_cost",
            "status1/no_code", "status2/truncated"} <= logged
