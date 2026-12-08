"""Pure-math tests: rewards, baselines, advantages, per-token placement. No model needed."""
import math

import pytest
import torch

from selfcorrect.advantages import (
    RewardConfig,
    group_normalize,
    stage_rewards,
    token_advantages,
    two_stage_advantages,
)

NAN = float("nan")


def t(x):
    return torch.tensor(x, dtype=torch.float64)


# ---------------------------------------------------------------- 3. numerics for equal rewards
def test_equal_rewards_give_exact_zero_not_nan():
    adv = group_normalize(t([[0.5, 0.5, 0.5, 0.5], [1.0, 1.0, 1.0, 1.0]]))
    assert torch.equal(adv, torch.zeros_like(adv))
    assert not torch.isnan(adv).any()


def test_float_noise_in_equal_rewards_is_not_amplified():
    base = 0.1 + 0.2  # 0.30000000000000004
    adv = group_normalize(t([[base, 0.3, 0.3, base + 1e-13]]))
    assert torch.equal(adv, torch.zeros_like(adv))


def test_scale_none_also_zero_for_equal_and_centered_otherwise():
    assert torch.equal(group_normalize(t([[1.0, 1.0]]), scale="none"), torch.zeros(1, 2))
    adv = group_normalize(t([[0.0, 1.0]]), scale="none")
    assert torch.allclose(adv, torch.tensor([[-0.5, 0.5]]))


def test_single_element_and_nan_groups():
    assert torch.equal(group_normalize(t([[1.0]])), torch.zeros(1, 1))
    adv = group_normalize(t([[1.0, 0.0, NAN]]))
    assert adv[0, 2] == 0 and adv[0, 0] > 0 > adv[0, 1]
    assert torch.equal(group_normalize(t([[NAN, NAN, NAN]])), torch.zeros(1, 3))
    # NaN must not change the statistics of the valid entries
    assert torch.allclose(group_normalize(t([[1.0, 0.0, NAN]]))[0, :2], group_normalize(t([[1.0, 0.0]]))[0])


def test_matches_trl_formula_on_regular_group():
    r = t([[0.0, 1.0, 0.5, 1.0]])
    expected = (r - r.mean()) / (r.std(unbiased=True) + 1e-4)
    assert torch.allclose(group_normalize(r).double(), expected, atol=1e-6)


# ---------------------------------------------------------------- 4. the four transitions
CFG_SIGN = RewardConfig(alpha=0.5, delta_mode="sign", stage2_baseline="per_prefix")


def test_transition_reward_ordering_with_sign_delta():
    rho1 = t([1.0, 1.0, 0.0, 0.0])
    rho2 = t([[1.0], [0.0], [1.0], [0.0]])  # RR, RW, WR, WW
    _, r2 = stage_rewards(rho1, rho2, torch.zeros(4, 1), 256.0, CFG_SIGN)
    rr, rw, wr, ww = r2[:, 0].tolist()
    assert wr > rr > ww > rw  # fixed > kept-correct > still-wrong > broke
    assert rw == pytest.approx(-0.5) and wr == pytest.approx(1.5)


def test_per_prefix_advantages_for_each_transition():
    z = torch.zeros(1, 2)
    # right -> right (both revisions keep it): no signal at stage 2
    _, a2 = two_stage_advantages(t([1.0]), t([[1.0, 1.0]]), z, 256.0, CFG_SIGN)
    assert torch.equal(a2, z)
    # wrong -> wrong: no signal
    _, a2 = two_stage_advantages(t([0.0]), t([[0.0, 0.0]]), z, 256.0, CFG_SIGN)
    assert torch.equal(a2, z)
    # wrong -> right vs wrong -> wrong inside one prefix: the fix gets the positive advantage
    _, a2 = two_stage_advantages(t([0.0]), t([[1.0, 0.0]]), z, 256.0, CFG_SIGN)
    assert a2[0, 0] > 0 > a2[0, 1]
    # right -> wrong vs right -> right: the break gets the negative advantage
    _, a2 = two_stage_advantages(t([1.0]), t([[0.0, 1.0]]), z, 256.0, CFG_SIGN)
    assert a2[0, 0] < 0 < a2[0, 1]


# ---------------------------------------------------------------- remark: linear delta is a no-op per prefix
def test_linear_delta_has_no_effect_with_per_prefix_baseline():
    rho1 = t([0.0, 0.5, 1.0])
    rho2 = t([[1.0, 0.0, 0.5], [0.5, 1.0, 0.0], [1.0, 0.0, 1.0]])
    z = torch.zeros(3, 3)
    # r2 = (1+alpha)*rho2 - alpha*rho1: the second term is constant inside a prefix group and the (1+alpha)
    # scale is absorbed by the std normalisation -> exactly alpha-invariant when eps = 0 ...
    a = [two_stage_advantages(rho1, rho2, z, 256.0, RewardConfig(alpha=al, delta_mode="linear", eps=0.0))[1]
         for al in (0.0, 0.7, 5.0)]
    assert torch.allclose(a[0], a[1], atol=1e-6) and torch.allclose(a[0], a[2], atol=1e-6)
    # ... and with the usual eps = 1e-4 only through that eps (~1e-4)
    b = [two_stage_advantages(rho1, rho2, z, 256.0, RewardConfig(alpha=al, delta_mode="linear"))[1] for al in (0.0, 5.0)]
    assert torch.allclose(b[0], b[1], atol=1e-3)
    # without std scaling alpha only rescales the advantages by (1+alpha)
    c = [two_stage_advantages(rho1, rho2, z, 256.0, RewardConfig(alpha=al, delta_mode="linear", scale="none"))[1]
         for al in (0.0, 1.0)]
    assert torch.allclose(c[1], 2.0 * c[0], atol=1e-6)


def test_linear_delta_matters_with_pooled_baseline_and_sign_matters_per_prefix():
    rho1 = t([0.0, 1.0])
    rho2 = t([[0.5, 0.5], [1.0, 0.0]])
    z = torch.zeros(2, 2)
    pooled = [two_stage_advantages(rho1, rho2, z, 256.0, RewardConfig(alpha=al, stage2_baseline="pooled"))[1] for al in (0.0, 1.0)]
    assert not torch.allclose(pooled[0], pooled[1])
    sign = [two_stage_advantages(t([0.5]), t([[0.5, 1.0, 0.0]]), torch.zeros(1, 3), 256.0,
                                 RewardConfig(alpha=a_, delta_mode="sign"))[1] for a_ in (0.0, 1.0)]
    assert not torch.allclose(sign[0], sign[1])


# ---------------------------------------------------------------- incentive structure (algebra, not behaviour)
def test_naive_trajectory_level_delta_rewards_a_weak_first_answer():
    alpha = 0.5
    r_traj = lambda r1, r2: r2 + alpha * (r2 - r1)  # one scalar broadcast to ALL tokens
    assert r_traj(0.0, 1.0) > r_traj(1.0, 1.0)  # sabotage y1 then fix it beats a correct y1


def test_stage1_advantage_ignores_delta_term_and_is_monotone_in_rho1():
    rho1 = t([0.0, 0.25, 0.5, 1.0])
    outs = []
    for alpha, rho2 in ((0.0, t([[1.0]] * 4)), (3.0, t([[0.0], [1.0], [0.0], [1.0]]))):
        a1, _ = two_stage_advantages(rho1, rho2, torch.zeros(4, 1), 256.0, RewardConfig(alpha=alpha))
        outs.append(a1)
    assert torch.allclose(outs[0], outs[1])  # independent of alpha and of rho2 (w = 0)
    assert (outs[0][1:] > outs[0][:-1]).all()  # strictly increasing in rho1: no direct incentive to degrade y1


def test_downstream_weight_reintroduces_dependence_on_rho2():
    rho1 = t([0.5, 0.5])
    a_a, _ = two_stage_advantages(rho1, t([[1.0, 1.0], [0.0, 0.0]]), torch.zeros(2, 2), 256.0,
                                  RewardConfig(stage1_downstream_weight=0.5))
    assert a_a[0] > 0 > a_a[1]  # a "probe" y1 that enables a good y2 is now rewarded: documented trade-off


def test_length_penalty_only_touches_stage2():
    rho1, rho2 = t([0.5, 0.5]), t([[1.0, 1.0], [1.0, 1.0]])
    len2 = t([[10.0, 200.0], [10.0, 200.0]])
    a1, a2 = two_stage_advantages(rho1, rho2, len2, 256.0, RewardConfig(c_len=1.0))
    assert torch.equal(a1, torch.zeros(2))
    assert (a2[:, 0] > 0).all() and (a2[:, 1] < 0).all()


def test_unscorable_rows_get_zero_advantage_and_do_not_bias_others():
    rho1 = t([0.0, 1.0, NAN])
    rho2 = t([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    a1, a2 = two_stage_advantages(rho1, rho2, torch.zeros(3, 2), 256.0, RewardConfig(alpha=0.5, delta_mode="sign"))
    assert a1[2] == 0 and torch.equal(a2[2], torch.zeros(2))
    a1b, a2b = two_stage_advantages(rho1[:2], rho2[:2], torch.zeros(2, 2), 256.0, RewardConfig(alpha=0.5, delta_mode="sign"))
    assert torch.allclose(a1[:2], a1b) and torch.allclose(a2[:2], a2b)


# ---------------------------------------------------------------- 2. advantages go only to their span
def test_token_advantages_place_each_advantage_on_its_own_span():
    adv = token_advantages(width=12, len_y1=[3, 2], len_fb=[2, 3], len_y2=[4, 5], a1=[1.5, -2.0], a2=[0.25, 3.0])
    assert adv.shape == (2, 12)
    assert adv[0, :3].tolist() == [1.5] * 3
    assert adv[0, 3:5].tolist() == [0.0, 0.0]
    assert adv[0, 5:9].tolist() == [0.25] * 4
    assert adv[0, 9:].tolist() == [0.0] * 3
    assert adv[1, :2].tolist() == [-2.0] * 2 and adv[1, 2:5].tolist() == [0.0] * 3
    assert adv[1, 5:10].tolist() == [3.0] * 5 and adv[1, 10:].tolist() == [0.0, 0.0]


def test_token_advantages_rejects_overflowing_spans():
    with pytest.raises(ValueError):
        token_advantages(width=5, len_y1=[3], len_fb=[2], len_y2=[4], a1=[1.0], a2=[1.0])


def test_invalid_config_values_rejected():
    for bad in ({"delta_mode": "x"}, {"stage2_baseline": "x"}, {"scale": "x"}):
        with pytest.raises(ValueError):
            RewardConfig(**bad)


# ---------------------------------------------------------------- Delta-R definition and its four canonical cases
def test_delta_r_range_and_the_four_cases_with_partial_credit():
    from selfcorrect.advantages import delta_term

    # R in [0, 1] (pass fraction on the permitted tests)  =>  Delta R = R_after - R_before in [-1, 1]
    cases = {"wrong->right": (0.0, 1.0), "wrong->wrong(partial gain)": (0.0, 0.5), "right->right": (1.0, 1.0), "right->wrong": (1.0, 0.0)}
    lin = {k: float(delta_term(t(a), t(b), "linear")) for k, (b, a) in cases.items()}
    assert lin == {"wrong->right": 1.0, "wrong->wrong(partial gain)": 0.5, "right->right": 0.0, "right->wrong": -1.0}
    sgn = {k: float(delta_term(t(a), t(b), "sign")) for k, (b, a) in cases.items()}
    assert sgn == {"wrong->right": 1.0, "wrong->wrong(partial gain)": 1.0, "right->right": 0.0, "right->wrong": -1.0}
    assert all(-1.0 <= v <= 1.0 for v in list(lin.values()) + list(sgn.values()))


def test_partial_improvement_is_ranked_between_no_change_and_full_fix_by_the_linear_delta():
    from selfcorrect.advantages import stage_rewards

    rho1 = t([0.0, 0.0, 0.0])
    rho2 = t([[0.0], [0.5], [1.0]])
    _, r2 = stage_rewards(rho1, rho2, torch.zeros(3, 1), 256.0, RewardConfig(alpha=0.5, delta_mode="linear"))
    assert r2[0, 0] < r2[1, 0] < r2[2, 0]


def test_reward_components_are_reported_separately_and_sum_to_the_stage2_reward():
    from selfcorrect.advantages import reward_components

    cfg = RewardConfig(alpha=0.5, delta_mode="sign", c_len=0.2)
    rho1, rho2, len2 = t([0.0, 1.0]), t([[1.0, 0.0], [1.0, 0.0]]), t([[128.0, 256.0], [0.0, 64.0]])
    comp = reward_components(rho1, rho2, len2, 256.0, cfg)
    assert set(comp) == {"correctness", "delta_term", "length_cost"}
    _, r2 = stage_rewards(rho1, rho2, len2, 256.0, cfg)
    assert torch.allclose(comp["correctness"] + comp["delta_term"] - comp["length_cost"], r2)
    # correctness alone can always outweigh the improvement/length terms when alpha, c_len < 1 (no format reward exists)
    assert comp["correctness"].max() == 1.0 and comp["delta_term"].abs().max() <= cfg.alpha and comp["length_cost"].max() <= cfg.c_len


def test_revision_only_variant_gives_the_first_turn_zero_advantage_in_every_credit_mode():
    rho1, rho2 = t([0.0, 0.0, 1.0]), t([[1.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
    for credit in ("separate", "naive", "mars", "mers"):
        a1, a2 = two_stage_advantages(rho1, rho2, torch.zeros(3, 2), 256.0, RewardConfig(credit=credit, train_first_turn=False))
        assert torch.equal(a1, torch.zeros(3)), credit
        b1, b2 = two_stage_advantages(rho1, rho2, torch.zeros(3, 2), 256.0, RewardConfig(credit=credit))
        assert torch.equal(a2, b2) and b1.abs().sum() > 0, credit  # y2 signal is untouched; y1 would otherwise have one
