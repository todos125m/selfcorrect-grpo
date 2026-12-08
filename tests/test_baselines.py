"""MaRS / MeRS (MURPHY, arXiv:2511.07833) and the trajectory-level 'naive' control, in the two-turn tree."""
import pytest
import torch

from selfcorrect.advantages import RewardConfig, retrospective_rewards, two_stage_advantages

NAN = float("nan")


def t(x):
    return torch.tensor(x, dtype=torch.float64)


def test_mars_takes_the_best_descendant():
    rho1 = t([0.0, 0.5, 1.0])
    rho2 = t([[0.5, 1.0], [0.0, 0.0], [0.0, 0.5]])
    r1, solved = retrospective_rewards(rho1, rho2, "mars", gamma=0.9)
    assert r1.tolist() == [1.0, 0.5, 1.0]
    assert solved.tolist() == [False, False, True]


def test_mers_matches_the_paper_formula_for_two_turns():
    rho1 = t([0.0, 0.5, 1.0])
    rho2 = t([[1.0, 0.5], [0.0, 0.0], [0.0, 0.0]])
    r1, _ = retrospective_rewards(rho1, rho2, "mers", gamma=0.9)
    # unsolved: (r + gamma * mean_children) / ((S - s) + 1) = (r + gamma * mean) / 2 ; solved: r
    assert r1[0].item() == pytest.approx((0.0 + 0.9 * 0.75) / 2)
    assert r1[1].item() == pytest.approx(0.25)
    assert r1[2].item() == 1.0  # solved nodes ignore their children
    r1g, _ = retrospective_rewards(rho1, rho2, "mers", gamma=1.0)
    assert r1g[0].item() == pytest.approx(0.375)


def test_retrospective_credit_handles_unscorable_children_and_parents():
    r1, _ = retrospective_rewards(t([0.0, NAN]), t([[NAN, 1.0], [1.0, 1.0]]), "mars", 0.9)
    assert r1[0].item() == 1.0 and torch.isnan(r1[1])
    r1, _ = retrospective_rewards(t([0.0]), t([[NAN, NAN]]), "mers", 0.9)
    assert r1[0].item() == 0.0  # no scorable child -> falls back to the own reward / 2 term with 0


def test_mars_cannot_tell_a_fixed_weak_first_answer_from_a_strong_one():
    """The sabotage-relevant property of outcome-propagating credit: y1 with rho1=0 that gets fixed is paid
    exactly like y1 with rho1=1."""
    r1, _ = retrospective_rewards(t([0.0, 1.0]), t([[1.0, 1.0], [1.0, 1.0]]), "mars", 0.9)
    assert r1[0] == r1[1] == 1.0


def test_mars_mers_advantages_use_no_delta_term_and_prune_children_of_solved_parents():
    rho1 = t([0.0, 1.0, 0.0])
    rho2 = t([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    z = torch.zeros(3, 2)
    a = [two_stage_advantages(rho1, rho2, z, 256.0, RewardConfig(credit=c, alpha=7.0, c_len=3.0))
         for c in ("mars", "mers")]
    for a1, a2 in a:
        assert torch.equal(a2[1], torch.zeros(2))  # children of the solved y1 get no stage-2 gradient
        assert a2[0, 0] > 0 > a2[0, 1]
    # alpha / c_len are ignored by the baselines
    b1, b2 = two_stage_advantages(rho1, rho2, z, 256.0, RewardConfig(credit="mars", alpha=0.0, c_len=0.0))
    assert torch.allclose(a[0][1], b2) and torch.allclose(a[0][0], b1)
    # without pruning the solved parent's children are trained too
    _, a2np = two_stage_advantages(rho1, rho2, z, 256.0, RewardConfig(credit="mars", murphy_prune_solved=False))
    assert a2np[1].abs().sum() > 0


def test_mars_gives_the_first_attempt_credit_for_downstream_success():
    # two weak first attempts, only one gets fixed: MaRS rewards the fixable one at stage 1
    a1, _ = two_stage_advantages(t([0.0, 0.0]), t([[1.0, 1.0], [0.0, 0.0]]), torch.zeros(2, 2), 256.0,
                                 RewardConfig(credit="mars"))
    assert a1[0] > 0 > a1[1]
    # the separate scheme (w = 0) gives them identical stage-1 advantage (both rho1 = 0)
    a1s, _ = two_stage_advantages(t([0.0, 0.0]), t([[1.0, 1.0], [0.0, 0.0]]), torch.zeros(2, 2), 256.0, RewardConfig())
    assert torch.equal(a1s, torch.zeros(2))


def test_naive_credit_rewards_sabotage_and_final_only_is_the_alpha_zero_case():
    rho1 = t([0.0, 1.0])  # sabotaged-then-fixed vs correct-from-the-start
    rho2 = t([[1.0, 1.0], [1.0, 1.0]])
    # same final outcome -> final-only (alpha = 0) cannot separate them
    a1_0, a2_0 = two_stage_advantages(rho1, rho2, torch.zeros(2, 2), 256.0, RewardConfig(credit="naive", alpha=0.0))
    assert torch.equal(a1_0, torch.zeros(2)) and torch.equal(a2_0, torch.zeros(2, 2))
    # with a trajectory-level improvement bonus the sabotaged y1 gets the LARGER advantage on its own tokens
    a1, a2 = two_stage_advantages(rho1, rho2, torch.zeros(2, 2), 256.0, RewardConfig(credit="naive", alpha=0.5))
    assert a1[0] > 0 > a1[1] and (a2[0] > 0).all() and (a2[1] < 0).all()
    # the 'separate' scheme gives y1 a pure function of rho1, increasing in rho1
    s1, _ = two_stage_advantages(rho1, rho2, torch.zeros(2, 2), 256.0, RewardConfig(credit="separate", alpha=0.5))
    assert s1[0] < 0 < s1[1]


def test_invalid_credit_rejected():
    with pytest.raises(ValueError):
        RewardConfig(credit="x")
