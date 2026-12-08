import math

import pytest

from selfcorrect.audit import audit_table, signal_stats

NAN = math.nan


def test_hand_computed_example():
    # problem 0: first attempts [0, 1]; revisions of y1_0 = [1, 0], of y1_1 = [1, 1]
    # problem 1: first attempts [0, 0]; revisions all 0
    rho1 = [[0.0, 1.0], [0.0, 0.0]]
    rho2 = [[[1.0, 0.0], [1.0, 1.0]], [[0.0, 0.0], [0.0, 0.0]]]
    s = signal_stats(rho1, rho2, G=2, K=2)
    assert s["stage1_var"] == 0.5                     # only problem 0 has differing first attempts
    assert s["stage2_prefix"] == 1 / 4                # only (problem 0, g=0) has differing revisions
    assert s["stage2_pooled"] == 0.5
    assert s["any_signal"] == 0.5
    assert s["fix_opp"] == pytest.approx(1 / 3)       # wrong y1s: (0,0) fixed; (1,0), (1,1) not
    assert s["break_opp"] == 0.0                      # the only correct y1 keeps both revisions correct


def test_subsetting_is_nested_and_monotone_in_k():
    rho1 = [[0.0, 0.0]]
    rho2 = [[[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]]]
    k2 = signal_stats(rho1, rho2, 2, 2)
    k4 = signal_stats(rho1, rho2, 2, 4)
    assert k2["stage2_prefix"] == 0.0 and k4["stage2_prefix"] == 0.5  # the fix only appears in revision 3
    assert k2["fix_opp"] == 0.0 and k4["fix_opp"] == 0.5
    assert k4["stage2_prefix"] >= k2["stage2_prefix"]


def test_nan_entries_are_ignored_and_empty_strata_are_nan():
    s = signal_stats([[NAN, 0.0]], [[[1.0, 1.0], [NAN, 0.0]]], 2, 2)
    assert s["stage2_prefix"] == 0.0 and s["stage1_var"] == 0.0
    assert math.isnan(s["break_opp"])  # no fully-correct first attempt in the sample


def test_requested_setting_must_fit_sampled_budget():
    with pytest.raises(ValueError):
        signal_stats([[0.0]], [[[0.0]]], 2, 1)
    with pytest.raises(ValueError):
        signal_stats([[0.0]], [[[0.0]]], 1, 2)
    with pytest.raises(ValueError):
        signal_stats([], [], 1, 1)


def test_audit_table_shapes():
    rho1 = [[0.0, 1.0, 0.0, 1.0]]
    rho2 = [[[0.0] * 4 for _ in range(4)]]
    rows = audit_table(rho1, rho2, [(2, 2), (4, 4)])
    assert [(r["G"], r["K"]) for r in rows] == [(2, 2), (4, 4)]


def test_problems_with_signal_selects_exactly_the_varying_ones():
    from selfcorrect.audit import problems_with_signal

    rho1 = [[0.0, 0.0], [0.0, 1.0], [0.0, 0.0]]
    rho2 = [[[0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]], [[0.0, 1.0], [0.0, 0.0]]]
    assert problems_with_signal([10, 20, 30], rho1, rho2, G=2, K=2) == [20, 30]
    assert problems_with_signal([10, 20, 30], rho1, rho2, G=2, K=1) == [20]  # K=1 leaves no revision group
