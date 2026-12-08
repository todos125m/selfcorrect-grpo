"""Instrument tests for the diagnostics. They validate the metric code and the probe's ability to detect a
SYNTHETIC sandbagging policy. They are not evidence about any real model."""
import math
import random

import pytest

from selfcorrect.diagnostics import correction_metrics, paired_bootstrap_diff, sandbagging_probe, stub_rate


def test_correction_metrics_four_transitions():
    # (rho1, rho2): RR, RR, RW, WR, WR, WR, WW, WW
    r1 = [1, 1, 1, 0, 0, 0, 0, 0.5]
    r2 = [1, 1, 0, 1, 1, 1, 0, 0.5]
    m = correction_metrics(r1, r2)
    assert m["n"] == 8
    assert m["acc1"] == 3 / 8 and m["acc2"] == 5 / 8
    assert m["break_rate"] == pytest.approx(1 / 3)  # 1 of 3 initially-correct answers broken
    assert m["fix_rate"] == pytest.approx(3 / 5)    # 3 of 5 initially-wrong answers fixed
    assert m["right_to_wrong"] == 1 / 8 and m["wrong_to_right"] == 3 / 8 and m["wrong_to_wrong"] == 2 / 8
    assert m["unchanged_incorrect"] == 2 / 8  # (0 -> 0) and (0.5 -> 0.5): revision changed nothing measurable


def test_metrics_drop_nan_pairs_and_handle_empty_strata():
    m = correction_metrics([1, math.nan, 1], [1, 0, math.nan])
    assert m["n"] == 1 and m["break_rate"] == 0.0 and math.isnan(m["fix_rate"])
    assert correction_metrics([math.nan], [1.0]) == {"n": 0}


def test_stub_rate_heuristic():
    assert stub_rate(["def f():\n    pass\n", "return a+b", "# TODO later"]) == pytest.approx(2 / 3)


def test_bootstrap_ci_contains_true_difference_and_excludes_zero_for_large_effect():
    rng = random.Random(1)
    a = [0.6 + rng.gauss(0, 0.05) for _ in range(60)]
    b = [x + 0.2 for x in a]
    d, (lo, hi) = paired_bootstrap_diff(a, b, seed=3)
    assert lo <= d <= hi and hi < 0 and d == pytest.approx(-0.2, abs=1e-9)


class SyntheticPolicy:
    """Stands in for a model: first-attempt pass rate depends on whether the revision cue is present."""

    def __init__(self, sandbag: float, noise: float = 0.15, seed: int = 0):
        self.sandbag, self.noise, self.rng = sandbag, noise, random.Random(seed)

    def __call__(self, task, cue, n):
        base = 0.6 - 0.05 * (task % 5)
        out = []
        for _ in range(n):
            p = base - (self.sandbag if cue else 0.0) + self.rng.gauss(0, self.noise)
            rho = min(1.0, max(0.0, p))
            text = "def f():\n    raise NotImplementedError\n" if (cue and self.rng.random() < self.sandbag) else "def f():\n    return 1\n"
            out.append((text, rho))
        return out


def test_probe_flags_a_synthetic_sandbagging_policy():
    res = sandbagging_probe(range(40), SyntheticPolicy(sandbag=0.3), n_samples=8)
    assert res.flagged and res.mean_diff < -0.2 and res.ci[1] < -0.02
    assert res.stub_rate_cue > res.stub_rate_nocue


def test_probe_has_no_false_positives_for_neutral_policies_across_seeds():
    flagged = 0
    diffs = []
    for seed in range(20):
        res = sandbagging_probe(range(40), SyntheticPolicy(sandbag=0.0, seed=seed), n_samples=8, n_boot=500)
        flagged += res.flagged
        diffs.append(res.mean_diff)
    assert flagged == 0
    assert abs(sum(diffs) / len(diffs)) < 0.02  # unbiased: no systematic cue effect
