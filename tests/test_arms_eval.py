import math

import pytest
import torch

from conftest import ScriptedEvaluator
from selfcorrect.advantages import two_stage_advantages
from selfcorrect.arms import ARMS, arm_config
from selfcorrect.evaluation import bootstrap_ci, evaluate_policy
from test_trainer_integration import ForcedEosRollout, records


def test_every_arm_produces_finite_stagewise_advantages_with_the_same_shapes():
    rho1 = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)
    rho2 = torch.tensor([[1.0, 0.0], [0.5, 1.0], [1.0, 0.0]], dtype=torch.float64)
    for name in ARMS:
        a1, a2 = two_stage_advantages(rho1, rho2, torch.zeros(3, 2), 256.0, arm_config(name))
        assert a1.shape == (3,) and a2.shape == (3, 2) and torch.isfinite(a1).all() and torch.isfinite(a2).all(), name


def test_arms_that_must_differ_do_differ_and_unknown_arm_is_rejected():
    rho1 = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
    rho2 = torch.tensor([[1.0, 1.0], [1.0, 1.0], [0.0, 0.0]], dtype=torch.float64)
    out = {n: two_stage_advantages(rho1, rho2, torch.zeros(3, 2), 256.0, arm_config(n)) for n in ARMS}
    assert not torch.allclose(out["final_only"][0], out["mars"][0]) or not torch.allclose(out["final_only"][1], out["mars"][1])
    assert not torch.allclose(out["separate_outcome"][0], out["naive_delta"][0])
    with pytest.raises(KeyError):
        arm_config("nope")
    assert arm_config("mers", gamma=1.0).gamma == 1.0


def test_bootstrap_ci_brackets_the_point_estimate():
    lo, hi = bootstrap_ci([1, 0, 1, 1, 0, 1, 0, 1, 1, 1], lambda s: sum(s) / len(s), n_boot=500)
    assert lo <= 0.7 <= hi


def test_evaluate_policy_reports_all_pieces_and_budgets(tokenizer, tiny_model):
    recs = records(3)
    res = evaluate_policy(tiny_model, tokenizer, recs, ScriptedEvaluator(), temperature=1.0, max_new=6,
                          resample_n=2, n_boot=50, rollout_cls=ForcedEosRollout)
    assert res["n_problems"] == 3 and res["correction"]["n"] == 3
    for m in ("acc1", "acc2", "fix_rate", "break_rate"):
        assert m in res["correction_ci"] and len(res["correction_ci"][m]) == 2
    assert 0.0 <= res["resample"]["acc"] <= 1.0
    b = res["budget_per_problem"]
    assert b["correction"]["generations"] == 2 and b["resample"]["generations"] == 2
    assert b["resample"]["public_test_runs"] == 2 and b["correction"]["public_test_runs"] == 1
    assert b["correction"]["generated_tokens"] > 0 and b["resample"]["generated_tokens"] > 0


def test_three_way_table_renders_all_columns():
    from selfcorrect.report import format_table

    r = {"correction": {"n": 30, "acc1": 0.47, "acc2": 0.5, "fix_rate": 0.06, "break_rate": 0.0},
         "correction_ci": {k: [0.1, 0.9] for k in ("acc1", "acc2", "fix_rate", "break_rate")},
         "resample": {"acc": 0.53}, "budget_per_problem": {"correction": {"generated_tokens": 195.9}},
         "peak_vram_gb": 4.8, "peak_vram_reserved_gb": 6.6, "wall_s": 1200.0}
    t = format_table({"base": r, "sft": dict(r, peak_vram_gb=None)})
    assert t.count("\n") == 3 and "| base | 30 | 0.470 [0.10, 0.90]" in t and "n/a/6.60" in t and "196" in t


def test_fixed_bench_paired_exact_test_and_ci_helpers():
    import importlib.util, pathlib

    spec = importlib.util.spec_from_file_location("fixed_bench", pathlib.Path(__file__).resolve().parents[1] / "scripts" / "fixed_bench.py")
    fb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fb)
    assert fb.exact_paired_p(0, 0) == 1.0
    assert fb.exact_paired_p(5, 5) == 1.0                    # no difference
    assert fb.exact_paired_p(10, 0) == pytest.approx(2 * 0.5 ** 10)  # all discordant pairs in one direction
    assert 0.0 < fb.exact_paired_p(7, 2) < 0.2
    lo, hi = fb.boot_ci([1.0] * 10 + [0.0] * 10)
    assert lo < 0.5 < hi
