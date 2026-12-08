"""Experiment arms. All arms use the same rollouts (G first attempts x K revisions), the same evaluator calls
and the same token budget; they differ ONLY in how rewards become per-token advantages.

arm               credit      stage-1 signal (y1 tokens)          stage-2 signal (y2 tokens)            role
final_only        naive       mean of trajectory advantages       trajectory advantage of rho2          outcome-only (final correctness) baseline
separate_outcome  separate    group-normalised rho1               group-normalised rho2 (per prefix)    isolates the delta term
delta_sign        separate    group-normalised rho1               rho2 + a*sign(rho2-rho1) (per prefix) method under study (non-linear delta)
delta_pooled      separate    group-normalised rho1               rho2 + a*(rho2-rho1) (pooled)         method under study (pooled baseline)
naive_delta       naive       mean of trajectory advantages       trajectory advantage of rho2+a*delta  sabotage control (delta on ALL tokens)
mars / mers       mars/mers   retrospective reward of y1 node     rho2, pooled, children of solved pruned   MURPHY-style baselines (arXiv:2511.07833)

Not included: MURPHY's rollout pruning (IntraP/InterP) and its exact G_1/G_2 split; the pooled stage-2
normalisation for MaRS/MeRS is my reading of the paper's "normalised per turn within each prompt's group".
"""

from __future__ import annotations

from dataclasses import replace

from .advantages import RewardConfig

ARMS: dict[str, RewardConfig] = {
    "final_only": RewardConfig(credit="naive", alpha=0.0, stage2_baseline="pooled"),
    "separate_outcome": RewardConfig(credit="separate", alpha=0.0, stage2_baseline="per_prefix"),
    "delta_sign": RewardConfig(credit="separate", alpha=0.5, delta_mode="sign", stage2_baseline="per_prefix"),
    "delta_pooled": RewardConfig(credit="separate", alpha=0.5, delta_mode="linear", stage2_baseline="pooled"),
    "naive_delta": RewardConfig(credit="naive", alpha=0.5, delta_mode="linear", stage2_baseline="pooled"),
    # minimal variant: only the revision policy is trained (y1 masked out of the loss) -> NO stage-wise credit assignment claim
    "revision_only_delta_sign": RewardConfig(credit="separate", alpha=0.5, delta_mode="sign", stage2_baseline="per_prefix",
                                             train_first_turn=False),
    "mars": RewardConfig(credit="mars", stage2_baseline="pooled"),
    "mers": RewardConfig(credit="mers", gamma=0.9, stage2_baseline="pooled"),
}


def arm_config(name: str, **overrides) -> RewardConfig:
    if name not in ARMS:
        raise KeyError(f"unknown arm {name!r}; choose from {sorted(ARMS)}")
    return replace(ARMS[name], **overrides) if overrides else ARMS[name]
