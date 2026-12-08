"""Stage-wise rewards and advantages for two-stage self-correction (pure torch, no TRL dependency).

Notation (one problem x; G first attempts, K revisions per first attempt)
    rho1[g]     in [0,1]  hidden-test pass rate of y1^(g)
    rho2[g,k]   in [0,1]  hidden-test pass rate of y2^(g,k) (revision of y1^(g))
    NaN means "unscorable" (evaluator infrastructure failure): excluded from baselines, advantage 0.

Stage-1 reward (credits only the tokens of y1):
    r1[g]   = rho1[g] + w * mean_k rho2[g,k]            (w = stage1_downstream_weight, default 0)

Stage-2 reward (credits only the tokens of y2):
    r2[g,k] = rho2[g,k] + alpha * D(rho2[g,k], rho1[g]) - c_len * len2[g,k] / max_len2
    D linear: rho2 - rho1          D sign: sign(rho2 - rho1)  (+1 fix/improve, -1 break/regress, 0 no change)

Advantages (group-relative, critic-free):
    A = (r - mean_group(r)) / (std_group(r) + eps)      zeroed when std_group(r) <= std_floor
    stage 1 group: the G first attempts of the same x.
    stage 2 group: "per_prefix" -> the K revisions of the same y1 (the baseline conditions on (x, y1, f1));
                   "pooled"     -> all G*K revisions of x (baseline mixes different prefixes).

Remark (checked in tests): with a *linear* D, r2 = (1+alpha)*rho2 - alpha*rho1 - ... . With the per_prefix
baseline rho1[g] is constant inside a stage-2 group, so the second term is removed by the group mean and the
(1+alpha) factor is absorbed by the std normalisation: alpha has NO effect on A2 (up to the eps term; with
scale="none" it only rescales A2 by (1+alpha)).
Likewise E[grad log pi(y2|x,y1,f1) * (rho2 - rho1)] = E[grad log pi * rho2] because rho1 does not depend on
y2. A linear Delta-R therefore only changes the *baseline* of the y2 tokens (variance), not their expected
gradient. A behavioural effect of the improvement term needs a non-linear D (e.g. "sign"), or the pooled
baseline, or credit flowing to y1 (which this implementation deliberately does not do for the Delta-R term).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class RewardConfig:
    alpha: float = 0.5
    delta_mode: str = "linear"  # "linear" | "sign"
    c_len: float = 0.0
    stage2_baseline: str = "per_prefix"  # "per_prefix" | "pooled"
    stage1_downstream_weight: float = 0.0
    scale: str = "group_std"  # "group_std" | "none"
    eps: float = 1e-4
    std_floor: float = 1e-6
    sign_tol: float = 1e-9
    # credit assignment scheme:
    #   "separate": A1 from r1 (y1 tokens), A2 from r2 (y2 tokens)              <- the method under study
    #   "naive":    ONE trajectory-level advantage of R_traj = r2 on every token  <- sabotage control / outcome-only
    #   "mars"/"mers": MURPHY-style retrospective credit (Ekbote et al., arXiv:2511.07833) <- baselines
    credit: str = "separate"
    gamma: float = 0.9  # MeRS discount
    murphy_prune_solved: bool = True  # MURPHY expands only unsolved nodes: children of a solved y1 get no stage-2 gradient
    # minimal variant: train ONLY the revision policy (y2 tokens). y1 is still sampled and still gives the context, but its tokens are
    # masked out of the loss and get zero advantage. In that variant no stage-wise credit assignment is claimed.
    train_first_turn: bool = True

    def __post_init__(self):
        if self.credit not in ("separate", "naive", "mars", "mers"):
            raise ValueError(f"credit must be 'separate', 'naive', 'mars' or 'mers', got {self.credit!r}")
        if self.delta_mode not in ("linear", "sign"):
            raise ValueError(f"delta_mode must be 'linear' or 'sign', got {self.delta_mode!r}")
        if self.stage2_baseline not in ("per_prefix", "pooled"):
            raise ValueError(f"stage2_baseline must be 'per_prefix' or 'pooled', got {self.stage2_baseline!r}")
        if self.scale not in ("group_std", "none"):
            raise ValueError(f"scale must be 'group_std' or 'none', got {self.scale!r}")


def group_normalize(r: torch.Tensor, scale: str = "group_std", eps: float = 1e-4, std_floor: float = 1e-6):
    """Row-wise group-relative advantage. ``r`` has shape (N, n); NaN entries are excluded.

    * rows with fewer than 2 valid entries -> zeros
    * rows whose (unbiased) std <= std_floor (e.g. all rewards equal) -> exact zeros, never eps-amplified noise
    * invalid entries -> 0
    """
    r = r.to(torch.float64)
    valid = ~torch.isnan(r)
    cnt = valid.sum(dim=-1, keepdim=True)
    r0 = torch.where(valid, r, torch.zeros_like(r))
    mean = r0.sum(dim=-1, keepdim=True) / cnt.clamp(min=1)
    centered = torch.where(valid, r - mean, torch.zeros_like(r))
    var = (centered**2).sum(dim=-1, keepdim=True) / (cnt - 1).clamp(min=1)
    std = var.sqrt()
    if scale == "none":
        adv = centered
        adv = torch.where(std > std_floor, adv, torch.zeros_like(adv))
    else:
        adv = torch.where(std > std_floor, centered / (std + eps), torch.zeros_like(centered))
    adv = torch.where(valid & (cnt >= 2), adv, torch.zeros_like(adv))
    return adv.to(torch.float32)


def delta_term(rho2: torch.Tensor, rho1: torch.Tensor, mode: str, tol: float = 1e-9) -> torch.Tensor:
    d = rho2 - rho1
    if mode == "linear":
        return d
    return torch.where(d > tol, torch.ones_like(d), torch.where(d < -tol, -torch.ones_like(d), torch.zeros_like(d)))


def stage_rewards(rho1: torch.Tensor, rho2: torch.Tensor, len2: torch.Tensor, max_len2: float, cfg: RewardConfig):
    """rho1: (G,), rho2: (G,K), len2: (G,K) -> (r1: (G,), r2: (G,K))."""
    r1 = rho1 + cfg.stage1_downstream_weight * torch.nanmean(rho2, dim=1) if cfg.stage1_downstream_weight else rho1.clone()
    d = delta_term(rho2, rho1[:, None], cfg.delta_mode, cfg.sign_tol)
    r2 = rho2 + cfg.alpha * d - cfg.c_len * len2 / max(max_len2, 1.0)
    # an unscorable y1 makes the delta undefined: exclude its whole revision group (explicit, because
    # comparisons with NaN would otherwise silently turn the sign-mode delta into 0)
    r2 = torch.where(torch.isnan(rho1)[:, None], torch.full_like(r2, float("nan")), r2)
    return r1, r2


def retrospective_rewards(rho1: torch.Tensor, rho2: torch.Tensor, mode: str, gamma: float, solved_tol: float = 1e-9):
    """MURPHY credit for the first-turn nodes (S = 2 turns, s = 1). Returns (r1': (G,), solved: (G,) bool).

    MaRS: r1' = max(rho1, max_k rho2)                                  (own reward vs best descendant)
    MeRS: r1' = (rho1 + gamma * mean_k rho2 * [unsolved]) / ([unsolved] * (S - s) + 1)
          i.e. unsolved: (rho1 + gamma*mean_k rho2) / 2 ; solved: rho1.
    A node is "solved" when its reward is 1. Leaves keep their own reward.
    Source: the method section of arXiv:2511.07833v2 (equations are unnumbered there); the second-turn
    group used for normalisation is my reading of "normalised per turn within each prompt's group".
    """
    solved = rho1 >= 1.0 - solved_tol
    child_max = torch.where(torch.isnan(rho2), torch.full_like(rho2, -float("inf")), rho2).amax(dim=1)
    child_max = torch.where(torch.isinf(child_max), torch.zeros_like(child_max), child_max)  # no scorable child -> 0
    child_mean = torch.nanmean(rho2, dim=1)
    child_mean = torch.where(torch.isnan(child_mean), torch.zeros_like(child_mean), child_mean)
    if mode == "mars":
        r1 = torch.maximum(rho1, child_max)
    else:
        r1 = torch.where(solved, rho1, (rho1 + gamma * child_mean) / 2.0)
    r1 = torch.where(torch.isnan(rho1), torch.full_like(r1, float("nan")), r1)
    return r1, solved


def two_stage_advantages(
    rho1: torch.Tensor, rho2: torch.Tensor, len2: torch.Tensor, max_len2: float, cfg: RewardConfig
):
    """Return (A1: (G,), A2: (G,K)) for one problem x."""
    a1, a2 = _two_stage_advantages(rho1, rho2, len2, max_len2, cfg)
    if not cfg.train_first_turn:
        a1 = torch.zeros_like(a1)
    return a1, a2


def reward_components(rho1, rho2, len2, max_len2: float, cfg: RewardConfig) -> dict:
    """Per-sample components of the stage-2 reward, for logging them SEPARATELY (rho2 + alpha*D - c_len*len):
    correctness, improvement term and length cost. (No format reward exists: an answer without a complete code block simply
    scores rho = 0 through the evaluator, so formatting can never outweigh correctness.)"""
    d = delta_term(rho2, rho1[:, None], cfg.delta_mode, cfg.sign_tol)
    return {"correctness": rho2, "delta_term": cfg.alpha * d, "length_cost": cfg.c_len * len2 / max(max_len2, 1.0)}


def _two_stage_advantages(
    rho1: torch.Tensor, rho2: torch.Tensor, len2: torch.Tensor, max_len2: float, cfg: RewardConfig
):
    if cfg.credit in ("mars", "mers"):
        r1, solved = retrospective_rewards(rho1, rho2, cfg.credit, cfg.gamma)
        r2 = rho2.clone()
        if cfg.murphy_prune_solved:
            r2 = torch.where(solved[:, None], torch.full_like(r2, float("nan")), r2)
        a1 = group_normalize(r1[None, :], cfg.scale, cfg.eps, cfg.std_floor)[0]
        if cfg.stage2_baseline == "per_prefix":
            a2 = group_normalize(r2, cfg.scale, cfg.eps, cfg.std_floor)
        else:
            a2 = group_normalize(r2.reshape(1, -1), cfg.scale, cfg.eps, cfg.std_floor).reshape(r2.shape)
        return a1, a2
    if cfg.credit == "naive":
        _, r2 = stage_rewards(rho1, rho2, len2, max_len2, cfg)
        a = group_normalize(r2.reshape(1, -1), cfg.scale, cfg.eps, cfg.std_floor).reshape(r2.shape)
        # y1 is trained once (through its k = 0 row); give it the mean return of its revisions (REINFORCE expectation)
        return a.mean(dim=1), a
    r1, r2 = stage_rewards(rho1, rho2, len2, max_len2, cfg)
    a1 = group_normalize(r1[None, :], cfg.scale, cfg.eps, cfg.std_floor)[0]
    if cfg.stage2_baseline == "per_prefix":
        a2 = group_normalize(r2, cfg.scale, cfg.eps, cfg.std_floor)
    else:
        a2 = group_normalize(r2.reshape(1, -1), cfg.scale, cfg.eps, cfg.std_floor).reshape(r2.shape)
    return a1, a2


def token_advantages(
    width: int,
    len_y1: list[int],
    len_fb: list[int],
    len_y2: list[int],
    a1: list[float],
    a2: list[float],
) -> torch.Tensor:
    """Per-token advantage matrix (B, width): A1 on the y1 span, A2 on the y2 span, 0 on feedback/padding."""
    out = torch.zeros(len(len_y1), width, dtype=torch.float32)
    for i, (l1, lf, l2, x1, x2) in enumerate(zip(len_y1, len_fb, len_y2, a1, a2)):
        if l1 + lf + l2 > width:
            raise ValueError(f"row {i}: spans ({l1}+{lf}+{l2}) exceed completion width {width}")
        out[i, :l1] = x1
        out[i, l1 + lf : l1 + lf + l2] = x2
    return out
