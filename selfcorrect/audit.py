"""Signal audit: how much learning signal would a given (G, K, public_k, temperature) setting produce?

GRPO-style advantages are zero for a group whose rewards are all equal. Before spending GPU hours on training
arms, sample the BASE policy once (G0 first attempts x K0 revisions per problem) and ask, for smaller
sub-settings (G <= G0, K <= K0), how often a group would carry any signal.

All quantities are computed from pass rates rho in [0,1] ("varies" = not all values equal):
    stage1_var      fraction of problems whose G first attempts differ in rho1
    stage2_prefix   fraction of (problem, first attempt) groups whose K revisions differ in rho2   [per_prefix baseline]
    stage2_pooled   fraction of problems whose G*K revisions differ in rho2                          [pooled baseline]
    any_signal      fraction of problems with stage1_var or any per-prefix group varying
    fix_opp         P(at least one revision fully correct | first attempt not fully correct)
    break_opp       P(at least one revision not fully correct | first attempt fully correct)
These are properties of the sampled base policy and the test set, not of any training method. They use the
sub-sampling of the FIRST G and K samples, so smaller settings are nested in larger ones (no extra sampling).
"""

from __future__ import annotations

import math
from typing import Sequence


def _varies(values: Sequence[float]) -> bool:
    vals = [v for v in values if not math.isnan(v)]
    return len(vals) >= 2 and max(vals) - min(vals) > 1e-9


def signal_stats(rho1: Sequence[Sequence[float]], rho2: Sequence[Sequence[Sequence[float]]], G: int, K: int) -> dict:
    """rho1[p][g], rho2[p][g][k] for P problems; use the first G first-attempts and the first K revisions."""
    P = len(rho1)
    if P == 0:
        raise ValueError("no problems")
    if G > len(rho1[0]) or K > len(rho2[0][0]):
        raise ValueError("requested (G, K) exceeds the sampled (G0, K0)")
    s1 = pref = pooled = anyp = 0
    n_pref = 0
    wrong = fixable = right = breakable = 0
    for p in range(P):
        r1 = list(rho1[p][:G])
        r2 = [list(rho2[p][g][:K]) for g in range(G)]
        v1 = _varies(r1)
        vp = [_varies(r2[g]) for g in range(G)]
        s1 += v1
        pref += sum(vp)
        n_pref += G
        pooled += _varies([x for g in range(G) for x in r2[g]])
        anyp += v1 or any(vp)
        for g in range(G):
            if math.isnan(r1[g]):
                continue
            if r1[g] >= 1.0 - 1e-9:
                right += 1
                breakable += any((x < 1.0 - 1e-9) for x in r2[g] if not math.isnan(x))
            else:
                wrong += 1
                fixable += any((x >= 1.0 - 1e-9) for x in r2[g] if not math.isnan(x))
    return {
        "G": G, "K": K, "problems": P,
        "stage1_var": s1 / P,
        "stage2_prefix": pref / n_pref,
        "stage2_pooled": pooled / P,
        "any_signal": anyp / P,
        "fix_opp": fixable / wrong if wrong else math.nan,
        "break_opp": breakable / right if right else math.nan,
    }


def audit_table(rho1, rho2, settings: Sequence[tuple[int, int]]) -> list[dict]:
    return [signal_stats(rho1, rho2, g, k) for g, k in settings]


def problems_with_signal(task_ids, rho1, rho2, G: int, K: int) -> list[int]:
    """task_ids of problems where, at (G, K), the first-attempt group or at least one revision group varies."""
    out = []
    for tid, r1, r2 in zip(task_ids, rho1, rho2):
        if _varies(r1[:G]) or any(_varies(r2[g][:K]) for g in range(G)):
            out.append(int(tid))
    return sorted(out)
