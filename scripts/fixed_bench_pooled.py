"""Pooled-over-seeds report for one or more fixed-attempt benchmarks, with CLUSTER bootstrap over problems.

    python scripts/fixed_bench_pooled.py --out runs/fixed_bench --out runs/fixed_bench_he

State files are named  <arm>  (seed 0) or <arm>_s<seed>.  For each arm the per-item score is the mean over its seeds, so every
item counts once; confidence intervals resample PROBLEMS (bench, task_id), not attempts, because several attempts come from the
same problem. Pairwise arm differences use the same resampled problems (paired). With several --out dirs, each bench is
reported alone and then COMBINED (arms present in every bench only).

The pre-registered contrasts (PREREG_HUMANEVAL.md) get Bonferroni-corrected intervals, each in two flavours:
    cluster        problems resampled; the seed mean is treated as fixed (uncertainty from items only)
    cluster+seed   problems AND each arm's training seeds resampled with replacement (adds seed-to-seed variability;
                   with 2-3 seeds this is crude and, if anything, still optimistic)
plus the seed-paired differences (same seed, arm A minus arm B) listed one by one. Everything else is uncorrected.

Metrics (per item and seed, then averaged over seeds):
    fix     revision at T=0.2 passes all hidden tests            (wrong_public items; wrong_hidden reported separately)
    break   revision at T=0.2 fails a hidden test                 (right items)
    fix@k   any of the k T=0.7 revisions passes all hidden tests (wrong_public)
    sfix    fraction of the k T=0.7 revisions that pass           (wrong_public; "stochastic fix rate")
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

PREREG_CONTRASTS = [("delta_sign", "final_only"), ("naive_delta", "final_only")]
METRIC_IDS = {"fix": "wrong_public", "brk": "right", "fixk": "wrong_public", "sfix": "wrong_public", "fixh": "wrong_hidden"}


def arm_seed(name):
    m = re.match(r"^(.*)_s(\d+)$", name)
    return (m.group(1), int(m.group(2))) if m else (name, 0)


def load_bench(out: Path):
    items = {it["id"]: it for it in json.loads((out / "items.json").read_text(encoding="utf-8"))}
    arms = defaultdict(dict)  # arm -> seed -> {id: record}
    for p in sorted(out.glob("state_*.json")):
        name = p.stem[6:]
        arm, seed = arm_seed(name)
        recs = {r["id"]: r for r in json.loads(p.read_text(encoding="utf-8"))}
        if any(r["rho_low"] != r["rho_low"] for r in recs.values()):
            print(f"!! {out.name}/{name}: NaN scores (sandbox failure) -> skipped")
            continue
        if set(recs) != set(items):
            print(f"!! {out.name}/{name}: item ids do not match items.json -> skipped")
            continue
        arms[arm][seed] = recs
    return items, arms


def indicator(rec, metric):
    if metric in ("fix", "fixh"):
        return 1.0 if rec["rho_low"] >= 1.0 else 0.0
    if metric == "brk":
        return 1.0 if rec["rho_low"] < 1.0 else 0.0
    if metric == "fixk":
        return 1.0 if rec["rho_high"] and max(rec["rho_high"]) >= 1.0 else 0.0
    if metric == "sfix":
        return float(np.mean([1.0 if r >= 1.0 else 0.0 for r in rec["rho_high"]])) if rec["rho_high"] else 0.0
    raise ValueError(metric)


class Pool:
    """Items from one or several benches; item key = '<bench>/<id>', cluster = (bench, task_id)."""

    def __init__(self, benches):  # benches: {label: (items, arms)}
        self.kind, self.cluster, self.seeds = {}, {}, defaultdict(dict)  # seeds: arm -> (label, seed) -> recs
        for label, (items, arms) in benches.items():
            for i, it in items.items():
                self.kind[f"{label}/{i}"] = it["kind"]
                self.cluster[f"{label}/{i}"] = (label, it["task_id"])
            for arm, by_seed in arms.items():
                for seed, recs in by_seed.items():
                    self.seeds[arm][(label, seed)] = {f"{label}/{i}": r for i, r in recs.items()}
        self.labels = list(benches)
        # an arm counts only if it has at least one seed in EVERY bench of the pool
        self.arms = sorted(a for a, s in self.seeds.items() if {lab for lab, _ in s} == set(self.labels))
        self.ids = {k: [i for i, kd in self.kind.items() if kd == k] for k in ("wrong_public", "wrong_hidden", "right")}

    def seed_labels(self, arm):
        return sorted({s for _, s in self.seeds[arm]})

    def n_seeds(self, arm):
        return min(sum(1 for lab, _ in self.seeds[arm] if lab == label) for label in self.labels)

    def matrix(self, arm, metric):
        """M[i, j] = indicator of item i (in METRIC_IDS[metric] order) under seed label j; NaN where that seed has no
        evaluation on the item's bench."""
        ids, labels = self.ids[METRIC_IDS[metric]], self.seed_labels(arm)
        M = np.full((len(ids), len(labels)), np.nan)
        pos = {key: n for n, key in enumerate(ids)}
        for (lab, seed), recs in self.seeds[arm].items():
            j = labels.index(seed)
            for key, rec in recs.items():
                if key in pos:
                    M[pos[key], j] = indicator(rec, metric)
        return M

    def cluster_index(self, kind):
        d = defaultdict(list)
        for n, key in enumerate(self.ids[kind]):
            d[self.cluster[key]].append(n)
        return [np.array(v) for v in d.values()]


def seed_mean(M, w=None):
    """Per-item mean over seeds. ``w`` = resampling counts per seed column (None = plain mean); an item whose bench has none
    of the resampled seeds falls back to its plain mean."""
    present = ~np.isnan(M)
    vals = np.nan_to_num(M)
    plain = vals.sum(1) / np.maximum(present.sum(1), 1)
    if w is None:
        return plain
    ww = present * w[None, :]
    den = ww.sum(1)
    return np.where(den > 0, (vals * ww).sum(1) / np.where(den > 0, den, 1), plain)


def boot(rng, A, B, clusters, n_boot, alpha, seeds=False):
    """(lo, hi) of mean(A) - mean(B) (B None -> mean(A)) under cluster resampling, plus seed resampling when ``seeds``."""
    n_cl = len(clusters)
    a_plain = seed_mean(A)
    b_plain = seed_mean(B) if B is not None else None
    stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([clusters[c] for c in rng.integers(0, n_cl, n_cl)])
        if seeds:
            wa = np.bincount(rng.integers(0, A.shape[1], A.shape[1]), minlength=A.shape[1])
            va = seed_mean(A, wa)[idx].mean()
        else:
            va = a_plain[idx].mean()
        vb = 0.0
        if B is not None:
            if seeds:
                wb = np.bincount(rng.integers(0, B.shape[1], B.shape[1]), minlength=B.shape[1])
                vb = seed_mean(B, wb)[idx].mean()
            else:
                vb = b_plain[idx].mean()
        stats[b] = va - vb
    stats.sort()
    return stats[int(alpha / 2 * n_boot)], stats[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]


def report(pool: Pool, title: str, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    flag = lambda lo, hi: " *" if (lo > 0 or hi < 0) else ""
    cl = {m: pool.cluster_index(k) for m, k in METRIC_IDS.items()}
    print(f"\n########## {title}")
    print("items: " + ", ".join(f"{k}={len(pool.ids[k])} ({len(pool.cluster_index(k))} problems)" for k in pool.ids))
    print(f"{'arm':14s} {'seeds':>5s} {'fix [95% cluster CI]':>26s} {'break [CI]':>22s} {'fix@k [CI]':>22s} {'sfix [CI]':>22s} {'fix_hidden':>11s}  per-seed fix / break counts")
    M = {arm: {m: pool.matrix(arm, m) for m in METRIC_IDS} for arm in pool.arms}
    for arm in pool.arms:
        cells = []
        for m in ("fix", "brk", "fixk", "sfix"):
            lo, hi = boot(rng, M[arm][m], None, cl[m], n_boot, 0.05)
            cells.append(f"{seed_mean(M[arm][m]).mean():.3f} [{lo:.3f},{hi:.3f}]")
        fh = f"{seed_mean(M[arm]['fixh']).mean():.3f}" if len(pool.ids['wrong_hidden']) else "n/a"
        per_seed = lambda m: " ".join(f"{np.nansum(M[arm][m][:, j]):.0f}" for j in range(M[arm][m].shape[1]))
        print(f"{arm:14s} {pool.n_seeds(arm):>5d} {cells[0]:>26s} {cells[1]:>22s} {cells[2]:>22s} {cells[3]:>22s} {fh:>11s}  {per_seed('fix')} / {per_seed('brk')}")
    print("\npairwise differences (A - B), paired cluster bootstrap, 95% (uncorrected); * = CI excludes 0:")
    for i, x in enumerate(pool.arms):
        for y in pool.arms[i + 1:]:
            parts = []
            for m in ("fix", "brk", "sfix"):
                d = seed_mean(M[x][m]).mean() - seed_mean(M[y][m]).mean()
                lo, hi = boot(rng, M[x][m], M[y][m], cl[m], n_boot, 0.05)
                parts.append(f"{m} {d:+.3f} [{lo:+.3f},{hi:+.3f}]{flag(lo, hi)}")
            print(f"  {x:12s} - {y:12s}: " + "   ".join(parts))
    pre = [(a, b) for a, b in PREREG_CONTRASTS if a in M and b in M]
    if pre:
        alpha = 0.05 / len(PREREG_CONTRASTS)
        print(f"\npre-registered contrasts (primary = fix on wrong_public): fix/sfix at {100 * (1 - alpha):.1f}% (Bonferroni, {len(PREREG_CONTRASTS)} contrasts), brk at 95% (adverse guard);")
        print("  SIGNAL = fix: both CIs > 0 and no negative seed-paired difference; ADVERSE = brk: cluster CI lower bound > 0")
        print(f"  {'contrast':28s} {'metric':6s} {'diff':>7s}  {'cluster CI':>20s}  {'cluster+seed CI':>20s}   seed-paired differences")
        for a, b in pre:
            common = sorted(set(pool.seed_labels(a)) & set(pool.seed_labels(b)))
            for m in ("fix", "brk", "sfix"):
                a_m = 0.05 if m == "brk" else alpha
                d = seed_mean(M[a][m]).mean() - seed_mean(M[b][m]).mean()
                lo1, hi1 = boot(rng, M[a][m], M[b][m], cl[m], n_boot, a_m)
                lo2, hi2 = boot(rng, M[a][m], M[b][m], cl[m], n_boot, a_m, seeds=True)
                paired, diffs = [], []
                for s in common:
                    ja, jb = pool.seed_labels(a).index(s), pool.seed_labels(b).index(s)
                    ca, cb = M[a][m][:, ja], M[b][m][:, jb]
                    ok = ~np.isnan(ca) & ~np.isnan(cb)
                    diffs.append((ca[ok] - cb[ok]).mean())
                    paired.append(f"s{s}:{diffs[-1]:+.3f}")
                verdict = ""
                if m == "fix" and lo1 > 0 and lo2 > 0 and all(x >= 0 for x in diffs):
                    verdict = "  <- SIGNAL (fix part of the rule)"
                if m == "brk" and lo1 > 0:
                    verdict = "  <- ADVERSE"
                print(f"  {a + ' - ' + b:28s} {m:6s} {d:+.3f}  [{lo1:+.3f},{hi1:+.3f}]{flag(lo1, hi1):2s}  [{lo2:+.3f},{hi2:+.3f}]{flag(lo2, hi2):2s}   {' '.join(paired)}{verdict}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", action="append", default=[], help="bench directory; repeat for several benches")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    outs = [Path(o) for o in (a.out or ["runs/fixed_bench"])]
    benches = {o.name: load_bench(o) for o in outs}
    for label, bench in benches.items():
        report(Pool({label: bench}), f"bench {label}", a.n_boot, a.seed)
    if len(benches) > 1:
        report(Pool(benches), "COMBINED " + " + ".join(benches), a.n_boot, a.seed)


if __name__ == "__main__":
    main()
