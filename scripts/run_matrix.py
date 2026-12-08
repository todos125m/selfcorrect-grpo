"""Runs (or prints) the GRPO experiment matrix: arms x seeds, resumable, skipping finished runs.

    python scripts/run_matrix.py --phase screen --steps 30 --G 2 --K 2 --init-adapter runs/sft_v1/adapter --dry
    python scripts/run_matrix.py --phase main   --steps 45 --G 2 --K 4 --init-adapter runs/sft_v1/adapter --only-ids data/rl_signal_ids.json

A run is finished when its output directory contains run_config.json (written after training). An interrupted run is resumed
from its newest checkpoint (--resume). After training, the printed eval command compares every arm with base and SFT under
one protocol (scripts/eval_three_way.py).
"""
import argparse
import subprocess
import sys
from pathlib import Path

PHASES = {
    # cheap look for gross effects and for sabotage signs: the baseline, the method, and the sabotage control
    "screen": {"arms": ["final_only", "delta_sign", "naive_delta"], "seeds": [0]},
    # full ablation; seeds 0..2 so that run-to-run variance can be reported
    "main": {"arms": ["final_only", "separate_outcome", "delta_sign", "delta_pooled", "revision_only_delta_sign",
                      "naive_delta", "mars", "mers"], "seeds": [0, 1, 2]},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=sorted(PHASES))
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--G", type=int, default=2)
    ap.add_argument("--K", type=int, default=2)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--init-adapter", required=True)
    ap.add_argument("--only-ids", default=None)
    ap.add_argument("--microbatch", type=int, default=2)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--arms", nargs="*", default=None, help="subset of the phase's arms")
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--sec-per-step", type=float, default=None, help="measured seconds per optimizer step, for the time estimate")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()

    spec = PHASES[a.phase]
    arms, seeds = a.arms or spec["arms"], a.seeds if a.seeds is not None else spec["seeds"]
    root = Path(a.out_root or f"runs/grpo_{a.phase}")
    jobs = [(arm, s) for arm in arms for s in seeds]
    todo = [(arm, s) for arm, s in jobs if not (root / f"{arm}_s{s}" / "run_config.json").exists()]
    print(f"{len(jobs)} runs, {len(jobs) - len(todo)} already finished, {len(todo)} to do -> {root}")
    if a.sec_per_step:
        print(f"estimated training time for the remaining runs: {len(todo) * a.steps * a.sec_per_step / 3600:.1f} h "
              f"(+ model load / startup per run, evaluation not included)")
    for arm, s in todo:
        cmd = [sys.executable, "scripts/run_pilot.py", "--arm", arm, "--seed", str(s), "--init-adapter", a.init_adapter,
               "--max-steps", str(a.steps), "--G", str(a.G), "--K", str(a.K), "--microbatch", str(a.microbatch),
               "--out-root", str(root), "--resume", "--save-steps", "5"]
        if a.lr is not None:
            cmd += ["--lr", str(a.lr)]
        if a.only_ids:
            cmd += ["--only-ids", a.only_ids]
        print(" ".join(cmd))
        if not a.dry:
            if subprocess.run(cmd).returncode != 0:
                print(f"!! {arm} seed {s} failed; re-run this command to resume from its last checkpoint")
                sys.exit(1)
    states = " ".join(f"--state {arm}_s{s}={root / f'{arm}_s{s}'}" for arm, s in jobs)
    print("\nevaluation (same protocol for every state):\n"
          f"python scripts/eval_three_way.py --split validation --n 90 --state base=none --state sft={a.init_adapter} {states} --out {root}/eval_val")


if __name__ == "__main__":
    main()
