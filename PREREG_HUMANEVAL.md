# Pre-registered analysis: fixed-attempt correction benchmark on HumanEval

Written 2026-11-08 (local time), BEFORE `scripts/fixed_bench.py make --dataset humaneval` was run on the full set and before any
HumanEval revision result existed. Everything below is fixed now; deviations must be reported as deviations.

## Question

Do the ΔR-based credit assignments (`delta_sign`, `naive_delta`) change the revision policy relative to a plain final-outcome
reward (`final_only`) after identical SFT warm-up and an identical GRPO budget (40 steps, G=2, K=4, lr 1e-4, seeds 0-2)?
The MBPP fixed set (105 wrong_public items from 52 validation problems) could not answer this: every GRPO arm fixes 4-11 of 105
and the pairwise cluster-bootstrap intervals straddle or barely touch 0.

## States (already trained; nothing is re-trained for this)

base (no adapter) · sft (`runs/sft_v1/adapter`) · final_only s0-2 · delta_sign s0-2 · naive_delta s0-2.
naive_delta s2 resumes from `checkpoint-15` after a disk-full crash truncated `checkpoint-20`; its MBPP fixed-set result is added
to the existing MBPP table with the same protocol as the other states. base and sft are single runs (no training seed).

## Data and protocol

- HumanEval, 160 of 164 problems (`selfcorrect/humaneval.py`: HumanEval/32, /34, /38, /50 have no simple public assert or no
  private test). Never used for SFT or GRPO training. One public assert shown; all other asserts hidden. Public assert
  selection rule: among the "simple" asserts (single statement, nothing from the check body's prelude), the first
  substantive `==` assert — every entry-point call has at least one argument that is not an empty container, '', 0, None or
  False — then the first substantive assert, then the first simple assert. Asserts that already name the entry point
  (tautologies after renaming `candidate`) are dropped. HumanEval docstrings contain worked examples that may coincide with
  hidden asserts, so "hidden" means not shown as a test, not unseen; this affects every state identically.
- First attempts: base model, T=0.7, 3 per problem, `max_new` 384, seed 0; identical code per problem de-duplicated;
  attempts whose public feedback is a NameError/SyntaxError/ImportError dropped (same rule as the MBPP set).
- Item kinds: wrong_public (all kept), wrong_hidden (cap 50), right (cap 100).
- Per state: 1 revision at T=0.2 (primary) and 4 at T=0.7 (secondary) for every item; hidden tests never shown;
  `max_new` 384 for every state (longer than MBPP's 256 because HumanEval solutions are longer; identical across arms).
- The MBPP test split stays untouched for a later, single report.

## Metrics

Per item and training seed: fix = the revision passes every hidden test (wrong items); break = the revision fails a hidden
test (right items). Per arm: mean over seeds of the per-item indicator, then mean over items. Intervals: cluster bootstrap over
problems (5000 resamples); pairwise differences use the same resampled problems (paired). Script: `scripts/fixed_bench_pooled.py`.

- Primary: fix rate on wrong_public at T=0.2.
- Secondary: break rate on right; fix@4 and the stochastic fix rate at T=0.7; fix rate on wrong_hidden.
- For the pre-registered contrasts two intervals are reported: *cluster* (problems resampled, the seed mean treated as
  fixed) and *cluster+seed* (problems and each arm's training seeds resampled with replacement, so seed-to-seed
  variability counts), plus the seed-paired differences (same seed, arm A minus arm B) listed one by one.

## Pre-registered contrasts and decision rule

Two primary contrasts: `delta_sign − final_only` and `naive_delta − final_only` on the primary metric, each reported for
(a) HumanEval alone and (b) HumanEval + MBPP combined (problems are distinct clusters across the two benches).
Bonferroni for two contrasts: 97.5% intervals.

- **Signal** for an arm: its combined 97.5% fix interval lies entirely above 0 under BOTH the cluster and the cluster+seed
  bootstrap, the point estimate is positive on both benches, no seed-paired fix difference is negative (zero allowed), and
  its break-rate difference `arm − final_only` is not adverse: adverse = the 95% cluster interval's lower bound > 0. The
  report prints these verdicts itself (`SIGNAL` / `ADVERSE` tags in the pre-registered block). → A longer-training phase
  for that arm is justified.
- **No signal**: anything else. → Report the null at this scale as the finding. The paper's contributions are then the analytic
  results (a linear ΔR with a per-prefix baseline adds no y2 signal; trajectory-level ΔR rewards sabotage), the SFT
  fix/break trade-off, and GRPO-after-SFT removing the breaks.

Not allowed after seeing results: changing caps, temperatures, `max_new`, the contrast set or interval levels; adding or
dropping states; re-making the item set with another seed; choosing between (a) and (b) after the fact (both are reported).

## Amendments

- 2026-11-09 00:45 local, before any HumanEval revision result existed (only an 8-problem pipeline smoke test in D:/tmp, not
  used): added the cluster+seed interval and the seed-paired differences, and made the signal rule require them. This only
  tightens the rule. Reason: the cluster-only interval ignores training-seed variance, which the MBPP per-seed counts
  (e.g. final_only 8/4/4) show is large.

- 2026-11-09 13:20 local, still before the HumanEval item set was made (the overnight chain stalled when the laptop slept at
  step 25 of naive_delta s2 and is now resuming), after an adversarial code review: (1) public assert selection rule made
  substantive (above) — with the original "first simple assert" rule 24 of 160 public tests were degenerate edge cases
  such as `rolling_max([]) == []`, which almost every wrong attempt passes, so those problems could never yield primary-metric
  items; (2) tautological asserts dropped (HumanEval/33); (3) the break guard pinned to the 95% cluster interval of
  `arm − final_only` and "same sign" defined (no negative seed-paired difference); (4) a sandbox stall now becomes NaN
  (state aborted and re-run) instead of a timeout score of 0 for the state that happened to be running; (5)
  `ModuleNotFoundError` added to the cheap-error filter; `from __future__` imports hoisted above `setup_code`.

- 2026-11-10 23:00 local, after base and sft were evaluated on HumanEval (their results not yet looked at) and before any GRPO
  state was: so the user can use ~20% of the GPU, the remaining nine states run with a 0.75 GPU-memory cap, a 25% idle
  pause after each generate call, and the k=4 T=0.7 samples generated 4 problems per call instead of 8 (8 does not fit the
  cap: measured 7.3 GiB worst case vs 5.0 GiB). The primary T=0.2 revisions keep 8 problems per call, so the primary metric
  is produced exactly as for base and sft. The batch size only changes how the random stream is laid out, not the
  distribution being sampled; all nine pre-registered-contrast states share one setting. Each state's settings are saved in
  `runs/fixed_bench_he/protocol_<state>.json`.

- 2026-11-11 10:05 local: at the user's request the GPU share left free is 10% instead of 20% (memory cap 0.85, idle pause
  10%); SC_EVAL_BATCH_HIGH stays 4 so all nine GRPO states keep one generation layout. Neither setting changes what is sampled.

## Known limitations

One base model; "seeds" are GRPO training seeds only; per-arm fix counts are small; HumanEval may be in the base model's
pre-training data (affects all arms equally); 40 GRPO steps is a screen, not a full run.
