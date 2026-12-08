# Pre-registered analysis: feedback-gated revision ("gate") on the two fixed-attempt benches

Written 2026-11-11 evening (local time), BEFORE `scripts/gate_bench.py run` produced any revision. Everything below is fixed
now; deviations must be reported as deviations.

## Where this comes from (exploratory, post hoc — not evidence)

After the pre-registered HumanEval + MBPP result (null, `PLAN_GRPO.md`), the stored results were re-read by edit rate
(`changed` flag, T=0.2, both benches pooled, seeds pooled):

| state | edits when public test failed | edits when code was right | passes hidden tests given an edit (wrong_public) |
|---|---|---|---|
| base | 0.07 | 0.06 | 0.00 |
| sft | 0.54 | 0.54 | 0.19 |
| final_only | 0.13 | 0.05 | 0.19 |
| delta_sign | 0.32 | 0.24 | 0.16 |
| naive_delta | 0.32 | 0.27 | 0.19 |

Reading: the trained states differ in HOW OFTEN they edit, not in how good an edit is, and the decision to edit barely
depends on whether the feedback reports a failure. Two caveats found on the way: (1) the stored `changed` flag is also true
when no code could be extracted; (2) 6 of the 197 wrong_public items (4 MBPP, 2 HumanEval) fail only the public test and
already pass every hidden test, so returning them unchanged counted as a "fix" under the earlier metric (all 6 base "fixes"
are of this kind). Neither changes the earlier pre-registered verdict; both are handled below.

## Question

If the edit decision is taken away from the model by a rule that uses only what the feedback already contains — public
test failed → an unchanged answer is not accepted; public test passed → the code is kept — (P1) how many failing attempts
get fixed, (P2) does checking the revision against the public test add to that, and (P3) once the rule is in place, does
SFT or GRPO training still make a difference?

## Protocol

- Items: every wrong_public item of `runs/fixed_bench` (MBPP validation, 105 items / 52 problems) and `runs/fixed_bench_he`
  (HumanEval, 92 items / 55 problems). Same first attempts, same feedback text, same revision prompt as before. The public
  test of each item is recovered from the dataset loader and checked: the prompt text must match and the first attempt must
  fail it in the sandbox, otherwise the run stops.
- Per state and item, up to R = 4 revision attempts from the SAME prompt (no new feedback between attempts): attempt 1 at
  T=0.2 (the earlier primary protocol), attempts 2-4 at T=0.7. Generation for an item stops at the first attempt that
  passes the public test. `max_new` 256 (MBPP) / 384 (HumanEval) as before; seed 0, re-seeded per state and bench; 8 prompts
  per generate call.
- Three decoding rules are read off that one stream (so they are paired by construction):
  - **U (ungated)**: attempt 1.
  - **A (forced edit)**: the first attempt that is a valid edit = code can be extracted and differs from the first
    attempt's code (whitespace-stripped). No valid edit in 4 attempts → failure.
  - **B (verified gate)**: the first attempt that passes the public test; if none does, rule A's choice.
- Success = **full fix**: the chosen revision passes the public test AND every hidden test. (The earlier hidden-only
  metric is also printed for comparison.) By construction U ≤ A ≤ B on every item, so "A is not worse than U" is not a
  finding; only sizes are.
- Items whose public test passed (right, wrong_hidden) are not generated: under the gate the code is kept, so break = 0
  and wrong_hidden fix = 0 by construction. That forgone wrong_hidden fix is the gate's known cost.
- States: phase 1 = sft, base. Phase 2 = final_only, delta_sign, naive_delta × seeds 0-2. All run in one chain; phase 1 is
  read as soon as both states exist, phase 2 is not opened before all nine exist.
- Intervals: cluster bootstrap over problems (5000 resamples, 95%); for seeded arms also cluster+seed. Script:
  `scripts/gate_bench.py report`.

## Decision rules

**P1 (primary; one test) — sft, rule A, both benches combined:**
- *Holds*: full-fix rate under A ≥ 0.15, AND the paired A − U interval's lower bound > 0, AND A − U > 0 on each bench.
- *Dead*: A − U < 0.02 (forced edits almost never fix; the model only edits when it already knows the fix).
- *Partial*: anything else.

**P2 (secondary) — sft, B − A**, paired 95% cluster interval, reported with the number of generate attempts used per item
(B costs up to 4 samples; the fair reference is the earlier fix@4, which needed an oracle).

**P3 (secondary, descriptive) — under rule B**: sft − base; each GRPO arm (seed mean) − sft; delta_sign − final_only;
naive_delta − final_only. Each gets a 95% cluster and cluster+seed interval and one of three labels: *differs* (cluster+seed
interval excludes 0), *indistinguishable at ±0.04* (cluster+seed interval inside (−0.04, +0.04)), *inconclusive* (else).
No claim is made from an inconclusive label.

Consequences: P1 *holds* → the gate is reported as a baseline every RL arm has to beat, and the paper's claim becomes
"reward variants move edit propensity, not edit quality". P1 *dead* → the gate idea is dropped and said so.

Not allowed after seeing results: changing R, temperatures, `max_new`, the success definition, thresholds (0.15, 0.02,
0.04), the state set, or re-running a state with another seed.

## Known limitations

The hypothesis was formed on these same items (the intervention's outcome is new, the items are not) — a confirmation on
untouched problems (MBPP test split) is still owed. Retries are at T=0.7, not 0.2. The gate needs the public test to be
executable at inference time. One base model, 2-3 training seeds, small counts, possible HumanEval contamination.

## Amendments

- 2026-11-11 evening, before any run on the full item set: (1) 16 prompts per generate call instead of 8 (the pipeline
  smoke test showed generation, not the sandbox, sets the run time; 16 sequences fit the 0.85 memory cap — 5.0 GiB measured
  earlier). The batch only lays out the random stream; every state uses the same setting, saved in `protocol_<state>.json`.
  (2) Disclosure: a smoke test ran sft on the first 6 wrong_public items of each bench into D:/tmp/gate_smoke (not used; I
  saw its 12 per-item outcomes while checking the pipeline). (3) GPU sharing as before: memory cap 0.85, 10% idle pause.
