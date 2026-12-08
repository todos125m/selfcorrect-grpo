"""Held-out evaluation of a (possibly LoRA-adapted) policy: two-stage correction vs matched-budget resampling.

Per problem, with the same hidden tests as in training:
    correction : y1 ~ pi, public-test feedback, y2 ~ pi(. | x, y1, f1)              -> rho1, rho2
    resample   : n independent y1's; pick the first that passes the PUBLIC tests, else the first  -> rho
Budget accounting (reported, not hidden): generations, generated tokens, public-test executions needed at
deployment. Private-test executions are evaluation-only and are not part of either method's cost.
The correction rows report acc1 / acc2 / fix_rate / break_rate separately, with percentile-bootstrap CIs over problems.
"""

from __future__ import annotations

import math
import random
from types import SimpleNamespace
from typing import Callable, Sequence

import torch

from .diagnostics import correction_metrics
from .rollout import RolloutConfig, TaskRegistry, TwoStageRollout, prompt_key


def _shim(model, tok):
    return SimpleNamespace(
        processing_class=tok, accelerator=SimpleNamespace(unwrap_model=lambda m: m), model=model,
        args=SimpleNamespace(num_generations=1), eos_token_ids=sorted({tok.eos_token_id}),
    )


def bootstrap_ci(items: Sequence, fn: Callable[[Sequence], float], n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        v = fn([rng.choice(items) for _ in items])
        if not math.isnan(v):
            vals.append(v)
    if not vals:
        return (math.nan, math.nan)
    vals.sort()
    return (vals[int(alpha / 2 * len(vals))], vals[min(int((1 - alpha / 2) * len(vals)), len(vals) - 1)])


def evaluate_policy(model, tok, records: Sequence[dict], evaluator, *, temperature: float = 0.2, max_new: int = 256,
                    resample_n: int = 2, seed: int = 0, rollout_cls=TwoStageRollout, n_boot: int = 1000) -> dict:
    torch.manual_seed(seed)
    registry = TaskRegistry.from_records(records)
    cfg = RolloutConfig(group_size=1, revisions_per_attempt=1, max_new_tokens_y1=max_new, max_new_tokens_y2=max_new,
                        temperature=temperature)
    ro = rollout_cls(registry, evaluator, cfg)
    shim = _shim(model, tok)

    rows, resample_rho, resample_tokens, corr_tokens = [], [], [], []
    for rec in records:
        out = ro([rec["prompt"]], shim)
        rows.append((out["rho1"][0], out["rho2"][0]))
        corr_tokens.append(out["len_y1"][0] + out["len_y2"][0])

        task = registry.get(rec["prompt"])
        prompt_text = tok.apply_chat_template(task.prompt, tokenize=False, add_generation_prompt=True)
        pids = tok(prompt_text, add_special_tokens=False)["input_ids"]
        gens = ro._sample(shim, [pids] * resample_n, max_new)
        chosen, toks = None, 0
        for gen, ended in gens:
            toks += len(gen)
            text = tok.decode(gen, skip_special_tokens=True)
            pub = ro._score(text, ended, task.public_tests, False, task.setup_code)
            priv = ro._score(text, ended, task.private_tests, False, task.setup_code)
            if chosen is None:
                chosen = priv.rate  # fallback: the first sample
            if pub.rate == 1.0:
                chosen = priv.rate
                break
        resample_rho.append(chosen)
        resample_tokens.append(toks)

    pairs = rows

    def metric(name):
        return lambda sample: correction_metrics([a for a, _ in sample], [b for _, b in sample]).get(name, math.nan)

    result = {"n_problems": len(records), "correction": correction_metrics([a for a, _ in pairs], [b for _, b in pairs])}
    result["correction_ci"] = {m: bootstrap_ci(pairs, metric(m), n_boot, seed) for m in ("acc1", "acc2", "fix_rate", "break_rate")}
    res_acc = [1.0 if r == 1.0 else 0.0 for r in resample_rho if not math.isnan(r)]
    result["resample"] = {
        "n_samples": resample_n, "acc": sum(res_acc) / max(len(res_acc), 1),
        "acc_ci": bootstrap_ci(res_acc, lambda s: sum(s) / len(s), n_boot, seed),
    }
    result["budget_per_problem"] = {
        "correction": {"generations": 2, "generated_tokens": sum(corr_tokens) / len(corr_tokens), "public_test_runs": 1},
        "resample": {"generations": resample_n, "generated_tokens": sum(resample_tokens) / len(resample_tokens),
                     "public_test_runs": resample_n},
    }
    return result
