"""Comparison table for the base / SFT / SFT+GRPO protocol."""

from __future__ import annotations


def _f(x, nd=3):
    return "n/a" if x is None or x != x else f"{x:.{nd}f}"


def format_table(results: dict[str, dict]) -> str:
    """results[name] = evaluate_policy(...) output plus optional 'peak_vram_gb', 'peak_vram_reserved_gb', 'wall_s'."""
    head = ("| state | n | acc1 | acc2 | fix-rate | break-rate | resample@2 | gen tokens/problem | peak VRAM alloc/reserved (GB) | wall s |\n"
            "|---|---|---|---|---|---|---|---|---|---|")
    rows = []
    for name, r in results.items():
        c, ci = r["correction"], r["correction_ci"]
        ci_s = lambda k: f"[{_f(ci[k][0], 2)}, {_f(ci[k][1], 2)}]"
        rows.append("| {} | {} | {} {} | {} {} | {} {} | {} {} | {} | {:.0f} | {}/{} | {} |".format(
            name, c["n"], _f(c["acc1"]), ci_s("acc1"), _f(c["acc2"]), ci_s("acc2"), _f(c["fix_rate"]), ci_s("fix_rate"),
            _f(c["break_rate"]), ci_s("break_rate"), _f(r["resample"]["acc"]),
            r["budget_per_problem"]["correction"]["generated_tokens"],
            _f(r.get("peak_vram_gb"), 2), _f(r.get("peak_vram_reserved_gb"), 2), _f(r.get("wall_s"), 0)))
    return head + "\n" + "\n".join(rows)
