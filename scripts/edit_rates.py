"""Exploratory (post hoc) edit-rate decomposition of the fixed-bench results, pooled over seeds and benches (T=0.2 revision).

    python scripts/edit_rates.py > runs/report_edit_rates.txt

`changed` is the flag stored by fixed_bench.py: the extracted revision differs from the first attempt's code (it is also
true when no code could be extracted). Not pre-registered; see PREREG_GATE.md "Where this comes from".
"""
import collections
import json
import sys
from pathlib import Path

ARMS = {"base": ["base"], "sft": ["sft"], **{a: [a, a + "_s1", a + "_s2"] for a in ("final_only", "delta_sign", "naive_delta")}}
tot = collections.defaultdict(lambda: collections.defaultdict(float))
benches = [Path(b) for b in (sys.argv[1:] or ["runs/fixed_bench", "runs/fixed_bench_he"])]
for b in benches:
    items = {i["id"]: i for i in json.loads((b / "items.json").read_text(encoding="utf-8"))}
    for arm, states in ARMS.items():
        for st in states:
            for r in json.loads((b / f"state_{st}.json").read_text(encoding="utf-8")):
                it, t = items[r["id"]], tot[(arm, items[r["id"]]["kind"])]
                ok, chg = r["rho_low"] >= 1.0, bool(r["changed"])
                t["n"] += 1; t["chg"] += chg; t["ok"] += ok; t["ok_chg"] += ok and chg
                t["up"] += r["rho_low"] > it["rho1"]; t["down"] += r["rho_low"] < it["rho1"]
print("benches:", ", ".join(b.name for b in benches))
for kind in ("wrong_public", "wrong_hidden", "right"):
    print(f"\n{kind}")
    print(f"{'arm':12} {'n':>5} {'changed':>8} {'pass':>7} {'pass|changed':>13} {'rho up':>7} {'rho down':>9}")
    for arm in ARMS:
        t = tot[(arm, kind)]
        print(f"{arm:12} {int(t['n']):5d} {t['chg'] / t['n']:8.3f} {t['ok'] / t['n']:7.3f} {t['ok_chg'] / max(t['chg'], 1):13.3f} {t['up'] / t['n']:7.3f} {t['down'] / t['n']:9.3f}")
for b in benches:
    wp = [i for i in json.loads((b / "items.json").read_text(encoding="utf-8")) if i["kind"] == "wrong_public"]
    print(f"\n{b.name}: {sum(i['rho1'] >= 1.0 for i in wp)} of {len(wp)} wrong_public items already pass every hidden test")
