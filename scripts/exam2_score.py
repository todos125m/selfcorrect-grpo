"""Exam 2, step 3: score the examinee's revisions (answers file: sections '### <id>' + code) against hidden labels.

    python scripts/exam2_score.py runs/exam2 runs/exam2/answers.txt

Reports, separately for the examinee and for the small model's own revision of the SAME attempts:
    fix rate    P(rho2 == 1 | rho1 < 1)       break rate   P(rho2 < 1 | rho1 == 1)
by kind, with exact counts (n is small: read counts, not percentages).
"""

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from selfcorrect.diagnostics import correction_metrics
from selfcorrect.evaluator import SubprocessEvaluator


def parse(path):
    out, cur, buf = {}, None, []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("### "):
            if cur is not None:
                out[cur] = "\n".join(buf).strip("\n")
            cur, buf = line[4:].strip(), []
        else:
            buf.append(line)
    if cur is not None:
        out[cur] = "\n".join(buf).strip("\n")
    return out


def main():
    root = Path(sys.argv[1])
    labels = json.loads((root / "labels.json").read_text(encoding="utf-8"))
    ans = parse(sys.argv[2])
    ev = SubprocessEvaluator(timeout_s=10.0)
    rows = []
    for lab in labels:
        code = ans.get(lab["id"])
        if code is None:
            raise SystemExit(f"missing answer for {lab['id']}")
        full = (lab["setup_code"] + "\n" + code) if lab["setup_code"] else code
        res = ev.evaluate(full, lab["private_tests"])
        rows.append(dict(lab, my_rho2=res.rate, changed=code.strip() != lab["code"].strip()))

    def block(name, key):
        print(f"\n== {name} ==")
        for kind in ("wrong_public", "wrong_hidden", "right", "ALL"):
            sub = [r for r in rows if kind == "ALL" or r["kind"] == kind]
            if not sub:
                continue
            m = correction_metrics([r["rho1"] for r in sub], [r[key] for r in sub])
            wrong = [r for r in sub if r["rho1"] < 1.0]
            right = [r for r in sub if r["rho1"] >= 1.0]
            fixed = sum(1 for r in wrong if r[key] >= 1.0)
            broken = sum(1 for r in right if r[key] < 1.0)
            print(f"{kind:>13}: n={len(sub):>2}  fix {fixed}/{len(wrong)}  break {broken}/{len(right)}  "
                  f"acc1={m['acc1']:.2f} acc2={m['acc2']:.2f}")

    block("EXAMINEE (me)", "my_rho2")
    block("SMALL MODEL's own revision of the same attempts", "qwen_rho2")
    print("\nrevision behaviour (examinee): changed code in "
          f"{sum(r['changed'] for r in rows)}/{len(rows)} items")
    for kind in ("wrong_public", "wrong_hidden", "right"):
        sub = [r for r in rows if r["kind"] == kind]
        print(f"   {kind:>13}: changed {sum(r['changed'] for r in sub)}/{len(sub)}")
    print("\nid   kind          rho1  my_rho2  qwen_rho2  changed")
    for r in rows:
        print(f"{r['id']}  {r['kind']:<13} {r['rho1']:>4.2f}  {r['my_rho2']:>6.2f}  {r['qwen_rho2']:>8.2f}  {r['changed']}")


if __name__ == "__main__":
    main()
