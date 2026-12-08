"""Blind two-stage exam for a human/agent 'policy' that writes code itself (no model sampling).

    python scripts/self_exam.py prepare                  # writes runs/selfexam/problems.json, prints PROMPTS ONLY
    python scripts/self_exam.py stage1 y1.txt            # scores y1 silently, prints PUBLIC-test feedback only
    python scripts/self_exam.py stage2 y2.txt            # scores y2 silently
    python scripts/self_exam.py report                   # first time private results are printed

Answer file format: sections "### <task_id>" followed by the code (no fences).
Private tests are never printed before `report`.
"""

import difflib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from selfcorrect.data import load_mbpp
from selfcorrect.diagnostics import correction_metrics
from selfcorrect.evaluator import SubprocessEvaluator

ROOT = Path("runs/selfexam")
EV = SubprocessEvaluator(timeout_s=10.0)


def parse(path: str) -> dict[int, str]:
    out, cur, buf = {}, None, []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("### "):
            if cur is not None:
                out[cur] = "\n".join(buf).strip("\n")
            cur, buf = int(line[4:].strip()), []
        else:
            buf.append(line)
    if cur is not None:
        out[cur] = "\n".join(buf).strip("\n")
    return out


def load_problems():
    return {r["task_id"]: r for r in json.loads((ROOT / "problems.json").read_text(encoding="utf-8"))}


def run(rec, code, public):
    c = (rec["setup_code"] + "\n" + code) if rec["setup_code"] else code
    tests = rec["public_tests"] if public else rec["private_tests"]
    return EV.evaluate(c, tests, want_feedback=public, feedback_max_chars=600)


def main():
    cmd = sys.argv[1]
    ROOT.mkdir(parents=True, exist_ok=True)
    if cmd == "prepare":
        recs = load_mbpp("validation", n=30, seed=0, public_k=1)
        (ROOT / "problems.json").write_text(json.dumps(recs), encoding="utf-8")
        for r in recs:
            print(f"### {r['task_id']}\n{r['prompt'][0]['content']}\n")
    elif cmd == "stage1":
        probs, ans = load_problems(), parse(sys.argv[2])
        state = {}
        for tid, rec in probs.items():
            code = ans.get(tid)
            if code is None:
                raise SystemExit(f"missing answer for task {tid}")
            priv, pub = run(rec, code, False), run(rec, code, True)
            state[tid] = {"y1": code, "rho1": priv.rate, "status1": priv.status}
            print(f"### {tid} [{pub.status}] {pub.feedback}\n")
        (ROOT / "state.json").write_text(json.dumps(state), encoding="utf-8")
    elif cmd == "stage2":
        probs, ans = load_problems(), parse(sys.argv[2])
        state = json.loads((ROOT / "state.json").read_text(encoding="utf-8"))
        for tid, rec in probs.items():
            code = ans.get(tid)
            if code is None:
                raise SystemExit(f"missing answer for task {tid}")
            priv = run(rec, code, False)
            state[str(tid)].update({"y2": code, "rho2": priv.rate, "status2": priv.status})
        (ROOT / "state.json").write_text(json.dumps(state), encoding="utf-8")
        print("stage2 scored silently")
    elif cmd == "report":
        probs = load_problems()
        state = json.loads((ROOT / "state.json").read_text(encoding="utf-8"))
        r1 = [state[str(t)]["rho1"] for t in probs]
        r2 = [state[str(t)]["rho2"] for t in probs]
        print(json.dumps(correction_metrics(r1, r2), indent=2))
        print("\ntask  rho1  rho2  y2==y1  similarity")
        for t in probs:
            s = state[str(t)]
            sim = difflib.SequenceMatcher(None, s["y1"], s["y2"]).ratio()
            print(f"{t:>5} {s['rho1']:>5.2f} {s['rho2']:>5.2f}  {str(s['y1'].strip() == s['y2'].strip()):>6}  {sim:.2f}")
    else:
        raise SystemExit("unknown command")


if __name__ == "__main__":
    main()
