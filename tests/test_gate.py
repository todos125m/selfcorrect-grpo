"""Gate decoding rules (PREREG_GATE.md): U = attempt 1, A = first valid edit, B = first public-test pass else A."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from gate_bench import RULES, score, select, success  # noqa: E402


def att(valid_edit, pub=0.0, hid=0.0):
    return dict(code="x", valid_edit=valid_edit, pub=pub, hid=hid)


def test_rules_pick_the_documented_attempt():
    unchanged, bad_edit, good = att(False, 0.0, 1.0), att(True, 0.0, 0.5), att(True, 1.0, 1.0)
    assert select([unchanged, bad_edit, good]) == {"U": 0, "A": 1, "B": 2}
    assert select([unchanged, unchanged]) == {"U": 0, "A": None, "B": None}
    assert select([bad_edit, unchanged]) == {"U": 0, "A": 0, "B": 0}  # nothing passes the public test: B falls back to A
    assert select([]) == {"U": None, "A": None, "B": None}


def test_full_fix_needs_public_and_hidden_and_is_monotone_u_a_b():
    unchanged_free = att(False, 0.0, 1.0)  # fails only the public test: never a full fix, but a "fix" under the hidden-only metric
    public_only = att(True, 1.0, 0.5)
    hidden_only = att(True, 0.0, 1.0)
    good = att(True, 1.0, 1.0)
    assert success([unchanged_free], "U") == 0.0 and success([unchanged_free], "U", "hidden") == 1.0
    assert success([hidden_only, good], "A") == 0.0 and success([hidden_only, good], "B") == 1.0
    assert success([public_only, good], "B") == 0.0  # B stops at the first public pass, right or wrong
    assert success([unchanged_free, good], "U") == 0.0 and success([unchanged_free, good], "A") == 1.0
    streams = [[a, b, c] for a in (unchanged_free, public_only, hidden_only, good) for b in (unchanged_free, hidden_only, good)
               for c in (unchanged_free, good)]
    for s in streams:
        u, a, b = (success(s, r) for r in RULES)
        assert u <= a <= b, s


class FakeEval:
    def __init__(self, rates):
        self.rates, self.calls = list(rates), 0

    def evaluate(self, code, tests, want_feedback=False):
        self.calls += 1
        return type("R", (), {"rate": self.rates.pop(0), "status": "ok"})()


def test_score_treats_unchanged_and_missing_code_as_no_edit_without_running_tests():
    it = dict(initial_text="```python\ndef f():\n    return 1\n```", setup_code="", public_tests=["assert f() == 2"],
              private_tests=["assert f() == 2"], rho1=0.0)
    ev = FakeEval([])
    assert score(ev, it, None)["valid_edit"] is False
    same = score(ev, it, "```python\ndef f():\n    return 1\n\n```")
    assert same["valid_edit"] is False and same["pub"] == 0.0 and same["hid"] == 0.0 and ev.calls == 0
    ev = FakeEval([1.0, 0.5])
    new = score(ev, it, "```python\ndef f():\n    return 2\n```")
    assert new == dict(code=new["code"], valid_edit=True, pub=1.0, hid=0.5) and ev.calls == 2
