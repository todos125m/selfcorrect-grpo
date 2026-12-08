"""HumanEval loader: the public/private split must be leak-free, standalone, and accepted by the reference solutions."""
import ast
import textwrap

import pytest

from selfcorrect.evaluator import SubprocessEvaluator
from selfcorrect.humaneval import DEFAULT_PATH, choose_public, load_humaneval, load_rows, make_record, public_rank, split_tests

CHECK = textwrap.dedent(
    '''
    METADATA = {"author": "x"}


    def check(candidate):
        import math
        base = 10
        assert True, "This prints if this assert fails"
        assert candidate(1) == 2
        assert math.isclose(candidate(2), 3.0)
        for x in range(3):
            assert candidate(x) == x + 1
        assert candidate(base) == 11
        print(candidate(5))
        assert candidate(3) == 4
    '''
)


def test_split_tests_classifies_simple_prelude_and_compound_statements():
    simple, tests = split_tests(CHECK, "f")
    assert simple == ["assert f(1) == 2", "assert f(3) == 4"]  # no prelude name, single assert, candidate renamed
    assert "assert True" not in "\n".join(tests) and "print" not in "\n".join(tests)
    assert len(tests) == 5
    prelude = "import math\nbase = 10\n"
    assert tests[1] == prelude + "assert math.isclose(f(2), 3.0)"
    assert tests[2].startswith(prelude + "for x in range(3):")
    assert tests[3] == prelude + "assert f(base) == 11"
    for t in tests:
        ast.parse(t)
        assert "candidate" not in t


def test_public_test_prefers_a_substantive_equality_assert_and_drops_tautologies():
    src = textwrap.dedent(
        '''
        def check(candidate):
            assert candidate([]) == []
            assert candidate('') == ''
            assert candidate(0) == 0
            assert math.isclose(candidate([3]), 3.0)
            assert candidate([5, 1]) == [1, 5]
            assert candidate([2]) == f([2])
        '''
    )
    simple, tests = split_tests(src, "f")
    assert "f([2]) == f([2])" not in "\n".join(tests) and len(tests) == 5  # tautology dropped before renaming
    assert choose_public(simple, "f", 1) == ["assert f([5, 1]) == [1, 5]"]
    assert choose_public(simple, "f", 2) == ["assert f([5, 1]) == [1, 5]", "assert math.isclose(f([3]), 3.0)"]
    assert public_rank("assert f([]) == []", "f") == (2, 0) and public_rank("assert f(True) == 1", "f") == (0, 0)
    assert choose_public(["assert f([]) == []", "assert f(0) == 0"], "f", 1) == ["assert f([]) == []"]  # fallback keeps order


def test_make_record_splits_without_leaking_and_builds_setup_from_the_stub_prefix():
    row = {"task_id": "HumanEval/999", "entry_point": "f", "test": CHECK,
           "prompt": "from typing import List\n\ndef helper(x):\n    return x\n\n\ndef f(x):\n    \"\"\"Add one.\"\"\"\n",
           "canonical_solution": "    return x + 1\n"}
    r = make_record(row)
    assert r["public_tests"] == ["assert f(1) == 2"]
    assert "assert f(1) == 2" not in r["private_tests"] and "assert f(3) == 4" in r["private_tests"]
    shown = r["prompt"][0]["content"]
    assert "assert f(1) == 2" in shown and "f(3) == 4" not in shown and "math.isclose" not in shown
    assert r["setup_code"] == "from typing import List\n\ndef helper(x):\n    return x"
    assert r["task_id"] == "HumanEval/999"
    assert make_record(dict(row, test="def check(candidate):\n    assert candidate(1) == 2\n")) is None  # nothing private
    assert make_record(dict(row, test="def check(candidate):\n    import m\n    assert m.g(candidate(1))\n")) is None


@pytest.fixture(scope="module")
def humaneval():
    if not DEFAULT_PATH.exists():  # pragma: no cover
        pytest.skip("HumanEval data file not present")
    return load_rows(), load_humaneval()


def test_real_humaneval_split_is_complete_and_leak_free(humaneval):
    rows, recs = humaneval
    assert len(rows) == 164 and len(recs) == 160
    dropped = {r["task_id"] for r in rows} - {r["task_id"] for r in recs}
    assert dropped == {"HumanEval/32", "HumanEval/34", "HumanEval/38", "HumanEval/50"}
    degenerate = 0
    for r in recs:
        assert len(r["public_tests"]) == 1 and r["private_tests"]
        pub = r["public_tests"][0]
        node = ast.parse(pub).body
        assert len(node) == 1 and isinstance(node[0], ast.Assert) and r["entry_point"] in pub
        degenerate += public_rank(pub, r["entry_point"])[0] == 2
        assert pub not in r["private_tests"] and len(set(r["private_tests"])) == len(r["private_tests"])
        for t in r["private_tests"]:
            ast.parse(t)
            assert "candidate" not in t and t not in r["prompt"][0]["content"]
        compile(r["setup_code"], "<setup>", "exec")
    assert degenerate == 0  # every problem has a substantive public test at the pinned file
    he33 = next(r for r in recs if r["task_id"] == "HumanEval/33")
    assert len(he33["private_tests"]) + 1 == 4 and "sort_third(" in he33["public_tests"][0] and "== tuple(sort_third" not in "".join(he33["private_tests"])


def test_reference_solutions_pass_every_split_test(humaneval):
    """If the reference fails a test we produced, the split is wrong, not the model."""
    rows, recs = humaneval
    by_id = {row["task_id"]: row for row in rows}
    ev = SubprocessEvaluator(timeout_s=20.0)
    failures = []
    for r in recs:
        row = by_id[r["task_id"]]
        code = r["setup_code"] + "\n" + row["prompt"] + row["canonical_solution"]
        res = ev.evaluate(code, r["public_tests"] + r["private_tests"])
        if res.rate != 1.0:
            failures.append((r["task_id"], res.status, res.failures[:2]))
    assert not failures, failures
