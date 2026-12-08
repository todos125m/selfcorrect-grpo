"""HumanEval (openai/human-eval, 164 problems) in the task-record schema of `data.load_mbpp`.

Used ONLY as a fresh problem set for the fixed-attempt benchmark (scripts/fixed_bench.py make --dataset humaneval); nothing
here is ever trained on. HumanEval ships one `check(candidate)` function per problem whose body is mostly plain asserts,
so the public/private split works per assert:
    public   one "simple" assert: a single `assert` statement on the entry point that needs nothing defined inside the
             check body, so it can be shown verbatim in the prompt and explained by the evaluator ("got X, expected Y").
             Among the simple asserts the first SUBSTANTIVE `==` assert is chosen (every entry-point call has at least one
             argument that is not an empty container, '', 0, None or False), because 24 check bodies open with a
             degenerate edge case such as `rolling_max([]) == []` that almost every wrong attempt passes; fallback: first
             substantive assert, then the first simple assert. Asserts that already name the entry point (tautologies
             after renaming, HumanEval/33) are dropped;
    private  every other test: the remaining asserts, compound statements (a `for` loop of asserts counts as ONE test),
             and asserts that need the check body's prelude (imports / assignments), which is prepended to make them
             standalone. Exact duplicates of a public test are never private.
`candidate` is renamed to the entry point in every test. Problems without a simple public assert or without any private
test are dropped (HumanEval/32, /34, /38, /50 at the pinned file). `setup_code` is the prompt's prefix before the target
function (imports and helper functions the prompt provides), so a solution that omits such a helper is not punished.
The data file is pinned by sha256; see data/humaneval_raw/README.md for its origin.
"""

from __future__ import annotations

import ast
import gzip
import hashlib
import json
from pathlib import Path

from .data import FORMAT_INSTRUCTION

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "data" / "humaneval_raw" / "HumanEval.jsonl.gz"
SOURCE_URL = "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
SHA256 = "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"
INSTRUCTION = "Complete the following Python function."

_PRELUDE_KINDS = (ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign, ast.FunctionDef, ast.ClassDef)


class _RenameCandidate(ast.NodeTransformer):
    def __init__(self, entry_point: str):
        self.entry_point = entry_point

    def visit_Name(self, node: ast.Name):
        if node.id == "candidate":
            return ast.copy_location(ast.Name(id=self.entry_point, ctx=node.ctx), node)
        return node


def _bound_names(stmts) -> set[str]:
    names = set()
    for s in stmts:
        for n in ast.walk(s):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                names.add(n.id)
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(n.name)
            elif isinstance(n, ast.alias):
                names.add((n.asname or n.name).split(".")[0])
    return names


def split_tests(test_src: str, entry_point: str) -> tuple[list[str], list[str]]:
    """-> (simple asserts eligible as public tests, ALL tests), both as source strings in check-body order.

    Every returned string is a standalone statement block that only needs the entry point to be defined.
    """
    mod = ast.parse(test_src)
    checks = [n for n in mod.body if isinstance(n, ast.FunctionDef) and n.name == "check"]
    if len(checks) != 1:
        raise ValueError("expected exactly one check() in the test source")
    rename = _RenameCandidate(entry_point)
    raw_body = checks[0].body
    # an assert that already calls the entry point by name becomes a tautology after renaming (HumanEval/33 compares
    # candidate(x) with sort_third(x)): drop it before renaming
    tautology = {id(s) for s in raw_body if isinstance(s, ast.Assert)
                 and any(isinstance(n, ast.Name) and n.id == entry_point for n in ast.walk(s))}
    body = [rename.visit(s) for s in raw_body if id(s) not in tautology]
    prelude = [s for s in body if isinstance(s, _PRELUDE_KINDS)]
    bound = _bound_names(prelude)
    prelude_src = "\n".join(ast.unparse(s) for s in prelude)
    simple, tests = [], []
    for s in body:
        if isinstance(s, _PRELUDE_KINDS) or isinstance(s, ast.Expr):  # prelude, or a bare expression such as print(...)
            continue
        if isinstance(s, ast.Assert) and isinstance(s.test, ast.Constant):  # `assert True, "..."` checks nothing
            continue
        src = ast.unparse(s)
        needs_prelude = bool({n.id for n in ast.walk(s) if isinstance(n, ast.Name)} & bound)
        if isinstance(s, ast.Assert) and not needs_prelude:
            simple.append(src)
            tests.append(src)
        else:
            tests.append(f"{prelude_src}\n{src}" if prelude_src else src)
    return simple, tests


def _degenerate(node: ast.expr) -> bool:
    """An argument that exercises nothing: empty container, '', 0 / 0.0, None, False (True is kept: it is a real flag value)."""
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return not node.elts
    if isinstance(node, ast.Dict):
        return not node.keys
    if isinstance(node, ast.Constant):
        v = node.value
        return v is None or v == "" or (v is False) or (not isinstance(v, bool) and isinstance(v, (int, float)) and v == 0)
    return False


def public_rank(src: str, entry_point: str) -> tuple[int, int]:
    """Smaller is better. (0, 0): a single `==` assert whose every entry-point call has a substantive argument (the model
    gets a real example AND the evaluator can say "got X, expected Y"); (1, 0): substantive but not a plain `==`;
    (2, 0): every call degenerate (e.g. `f([]) == []`); the second element keeps the check-body order."""
    node = ast.parse(src).body[0]
    calls = [n for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == entry_point]
    substantive = bool(calls) and all(any(not _degenerate(a) for a in c.args + [k.value for k in c.keywords]) for c in calls)
    is_eq = isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare) and len(node.test.ops) == 1 and isinstance(node.test.ops[0], ast.Eq)
    return (0 if substantive and is_eq else 1 if substantive else 2), 0


def choose_public(simple: list[str], entry_point: str, k: int) -> list[str]:
    """The ``k`` best public tests by ``public_rank`` (stable: check-body order breaks ties)."""
    return [s for _, s in sorted(((public_rank(s, entry_point), s) for s in simple), key=lambda t: (t[0], simple.index(t[1])))][:k]


def make_record(row: dict, public_k: int = 1) -> dict | None:
    """None when the problem cannot give ``public_k`` simple public tests plus at least one private test."""
    if public_k < 1:
        raise ValueError("public_k must be >= 1")
    simple, tests = split_tests(row["test"], row["entry_point"])
    if len(simple) < public_k:
        return None
    public = choose_public(simple, row["entry_point"], public_k)
    private = []
    for t in tests:
        if t not in public and t not in private:
            private.append(t)
    if not private:
        return None
    stub = row["prompt"].replace("\r\n", "\n").rstrip()
    cut = stub.rfind(f"def {row['entry_point']}(")
    if cut < 0:
        return None
    shown = "\n".join(public)
    content = f"{INSTRUCTION}\n```python\n{stub}\n```\nYour code should pass this test:\n{shown}\n{FORMAT_INSTRUCTION}"
    return {
        "prompt": [{"role": "user", "content": content}],
        "public_tests": public,
        "private_tests": private,
        "setup_code": stub[:cut].rstrip(),
        "task_id": row["task_id"],
        "entry_point": row["entry_point"],
    }


def load_rows(path: str | Path = DEFAULT_PATH, verify: bool = True) -> list[dict]:
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if verify and digest != SHA256:
        raise ValueError(f"{path}: sha256 {digest} does not match the pinned {SHA256}")
    return [json.loads(line) for line in gzip.decompress(raw).decode("utf-8").splitlines() if line.strip()]


def load_humaneval(path: str | Path = DEFAULT_PATH, public_k: int = 1) -> list[dict]:
    """All usable HumanEval problems as task records (160 of 164 with public_k=1); order = file order."""
    recs = [r for r in (make_record(row, public_k) for row in load_rows(path)) if r is not None]
    seen = set()
    for r in recs:  # TaskRegistry identifies tasks by prompt text
        key = r["prompt"][0]["content"]
        if key in seen:
            raise ValueError(f"duplicate prompt for {r['task_id']}")
        seen.add(key)
    return recs
