"""Controlled single-site AST mutations of a known-correct solution (used to manufacture 'initial attempts').

A mutant is only a *candidate*: ``scripts/gen_sft_data.py`` executes it and keeps it only if it fails a feedback test
in an informative way (see ``LOW_VALUE_ERRORS``). Mutants are shown to the model together with their real execution
feedback; the correction target is the unmutated reference, so the supervised edit is minimal and verified.
"""

from __future__ import annotations

import ast
import random
from dataclasses import dataclass

_BINOP = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Add, ast.FloorDiv: ast.Mult, ast.Mod: ast.FloorDiv}
_CMP = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}
_BOOL = {ast.And: ast.Or, ast.Or: ast.And}

# error classes that a real model would almost never make / that make feedback trivially uninformative
LOW_VALUE_ERRORS = ("NameError", "SyntaxError", "ImportError", "ModuleNotFoundError", "IndentationError")


def informative_failure(result) -> bool:
    """Feedback-test failure that is real, informative and not one of the cheap/synthetic-looking error classes."""
    if result.status in ("infra_error", "timeout", "no_code", "truncated") or result.rate >= 1.0:
        return False
    text = (result.feedback or "") + " ".join(result.failures)
    return not any(e in text for e in LOW_VALUE_ERRORS)


@dataclass
class Mutant:
    code: str
    op: str
    lineno: int
    desc: str


def normalize(code: str) -> str:
    """Canonical formatting (tabs/CRLF removed, comments dropped) so initial and corrected code differ only semantically."""
    return ast.unparse(ast.parse(code.replace("\r\n", "\n").replace("\r", "\n")))


class _Mutator(ast.NodeTransformer):
    def __init__(self, target: int | None):
        self.target, self.i, self.sites, self.applied = target, -1, [], None

    def _hit(self, node, op: str, desc: str) -> bool:
        self.i += 1
        self.sites.append((op, getattr(node, "lineno", 0), desc))
        if self.i == self.target:
            self.applied = (op, getattr(node, "lineno", 0), desc)
            return True
        return False

    def visit_BinOp(self, node):
        self.generic_visit(node)
        new = _BINOP.get(type(node.op))
        if new and self._hit(node, "binop", f"{type(node.op).__name__}->{new.__name__}"):
            node.op = new()
        return node

    def visit_Compare(self, node):
        self.generic_visit(node)
        new = _CMP.get(type(node.ops[0]))
        if new and self._hit(node, "compare", f"{type(node.ops[0]).__name__}->{new.__name__}"):
            node.ops[0] = new()
        return node

    def visit_BoolOp(self, node):
        self.generic_visit(node)
        new = _BOOL.get(type(node.op))
        if new and self._hit(node, "boolop", f"{type(node.op).__name__}->{new.__name__}"):
            node.op = new()
        return node

    def visit_Constant(self, node):
        if isinstance(node.value, int) and not isinstance(node.value, bool):
            if self._hit(node, "const", f"{node.value}->{node.value + 1}"):
                return ast.copy_location(ast.Constant(node.value + 1), node)
        return node


def count_sites(code: str) -> int:
    m = _Mutator(None)
    m.visit(ast.parse(code))
    return len(m.sites)


def make_mutant(code: str, site: int) -> Mutant | None:
    tree = ast.parse(code)
    m = _Mutator(site)
    tree = m.visit(tree)
    if m.applied is None:
        return None
    ast.fix_missing_locations(tree)
    op, lineno, desc = m.applied
    return Mutant(ast.unparse(tree), op, lineno, desc)


def candidate_mutants(reference: str, limit: int, seed: int) -> list[Mutant]:
    """Up to ``limit`` distinct mutants (different from the reference and from each other), sampled with a fixed seed."""
    ref = normalize(reference)
    n = count_sites(ref)
    sites = list(range(n))
    random.Random(seed).shuffle(sites)
    out, seen = [], {ref}
    for s in sites:
        mu = make_mutant(ref, s)
        if mu is None or mu.code in seen:
            continue
        try:
            compile(mu.code, "<mutant>", "exec")
        except SyntaxError:
            continue
        seen.add(mu.code)
        out.append(mu)
        if len(out) >= limit:
            break
    return out
