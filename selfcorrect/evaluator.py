"""Code evaluator contract and a best-effort subprocess implementation.

Contract (``CodeEvaluator.evaluate``)
-------------------------------------
Input
    code:   candidate Python source, or ``None`` when no complete code block could be extracted.
    tests:  list of Python statements (typically ``assert ...``) executed one by one, in the namespace
            produced by running ``code``. Each test is isolated (one failing test does not stop the others).
    feedback_max_chars: truncation limit for the feedback string (only used when ``want_feedback``).
Output (``EvalResult``)
    passed / total   number of passing tests / number of tests.
    status           one of ``STATUSES``. ``infra_error`` means the evaluator itself failed; the sample
                     must NOT be scored (the trainer treats its reward as NaN and gives it zero advantage).
                     Every other status is attributable to the model and yields ``rate`` in [0, 1].
    feedback         human-readable summary of failing tests (empty unless requested).

SECURITY NOTE: ``SubprocessEvaluator`` runs the tests in the *same interpreter* as the candidate code. A
malicious or reward-hacking candidate can therefore tamper with the checker. It uses a per-run nonce so
that merely printing a fake result line does not work, but it is NOT a security boundary. For real
training run it inside a container/VM with no network, a non-privileged user, CPU/memory/pid limits and a
read-only filesystem. Resource limits via ``resource`` are applied only on POSIX.
"""

from __future__ import annotations

import json
import math
import os
import re
import secrets
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from typing import Protocol, Sequence

STATUSES = ("ok", "syntax_error", "load_error", "timeout", "no_code", "truncated", "infra_error")


@dataclass
class EvalResult:
    passed: int
    total: int
    status: str
    feedback: str = ""
    failures: list[str] = field(default_factory=list)

    @property
    def rate(self) -> float:
        """Pass fraction in [0, 1]; NaN for infra errors or when there are no tests."""
        if self.status == "infra_error" or self.total <= 0:
            return math.nan
        return self.passed / self.total


class CodeEvaluator(Protocol):
    def evaluate(
        self,
        code: str | None,
        tests: Sequence[str],
        *,
        want_feedback: bool = False,
        feedback_max_chars: int = 600,
    ) -> EvalResult: ...


_FENCE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_code(text: str) -> str | None:
    """Return the LAST complete fenced code block, or None.

    An unterminated fence (typical for a truncated generation) is deliberately NOT accepted.
    """
    blocks = _FENCE.findall(text)
    if not blocks:
        return None
    code = blocks[-1].strip("\n")
    return code if code.strip() else None


_RUNNER = r"""
import json, sys, ast
payload = json.loads(sys.stdin.read())
_nonce = payload["nonce"]; _code = payload["code"]; _tests = payload["tests"]; _detail = payload.get("detail", False)
del payload
out = {"status": "ok", "results": []}
ns = {"__name__": "__candidate__"}

def _explain(test):
    # For `assert A == B` report the actual value of A (real execution, never model-generated).
    try:
        node = ast.parse(test).body[0]
        c = node.test
        if isinstance(node, ast.Assert) and isinstance(c, ast.Compare) and len(c.ops) == 1 and isinstance(c.ops[0], ast.Eq):
            left = eval(compile(ast.Expression(c.left), "<l>", "eval"), ns)
            right = eval(compile(ast.Expression(c.comparators[0]), "<r>", "eval"), ns)
            return "got %s, expected %s" % (repr(left)[:100], repr(right)[:100])
    except BaseException as e:
        return "evaluating the call raised %s: %s" % (type(e).__name__, str(e)[:100])
    return ""

try:
    exec(compile(_code, "<candidate>", "exec"), ns)
except SyntaxError as e:
    out["status"] = "syntax_error"; out["error"] = "SyntaxError: %s (line %s)" % (e.msg, e.lineno)
except BaseException as e:
    out["status"] = "load_error"; out["error"] = "%s: %s" % (type(e).__name__, str(e)[:200])
else:
    for t in _tests:
        try:
            exec(compile(t, "<test>", "exec"), ns)
            out["results"].append([True, ""])
        except BaseException as e:
            msg = "%s: %s" % (type(e).__name__, str(e)[:200])
            if _detail and isinstance(e, AssertionError):
                msg = "AssertionError: " + _explain(t)
            out["results"].append([False, msg])
sys.stdout.flush()
sys.__stdout__.write("\n@@RESULT:" + _nonce + "@@" + json.dumps(out) + "\n")
sys.__stdout__.flush()
"""


def _posix_limits(cpu_seconds: int, mem_bytes: int):
    def apply():  # pragma: no cover - POSIX only
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))

    return apply


class SubprocessEvaluator:
    """Runs candidate + tests in a fresh ``python -I`` subprocess with a wall-clock timeout.

    NOT a security boundary (see module docstring); use ``DockerEvaluator`` (selfcorrect/sandbox.py) for real isolation.
    Subclasses only need to implement ``_execute``.
    """

    def __init__(self, timeout_s: float = 5.0, memory_mb: int = 1024, max_output_chars: int = 20000):
        self.timeout_s = timeout_s
        self.memory_mb = memory_mb
        self.max_output_chars = max_output_chars

    # -- execution backend -------------------------------------------------------------------------------
    def _execute(self, payload: str) -> tuple[str, int | None, float]:
        """Run the runner with ``payload`` on stdin. Returns (stdout, returncode, elapsed_s).
        Raises subprocess.TimeoutExpired on wall-clock timeout; any other exception means an infrastructure failure."""
        kwargs: dict = {}
        if os.name == "posix":  # pragma: no cover
            kwargs["preexec_fn"] = _posix_limits(int(self.timeout_s) + 1, self.memory_mb * 1024 * 1024)
        env = {k: v for k, v in os.environ.items() if k in ("PATH", "SYSTEMROOT", "TEMP", "TMP", "LANG")}
        env["PYTHONIOENCODING"] = "utf-8"
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory() as cwd:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", _RUNNER], input=payload, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=self.timeout_s, cwd=cwd, env=env, **kwargs)
        return proc.stdout, proc.returncode, time.monotonic() - t0

    # -- common logic ------------------------------------------------------------------------------------
    def evaluate(
        self,
        code: str | None,
        tests: Sequence[str],
        *,
        want_feedback: bool = False,
        feedback_max_chars: int = 600,
    ) -> EvalResult:
        tests = list(tests)
        if not tests:
            return EvalResult(0, 0, "infra_error", "no tests were supplied")
        if code is None:
            fb = "No complete ```python code block was found in your answer." if want_feedback else ""
            return EvalResult(0, len(tests), "no_code", fb)

        nonce = secrets.token_hex(16)
        payload = json.dumps({"nonce": nonce, "code": code, "tests": tests, "detail": bool(want_feedback)})
        try:
            stdout, returncode, elapsed = self._execute(payload)
        except subprocess.TimeoutExpired:
            fb = f"Execution exceeded the {self.timeout_s:.0f}s time limit." if want_feedback else ""
            return EvalResult(0, len(tests), "timeout", fb)
        except Exception as exc:  # evaluator failure, not the model's fault
            return EvalResult(0, len(tests), "infra_error", f"{type(exc).__name__}: {exc}")

        marker = "@@RESULT:" + nonce + "@@"
        stdout = stdout[-self.max_output_chars :]
        idx = stdout.rfind(marker)
        if idx < 0:
            if elapsed >= self.timeout_s - 0.05 and returncode in (137, -9, None):
                fb = f"Execution exceeded the {self.timeout_s:.0f}s time limit." if want_feedback else ""
                return EvalResult(0, len(tests), "timeout", fb)
            # The child died without reporting (sys.exit, os._exit, OOM kill, segfault, ...): attributable to the code.
            fb = "The program terminated abnormally before the tests finished." if want_feedback else ""
            return EvalResult(0, len(tests), "load_error", fb)
        try:
            out = json.loads(stdout[idx + len(marker) :].strip().splitlines()[0])
        except Exception as exc:
            return EvalResult(0, len(tests), "infra_error", f"unparseable result: {exc}")

        status = out["status"]
        if status != "ok":
            fb = out.get("error", status) if want_feedback else ""
            return EvalResult(0, len(tests), status, fb[:feedback_max_chars])
        results = out["results"]
        passed = sum(1 for ok, _ in results if ok)
        failures = [f"{t.strip()}  ->  {msg}" for t, (ok, msg) in zip(tests, results) if not ok]
        fb = ""
        if want_feedback:
            fb = f"{passed}/{len(tests)} public tests passed."
            if failures:
                fb += " Failing tests:\n" + "\n".join(failures)
            fb = fb[:feedback_max_chars]
        return EvalResult(passed, len(tests), "ok", fb, failures)
