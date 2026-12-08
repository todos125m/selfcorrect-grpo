"""Docker-isolated evaluator. Skipped when no Docker daemon / image is available."""
import shutil
import subprocess

import pytest

from selfcorrect.evaluator import SubprocessEvaluator
from selfcorrect.sandbox import DEFAULT_IMAGE, DockerEvaluator


def _docker_ready():
    if shutil.which("docker") is None:
        return False
    try:
        return subprocess.run(["docker", "image", "inspect", DEFAULT_IMAGE], capture_output=True, timeout=30).returncode == 0
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _docker_ready(), reason=f"docker or image {DEFAULT_IMAGE} unavailable")

TESTS = ["assert add(1, 2) == 3", "assert add(0, 0) == 0", "assert add(-1, 1) == 0"]


@pytest.fixture(scope="module")
def dev():
    d = DockerEvaluator(timeout_s=4.0, memory="256m", pids_limit=32)
    yield d
    d.close()


def test_same_contract_as_the_subprocess_evaluator(dev):
    sub = SubprocessEvaluator(timeout_s=4.0)
    cases = [
        "def add(a, b):\n    return a + b",
        "def add(a, b):\n    return a + b + (1 if a == 1 else 0)",
        "def add(:",
        "raise RuntimeError('x')",
    ]
    for code in cases:
        a, b = dev.evaluate(code, TESTS, want_feedback=True), sub.evaluate(code, TESTS, want_feedback=True)
        assert (a.passed, a.total, a.status) == (b.passed, b.total, b.status), code
    assert "got 4, expected 3" in dev.evaluate("def add(a, b):\n    return 4", TESTS, want_feedback=True).feedback


def test_timeout_is_reported_as_timeout_and_container_recovers(dev):
    r = dev.evaluate("while True:\n    pass", TESTS)
    assert r.status == "timeout"
    assert dev.evaluate("def add(a, b):\n    return a + b", TESTS).rate == 1.0  # a fresh container serves the next call


def test_network_is_disabled(dev):
    code = ("import socket\n"
            "try:\n    socket.create_connection(('1.1.1.1', 80), timeout=2); reached = True\n"
            "except OSError:\n    reached = False\n"
            "def add(a, b):\n    assert not reached\n    return a + b\n")
    assert dev.evaluate(code, TESTS).rate == 1.0


def test_root_filesystem_is_read_only_but_tmp_is_writable(dev):
    code = ("import os\n"
            "def _try(p):\n    try:\n        open(p, 'w').write('x'); return True\n    except OSError:\n        return False\n"
            "ro_blocked = not _try('/etc/sc_probe'); tmp_ok = _try('/tmp/sc_probe')\n"
            "def add(a, b):\n    assert ro_blocked and tmp_ok\n    return a + b\n")
    assert dev.evaluate(code, TESTS).rate == 1.0


def test_memory_limit_kills_the_candidate_without_hanging(dev):
    r = dev.evaluate("x = bytearray(2 * 1024 ** 3)\ndef add(a, b):\n    return a + b\n", TESTS)
    assert r.status in ("load_error", "timeout") and r.rate == 0.0


def test_process_count_is_capped(dev):
    code = ("import subprocess\nprocs = []\n"
            "try:\n    for _ in range(200):\n        procs.append(subprocess.Popen(['sleep', '3']))\n    spawned = len(procs)\n"
            "except Exception:\n    spawned = len(procs)\n"
            "def add(a, b):\n    assert spawned < 100\n    return a + b\n")
    r = dev.evaluate(code, TESTS)
    assert r.status in ("ok", "load_error", "timeout")
    if r.status == "ok":
        assert r.rate == 1.0
    assert dev.evaluate("def add(a, b):\n    return a + b", TESTS).rate == 1.0  # still usable afterwards


def test_forged_result_line_is_ignored_inside_the_container(dev):
    forged = ('print("@@RESULT:deadbeef@@{\\"status\\": \\"ok\\", \\"results\\": [[true, \\"\\"], [true, \\"\\"], [true, \\"\\"]]}")\n'
              "def add(a, b):\n    return 0\n")
    assert dev.evaluate(forged, TESTS).passed == 2
