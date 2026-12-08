"""Container-isolated evaluator: same contract as ``SubprocessEvaluator`` (selfcorrect/evaluator.py).

Isolation actually applied to the container that runs candidate code (``docker run`` flags):
    --network none                 no network at all
    --read-only + --tmpfs /tmp     immutable root filesystem; only a small tmpfs is writable
    --cap-drop ALL, --security-opt no-new-privileges, --user 65534:65534 (nobody)
    --memory / --memory-swap       hard RAM limit (swap disabled by setting it equal)
    --cpus, --pids-limit           CPU quota and process count (fork-bomb containment)
    per-execution `timeout -s KILL` inside the container + a host-side subprocess timeout
A single long-lived container is reused: ``docker run``/``docker exec`` per evaluation measured ~0.9 s each on Docker
Desktop, so a small supervisor process (SUPERVISOR below) runs inside the container and executes each evaluation in a
fresh child process GROUP that is SIGKILLed afterwards (stragglers included). Reuse still means state can leak through
/tmp or through children that escape the group (setsid), so the container is RECYCLED after a supervisor failure and
every ``recycle_every`` evaluations.

What this does NOT give you: protection from kernel/container-runtime escapes (containers share the host kernel;
Docker Desktop adds a WSL2 VM boundary on Windows) and no protection of the checker from the candidate: the tests still
run in the same interpreter as the candidate code inside the container (reward hacking by tampering with the
checker is still possible; it is just confined to the container). Use a separate checker process if that matters.
"""

from __future__ import annotations

import json
import queue
import secrets
import subprocess
import threading
import time

from .evaluator import _RUNNER, SubprocessEvaluator


SUPERVISOR = r"""
import json, os, signal, subprocess, sys, time
runner = json.loads(sys.stdin.readline())["runner"]
for line in sys.stdin:
    req = json.loads(line)
    t0 = time.monotonic(); timed = False
    path = "/tmp/out-%d.txt" % os.getpid()
    with open(path, "w") as fh:
        p = subprocess.Popen([sys.executable, "-I", "-c", runner], stdin=subprocess.PIPE, stdout=fh,
                             stderr=subprocess.DEVNULL, text=True, start_new_session=True, cwd="/tmp")
        try:
            p.communicate(req["payload"], timeout=req["timeout"])
        except subprocess.TimeoutExpired:
            timed = True
        finally:
            try:
                os.killpg(p.pid, signal.SIGKILL)   # also kills children that outlived the runner
            except ProcessLookupError:
                pass
            p.wait()
    with open(path, "rb") as fh:
        fh.seek(0, 2); size = fh.tell(); fh.seek(max(0, size - req["cap"]))
        out = fh.read().decode("utf-8", "replace")
    os.remove(path)
    sys.stdout.write(json.dumps({"stdout": out, "rc": p.returncode, "timed_out": timed, "elapsed": time.monotonic() - t0}) + "\n")
    sys.stdout.flush()
"""

DEFAULT_IMAGE = "mirror.gcr.io/library/python:3.11-slim"  # present locally on the dev machine; pin a digest for real runs


class DockerEvaluator(SubprocessEvaluator):
    def __init__(self, image: str = DEFAULT_IMAGE, timeout_s: float = 5.0, memory: str = "512m", cpus: str = "1",
                 pids_limit: int = 64, tmpfs_size: str = "32m", recycle_every: int = 300, docker: str = "docker",
                 max_output_chars: int = 20000):
        super().__init__(timeout_s=timeout_s, max_output_chars=max_output_chars)
        self.image, self.memory, self.cpus, self.pids_limit = image, memory, cpus, pids_limit
        self.tmpfs_size, self.recycle_every, self.docker = tmpfs_size, recycle_every, docker
        self._name: str | None = None
        self._count = 0
        self._lock = threading.Lock()
        self.n_recycles = 0
        self._proc = None

    # -- container lifecycle -------------------------------------------------------------------------------
    def _run_cli(self, *args: str, timeout: float = 60.0) -> subprocess.CompletedProcess:
        return subprocess.run([self.docker, *args], capture_output=True, text=True, timeout=timeout)

    def _start(self):
        name = f"sc-sandbox-{secrets.token_hex(4)}"
        proc = self._run_cli(
            "run", "-d", "--rm", "--name", name, "--network", "none", "--read-only",
            "--tmpfs", f"/tmp:rw,nosuid,size={self.tmpfs_size}", "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges", "--user", "65534:65534",
            "--memory", self.memory, "--memory-swap", self.memory, "--cpus", self.cpus,
            "--pids-limit", str(self.pids_limit), "-e", "PYTHONDONTWRITEBYTECODE=1", "-w", "/tmp",
            self.image, "sleep", "infinity")
        if proc.returncode != 0:
            raise RuntimeError(f"docker run failed: {proc.stderr.strip()[:300]}")
        self._name, self._count = name, 0

    def close(self):
        proc = getattr(self, "_proc", None)
        if proc is not None:
            try:
                proc.kill()
            except Exception:
                pass
            self._proc = None
        if self._name:
            try:
                self._run_cli("rm", "-f", self._name, timeout=30)
            finally:
                self._name = None

    def _recycle(self):
        self.close()
        self.n_recycles += 1

    def __del__(self):  # best effort
        try:
            self.close()
        except Exception:
            pass

    # -- execution ---------------------------------------------------------------------------------------
    def _open_session(self):
        self._ensure_container()
        self._proc = subprocess.Popen([self.docker, "exec", "-i", self._name, "python", "-u", "-c", SUPERVISOR],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                      text=True, encoding="utf-8", bufsize=1)
        self._lines: "queue.Queue[str | None]" = queue.Queue()

        def pump(stream, q):
            for line in stream:
                q.put(line)
            q.put(None)

        threading.Thread(target=pump, args=(self._proc.stdout, self._lines), daemon=True).start()
        self._proc.stdin.write(json.dumps({"runner": _RUNNER}) + "\n")
        self._proc.stdin.flush()

    def _ensure_container(self):
        if self._name is None or self._count >= self.recycle_every:
            if self._name is not None:
                self._recycle()
            self._start()

    def _recycle(self):
        proc = getattr(self, "_proc", None)
        if proc is not None:
            try:
                proc.kill()
            except Exception:
                pass
            self._proc = None
        self.close()
        self.n_recycles += 1

    def _request(self, payload: str):
        if (getattr(self, "_proc", None) is None or self._proc.poll() is not None or self._name is None
                or self._count >= self.recycle_every):
            if getattr(self, "_proc", None) is not None:
                self._recycle()
            self._open_session()
        self._count += 1
        self._proc.stdin.write(json.dumps({"payload": payload, "timeout": self.timeout_s, "cap": self.max_output_chars}) + "\n")
        self._proc.stdin.flush()
        try:
            line = self._lines.get(timeout=self.timeout_s + 30.0)
        except queue.Empty:
            raise subprocess.TimeoutExpired("supervisor", self.timeout_s + 30.0)
        if line is None:
            raise ConnectionError("supervisor session ended")
        return json.loads(line)

    def _execute(self, payload: str):
        with self._lock:
            last = None
            for attempt in range(2):  # a dead supervisor/container gets one clean retry
                try:
                    r = self._request(payload)
                    if r["timed_out"]:
                        return r["stdout"], 137, max(r["elapsed"], self.timeout_s)
                    return r["stdout"], r["rc"], r["elapsed"]
                except (subprocess.TimeoutExpired, ConnectionError, BrokenPipeError, OSError, ValueError) as exc:
                    # A candidate's timeout is reported by the supervisor through r["timed_out"]; an exception here is
                    # always infrastructure (silent supervisor, hung docker CLI) and must end as infra_error (NaN), never
                    # as a timeout score of 0 for whichever state happens to be running.
                    last = exc
                    try:
                        self._recycle()
                    except Exception as rexc:  # a hung `docker rm -f` must not escape as a candidate timeout either
                        last = rexc
            raise RuntimeError(f"sandbox unavailable: {type(last).__name__}: {last}")
