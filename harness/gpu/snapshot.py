"""Keeps a warm session (``harness.gpu.warm``) where the machine allows it, with NVIDIA's ``cuda-checkpoint`` and with
CRIU and its CUDA plugin:

- ``suspend`` moves the GPU state of a process to host memory, which frees its GPU memory, and ``resume`` moves it
  back (``cuda-checkpoint --toggle``). Another GPU run then has the whole GPU, and the session stays warm.
- ``dump`` writes a running process, its GPU state with it, to a folder (``criu dump --leave-running``), and
  ``restore`` starts it again from there. A session that ended starts from that state in place of a cold load.

Each needs root and its tools on the path (``available``), and says whether it worked. Where it cannot, or fails, the
session ends and the next script starts a new one.
"""

import os
import shutil
import subprocess
import time
from pathlib import Path

from harness.gpu.processes import state_of

SECONDS = 600  # for one call of a tool


def available(*tools: str) -> bool:
    return os.geteuid() == 0 and all(shutil.which(tool) for tool in tools)


def call(command: list[str]) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=SECONDS)
    except (OSError, subprocess.SubprocessError):
        return None


def cuda_state(pid: int) -> str | None:
    """"running", "locked" or "checkpointed", or None for a process without a CUDA setup."""
    done = call(["cuda-checkpoint", "--get-state", "--pid", str(pid)])
    return done.stdout.strip() if done and done.returncode == 0 else None


def toggle(pid: int, wanted: str) -> bool:
    if not available("cuda-checkpoint") or cuda_state(pid) is None:
        return False
    if cuda_state(pid) != wanted:
        call(["cuda-checkpoint", "--toggle", "--pid", str(pid)])
    return cuda_state(pid) == wanted


def suspend(pid: int) -> bool:
    return toggle(pid, "checkpointed")


def resume(pid: int) -> bool:
    return toggle(pid, "running")


def dump(pid: int, folder: Path) -> bool:
    """Writes the process ``pid`` and its children to ``folder``. They go on running."""
    if not available("criu", "cuda-checkpoint"):
        return False
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    done = call(["criu", "dump", "--tree", str(pid), "--images-dir", str(folder), "--leave-running",
                 "--log-file", "dump.log", "-v2"])
    return bool(done) and done.returncode == 0


def restore(folder: Path) -> int | None:
    """Starts the processes written to ``folder`` again, with their own process ids. Returns the id of the first."""
    if not available("criu", "cuda-checkpoint") or not (folder / "dump.log").exists():
        return None
    pidfile = folder / "restored.pid"
    pidfile.unlink(missing_ok=True)
    done = call(["criu", "restore", "--images-dir", str(folder), "--restore-detached", "--pidfile", str(pidfile),
                 "--log-file", "restore.log", "-v2"])
    return int(pidfile.read_text()) if done and done.returncode == 0 and pidfile.exists() else None


class Restored:
    """A process that ``restore`` started, which is not a child of this one, with what ``WarmSession`` asks of a
    ``subprocess.Popen``."""

    def __init__(self, pid: int):
        self.pid, self.returncode = pid, None

    def poll(self) -> int | None:
        if state_of(self.pid) in ("Z", "X"):
            self.returncode = -9 if self.returncode is None else self.returncode
        return self.returncode

    def wait(self) -> int:
        """Waits until the process has ended, which shows in /proc: it is no child of this process."""
        while self.poll() is None:
            time.sleep(0.05)
        return self.returncode
