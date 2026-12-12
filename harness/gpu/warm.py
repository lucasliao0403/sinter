"""The harness's side of a warm session (``harness.gpu.session``). It starts the session's process, sends it one
script at a time, and stops every process of the session between scripts, so that nothing of it runs while another
GPU run does. A script that runs too long, a process that ends and a CUDA setup that fails end the session; the next
script starts a new one.

A session's folder names the process of its harness (``new_folder``), so that a harness that starts ends the
sessions of a harness that was killed, which hold GPU memory (``end_abandoned``).

As root, the session runs as ``SCRATCH_USER``, in a network of its own where the machine allows one, as the code of
an arm does (``harness.gpu.arm``), and between scripts every process of that user is stopped. Without root, the
process group of the session is.

Where the machine has the tools of ``harness.gpu.snapshot``, another GPU run moves the session's GPU state to host
memory in place of ending it, and the first script of a session that ends well is followed by a snapshot of the
session, from which a session that ended starts again.
"""

import json
import os
import re
import select
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path

from harness.gpu import snapshot
from harness.gpu.arm import isolated, machine_root, offline
from harness.gpu.processes import ROUNDS, SCRATCH_USER, alive, end_running, naming, send, stop_all

LATE = "the script reached its time limit"  # why a session ends with a script that runs too long
FOLDER = re.compile(r"sinter-warm-(?P<harness>\d+)-.+")  # the name of a session's folder in the temporary folder


def new_folder() -> Path:
    """A new folder for a session of this process, in the temporary folder."""
    return Path(tempfile.mkdtemp(prefix=f"sinter-warm-{os.getpid()}-"))


def end_abandoned() -> None:
    """Ends the sessions whose harness has ended, and removes their folders. A session's processes are those of
    its user (``SCRATCH_USER`` as root) that work in its folder or whose variables name it."""
    user = SCRATCH_USER if machine_root() else os.getuid()
    for folder in Path(tempfile.gettempdir()).glob("sinter-warm-*"):
        if (match := FOLDER.fullmatch(folder.name)) and not alive(int(match["harness"])):
            for _ in range(ROUNDS):
                if not (left := naming(user, folder)):
                    break
                send(left, signal.SIGKILL)
                time.sleep(0.01)
            shutil.rmtree(folder, ignore_errors=True)


class WarmSession:
    def __init__(self, folder: Path, interpreter: str, target: str, option: str, env: dict[str, str]):
        """``folder`` holds the session's files: ``runs/``, under which each script gets its output folder,
        its FIFOs and its log. ``env`` holds the variables of the process, ``PYTHONPATH`` with the harness among
        them."""
        self.folder, self.interpreter, self.target, self.option, self.env = folder, interpreter, target, option, env
        self.runs = folder / "runs"
        self.root = machine_root()
        self.process: subprocess.Popen | None = None
        self.stopped: set[int] = set()  # the processes of the session, stopped between scripts
        self.files: list[int] = []
        self.suspended = False  # its GPU state is in host memory
        self.paused = False  # every process of the session is stopped, and in ``stopped``
        # The processes in the snapshot, stopped as they were then, or None without a snapshot. Without root none are
        # listed: the process group of the session is stopped.
        self.saved: set[int] | None = None

    def alive(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def start(self) -> bool:
        """Starts the session's process: from the snapshot when there is one, which it says, and else anew."""
        self.runs.mkdir(parents=True, exist_ok=True)
        fifos = [self.folder / "requests", self.folder / "replies"]
        for path in fifos:
            path.unlink(missing_ok=True)
            os.mkfifo(path, 0o600)
            if self.root:
                os.chown(path, SCRATCH_USER, SCRATCH_USER)
        # Open for reading and writing, so that neither end waits for the other to open.
        self.files = [os.open(path, os.O_RDWR) for path in fifos]
        self.pending = b""
        if self.saved is not None and (pid := snapshot.restore(self.folder / "snapshot")):
            self.process, self.stopped = snapshot.Restored(pid), set(self.saved)
            return True
        command = [str(self.interpreter), "-m", "harness.gpu.session", "--target", self.target, "--option",
                   self.option, "--runs", str(self.runs), "--requests", str(fifos[0]), "--replies", str(fifos[1])]
        identity = {}
        if self.root:
            identity = {"user": SCRATCH_USER, "group": SCRATCH_USER, "extra_groups": []}
            if isolated(str(self.interpreter)):
                command = offline(command, str(self.interpreter))
        with open(self.folder / "session.log", "ab") as log:
            self.process = subprocess.Popen(command, cwd=self.folder, env=self.env, stdin=subprocess.DEVNULL,
                                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True, **identity)
        return False

    def run(self, request: dict, seconds: float) -> dict:
        """Runs one script (see ``harness.gpu.session``) for at most ``seconds``. The answer has its ``exit_code``,
        ``timed_out``, ``seconds``, ``new`` when the session started for it, ``restored`` when it started from its
        snapshot, ``dropped``: the held values that the script changed in place, and ``ended``: why the session
        ended with it, or None."""
        new, restored = not self.alive(), False
        if new:
            self.stop()
            restored = self.start()
        self.signal(signal.SIGCONT)
        self.paused = False
        if self.suspended or restored:
            self.suspended = False
            if not snapshot.resume(self.process.pid) and snapshot.cuda_state(self.process.pid) is not None:
                self.stop()  # its GPU state stays in host memory
                self.saved = None  # it starts anew, and its first script makes a new snapshot
                new, restored = True, self.start()
        start = time.monotonic()
        os.write(self.files[0], (json.dumps(request) + "\n").encode())
        answer, ended = self.answer(start + seconds)
        done = {"new": new, "restored": restored, "seconds": time.monotonic() - start,
                "timed_out": ended == LATE and self.alive(), "dropped": answer["dropped"] if answer else []}
        if answer is None:
            self.stop()
            return done | {"exit_code": self.process_code, "ended": ended}
        if not answer["healthy"]:
            self.stop()
            ended = "its CUDA setup failed"
        else:
            self.pause()
            if new and not restored:
                self.saved = self.stopped if snapshot.dump(self.process.pid, self.folder / "snapshot") else None
        return done | {"exit_code": answer["exit_code"], "ended": ended}

    def set_aside(self) -> None:
        """Frees the GPU memory of the session for another GPU run: it moves the session's GPU state to host memory
        where the machine allows it, and else ends the session."""
        if not self.alive() or self.suspended:
            return
        self.signal(signal.SIGCONT)
        self.paused = False
        self.suspended = snapshot.suspend(self.process.pid)
        self.pause() if self.suspended else self.stop()

    def answer(self, deadline: float) -> tuple[dict | None, str | None]:
        while b"\n" not in self.pending:
            left = deadline - time.monotonic()
            if left <= 0:
                return None, LATE
            ready, _, _ = select.select([self.files[1]], [], [], min(left, 1.0))
            if ready:
                self.pending += os.read(self.files[1], 65536)
            elif not self.alive():
                return None, "its process ended"
        line, _, self.pending = self.pending.partition(b"\n")
        try:
            return json.loads(line), None
        except ValueError:
            return None, f"it sent a reply that is not JSON: {line[:200]!r}"

    def signal(self, number: int) -> None:
        """Sends ``number`` to every process of the session."""
        if self.root:
            send(self.stopped, number)
        else:
            try:
                os.killpg(self.process.pid, number)
            except ProcessLookupError:
                pass

    def pause(self) -> None:
        """Stops every process of the session until the next script."""
        if self.root:
            self.stopped = stop_all(SCRATCH_USER)
        else:
            self.signal(signal.SIGSTOP)
        self.paused = True

    def stop(self) -> None:
        """Ends every process of the session. While it runs a script, that is every running process of the scripts'
        user, which holds the lock of the GPUs; while it waits, the processes it stopped."""
        self.process_code = None
        if self.process is not None:
            self.signal(signal.SIGKILL)
            if self.root and not self.paused:
                end_running(SCRATCH_USER)
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.process_code = self.process.wait()
            self.process = None
        self.stopped, self.suspended, self.paused = set(), False, False
        for file in self.files:
            os.close(file)
        self.files = []
