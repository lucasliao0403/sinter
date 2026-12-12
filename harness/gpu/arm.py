"""One arm of an evaluation: a worker process that runs one version of the inference code."""

import json
import os
import subprocess
import sys
import time
from enum import StrEnum
from functools import cache
from pathlib import Path

from harness.gpu.replies import ENDED, LATE, Replies

HARNESS_ROOT = Path(__file__).resolve().parent.parent.parent
SECRET_PREFIXES = ("AWS_", "MODAL_", "HF_", "BENCH_", "HARNESS_")  # never passed to the code under test
# As root, the user and group of the code under test: no account, and nothing else runs as it, so that every process
# that an evaluation leaves behind ends with it (``harness.gpu.evaluate``).
UNPRIVILEGED = 65532
UNPRIVILEGED_NAME = "arm"  # its name in the variables of its processes, which a library reads


CUDA_BIN = Path("/usr/local/cuda/bin")  # nvcc, cuobjdump and nvdisasm, where the image has the kernel tools


def machine_root() -> bool:
    """Whether this process is root with every user id of the machine, which the code under test then runs as a
    user of its own and is given its files. Root of a user namespace that maps one user, as in a warm session
    (``offline``), cannot give files to another user."""
    if os.geteuid() != 0:
        return False
    try:
        return Path("/proc/self/uid_map").read_text().split()[:3] == ["0", "0", "4294967295"]
    except OSError:
        return True


def cuda_home() -> Path:
    """The CUDA toolkit of the kernel tools: the ``cuda`` folder of a GPU Python that ``sinter setup`` made, or
    ``/usr/local/cuda`` of the image."""
    own = Path(sys.prefix) / "cuda"
    return own if own.is_dir() else CUDA_BIN.parent


def tool_env(home: Path) -> dict[str, str]:
    """Puts the CUDA tools and the commands of a virtual environment, such as ninja, on the path, and the compile
    caches of the kernel tools under ``home/.cache``, which ``harness.gpu.slots`` stores.

    Triton uses ``home/.triton`` and ``torch.utils.cpp_extension`` uses ``home/.cache/torch_extensions`` on their own.
    TorchInductor keeps its graphs and the Triton kernels that it compiles in ``TORCHINDUCTOR_CACHE_DIR``. The CuTe
    DSL, FlashAttention 4 and quack default to folders under the temporary folder, and FlashAttention 4 keeps its
    compiled kernels in memory only unless its cache is turned on.
    """
    cache, cuda = home / ".cache", cuda_home()
    path = os.environ.get("PATH", os.defpath) + (os.pathsep + str(cuda / "bin") if (cuda / "bin").is_dir() else "")
    if sys.prefix != sys.base_prefix:
        path = str(Path(sys.executable).parent) + os.pathsep + path
    return ({"CUDA_HOME": str(cuda)} if cuda != CUDA_BIN.parent else {}) | {
            "PATH": path, "TORCHINDUCTOR_CACHE_DIR": str(cache / "inductor"), "CUTE_DSL_CACHE_DIR": str(cache / "cute_dsl"),
            "FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED": "1",
            "FLASH_ATTENTION_CUTE_DSL_CACHE_DIR": str(cache / "flash_attn_cute"),
            "QUACK_CACHE_DIR": str(cache / "quack")}


# Exits with the first path that the user cannot read and enter.
CAN_READ = "import os, sys; sys.exit(next((p for p in sys.argv[1:] if not os.access(p, os.R_OK | os.X_OK)), None))"


# Sets up the loopback of a new network with a netlink RTM_NEWLINK request, then runs the command that follows.
LOOPBACK_UP = ("import os, socket, struct, sys; s = socket.socket(socket.AF_NETLINK, socket.SOCK_RAW); "
               "s.send(struct.pack('=IHHIIBBHiII', 32, 16, 5, 1, 0, 0, 0, 0, socket.if_nametoindex('lo'), 1, 1)); "
               "error = struct.unpack('=i', s.recv(4096)[16:20])[0]; "
               "sys.exit(f'loopback: {os.strerror(-error)}') if error else os.execv(sys.argv[1], sys.argv[1:])")


def offline(command: list[str], python: str = sys.executable) -> list[str]:
    """``command`` in a network of its own that has only the loopback. It runs as root of a user namespace that maps
    that root to the user that starts it, and gains no right outside the namespace. ``python`` sets up the loopback,
    so the user must be able to run it."""
    return ["unshare", "--user", "--map-root-user", "--net", python, "-I", "-c", LOOPBACK_UP, *command]


def confined(command: list[str], user: int, python: str = sys.executable) -> tuple[list[str], dict]:
    """For a harness that is root of the machine (``machine_root``): ``command`` in a network of its own where the
    machine allows one (``offline``, set up with ``python``), and the arguments of ``subprocess.Popen`` that run it as
    ``user``, with no other group."""
    identity = {"user": user, "group": user, "extra_groups": []}
    return (offline(command, python) if isolated(python) else command), identity


def public_env() -> dict[str, str]:
    """The variables of this process without the harness's secrets (``SECRET_PREFIXES``)."""
    return {key: value for key, value in os.environ.items() if not key.startswith(SECRET_PREFIXES)}


@cache
def isolated(python: str = sys.executable) -> bool:
    """Whether the user of the code under test can have a network of its own (``offline``), with ``python`` to set
    it up. Containers such as RunPod pods and Docker's default settings do not allow new user and network
    namespaces."""
    try:
        done = subprocess.run(offline([python, "-I", "-c", ""], python), cwd="/", capture_output=True,
                              env={"PATH": os.environ.get("PATH", os.defpath)},
                              timeout=60, user=UNPRIVILEGED, group=UNPRIVILEGED, extra_groups=[])
    except (OSError, subprocess.SubprocessError):
        return False
    return done.returncode == 0


def isolation_warning(python: str = sys.executable) -> str | None:
    """What the code under test, run with ``python``, can reach on this machine beyond what a full machine run as
    root allows, or None. The user of the code under test must be able to run ``python`` (``unreadable``)."""
    if not machine_root():
        return ("WARNING: the harness does not run as root, so the code under test runs as your user, with the "
                "network and the files that your user has. Run sinter as root (sudo) to run it as an unprivileged "
                "user without the network.")
    if not isolated(python):
        return ("WARNING: this machine does not allow new user and network namespaces, as in most containers. The "
                "code under test runs as an unprivileged user but keeps the network, and the sandbox of Claude Code "
                "may not confine the agent's shell. On Ubuntu 23.10 and later, sysctl "
                "kernel.apparmor_restrict_unprivileged_userns=0 allows them.")
    return None


def unreadable(paths: list[Path], python: str = sys.executable) -> str | None:
    """As root, the first of ``python`` and the existing ``paths`` that the user of the code under test cannot read.
    ``python`` runs the check as that user: the Python that runs the code under test. None when it reads them all,
    or when the harness does not run as root."""
    if not machine_root():
        return None
    existing = [str(path) for path in paths if Path(path).exists()]
    try:
        done = subprocess.run([python, "-I", "-c", CAN_READ, *existing], cwd="/", env={}, capture_output=True,
                              text=True, user=UNPRIVILEGED, group=UNPRIVILEGED, extra_groups=[])
    except PermissionError:
        return python
    return (done.stderr.strip() or python) if done.returncode else None


def unreadable_message(path: str) -> str:
    """Why a run cannot start when the user of the code under test cannot read ``path``, and the fix. A home folder
    on Ubuntu lets no other user through it."""
    closed = [str(folder) for folder in reversed(Path(path).absolute().parents) if not folder.stat().st_mode & 0o001]
    fix = f"Let every user through: chmod o+x {' '.join(closed)}" if closed else "Make it readable by every user"
    return (f"As root, the code under test runs as user {UNPRIVILEGED}, which cannot read {path}. {fix}, or run the "
            "harness as another user.")


class Status(StrEnum):
    """The status of an arm, as the result of a job holds it."""
    OK = "ok"  # its worker answers, or it ended during the single-step checks (``Arm.ended``)
    CRASH = "crash"  # its worker ended, or sent an error or a reply that is not JSON
    TIMEOUT = "timeout"  # its worker did not answer in time


class Arm:
    def __init__(self, name: str, target: str, code: Path, workdir: Path, option: str = "", home: Path | None = None,
                 placed: dict | None = None):
        """A worker of ``code``. An arm of a test gets the home folder of its fixed folder (``harness.gpu.place``),
        with its own compile caches; a scratch script gives its own ``home``, so that the caches last between its
        loads. ``placed``: the times of the code files in the fixed folder, which go with its compile cache."""
        self.name, self.error = name, None
        self.status = Status.OK  # a failed arm is stopped and stays failed
        self.ended = False  # the worker ended during the single-step checks, which fails no output
        self.placed = {} if placed is None else placed
        self.out = workdir / name
        (self.out / "home").mkdir(parents=True)
        self.home = home = home or self.out / "home"
        self.log_path = workdir / f"{name}.log"
        env = public_env() | {"PYTHONPATH": str(HARNESS_ROOT), "HOME": str(home), "TMPDIR": str(self.out / "home")}
        env |= tool_env(home)
        self.reply_fd, write_fd = os.pipe()
        command = [sys.executable, "-m", "harness.gpu.worker", "--target", target, "--option", option, "--code",
                   str(code), "--reply-fd", str(write_fd)]
        identity = {}
        if machine_root():  # as root, the code under test runs as a user that cannot read the evaluator's files
            for folder in (self.out, self.out / "home"):
                os.chown(folder, UNPRIVILEGED, UNPRIVILEGED)
            env |= {"USER": UNPRIVILEGED_NAME, "LOGNAME": UNPRIVILEGED_NAME}  # for getpass.getuser() and the like
            # and cannot reach the network, which the evaluator uses with the store's keys
            command, identity = confined(command, UNPRIVILEGED)
        with open(self.log_path, "wb") as log:
            self.process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, pass_fds=[write_fd], env=env,
                cwd=self.out, **identity)
        os.close(write_fd)
        self.replies = Replies(self.reply_fd)

    def request(self, message: dict, timeout: float) -> dict | None:
        """The worker's answer, or None when the arm has failed. A failed arm is stopped and stays failed."""
        if self.status != Status.OK:
            return None
        try:
            self.process.stdin.write(json.dumps(message).encode() + b"\n")
            self.process.stdin.flush()
        except (OSError, ValueError):  # ValueError: the arm was stopped
            return self.fail(Status.CRASH, "the process exited")
        answer, why = self.replies.next(time.monotonic() + timeout)
        if why == LATE:
            return self.fail(Status.TIMEOUT, f"no answer in {timeout:.0f} s")
        if why == ENDED:
            return self.fail(Status.CRASH, "the process exited")
        if why:
            return self.fail(Status.CRASH, why)
        if "error" in answer:
            return self.fail(Status.CRASH, answer["error"])
        return answer

    def fail(self, status: Status, error: str) -> None:
        self.status, self.error = status, error
        self.stop()
        return None

    def ended_in_checks(self) -> str | None:
        """After a single-step check: a crash or a timeout there ends the worker but fails no output, so the arm is
        ``ended`` and its status is OK again. Returns the failure, or None when the worker still runs."""
        if self.status == Status.OK:
            return None
        failure = f"{self.status} during the checks: {self.error}"
        self.status, self.error, self.ended = Status.OK, None, True
        return failure

    def stop(self) -> None:
        """Ends the worker and closes the pipes to it. A second call does nothing more."""
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        try:
            self.process.stdin.close()
        except OSError:  # a write that the worker never read
            pass
        if self.reply_fd is not None:
            os.close(self.reply_fd)
            self.reply_fd = None

    def log_size(self) -> int:
        return self.log_path.stat().st_size

    def log_tail(self) -> str:
        return self.log_path.read_bytes()[-4000:].decode(errors="replace")
