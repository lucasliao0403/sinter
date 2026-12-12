"""The processes of the agent's scripts. As root, a script runs as ``SCRATCH_USER``, a user that no other process
uses, so the harness finds every process that a script started, also one that left its process group, and stops,
continues or ends them by their user."""

import os
import signal
import time
from pathlib import Path
from typing import Callable

SCRATCH_USER = 65533  # no account: the code of an arm runs as another user, whose processes this user cannot reach
SCRATCH_NAME = "scratch"  # the name of SCRATCH_USER in the variables of its processes, which a library reads
ROUNDS = 100  # of signals, each after a short wait, while new processes of the user appear


def of_user(user: int) -> dict[int, str]:
    """Each process whose real user is ``user``, with its state ("R", "S", "T" for stopped, "Z" for ended, ...)."""
    found = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            fields = dict(line.split(":", 1) for line in Path(f"/proc/{entry}/status").read_text().splitlines()
                          if ":" in line)
        except OSError:  # it ended
            continue
        if int(fields["Uid"].split()[0]) == user:
            found[int(entry)] = fields["State"].split()[0]
    return found


def naming(user: int, folder: Path) -> set[int]:
    """The processes of ``user`` that work in ``folder`` or whose variables name it, as those that a process
    started there inherit."""
    found, name = set(), str(folder).encode()
    for pid in of_user(user):
        try:
            if Path(f"/proc/{pid}/cwd").readlink().is_relative_to(folder) or name in Path(
                    f"/proc/{pid}/environ").read_bytes():
                found.add(pid)
        except OSError:  # it ended
            pass
    return found


def state_of(pid: int) -> str:
    """The state of process ``pid`` ("R", "S", "T" for stopped, "Z" for ended, ...), "X" when it has none."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0]
    except OSError:
        return "X"


def alive(pid: int) -> bool:
    """Whether process ``pid`` runs or is stopped, and has not ended."""
    return state_of(pid) not in ("Z", "X")


def running(user: int) -> set[int]:
    """The processes of ``user`` that are neither stopped nor ended."""
    return {pid for pid, state in of_user(user).items() if state not in ("T", "t", "Z", "X")}


def send(pids, number: int) -> None:
    for pid in pids:
        try:
            os.kill(pid, number)
        except ProcessLookupError:
            pass


def send_while(find: Callable[[], set[int]], number: int) -> set[int]:
    """Sends ``number`` to the processes that ``find`` returns, and again after a short wait while it finds any, at
    most ``ROUNDS`` times, so that it reaches those that start meanwhile. Returns every process it sent it to."""
    sent = set()
    for _ in range(ROUNDS):
        if not (left := find()):
            break
        send(left, number)
        sent |= left
        time.sleep(0.01)
    return sent


def stop_all(user: int) -> set[int]:
    """Stops every running process of ``user``, also those that start while it does. Returns those it stopped."""
    return send_while(lambda: running(user), signal.SIGSTOP)


def end_all(user: int) -> None:
    """Ends every process of ``user``, also those that are stopped and those that start while it does."""
    send_while(lambda: {pid for pid, state in of_user(user).items() if state not in ("Z", "X")}, signal.SIGKILL)


def end_running(user: int) -> None:
    """Ends every running process of ``user``. A stopped process is left as it is: it belongs to a warm session
    (``harness.gpu.warm``) that waits for its next script."""
    send_while(lambda: running(user), signal.SIGKILL)
