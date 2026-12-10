"""The fixed folders that the code under test runs from, so that a kernel that an earlier run compiled from the same
files is not compiled again.

``torch.utils.cpp_extension`` builds with ninja, and other kernel tools do too. A build names its source files, and
the build folder of ``load_inline``, by their absolute paths, and ninja builds again what a changed command or a newer
input feeds. So an arm and a scratch script run their code from a folder whose path is the same from one run to the
next, with the home folder of the compile caches next to it, and each file of the code keeps the time that it had when
its bytes came there (``place``): a file whose bytes changed gets a time later than every file of the caches, so ninja
builds again exactly what it feeds.

The times of the code go with a compile cache (``harness.gpu.evaluate``), so a cache restored in a fresh machine sets
the same times. Ninja also compares the time of an output with the one that its log holds, to the nanosecond, so a
cache keeps the exact time of each of its files too (``set_times``).
"""

import hashlib
import os
import shutil
import stat
import time
from pathlib import Path


def digest(path: Path) -> str | None:
    """The sha256 of a regular file, without following a link; None for anything else."""
    try:
        handle = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError:
        return None
    with os.fdopen(handle, "rb") as file:
        if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
            return None
        hashed = hashlib.sha256()
        while chunk := file.read(1 << 20):
            hashed.update(chunk)
        return hashed.hexdigest()


def code_times(folder: Path) -> dict[str, list]:
    """``[sha256, time in ns]`` of each regular file under ``folder``, by its path in it. Links are not followed."""
    found = {}
    for parent, _, names in os.walk(folder):
        for name in names:
            path = Path(parent) / name
            if (hashed := digest(path)) is not None:
                found[str(path.relative_to(folder))] = [hashed, path.lstat().st_mtime_ns]
    return found


def set_times(folder: Path, times: dict[str, int]) -> None:
    """Gives each regular file under ``folder`` that ``times`` names that time."""
    for name, ns in times.items():
        path = folder / name
        if path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(folder.resolve()):
            os.utime(path, ns=(ns, ns), follow_symlinks=False)


def latest(folder: Path) -> int:
    """The latest time in ns of a file under ``folder``, or 0."""
    return max((path.lstat().st_mtime_ns for path in folder.rglob("*")), default=0)


def place(source: Path, destination: Path, known: dict[str, list], after: int = 0) -> dict[str, list]:
    """Replaces ``destination`` with a copy of ``source``, links kept as links. A file whose path and bytes ``known``
    lists (``code_times``) gets the time listed there; every other file gets the current time, and at least ``after``
    plus 1 ns. Returns the ``code_times`` of the copy."""
    shutil.rmtree(destination, ignore_errors=True)
    shutil.copytree(source, destination, symlinks=True, copy_function=shutil.copy)
    now = max(time.time_ns(), after + 1)
    placed = {}
    for name, (hashed, _) in code_times(destination).items():
        ns = known[name][1] if known.get(name, [None])[0] == hashed else now
        os.utime(destination / name, ns=(ns, ns), follow_symlinks=False)
        placed[name] = [hashed, ns]
    return placed



def sync(source: Path, destination: Path, after: int = 0) -> Path:
    """``place`` with the times of the files that ``destination`` holds now, which keeps them from one run to the
    next. Returns ``destination``."""
    place(source, destination, code_times(destination) if destination.is_dir() else {}, after)
    return destination
