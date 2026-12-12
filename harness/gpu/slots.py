"""The fixed folders of the machine from which the arms of a job run their code, and the compile caches of the arms.

A compile cache holds the kernels that an arm compiled at load. With it, the next load of the same code compiles
less. A cache never holds anything from a hidden prompt: a job with ``stop`` packs its caches before its first
hidden case, and any other job writes a cache only when it runs no hidden case. Each arm runs its code from a fixed
folder of the machine, ``arms/<n>`` of its folder (``harness.machine``), the n-th arm of the job, with its home
folder next to it, and its code files keep their times from the cache (``harness.gpu.place``): a kernel tool that
names its sources by their paths, such as ``torch.utils.cpp_extension``, builds again only what changed. A job holds
the machine's lock of these folders while it runs (``locked``).
"""

import fcntl
import io
import json
import os
import shutil
import tarfile
from contextlib import contextmanager
from pathlib import Path

from harness import machine
from harness.gpu.arm import UNPRIVILEGED, Arm, machine_root
from harness.gpu.job import spent
from harness.gpu.place import latest, place, set_times

@contextmanager
def locked():
    """Holds the machine's lock of the fixed folders: one job at a time uses them."""
    lock = machine.data() / "arms.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with open(lock, "a") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        yield


# Where Triton and PyTorch keep compiled kernels, under the home folder of an arm. The cache of the CUDA driver in
# .nv is left out: it is about 200 MB, and a load is not faster with it.
CACHE_FOLDERS = (".triton", ".cache")
CACHE_LIMIT = 256 * 2**20  # a larger cache is not stored


def arm_at(name: str, code: str, index: int, job: dict, store, workdir: Path, packed: dict | None = None) -> Arm:
    """An arm that runs its code from the fixed folder ``index`` of the machine (``harness.gpu.place``), with its home
    folder next to it, which holds its compile cache. The cache is the one that this job packed for it, if any, and
    else the last stored one of the keys that the job reads; the times of the code files come with it."""
    slot = machine.data() / "arms" / str(index)
    shutil.rmtree(slot, ignore_errors=True)
    home = slot / "home"
    home.mkdir(parents=True)
    with spent("caches"):
        known = restore_cache(home, job["caches"].get(name, {}), store, packed)
    placed = place(Path(code), slot / "code", known, latest(home))
    for folder in (slot.parent, slot):
        folder.chmod(0o755)  # the user of the code under test reads its code
    if machine_root():
        for folder, _, names in os.walk(home):
            for path in [folder, *(os.path.join(folder, name) for name in names)]:
                os.chown(path, UNPRIVILEGED, UNPRIVILEGED, follow_symlinks=False)
    arm = Arm(name, job["target"], slot / "code", workdir, job.get("option", ""), home)
    arm.placed = placed
    return arm


TIMES = "times.json"  # in a packed cache: the exact times of its files and the times of the arm's code files


def restore_cache(home: Path, caches: dict, store, packed: dict[str, bytes] | None) -> dict:
    """Puts one compile cache in ``home``, with the exact times of its files. Returns the times of the code files
    that it was built from (``harness.gpu.place.code_times``). Caches are not merged: the build of one would take the
    times of another's code."""
    if packed and caches.get("write") in packed:
        data = packed[caches["write"]]
    elif stored := [key for key in caches.get("read", []) if store.exists(key)]:
        data = store.get(stored[-1])
    else:
        return {}
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        times = tar.extractfile(TIMES) if TIMES in tar.getnames() else None
        times = json.loads(times.read()) if times else {}
        tar.extractall(home, members=[member for member in tar if member.name != TIMES],
                       filter="data")  # no links and no paths that leave the folder
    set_times(home, times.get("home", {}))
    return times.get("code", {})


def pack_caches(arms: list[Arm], job: dict) -> dict[str, bytes]:
    """The compile cache of each arm that works, as a tar file under the store key that the job gives for it, with
    the exact times of its files and the times of the arm's code files."""
    packed = {}
    with spent("caches"):
        for arm in arms:
            key, home = job["caches"].get(arm.name, {}).get("write"), arm.home
            if not key or arm.status != "ok":
                continue
            buffer, files = io.BytesIO(), {}
            with tarfile.open(fileobj=buffer, mode="w") as tar:
                for cache in CACHE_FOLDERS:
                    for folder, _, names in os.walk(home / cache):
                        for path in sorted(Path(folder) / name for name in names):
                            if path.is_file() and not path.is_symlink():  # the code under test wrote these files
                                name = str(path.relative_to(home))
                                files[name] = path.lstat().st_mtime_ns
                                tar.add(path, arcname=name, recursive=False)
                times = json.dumps({"home": files, "code": getattr(arm, "placed", {})}).encode()
                info = tarfile.TarInfo(TIMES)
                info.size = len(times)
                tar.addfile(info, io.BytesIO(times))
            if files and buffer.tell() <= CACHE_LIMIT:
                packed[key] = buffer.getvalue()
    return packed


def save_caches(arms: list[Arm], job: dict, store, packed: dict[str, bytes] | None = None) -> None:
    """Stores the compile caches: the ones packed earlier, or the caches as they are now."""
    with spent("caches"):
        for key, data in (pack_caches(arms, job) if packed is None else packed).items():
            store.put(key, data)


def cache_files(arm: Arm) -> int:
    return sum(len(names) for cache in CACHE_FOLDERS for _, _, names in os.walk(arm.home / cache))
