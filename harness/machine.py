"""The machine that runs a campaign in local mode: its folder for the GPU Python, the weights, the store and the
scratch homes, and the name of its GPUs.

The folder is ``/var/tmp/sinter``, or the one that ``HARNESS_DATA`` names. As root, the code under test runs as
user 65532 (``harness.gpu.arm``), which must read the GPU Python and the weights, so the folder is outside the home
folders.
"""

import fcntl
import hashlib
import json
import os
import re
import subprocess
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from harness.config import GPU_DOLLARS_PER_SECOND

DATA_ENV = "HARNESS_DATA"


def data() -> Path:
    return Path(os.environ.get(DATA_ENV) or "/var/tmp/sinter")


def default_store() -> Path:
    """The store of a run on this machine when none is set. A store folder is readable by its owner only."""
    return data() / "store"


def weights_dir() -> Path:
    """The weights of every target, each in the folder that its runtime.json names, as on the Modal volume."""
    return data() / "weights"


def scratch_homes() -> Path:
    """One folder for the scratch runs of each campaign: the home folder with the compile caches of its scripts, and
    the code that they run from."""
    return data() / "scratch"


@dataclass(frozen=True)
class Turn:
    """A GPU run's turn on the GPUs: what the run is, such as "test 1a2b", and its expected time, for the runs that
    wait for it, and what it does when it has to wait itself: ``waiting`` gets the turn of the run in progress
    (``holder``)."""
    what: str = ""
    expected_s: float | None = None
    waiting: Callable[[dict], None] | None = None


HOLDER = "gpu.holder.json"  # the turn of the GPU run in progress, next to the lock
queued = 0  # the GPU runs of this process that wait for the GPUs
queued_lock = threading.Lock()


def holder() -> dict:
    """The turn of the GPU run in progress, with ``started``, its start time. Empty when that run named nothing."""
    try:
        return json.loads((data() / HOLDER).read_text())
    except (OSError, ValueError):
        return {}


@contextmanager
def hold_gpus(needed: bool = True, turn: Turn = Turn()):
    """Waits until no other GPU run, of this process or another, holds the GPUs of the machine, and holds them.
    Before it waits, it calls ``turn.waiting`` with the turn of the run in progress and ``queued``, the count of the
    other runs of this process that wait too."""
    if not needed:
        yield
        return
    global queued
    path = data() / "gpu.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as file:  # each holder opens the file, so threads of one process wait for each other too
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            with queued_lock:
                others, queued = queued, queued + 1
            try:
                if turn.waiting:
                    turn.waiting(holder() | {"queued": others})
                fcntl.flock(file, fcntl.LOCK_EX)
            finally:
                with queued_lock:
                    queued -= 1
        mine = path.with_name(HOLDER)
        draft = mine.with_suffix(f".{os.getpid()}.{threading.get_ident()}")
        draft.write_text(json.dumps({"what": turn.what, "expected_s": turn.expected_s, "started": time.time()}))
        draft.rename(mine)
        try:
            yield
        finally:
            mine.unlink(missing_ok=True)


def python_env(target: str, runtime: bytes) -> Path:
    """The folder of the GPU Python of a target: a new one for each version of its runtime.json."""
    return data() / "python" / f"{target}-{hashlib.sha256(runtime).hexdigest()[:12]}"


def normal_name(name: str) -> str:
    """A GPU name as nvidia-smi prints it, such as "NVIDIA H100 80GB HBM3", in the form that originals and limits are
    keyed by: the GPU type of Modal's price list when the name holds one ("H100"), else the name without "NVIDIA"
    and with dashes for spaces."""
    words = re.sub(r"^NVIDIA\s+", "", name.strip()).split()
    known = [word for word in re.split(r"[\s-]+", " ".join(words)) if word in GPU_DOLLARS_PER_SECOND]
    return known[0] if known else "-".join(words)


def visible(names: list[str], devices: str | None) -> list[str]:
    """The GPUs that ``CUDA_VISIBLE_DEVICES`` leaves visible: those of the indices it lists, or as many as it lists
    when it lists UUIDs."""
    if devices is None:
        return names
    listed = [item.strip() for item in devices.split(",") if item.strip()]
    if all(item.isdigit() for item in listed):
        return [names[int(item)] for item in listed if int(item) < len(names)]
    return names[:1] * len(listed)


def gpu_name(query=None) -> str | None:
    """The GPUs of this machine in Modal's form: "B200" for one, "B200:8" for eight. None with no NVIDIA GPU. Every
    GPU that a test sees is of the first one's type."""
    try:
        printed = (query or nvidia_smi)()
    except (OSError, subprocess.CalledProcessError):
        return None
    found = visible([line for line in printed.splitlines() if line.strip()], os.environ.get("CUDA_VISIBLE_DEVICES"))
    if not found:
        return None
    name = normal_name(found[0])
    return name if len(found) == 1 else f"{name}:{len(found)}"


def smi(*arguments: str) -> str:
    return subprocess.run(["nvidia-smi", *arguments], capture_output=True, text=True, check=True).stdout


def nvidia_smi() -> str:
    return smi("--query-gpu=name", "--format=csv,noheader")


def host(cpuinfo: Path = Path("/proc/cpuinfo")) -> dict:
    """What a GPU run's timings depend on besides its code: the driver and the CUDA version that it supports, the
    name, memory and power limit of each GPU that the run sees, and the CPU model."""
    rows = [line for line in smi("--query-gpu=driver_version,name,memory.total,power.limit", "--format=csv,noheader")
            .splitlines() if line.strip()]
    rows = [[part.strip() for part in row.split(",")] for row in visible(rows, os.environ.get("CUDA_VISIBLE_DEVICES"))]
    cuda = re.search(r"CUDA Version\s*:\s*([\d.]+)", smi())
    try:
        cpu = re.search(r"^model name\s*:\s*(.+)$", cpuinfo.read_text(), re.MULTILINE)
    except OSError:
        cpu = None
    return {"driver": rows[0][0] if rows else None, "cuda": cuda and cuda.group(1),
            "gpus": [{"name": name, "memory": memory, "power_limit": power} for _, name, memory, power in rows],
            "cpu": cpu and cpu.group(1).strip()}
