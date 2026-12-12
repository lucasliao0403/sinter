"""Reads the target's weight files ahead, once, in parallel parts, while the arms of a job start, so that the loads
find them in memory. Nothing is timed before that read ends."""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from harness import runtime
from harness.adapter import load_target
from harness.gpu.job import spent

READERS, PART = 16, 1 << 30  # the threads that read the weights ahead, and the bytes of one part of a file


def weight_files(job: dict) -> list[Path]:
    """The weight files of the job's target and options under ``$WEIGHTS_DIR``, as its runtime.json names them. None
    without ``$WEIGHTS_DIR`` or a runtime.json."""
    if not os.environ.get("WEIGHTS_DIR") or not runtime.exists(job["target"]):
        return []
    weights = load_target(job["target"], job.get("option", "")).weights(runtime.read(job["target"])["weights"])
    folder = Path(os.environ["WEIGHTS_DIR"]) / weights["folder"]
    return sorted({path for pattern in weights["files"] for path in folder.glob(pattern) if path.is_file()})


def read_part(path: Path, offset: int, length: int) -> int:
    """Reads ``length`` bytes of a file from ``offset`` and returns how many it read."""
    buffer, done = memoryview(bytearray(16 << 20)), 0
    with open(path, "rb", buffering=0) as file:
        file.seek(offset)
        while done < length and (count := file.readinto(buffer[:min(len(buffer), length - done)])):
            done += count
    return done


def read_ahead(job: dict) -> ThreadPoolExecutor:
    """Starts to read the weight files in parts of ``PART`` bytes on ``READERS`` threads: a network volume serves
    parallel reads faster than a loader that reads one file after the other. ``read_weights`` waits for the end."""
    pool = ThreadPoolExecutor(READERS)
    for path in weight_files(job):
        size = path.stat().st_size
        for offset in range(0, size, PART):
            pool.submit(read_part, path, offset, min(PART, size - offset))
    return pool


AHEAD = []  # the reads that the job runs now


def read_weights() -> None:
    """Waits until the job has read its weight files ahead, so that the reads disturb no timing."""
    with spent("read_ahead"):
        while AHEAD:
            AHEAD.pop().shutdown()
