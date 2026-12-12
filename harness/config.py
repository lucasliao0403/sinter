"""Settings that are the same for every target."""

import os
import sys
from pathlib import Path

from harness.errors import HarnessError
from harness.store import STORE_ENV

ROOT = Path(__file__).resolve().parent.parent
MODAL_APP = "inference-testing"


def default_campaigns(platform: str = sys.platform) -> Path:
    """Campaign folders are outside the home folder: the agent's sandbox may read nothing under the home folder, and
    tools such as git and Python fail in a folder whose parents they cannot read. Every user can reach both folders,
    and both outlive a restart."""
    return Path("/Users/Shared/inference-campaigns" if platform == "darwin" else "/var/tmp/inference-campaigns")


CAMPAIGNS = Path(os.environ.get("HARNESS_CAMPAIGNS") or default_campaigns())
WEIGHTS_VOLUME = "hf-cache"
MODAL_PREFIX = "HARNESS_MODAL_PREFIX"  # the variable whose value starts the name of every Modal app, volume and secret
# The model and the effort level of the agent, for each backend in harness.backends. --model names another model.
AGENT_MODEL = {"claude": "claude-fable-5-2[1m]"}  # [1m] is a context of 1M tokens
AGENT_EFFORT = {"claude": "high"}
# How many times a practice case runs in the quick stage of a test, and the hidden case of each kind in each process
# of the full stage. A GPU whose timings spread little needs fewer: HARNESS_QUICK_REPEATS and HARNESS_TIMED_PASSES.
# A campaign keeps the numbers that it started with.
QUICK_REPEATS = int(os.environ.get("HARNESS_QUICK_REPEATS") or 3)
TIMED_PASSES = int(os.environ.get("HARNESS_TIMED_PASSES") or 3)
ROUNDS = 3  # in one arm, how many fresh processes of each version the final measurement and submit time, in turns
SESSION_S = 3 * 3600  # the longest session of the agent
GRACE_S = 600  # after the time of the campaign is used, the session has this long to write its handoff
STEPS_PER_PROJECT = 15  # how many sessions one project may take; together they count as one failure
PROJECT_MISSES = 3  # a project whose steps end this many times in a row with no correct checkpoint is closed
STRATEGY_EVERY = 5  # after this many failures in a row, and once at the start from an earlier best: a strategy session
SCRATCH_SECONDS = 900  # the time limit of one script; its GPU time counts toward the GPU budget
AWS_KEYS = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_DEFAULT_REGION")
# Modal's price of one GPU, in dollars per second. Read from https://modal.com/pricing on 2026-11-19.
GPU_DOLLARS_PER_SECOND = {"B200": 0.001736, "H200": 0.001261, "H100": 0.001097, "L40S": 0.000542, "cpu": 0.0}


def modal_name(name: str) -> str:
    """The name of a Modal app, volume or secret, after the prefix that ``HARNESS_MODAL_PREFIX`` sets, if any."""
    return os.environ.get(MODAL_PREFIX, "") + name


def gpu_type(gpu: str) -> tuple[str, int]:
    """The type and the count of a GPU name in Modal's form: "B200" is one B200, "B200:8" is eight in one sandbox."""
    name, _, count = gpu.partition(":")
    return name, int(count or 1)


def dollars_per_second(gpu: str) -> float:
    name, count = gpu_type(gpu)
    if name not in GPU_DOLLARS_PER_SECOND:
        raise HarnessError(f"The harness has no price for the GPU type {name}. It knows "
                           f"{', '.join(GPU_DOLLARS_PER_SECOND)} (GPU_DOLLARS_PER_SECOND in harness/config.py).")
    return count * GPU_DOLLARS_PER_SECOND[name]


def load_env(path: Path = ROOT / ".env") -> None:
    """Reads KEY=VALUE lines into the environment. A variable that is already set wins."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        key, separator, value = line.strip().partition("=")
        if separator and key and not key.startswith("#"):
            os.environ.setdefault(key, value.strip().strip("'\""))


def store_uri(default: Path | None = None) -> str:
    """The store that ``HARNESS_STORE`` names: ``s3://<bucket>/<prefix>``, or a folder, as an absolute path because the
    evaluator and the arms run in other folders. When it is not set, a bucket in ``BENCH_S3_BUCKET`` stands for
    ``s3://<bucket>/harness``, and with neither the store is the folder ``default``, if given."""
    uri = os.environ.get(STORE_ENV) or (f"s3://{os.environ['BENCH_S3_BUCKET']}/harness"
                                        if os.environ.get("BENCH_S3_BUCKET") else str(default or ""))
    if not uri:
        raise HarnessError(f"No store is set. A run on Modal needs one on S3: pass --store s3://<bucket>/<prefix>, or "
                           f"set {STORE_ENV}.")
    return uri if uri.startswith("s3://") else str(Path(uri).resolve())
