"""What a scratch script can import: the loader, the timer, the comparison with the original and the single-step checks of a
test, with the limits of a test, against the stored originals of the practice cases.

  from harness.gpu import bench

  mine = bench.load()                                         # the code in the working folder
  best = bench.load(os.environ["BEST_CODE"], worker=True)     # the code of the current best
  case = bench.cases()[0]
  bench.warm(mine, case)
  made = bench.output(mine, case)     # output, seconds, stages, peak_memory_bytes, diff from the original, within
  found = bench.check(mine, case)     # the step and decode checks, with "fails": the parts of rule B that fail

``load`` loads one version of the code as the worker of a test does: in this process, so that a script can replace
a function of the code before or after the load, or with ``worker=True`` in a worker process of its own, as an arm of
a test runs, with the script's home folder and compile caches. A load in this process imports the code of its folder
anew: a version that an earlier load made keeps its own modules, and an import by name after the load finds the modules
of the last version loaded.

``keep`` holds a value for the rest of the process, which in a warm session is the scripts that follow, such as the
current best loaded or weights in another layout (``harness.gpu.held``).

It reads ``$SCRATCH_TARGET``, ``$SCRATCH_OPTION``, ``$SCRATCH_WORKLOAD``, ``$SCRATCH_GPU``, ``$PRACTICE_STORE``
and ``$PRACTICE_ORIGINALS``, which a scratch run sets.
"""

import atexit
import hashlib
import inspect
import os
import secrets
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np

from harness import evaluation
from harness.adapter import load_target
from harness.workload import DEFAULT, practice_cases
from harness.cases import Case
from harness.checks import rule_b
from harness.compare import Limits, within
from harness.gpu import held
from harness.gpu.arm import Arm, Status
from harness.gpu.job import DEFAULTS, difference
from harness import keys
from harness.gpu.session import drop_modules
from harness.gpu.steps import Stored, loop_check, step_checks
from harness.gpu.timing import run_case
from harness.gpu.weights import read_ahead
from harness.gpu.worker import handle
from harness.store import LocalStore

WORK = Path(tempfile.mkdtemp(prefix="bench-"))
atexit.register(shutil.rmtree, WORK, ignore_errors=True)
READ = []  # holds True once a load of this process has read the weight files ahead
LOADED: list[str] = []  # the folders that the loads of this process imported code from


def target() -> str:
    return os.environ["SCRATCH_TARGET"]


def option() -> str:
    """The options of the target in this campaign (``harness.adapter.option_text``)."""
    return os.environ.get("SCRATCH_OPTION", "")


def workload() -> str:
    """The workload of this campaign (``harness.workload``)."""
    return os.environ.get("SCRATCH_WORKLOAD", DEFAULT)


def job() -> dict:
    """The fields of an evaluation job that the functions of ``harness.gpu.evaluate`` read."""
    return DEFAULTS | {"target": target(), "originals": os.environ["PRACTICE_ORIGINALS"]} | \
        ({"option": option()} if option() else {}) | ({"workload": workload()} if workload() != DEFAULT else {})


def store() -> LocalStore:
    if not os.environ.get("PRACTICE_STORE"):
        raise RuntimeError("This scratch run has no stored originals: none are stored for this GPU type.")
    return LocalStore(os.environ["PRACTICE_STORE"])


class InProcess:
    """One version of the code in this process, with the interface of an ``Arm``."""

    def __init__(self, name: str, code: Path):
        self.name, self.code, self.status, self.error, self.ended = name, code, Status.OK, None, False
        self.target, self.out = load_target(target(), option()), WORK / name
        self.out.mkdir(parents=True)

    def request(self, message: dict, timeout: float | None = None) -> dict:
        return handle(self.target, self.code, message)


def load(folder: str | Path = ".", worker: bool = False, name: str | None = None):
    """The code in ``folder``, loaded. ``.target`` of a version in this process is its adapter. The first load reads
    the weight files ahead, as a test does, and returns when that read has ended."""
    code = Path(folder).resolve()
    name = name or f"{code.name}-{secrets.token_hex(2)}"
    ahead = None
    if not READ:
        READ.append(True)
        ahead = read_ahead({"target": target(), "option": option()})
    if not worker:
        drop_modules(LOADED)
        LOADED.extend(str(path) for path in load_target(target(), option()).import_paths(code))
    home = Path(os.environ["HOME"]) if os.environ.get("HOME") else None  # the script's, where its caches last
    arm = Arm(name, target(), code, WORK, option(), home) if worker else InProcess(name, code)
    loaded = arm.request({"op": "load"}, DEFAULTS["load_timeout_s"])
    if ahead:
        ahead.shutdown()
    if loaded is None:
        raise RuntimeError(f"{code} did not load: {arm.error}\n{arm.log_tail()}")
    return arm


def keep(name: str, make, *code) -> object:
    """``make()``, held in this process under ``name``: in a warm session, for the later scripts too. It is made
    again when the source of ``code`` (functions, classes or modules, such as the code that converts the weights)
    differs from the source it was made with, and after a script changed its arrays or tensors in place."""
    return held.keep(name, make, source_digest(code))


def source_digest(code) -> str:
    def text(item) -> str:
        try:
            return inspect.getsource(item)
        except (OSError, TypeError):
            return repr(item)

    return hashlib.sha256("\n".join(text(item) for item in code).encode()).hexdigest()


def cases(kinds: list[str | int] | None = None) -> list[Case]:
    """The practice cases of the workload, of the kinds given (names or numbers) or of every kind."""
    wanted = None if kinds is None else {str(kind) for kind in kinds}
    return [case for case in practice_cases(target(), workload()) if wanted is None or case.kind in wanted]


def limits() -> Limits:
    """The allowed difference and the step limits that a test of this campaign uses."""
    return evaluation.limits(target(), os.environ["SCRATCH_GPU"], option(), workload())


def original(case: Case) -> np.ndarray:
    """The original output of a practice case."""
    return np.load(store().root / keys.original(job()["originals"], case))


def state(case: Case, index: int) -> np.ndarray:
    """The original's state before step ``index`` of a practice case. The index that equals the number of steps is
    the final state."""
    return np.load(store().root / keys.original_state(job()["originals"], case, index))


def warm(arm, case: Case) -> float:
    """The short warm-up of a shape that the full stage of a test gives before its timed output. Its seconds."""
    return arm.request({"op": "warm", "case": asdict(case)}, DEFAULTS["generate_timeout_s"])["seconds"]


def output(arm, case: Case) -> dict:
    """One output, timed as a test times it, and its difference from the original."""
    made = run_case(arm, case, job())
    if made is None:
        raise RuntimeError(f"{arm.name} failed: {arm.error}\n{arm.log_tail()}")
    diff = difference(job(), made["output"], original(case))
    return made | {"diff": diff, "within": within(diff, limits())}


def check(arm, case: Case, steps: int | str = "all", made: np.ndarray | None = None) -> dict:
    """The step check of ``steps`` steps ("all" or a number drawn at random) and the decode check of a case, as a
    test runs them. With ``made``, an output of the arm, also the loop check and the backstop. ``fails`` lists the
    parts of rule B that fail (``harness.checks.rule_b``)."""
    states = Stored(store(), job()["originals"])
    found = step_checks(arm, case, original(case), steps, secrets.randbits(63), job(), states)
    diffs = []
    if made is not None and "error" not in found:
        found |= loop_check(arm, case, made, found["steps"], job(), states)
        diffs = [difference(job(), made, original(case))]
    states.close()
    return found | {"fails": rule_b(found, diffs, limits())}
