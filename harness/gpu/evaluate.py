"""Runs on the GPU box: makes the original outputs, or runs the arms of an evaluation and measures them.

It writes raw numbers only. The verdict is computed from them elsewhere. A job with ``stop`` ends as soon as its
rule says that the candidate cannot be kept. Nothing here is specific to one cloud.

  python -m harness.gpu.evaluate jobs.json

A job is a JSON object, and the file holds one job or a list of jobs:

  mode             "originals", "evaluate", "profile" or "load"
  target           the name of the adapter
  gpu              the GPUs that the job asked for, in Modal's form ("B200", "B200:8"), or "cpu", the default. A job on
                   GPUs of another type or count stops at once. A job on GPUs records their host in "host" of the result
                   (``harness.machine.host``), or None when it cannot be read
  option           the options of the target (``harness.adapter.option_text``); none for the default run
  workload         the workload whose cases run (``harness.workload``); none for the default workload
  arms             {name: folder of that arm's inference code}; "originals", "profile" and "load" use one arm. An
                   "evaluate" job may have one arm too: it times that arm alone
  groups           the case groups to run: "practice", "hidden" or both
  kinds            the kinds of input to run; the default is every kind
  practice_repeats how many times in a row each practice case runs (evaluate); the first run warms its shape
  hidden_cases     the store key of the hidden cases
  originals        the store prefix of the original outputs
  out              the store prefix of this job's outputs
  save_images      the arms whose outputs are kept as files for a person, as the adapter makes them (evaluate)
  short_warmup     the arms that warm a kind with the adapter's ``warm`` in place of its practice output (evaluate);
                   such an arm has no practice run, so its practice outputs are not compared
  stop             {"limits": ..., "rule": ...}, the allowed difference and the verdict rule (evaluate). With it the
                   cases run kind by kind, the smallest case first: a short warm-up, then the hidden case. The job
                   ends after the kind at which the arm "candidate" can no longer be kept against the arm "best", or
                   in one arm against ``best_times``.
                   After the last kind it looks at the gain (``harness.verdict.judge``), and while the gain is
                   undecided, a fresh pair of processes times the kinds again before the next look. The looks go to
                   "looks" of the arm "candidate", and the runs of the second pair of processes have "process": 2.
  quick            the kinds of the quick stage of a job with ``stop``. Their practice cases run first, each
                   ``practice_repeats`` times, as whole outputs that are compared. The job ends there if an output
                   differs. Then every kind runs, these kinds first and with no further warm-up.
  profile          a kind (evaluate). After the last whole practice output and before any hidden case, each arm
                   makes one more output of the practice case of this kind, under the profiler. That output is not
                   timed and not compared. The profiles go to the store as ``profiles/<arm>.json``.
  repeats          how many times each case runs (originals). For a target with single steps, an originals run
                   also chains the single steps of each case once, stores the state before each step and the final
                   state, and compares the decode of the final state with the original output.
  passes           how many times each hidden case runs (evaluate). Its runs follow each other. The arm that goes
                   first alternates from one run to the next, and between the first runs of the cases, so that a drift
                   over time moves both arms alike: the first output after a warm-up can be faster than the next.
  load_timeout_s, generate_timeout_s
  release_memory   true to return cached GPU memory after each output, for a GPU that is too small for two arms
  caches           {arm name: {"read": [store keys], "write": store key}}: the compile caches of the arms
  campaign         the id of the campaign that started the job, if any; it is only kept in the result
  pooled           the earlier tests of the same files against the same best, whose runs the looks of a job with
                   ``stop`` pool with its own (``harness.verdict.pool``): [{"test": id, "kinds": rows}]
  first_look       the number of the first look of the job: one more than the last look of the pooled tests
  best_times       the stored times of the best (``harness.verdict.times_of``), for a job with ``stop`` and the one
                   arm "candidate": its stop rule and its looks compare the candidate's runs with these
  checks           {"arms": [...], "steps": "all", "loop_cases": 3, "limits": ...}: measures the single steps of these
                   arms (evaluate), against the states that the originals run stored. "all" checks every step or
                   every case, and a number checks that many, chosen at random. With "limits", the limits of
                   ``harness.compare``, only a case with an output outside the tight limits is checked; without,
                   every case is. A checked case gets:
                   - the step check: ``steps`` steps of the case, each from the original's stored state, each
                     compared with the original's next state (see ``step_error``);
                   - the decode check: the decode of the original's final state, compared with the original output;
                   - the loop check, on ``loop_cases`` cases drawn after the last output among the checked cases that
                     rule B can still pass: the arm's own output compared with the decode of the chain of its own single
                     steps from the original's first state.
                   The step and decode checks of a case run after the last timed outputs of both arms when the stop rule
                   needs them, which is when the output is outside the limits of ``stop``, and after the last output
                   otherwise. A random seed, new in each job, picks the steps and the cases, so the code under test
                   cannot know them.
                   The numbers go to ``checks`` of the arm in the result; a check that ran after the first hidden case
                   is marked "late". A step that raises an error leaves the arm running. A crash or a timeout in a
                   check ends the worker but fails no output: the check records the error, a job with ``stop`` stops,
                   and the arm's later checks do not run.

While the arms start, the job reads the target's weight files once, in parallel parts, so that the loads find them
in memory. Nothing is timed before that read ends.

A compile cache holds the kernels that an arm compiled at load. With it, the next load of the same code compiles
less. A cache never holds anything from a hidden prompt: a job with ``stop`` packs its caches before its first
hidden case, and any other job writes a cache only when it runs no hidden case. Each arm runs its code from a fixed
folder of the machine, ``arms/<n>`` of its folder (``harness.machine``), the n-th arm of the job, with its home
folder next to it, and its code files keep their times from the cache (``harness.gpu.place``): a kernel tool that
names its sources by their paths, such as ``torch.utils.cpp_extension``, builds again only what changed. A job holds
the machine's lock of these folders while it runs.
"""

import fcntl
import gzip
import hashlib
import io
import json
import math
import os
import secrets
import shutil
import sys
import tarfile
import tempfile
import threading
import time
import traceback
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from functools import cache
from pathlib import Path

import numpy as np

from harness import machine
from harness.adapter import TARGETS, Target, load_target
from harness.config import gpu_type
from harness.errors import HarnessError, entry
from harness.workload import DEFAULT, cases_folder, practice_cases
from harness.cases import Case, loads
from harness.compare import Limits, within
from harness.gpu.arm import UNPRIVILEGED, Arm, machine_root
from harness.gpu.place import latest, place, set_times
from harness.gpu.processes import end_all
from harness.store import open_store
from harness.checks import rule_b
from harness.verdict import Rule, early_stop, judge, outcomes, paired, pool, with_shares, with_stored

DEFAULTS = {"groups": ["practice", "hidden"], "kinds": None, "practice_repeats": 1, "save_images": ["candidate"],
            "short_warmup": [], "stop": None, "quick": [], "profile": None, "repeats": 2, "passes": 1,
            "load_timeout_s": 600,
            "generate_timeout_s": 300, "release_memory": False, "caches": {}, "checks": None, "pooled": [],
            "first_look": 1, "best_times": None}
# Every step is checked: the steps differ in how far a change of rounding moves them, and a test must not
# depend on which steps it draws.
CHECKS = {"arms": ["candidate"], "steps": "all", "loop_cases": 3}
# Where Triton and PyTorch keep compiled kernels, under the home folder of an arm. The cache of the CUDA driver in
# .nv is left out: it is about 200 MB, and a load is not faster with it.
CACHE_FOLDERS = (".triton", ".cache")
CACHE_LIMIT = 256 * 2**20  # a larger cache is not stored


SPENT = defaultdict(float)  # the wall time of each part of the job that runs now; result.json holds it
THREADS = 8  # for reads and writes of the store
STATE_BYTES = 2 * 2**30  # the stored states that the single-step checks hold in memory at most
READERS, PART = 16, 1 << 30  # the threads that read the weights ahead, and the bytes of one part of a file


@contextmanager
def spent(part: str):
    start = time.time()
    try:
        yield
    finally:
        SPENT[part] += time.time() - start


def case_digest(case: Case) -> str:
    """What an original belongs to: the case with its parameters, but not its kind."""
    fields = {"id": case.id, "prompt": case.prompt, "seed": case.seed, "group": case.group} | case.params
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:12]


def original_key(prefix: str, case: Case) -> str:
    """The key changes when the case changes, so an original can never belong to a different input."""
    return f"{prefix}/{case.id}-{case_digest(case)}.npy"


def state_key(prefix: str, case: Case, index: int | str) -> str:
    """The original's state before step ``index`` of ``case``. The index that equals the number of steps is the
    final state, and the index "chain" holds the number of steps; it is written after the states. Like the original
    output, the key changes when the case changes."""
    return f"{prefix}/states/{case.id}-{case_digest(case)}/{index}." + ("json" if index == "chain" else "npy")


def to_npy(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array)
    return buffer.getvalue()


@cache
def adapter(name: str, option: str = "") -> Target:
    """The adapter of a target with ``option``, not loaded: it compares the outputs and makes their files."""
    return load_target(name, option)


def difference(job: dict, made: np.ndarray, original: np.ndarray) -> dict[str, float]:
    return adapter(job["target"], job.get("option", "")).difference(made, original)


def output_key(job: dict, arm: str, case: Case, output: np.ndarray) -> tuple[str, bytes]:
    """The store key and the bytes of the file of an output that a person can look at."""
    suffix, data = adapter(job["target"], job.get("option", "")).output_file(output)
    return f"{job['out']}/images/{arm}/{case.id}.{suffix}", data


def hidden_cases(job: dict, store) -> list[Case]:
    """The hidden cases come from the store. A target whose hidden cases are no secret, such as a fake one, keeps
    them in git next to the practice cases of the workload, which serves when the store has none."""
    public = cases_folder(job["target"], workload(job)) / "hidden.json"
    if not store.exists(job["hidden_cases"]) and public.is_file():
        return loads(public.read_text())
    return loads(store.get(job["hidden_cases"]).decode())


def workload(job: dict) -> str:
    return job.get("workload", DEFAULT)


def load_cases(job: dict, store) -> list[Case]:
    cases = practice_cases(job["target"], workload(job)) if "practice" in job["groups"] else []
    if "hidden" in job["groups"]:
        cases += hidden_cases(job, store)
    if job["kinds"] is not None:
        cases = [case for case in cases if case.kind in job["kinds"]]
    # The practice case of a kind runs before its hidden case, so the hidden case does not pay for the first use
    # of the shape.
    return sorted(cases, key=lambda case: case.group != "practice")


def weight_files(job: dict) -> list[Path]:
    """The weight files of the job's target and options under ``$WEIGHTS_DIR``, as its runtime.json names them. None
    without ``$WEIGHTS_DIR`` or a runtime.json."""
    spec = TARGETS / job["target"] / "runtime.json"
    if not os.environ.get("WEIGHTS_DIR") or not spec.is_file():
        return []
    weights = load_target(job["target"], job.get("option", "")).weights(json.loads(spec.read_text())["weights"])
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


def run_case(arm: Arm, case: Case, job: dict) -> dict | None:
    path = arm.out / f"{case.id}.npy"
    request = {"op": "generate", "case": asdict(case), "save": str(path), "release_memory": job["release_memory"]}
    with spent("generate"):
        answer = arm.request(request, job["generate_timeout_s"])
        if answer is None:
            return None
        answer["output"] = np.load(path)
        path.unlink()
    return answer


def ask(arm: Arm, request: dict, job: dict, state: np.ndarray | None = None) -> tuple[np.ndarray | None, str | None]:
    """Sends one request about single steps, with ``state`` as its input. Returns the array that the worker saved,
    or None and why there is none."""
    given, made = arm.out / "state-in.npy", arm.out / "state-out.npy"
    request = request | {"save": str(made)}
    if state is not None:
        np.save(given, state)
        request["load"] = str(given)
    answer = arm.request(request, job["generate_timeout_s"])
    if answer is None or "failed" in answer:
        return None, arm.error if answer is None else answer["failed"]
    array = np.load(made)
    made.unlink()
    return array, None


def step_count(arm: Arm, case: Case, job: dict) -> int:
    """The number of single steps that the code in ``arm`` offers for ``case``: 0 when it offers none."""
    answer = arm.request({"op": "steps", "case": asdict(case)}, job["generate_timeout_s"])
    return answer.get("steps", 0) if answer else 0


def store_states(arm: Arm, case: Case, steps: int, output: np.ndarray, job: dict, store) -> dict:
    """Chains the single steps of ``case``, stores the state before each step and the final state, and compares
    the decode of the final state with ``output``, the original output."""
    state, error = ask(arm, {"op": "start", "case": asdict(case)}, job)
    states = [state]
    for index in range(steps):
        if error:
            break
        state, error = ask(arm, {"op": "step", "case": asdict(case), "index": index}, job, state)
        states.append(state)
    if not error:
        decoded, error = ask(arm, {"op": "decode", "case": asdict(case)}, job, state)
    if error:
        return {"case": case.id, "steps": steps, "error": error}
    with spent("save_states"), ThreadPoolExecutor(THREADS) as pool:
        list(pool.map(lambda item: store.put(state_key(job["originals"], case, item[0]), to_npy(item[1])),
                      enumerate(states)))
    chain = {"case": case.id, "steps": steps, "diff": difference(job, decoded, output),
             "same": bool(np.array_equal(decoded, output))}
    store.put(state_key(job["originals"], case, "chain"), json.dumps(chain).encode())
    return chain


def step_error(given: np.ndarray, original: np.ndarray, made: np.ndarray) -> dict:
    """How far one step of the code under test is from the original's step, from the same state ``given``.

    error: rms(made - original) / rms(original - given), the miss relative to the size of the step.
    bias: |mean(made - original)| / rms(made - original), near 1 when the miss is a shift of every value, and 0
    when the two are equal.
    """
    if made.shape != original.shape:
        return {"error": math.inf, "bias": 0.0}
    miss = made.astype(np.float64) - original
    size, rms = np.sqrt(np.mean(np.square(original.astype(np.float64) - given))), np.sqrt(np.mean(np.square(miss)))
    return {"error": float(rms / size) if size else (0.0 if rms == 0 else math.inf),
            "bias": float(abs(np.mean(miss)) / rms) if rms else 0.0}


class Stored:
    """The states that the originals run stored for the cases of a job, read from the store by a pool of threads.

    Each state is read once. The reads start when the object is made, in the order of ``cases``, so that they run
    while the arms load and make their outputs. The states that are read or being read take at most ``budget`` bytes.
    Each of the ``users`` (the arms with checks) calls ``release`` for a case once it needs no more checks of it; the
    last call frees its states and makes room for the next. A state that a check needs and that is not read yet is
    read at once, and a case that is not in ``cases`` is read when it is first asked for."""

    def __init__(self, store, prefix: str, cases: list[Case] = (), users: int = 1, budget: int = STATE_BYTES):
        self.store, self.prefix, self.users, self.budget = store, prefix, users, budget
        self.pool, self.lock = ThreadPoolExecutor(THREADS), threading.RLock()  # a read that ends at once calls back
        self.cases, self.order, self.found = {case.id: case for case in cases}, [case.id for case in cases], {}
        self.waiting = deque()  # the states to read, as (case id, index)
        self.states = {}  # (case id, index): the future of the array
        self.released, self.releases, self.firsts = set(), defaultdict(int), set()  # firsts: kept after release
        self.held, self.reading, self.size = 0, 0, 0  # the bytes held, the reads running, the largest state
        self.queued = 0  # the cases at the start of the order whose states are queued
        self.chains = {case.id: self.pool.submit(self.chain, case) for case in cases}

    def chain(self, case: Case) -> int | None:
        """The number of steps of ``case`` that the originals run stored, or None when it stored no states. Queues
        the reads of its states."""
        key = state_key(self.prefix, case, "chain")
        steps = json.loads(self.store.get(key))["steps"] if self.store.exists(key) else None
        with self.lock:
            self.found[case.id] = steps
            while self.queued < len(self.order) and self.order[self.queued] in self.found:  # in the order of cases
                case_id = self.order[self.queued]
                if self.found[case_id] is not None and case_id not in self.released:
                    self.waiting.extend((case_id, index) for index in range(self.found[case_id] + 1))
                self.queued += 1
            self.fill()
        return steps

    def read(self, case_id: str, index: int) -> np.ndarray:
        return np.load(io.BytesIO(self.store.get(state_key(self.prefix, self.cases[case_id], index))))

    def start(self, case_id: str, index: int) -> None:
        """Starts the read of one state. The caller holds the lock."""
        self.reading += 1
        future = self.states[case_id, index] = self.pool.submit(self.read, case_id, index)
        future.add_done_callback(lambda future: self.done(case_id, index, future))

    def done(self, case_id: str, index: int, future) -> None:
        with self.lock:
            self.reading -= 1
            if not future.cancelled() and future.exception() is None:
                self.size = max(self.size, future.result().nbytes)
                if self.needed(case_id, index):
                    self.held += future.result().nbytes
                else:  # its case was released while it was read
                    self.states.pop((case_id, index), None)
            self.fill()

    def needed(self, case_id: str, index: int) -> bool:
        return case_id not in self.released or (index == 0 and case_id in self.firsts)

    def fill(self) -> None:
        """Starts the reads that the budget allows: one at a time until the size of a state is known. The caller
        holds the lock."""
        while self.waiting and ((not self.held and not self.reading)
                                or (self.size and self.held + (self.reading + 1) * self.size <= self.budget)):
            self.start(*self.waiting.popleft())

    def steps(self, case: Case) -> int | None:
        if case.id not in self.chains:
            self.cases[case.id] = case
            self.chains[case.id] = self.pool.submit(self.chain, case)
        with spent("states"):
            return self.chains[case.id].result()

    def state(self, case: Case, index: int) -> np.ndarray:
        """The original's state before step ``index`` of ``case``; the index that equals the number of steps is the
        final state."""
        self.steps(case)
        with self.lock:
            if (case.id, index) not in self.states:
                if (case.id, index) in self.waiting:
                    self.waiting.remove((case.id, index))
                self.start(case.id, index)
        with spent("states"):
            return self.states[case.id, index].result()

    def release(self, case: Case, checked: bool = True) -> None:
        """Frees the states of ``case``, but its first when it was ``checked``, as a loop check starts from it, and
        drops its reads that have not started."""
        self.releases[case.id] += 1
        if checked:
            self.firsts.add(case.id)
        if self.releases[case.id] < self.users:
            return
        with self.lock:
            self.released.add(case.id)
            self.waiting = deque(item for item in self.waiting if item[0] != case.id)
            for (case_id, index), future in list(self.states.items()):
                if case_id == case.id and not self.needed(case_id, index) and future.done():
                    del self.states[case_id, index]
                    if future.exception() is None:
                        self.held -= future.result().nbytes
            self.fill()

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.states.clear()


def step_checks(arm: Arm, case: Case, original: np.ndarray, wanted: int | str, seed: int, job: dict,
                states: Stored) -> dict:
    """The step check of ``wanted`` steps and the decode check of one case in one arm. ``original`` is the original
    output. The fields are described in the docstring of the module, under ``checks``."""
    stored = lambda index: states.state(case, index)
    made, steps = {"case": case.id}, states.steps(case)
    if steps is None:
        return made | {"error": "the originals run stored no states of this case"}
    offered = step_count(arm, case, job)
    made |= {"steps": steps} | ({"arm_steps": offered} if offered != steps else {})
    if not offered:
        return made | {"error": "the code offers no single steps" if arm.status == "ok" else arm.error}
    rng = np.random.default_rng([seed, int(case_digest(case), 16)])
    chosen = range(steps) if wanted == "all" else sorted(rng.choice(steps, min(wanted, steps), replace=False))
    checked = []
    for index in map(int, chosen):
        given = stored(index)
        state, error = ask(arm, {"op": "step", "case": asdict(case), "index": index}, job, given)
        if error:
            return made | {"error": error, "failed_step": index}
        checked.append({"step": index} | step_error(given, stored(index + 1), state))
    worst, biased = max(checked, key=lambda row: row["error"]), max(checked, key=lambda row: row["bias"])
    made["step"] = {"error": worst["error"], "error_step": worst["step"], "bias": biased["bias"],
                    "bias_step": biased["step"], "steps": checked}
    decoded, error = ask(arm, {"op": "decode", "case": asdict(case)}, job, stored(steps))
    if error:
        return made | {"error": error}
    return made | {"decode": difference(job, decoded, original)}


def loop_check(arm: Arm, case: Case, output: np.ndarray, steps: int, job: dict, states: Stored) -> dict:
    """The loop check of one case in one arm: ``output``, the arm's own output, against the decode of the chain of its
    own single steps from the original's first state."""
    state, error = states.state(case, 0), None
    for index in range(steps):
        state, error = ask(arm, {"op": "step", "case": asdict(case), "index": index}, job, state)
        if error:
            return {"error": error, "failed_step": index}
    chained, error = ask(arm, {"op": "decode", "case": asdict(case)}, job, state)
    if error:
        return {"error": error}
    return {"loop": difference(job, output, chained) | {"same": bool(np.array_equal(output, chained))}}


def survived(arm: Arm, record: dict) -> bool:
    """A crash or a timeout during a check ends the worker, but it is no failure of an output: the record keeps the
    error, and the arm keeps its status. False when the worker has ended."""
    if arm.status == "ok":
        return True
    record["error"] = f"{arm.status} during the checks: {arm.error}"
    arm.status, arm.error, arm.ended = "ok", None, True
    return False


def summary(arm: Arm, load: dict | None, runs: list[dict], failed_in: str | None, public_log_bytes: int,
            warmup_seconds: float = 0.0) -> dict:
    """``warmup_seconds`` is the time of the short warm-ups. A practice output that warms a kind is in ``runs``."""
    return {"status": arm.status, "error": arm.error, "failed_in": failed_in, "load_seconds": load and load["seconds"],
            "device": load and load.get("device"), "public_log_bytes": public_log_bytes, "runs": runs,
            "warmup_seconds": warmup_seconds}


def make_originals(job: dict, store, workdir: Path) -> dict:
    (name, code), = job["arms"].items()
    arm = arm_at(name, code, 0, job, store, workdir)
    load = arm.request({"op": "load"}, job["load_timeout_s"])
    read_weights()
    runs, chains, failed_in = [], [], None if load else "load"
    for case in load_cases(job, store) if load else []:
        key, first = original_key(job["originals"], case), None
        steps = step_count(arm, case, job)
        if store.exists(key):  # an original is made once and never replaced
            if steps and not store.exists(state_key(job["originals"], case, "chain")):  # nor are its states
                output = np.load(io.BytesIO(store.get(key)))
                chains.append(store_states(arm, case, steps, output, job, store))
            continue
        for repeat in range(job["repeats"]):
            run = run_case(arm, case, job)
            if run is None:
                failed_in = case.group
                break
            output = run.pop("output")
            if first is None:
                first = output
                store.put(key, to_npy(output))
                store.put(*output_key(job, name, case, output))
            runs.append(run | {"case": case.id, "repeat": repeat, "diff": difference(job, output, first)})
        if failed_in:
            break
        if steps:
            chains.append(store_states(arm, case, steps, first, job, store))
    arm.stop()
    store.put(f"{job['out']}/logs/{name}.log", arm.log_path.read_bytes())
    return {name: summary(arm, load, runs, failed_in, arm.log_size()) | {"chains": chains}}


def profile_arms(arms: list[Arm], case: Case, job: dict) -> tuple[dict, dict]:
    """One profiled output of ``case`` in each arm: the profiles and the errors, by the name of the arm.

    A profile that fails inside the worker leaves the arm running, so the outputs that follow still count.
    No trace is written: on the B200 that costs about 2 s more per arm, and the profile itself about 1.6 s.
    """
    profiles, errors = {}, {}
    for arm in arms:
        with spent("profile"):
            made = arm.request({"op": "profile", "case": asdict(case), "trace": None}, job["generate_timeout_s"])
        if made is None or "failed" in made:
            errors[arm.name] = arm.error if made is None else made["failed"]
        else:
            profiles[arm.name] = made | {"case": case.id, "kind": case.kind, "size": case.label}
    return profiles, errors


def profile_kinds(arm: Arm, load: dict, job: dict, store, trace: Path | None = None) -> dict[str, str]:
    """One profiled output of the practice case of every kind, each after a warm-up of its shape. The profiles go to
    the store as ``profiles/<arm>/<kind>.json``, and ``trace`` gets the trace of the first kind. Returns the errors by
    kind."""
    errors = {}
    for case in practice_cases(job["target"], workload(job)):
        with spent("profile"):
            made = arm.request({"op": "warm", "case": asdict(case)}, job["generate_timeout_s"]) and arm.request(
                {"op": "profile", "case": asdict(case), "trace": str(trace) if trace else None},
                job["generate_timeout_s"])
        trace = None
        if made is None:  # the worker ended
            errors[case.kind] = arm.error
            break
        if "failed" in made:
            errors[case.kind] = made["failed"]
            continue
        made |= {"case": case.id, "kind": case.kind, "size": case.label, "device": load["device"]}
        store.put(f"{job['out']}/profiles/{arm.name}/{case.kind}.json", json.dumps(made, indent=1).encode())
    return errors


DIFFERS = "an output differs from its original"


def differs(job: dict, runs: list[dict], checked: list[dict]) -> str | None:
    """Why the outputs of the candidate in ``runs`` are not correct by the verdict's rules, as far as the checks that
    have run show. None when they are. A loop check that has not run yet passes."""
    limits = Limits.of(job["stop"]["limits"])
    if all(outcome["rule"] for outcome in outcomes(runs, checked, limits).values()):
        return None
    return DIFFERS + (", and its single steps do not pass the checks" if limits.steps else "")


def hidden_runs(cases: list[Case], runs: dict[str, list[dict]], job: dict) -> dict[str, list[tuple]]:
    """The runs of each hidden case that has run, in the order of their first runs: each run of the candidate with the
    run of the best next to it, or with None in one arm."""
    hidden, made = {case.id for case in cases if case.group == "hidden"}, {}
    for best, candidate in paired(None if job["best_times"] else runs["best"], runs["candidate"]):
        if candidate["case"] in hidden:
            made.setdefault(candidate["case"], []).append((best, candidate))
    return made


def rows_of(kind: str, made: list[tuple], job: dict) -> dict:
    """The row of ``harness.verdict`` of one kind from its runs (``hidden_runs``), without the pooled tests."""
    row = {"kind": kind, "best_runs": [best["seconds"] for best, _ in made if best],
           "candidate_runs": [candidate["seconds"] for _, candidate in made],
           "processes": [candidate.get("process", 1) for _, candidate in made]}
    return with_stored([row], job["best_times"])[0]


def stop_reason(job: dict, cases: list[Case], runs: dict[str, list[dict]], checked: list[dict] = (),
                seconds: float | None = None) -> str | None:
    """Why the candidate can no longer be kept, from the hidden cases that have run and the checks of the
    candidate, with ``seconds`` for the runs of a second look. None while it can."""
    rule = Rule(**job["stop"]["rule"])
    pairs = hidden_runs(cases, runs, job)
    left = [case.kind for case in cases if case.group == "hidden" and case.id not in pairs]
    if not left:
        return None
    last = list(pairs.values())[-1]
    if why := differs(job, [candidate for _, candidate in last], list(checked)):
        return why
    kind = {case.id: case.kind for case in cases}
    rows = [rows_of(kind[case], made, job) for case, made in pairs.items()]
    shares = job.get("shares")
    return early_stop(with_shares(pool(rows, job["pooled"]), shares),
                      sum(shares[kind] for kind in left) if shares else len(left), rule, seconds, job["first_look"])


def warm_shape(arm: Arm, case: Case, job: dict, warmups: dict[str, float]) -> bool:
    """The short warm-up of the shape of ``case`` in ``arm``. False when the worker failed."""
    with spent("generate"):
        warmed = arm.request({"op": "warm", "case": asdict(case)}, job["generate_timeout_s"])
    if warmed is not None:
        warmups[arm.name] += warmed["seconds"]
    return warmed is not None


def time_output(arm: Arm, case: Case, job: dict, runs: dict[str, list[dict]], originals: dict, kept: dict,
               process: int | None = None) -> np.ndarray | None:
    """One timed output of ``case`` in ``arm``, compared with its original and added to ``runs``, with the pair of
    processes that made it when that is not the first. None when the worker failed. An output to save goes to
    ``kept``."""
    run = run_case(arm, case, job)
    if run is None:
        return None
    output = run.pop("output")
    with spent("compare"):
        runs[arm.name].append(run | {"case": case.id, "diff": difference(job, output, originals[case.id])}
                              | ({"process": process} if process else {}))
    if arm.name in job["save_images"]:
        kept[arm.name, case] = output
    return output


def timed_kinds(cases: list[Case], runs: dict[str, list[dict]], costs: dict, job: dict) -> list[dict]:
    """The rows of ``harness.verdict`` for the hidden cases that have run: the runs of the arms, the pair of
    processes of each run, what one more run and one more warm-up of a kind cost, from ``costs``, and the share of the
    kind in the workload, with the runs of the tests that the job pools with."""
    rows, warms = [], [costs[case.kind, "warm_s"] for case in cases if costs[case.kind, "warm_s"]]
    pairs = hidden_runs(cases, runs, job)
    for case in cases:
        if made := pairs.get(case.id):
            rows.append(rows_of(case.kind, made, job) | {
                "pair_s": costs[case.kind, "time_s"] / len(made),
                "warm_s": costs[case.kind, "warm_s"] or (float(np.mean(warms)) if warms else 0.0)})
    return with_shares(pool(rows, job["pooled"]), job.get("shares"))


def time_again(arms: list[Arm], job: dict, cases: list[Case], runs: dict[str, list[dict]], originals: dict,
               kept: dict, begun: dict[str, int], costs: dict, failed_in: dict, warmups: dict[str, float],
               checked: list[dict], looks: list[dict], workdir: Path, store, packed: dict | None) -> tuple[dict | None,
                                                                                                        list[Arm]]:
    """The second look of a test whose first look left the gain undecided. The arms that made the first runs stop,
    and a fresh pair of processes, with the compile caches that the job read and packed, times each kind as many
    times as the first look planned, a short warm-up first, for at most the extra seconds of the rule with its load.
    The arm that goes first after a warm-up is the other one than in the first runs. Its runs are those of process 2.
    Returns why the job stopped, or None, and the fresh arms."""
    rule = Rule(**job["stop"]["rule"])
    start = time.time()
    for arm in arms:
        arm.stop()
    folder = workdir / "again"
    folder.mkdir()
    folder.chmod(0o755)
    fresh = [arm_at(arm.name, job["arms"][arm.name], index, job, store, folder, packed)
             for index, arm in enumerate(arms)]
    with spent("load"), ThreadPoolExecutor(len(fresh)) as pool:
        loaded = list(pool.map(lambda arm: arm.request({"op": "load"}, job["load_timeout_s"]), fresh))
    for arm, load in zip(fresh, loaded):
        if not load:
            failed_in[arm.name] = "hidden"
    hidden = [case for case in cases if case.group == "hidden"]
    warming = {case.kind: case for case in cases if case.group == "practice"}
    over = lambda: time.time() - start >= rule.extra_seconds
    for case, count in zip(hidden, looks[-1]["runs"]):
        if not count or over() or any(failed_in.values()):
            continue
        with cost(costs, case.kind, "warm_s"):
            for arm in fresh:
                if not warm_shape(arm, warming[case.kind], job, warmups):
                    failed_in[arm.name] = "hidden"
        for index in range(count):
            if over() or any(failed_in.values()):
                break
            with cost(costs, case.kind, "time_s"):
                for arm in reversed(fresh) if (begun[case.id] + 1 + index) % 2 else fresh:
                    if time_output(arm, case, job, runs, originals, kept, process=2) is None:
                        failed_in[arm.name] = "hidden"
                        break
        if why := differs(job, [run for run in runs["candidate"] if run["case"] == case.id], checked):
            return {"stage": "full", "kinds": len(hidden), "of": len(hidden), "why": why}, fresh
    if not any(failed_in.values()):
        looks.append(judge(timed_kinds(hidden, runs, costs, job), looks[-1]["look"] + 1, 0.0, rule,
                           job["first_look"] + rule.looks - 1) | {"extra_seconds": time.time() - start})
    return None, fresh


@contextmanager
def cost(costs: dict, kind: str, part: str):
    """Adds the wall time of the block to ``costs[kind, part]``."""
    start = time.time()
    try:
        yield
    finally:
        costs[kind, part] += time.time() - start


def late_checks(arms: list[Arm], checked: dict, pending: list, held: dict, limits: Limits | None, runs: dict,
                cases: dict[str, Case], originals: dict, seed: int, job: dict, states: Stored, late: bool) -> None:
    """The checks that run after the last output: the step and decode checks that the stop rule did not need, then
    the loop checks. They are untimed, and a crash in them fails no output.

    The loop check runs on ``loop_cases`` of the checked cases, drawn now at random, so that the code under test cannot
    know them while it makes its outputs. With step limits in ``limits``, only a case that rule B can still pass is
    drawn.
    """
    checks = CHECKS | job["checks"]
    for arm, case in pending:
        if arm.status == "ok" and not arm.ended:
            record = step_checks(arm, case, originals[case.id], checks["steps"], seed, job, states)
            survived(arm, record)
            states.release(case)
        else:
            record = {"case": case.id, "error": "the arm failed or ended before its checks"}
        checked[arm.name][case.id] = record | ({"late": True} if late else {})
    for arm in arms:
        if arm.name not in checked or arm.status != "ok" or arm.ended:
            continue
        diffs = lambda case_id: [run["diff"] for run in runs[arm.name] if run["case"] == case_id]
        drawn = sorted(case_id for case_id, record in checked[arm.name].items() if "error" not in record
                       and not (limits and limits.steps and rule_b(record, diffs(case_id), limits)))
        count = len(drawn) if checks["loop_cases"] == "all" else min(checks["loop_cases"], len(drawn))
        for case_id in np.random.default_rng(seed).choice(drawn, count, replace=False).tolist():
            record = checked[arm.name][case_id]
            record |= loop_check(arm, cases[case_id], held[arm.name, case_id], record["steps"], job, states)
            record |= {"late": True} if late else {}
            if not survived(arm, record):
                break


def evaluate(job: dict, store, workdir: Path) -> dict:
    cases = load_cases(job, store)
    arms = [arm_at(name, code, index, job, store, workdir) for index, (name, code) in enumerate(job["arms"].items())]
    practice = [case for case in cases if case.group == "practice" and (not job["stop"] or case.kind in job["quick"])
                for _ in range(job["practice_repeats"])]  # the cases that run as whole outputs, before any hidden case
    if job["stop"]:  # then kind by kind, the smallest case first; load_cases has put each practice case first
        rest = [case for case in cases if case not in practice]
        rest = sorted(rest, key=lambda case: (case.kind not in job["quick"], case.size, case.kind))
    else:
        rest = [case for case in cases if case.group == "hidden"]
    order = practice + [case for case in rest for _ in range(job["passes"] if case.group == "hidden" else 1)]
    checks = None if job["checks"] is None else CHECKS | job["checks"]
    checked = {arm.name: {} for arm in arms if checks and arm.name in checks["arms"]}
    held, pending, ended = {}, [], False  # outputs for the loop check; checks that run after the last output
    seed = secrets.randbits(63)
    timed_at = {case.id: position for position, case in enumerate(order)
                if case.group == "hidden" or position < len(practice)}  # the last timed output of each case
    by_id = {case.id: case for case in cases}
    states = Stored(store, job["originals"], [by_id[case_id] for case_id in sorted(timed_at, key=timed_at.get)],
                    len(checked)) if checked else None  # read while the arms load, in the order of their checks
    original = lambda case: np.load(io.BytesIO(store.get(original_key(job["originals"], case))))
    with spent("load"), ThreadPoolExecutor(len(arms) + THREADS) as pool:
        loading = [pool.submit(arm.request, {"op": "load"}, job["load_timeout_s"]) for arm in arms]
        with spent("originals"):  # read while the arms load
            originals = dict(zip([case.id for case in cases], pool.map(original, cases)))
        loaded = [future.result() for future in loading]
    read_weights()
    runs = {arm.name: [] for arm in arms}
    warmups = {arm.name: 0.0 for arm in arms}
    kept = {}  # the outputs to save. They are saved after the last run, so that the saving disturbs no timing.
    failed_in = {arm.name: None if load else "load" for arm, load in zip(arms, loaded)}
    public_log_bytes, stopped, packed, turns, begun = {}, None, None, {"practice": 0, "hidden": 0}, {}
    costs = defaultdict(float)  # the wall time of the warm-ups and of the timed outputs of each kind, in both arms
    rule = Rule(**job["stop"]["rule"]) if job["stop"] else None
    reload = max((load["seconds"] for load in loaded if load), default=0.0)  # what loading the arms again costs
    profiles, profile_errors = {}, {}
    outside = lambda arm, case, limits: limits and not all(within(run["diff"], limits) for run in runs[arm.name]
                                                           if run["case"] == case.id)
    wanted = Limits.of(checks["limits"]) if checks and checks.get("limits") else None
    stop_limits = Limits.of(job["stop"]["limits"]) if job["stop"] else None
    for position, case in enumerate(order):
        alive = [arm for arm in arms if not failed_in[arm.name]]
        if failed_in[arms[0].name] or len(alive) < min(2, len(arms)):  # nothing is left to compare with the first arm
            break
        if case.group == "hidden" and not public_log_bytes:
            public_log_bytes = {arm.name: arm.log_size() for arm in arms}
            packed = pack_caches(arms, job) if job["stop"] else None
        # After the first hidden case, a failure counts as one on a hidden case, and the agent sees no detail of
        # it: the code under test could carry a hidden prompt into the error of a later practice case.
        where = "hidden" if public_log_bytes else case.group
        turns[case.group] += 1
        if case.group == "hidden":  # from one run to the next, and between the first runs of the hidden cases
            begun.setdefault(case.id, len(begun))
            turn = begun[case.id] + sum(run["case"] == case.id for run in runs[alive[0].name])
        else:
            turn = turns[case.group] - 1
        now = []  # the arms whose checks of this case the stop rule needs
        for arm in reversed(alive) if turn % 2 else alive:  # the arm that goes first alternates
            if case.group == "practice" and (position >= len(practice) or arm.name in job["short_warmup"]):
                with cost(costs, case.kind, "warm_s"):
                    warmed = warm_shape(arm, case, job, warmups)
                if not warmed:
                    failed_in[arm.name] = where
                continue
            with cost(costs, case.kind, "time_s") if case.group == "hidden" else nullcontext():
                output = time_output(arm, case, job, runs, originals, kept)
            if output is None:
                failed_in[arm.name] = where
                continue
            if arm.name in checked and timed_at[case.id] == position and (not wanted or outside(arm, case, wanted)):
                held[arm.name, case.id] = output
                if outside(arm, case, stop_limits):
                    now.append(arm)
                else:
                    pending.append((arm, case))
            elif arm.name in checked and timed_at[case.id] == position:
                states.release(case, checked=False)  # its output is within the limits, so it is not checked
        for arm in now:  # after the outputs of both arms, so that the order is the same whichever arm went first
            with spent("checks"):
                record = step_checks(arm, case, originals[case.id], checks["steps"], seed, job, states)
            states.release(case)
            ended |= not survived(arm, record)
            checked[arm.name][case.id] = record | ({"late": True} if public_log_bytes else {})
        profiled = [c for c in practice if c.kind == job["profile"]][:1] if position == len(practice) - 1 else []
        if profiled and not any(failed_in.values()):
            profiles, profile_errors = profile_arms(arms, profiled[0], job)
            for arm in arms:
                if arm.status != "ok":
                    failed_in[arm.name] = where
        if job["stop"] and not any(failed_in.values()):
            quick_done = position == len(practice) - 1
            if ended:
                why = DIFFERS + ", and its single-step checks did not finish"
            elif quick_done:
                why = differs(job, runs["candidate"], list(checked.get("candidate", {}).values()))
            else:  # after the last run of a hidden case
                why = case.group == "hidden" and timed_at[case.id] == position and stop_reason(
                    job, cases, runs, list(checked.get("candidate", {}).values()), rule.extra_seconds - reload)
            if why:
                done = len({case.id for case in order[:position + 1] if case.group == "hidden"})
                stopped = {"stage": "quick" if position < len(practice) else "full", "kinds": done,
                           "of": sum(case.group == "hidden" for case in cases), "why": why}
                break
    looks, fresh = [], []
    if job["stop"] and not stopped and not any(failed_in.values()):
        hidden = [case for case in cases if case.group == "hidden"]
        looks.append(judge(timed_kinds(hidden, runs, costs, job), job["first_look"],
                           rule.extra_seconds - reload, rule, job["first_look"] + rule.looks - 1)
                     | {"extra_seconds": 0.0})
    if checks:
        with spent("checks"):
            late_checks(arms, checked, pending, held, wanted or stop_limits, runs, {case.id: case for case in cases},
                        originals, seed, job, states, late=bool(public_log_bytes))
    if states:
        states.close()
    if looks and looks[-1]["outcome"] == "undecided" and not any(failed_in.values()):
        stopped, fresh = time_again(arms, job, cases, runs, originals, kept, begun, costs, failed_in, warmups,
                                    list(checked.get("candidate", {}).values()), looks, workdir, store, packed)
    result = {}
    for arm, load in zip(arms, loaded):
        arm.stop()
        store.put(f"{job['out']}/logs/{arm.name}.log", arm.log_path.read_bytes())
        # The agent may see the log only up to the first hidden case.
        public = public_log_bytes.get(arm.name, arm.log_size())
        result[arm.name] = summary(arm, load, runs[arm.name], failed_in[arm.name], public, warmups[arm.name])
        if arm.name in profiles:
            profile = profiles[arm.name] | {"device": load["device"]}
            store.put(f"{job['out']}/profiles/{arm.name}.json", json.dumps(profile, indent=1).encode())
        if arm.name in profile_errors:
            result[arm.name]["profile_error"] = profile_errors[arm.name]
        if arm.name in checked:
            result[arm.name]["checks"] = {"seed": seed, "cases": sorted(checked[arm.name].values(),
                                                                        key=lambda record: timed_at[record["case"]])}
    for arm in fresh:  # the pair of processes of the second look
        arm.stop()
        store.put(f"{job['out']}/logs/{arm.name}-again.log", arm.log_path.read_bytes())
        if arm.status != "ok":
            result[arm.name] |= {"status": arm.status, "error": arm.error, "failed_in": "hidden"}
    if stopped:
        result["candidate"]["stopped"] = stopped
    if looks:
        result["candidate"]["looks"] = looks
    if packed is not None or "hidden" not in job["groups"]:
        save_caches(arms, job, store, packed)
    with spent("save_images"), ThreadPoolExecutor(THREADS) as pool:
        list(pool.map(lambda item: store.put(*output_key(job, *item[0], item[1])), kept.items()))
    return result


def make_profile(job: dict, store, workdir: Path) -> dict:
    """Profiles one output of the practice case of every kind, each after a warm-up of its shape."""
    (name, code), = job["arms"].items()
    arm = arm_at(name, code, 0, job, store, workdir)
    load = arm.request({"op": "load"}, job["load_timeout_s"])
    read_weights()
    trace = arm.out / "trace.json"
    errors = profile_kinds(arm, load, job, store, trace) if load else {}
    arm.stop()
    save_caches([arm], job, store)
    store.put(f"{job['out']}/logs/{name}.log", arm.log_path.read_bytes())
    if trace.exists():
        store.put(f"{job['out']}/trace.json.gz", gzip.compress(trace.read_bytes()))
    made = bool(store.keys(f"{job['out']}/profiles/{name}/"))
    return {name: summary(arm, load, [], None if made else "practice", arm.log_size())
            | ({"profile_kinds_errors": errors} if errors else {})}


def cache_files(arm: Arm) -> int:
    return sum(len(names) for cache in CACHE_FOLDERS for _, _, names in os.walk(arm.home / cache))


def profile_load(job: dict, store, workdir: Path) -> dict:
    """Loads the code three times and makes no output: alone with a profiler, alone again, then two copies at once.

    The first load reads the weights for the first time on this machine. The last one shows how much two loads
    slow each other. A compile cache that gets files during a load did not hold every kernel that the load needs.
    The stacks of the first load go to the store as ``load_stacks.txt``.
    """
    (name, code), = job["arms"].items()
    rounds, first = [], None
    for index, (copies, profiled) in enumerate(((1, True), (1, False), (2, False))):
        arms = [arm_at(name, code, copy, job, store, workdir / f"{index}-{copy}") for copy in range(copies)]
        before = [cache_files(arm) for arm in arms]
        request = {"op": "load", "profile": str(arms[0].out / "home" / "load_stacks.txt") if profiled else None}
        with ThreadPoolExecutor(copies) as pool:
            loads = list(pool.map(lambda arm: arm.request(request, job["load_timeout_s"]), arms))
        for arm in arms:
            arm.stop()
        first = first or (arms[0], loads[0])
        rounds.append({"copies": copies, "profiled": profiled, "seconds": [load and load["seconds"] for load in loads],
                       "cache_files": [[count, cache_files(arm)] for count, arm in zip(before, arms)]})
    arm, load = first
    store.put(f"{job['out']}/logs/{name}.log", arm.log_path.read_bytes())
    if load:
        made = {"rounds": rounds, "functions": load["functions"], "device": load["device"]}
        store.put(f"{job['out']}/load_profile.json", json.dumps(made, indent=1).encode())
        store.put(f"{job['out']}/load_stacks.txt", (arm.out / "home" / "load_stacks.txt").read_bytes())
    return {name: summary(arm, load, [], None if load else "load", arm.log_size())}


MODES = {"originals": make_originals, "evaluate": evaluate, "profile": make_profile, "load": profile_load}


def check_gpu(job: dict) -> None:
    """Stops a job that runs on other GPUs than it asked for: their timings are not those of its GPU."""
    found = machine.gpu_name()
    if found is None or gpu_type(found) != gpu_type(job["gpu"]):
        raise RuntimeError(f"The job asked for {job['gpu']} and runs on {found or 'no NVIDIA GPU'}.")


def host() -> dict | None:
    """``machine.host``, or None when it fails: it only describes the machine, and the job goes on without it."""
    try:
        return machine.host()
    except Exception:
        traceback.print_exc()
        return None


def run_job(job: dict, workdir: Path) -> None:
    lock = machine.data() / "arms.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with open(lock, "a") as file:  # one job at a time uses the fixed folders of the arms
        fcntl.flock(file, fcntl.LOCK_EX)
        run_locked(job, workdir)


def run_locked(job: dict, workdir: Path) -> None:
    job = DEFAULTS | job
    store = open_store(job.get("store"))
    started = time.time()
    SPENT.clear()
    result = {"job": {key: value for key, value in job.items() if key != "store"}, "started": started}
    stop = None  # a Ctrl-C, an exit or a HarnessError, raised again once the result is written
    try:
        if job.get("gpu", "cpu") != "cpu":
            check_gpu(job)
            result["host"] = host()
        AHEAD.append(read_ahead(job))
        result["arms"] = MODES[job["mode"]](job, store, workdir)
        cases = load_cases(job, store)
        result["cases"] = [{"id": c.id, "group": c.group, "kind": c.kind} | c.params for c in cases]
    except BaseException as error:  # any failure is recorded, so that the caller never waits for a missing file
        result["harness_error"] = traceback.format_exc()
        stop = None if isinstance(error, Exception) and not isinstance(error, HarnessError) else error
    if machine_root():  # a process that the code under test left behind, also one that left its process group
        end_all(UNPRIVILEGED)
    read_weights()
    result["seconds"] = time.time() - started
    result["harness_seconds"] = dict(SPENT)
    store.put(f"{job['out']}/result.json", json.dumps(result, indent=1).encode())
    if stop is not None:
        raise stop


@entry
def main() -> None:
    jobs = json.loads(Path(sys.argv[1]).read_text())
    for job in jobs if isinstance(jobs, list) else [jobs]:
        with tempfile.TemporaryDirectory() as workdir:
            Path(workdir).chmod(0o755)  # an arm that runs as another user must reach its own folder
            run_job(job, Path(workdir))


if __name__ == "__main__":
    main()
