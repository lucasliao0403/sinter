"""The single-step checks of an arm (``checks`` of a job, ``harness.gpu.job``), against the states that the originals
run stored, and the chain of single steps that stores those states."""

import io
import json
import math
import threading
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import numpy as np

from harness import keys
from harness.cases import Case
from harness.checks import rule_b
from harness.compare import Limits
from harness.gpu.arm import Arm
from harness.gpu.job import CHECKS, THREADS, Evaluation, difference, spent, to_npy

STATE_BYTES = 2 * 2**30  # the stored states that the single-step checks hold in memory at most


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
        list(pool.map(lambda item: store.put(keys.original_state(job["originals"], case, item[0]), to_npy(item[1])),
                      enumerate(states)))
    chain = {"case": case.id, "steps": steps, "diff": difference(job, decoded, output),
             "same": bool(np.array_equal(decoded, output))}
    store.put(keys.original_state(job["originals"], case, "chain"), json.dumps(chain).encode())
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
        key = keys.original_state(self.prefix, case, "chain")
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
        return np.load(io.BytesIO(self.store.get(keys.original_state(self.prefix, self.cases[case_id], index))))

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
    output. The fields are described under ``checks`` in ``harness.gpu.job``."""
    stored = lambda index: states.state(case, index)
    made, steps = {"case": case.id}, states.steps(case)
    if steps is None:
        return made | {"error": "the originals run stored no states of this case"}
    offered = step_count(arm, case, job)
    made |= {"steps": steps} | ({"arm_steps": offered} if offered != steps else {})
    if not offered:
        return made | {"error": "the code offers no single steps" if arm.status == "ok" else arm.error}
    rng = np.random.default_rng([seed, int(keys.case_digest(case), 16)])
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


def late_checks(arms: list[Arm], pending: list, limits: Limits | None, ev: Evaluation, late: bool) -> None:
    """The checks that run after the last output: the step and decode checks that the stop rule did not need, then
    the loop checks. They are untimed, and a crash in them fails no output.

    The loop check runs on ``loop_cases`` of the checked cases, drawn now at random, so that the code under test cannot
    know them while it makes its outputs. With step limits in ``limits``, only a case that rule B can still pass is
    drawn.
    """
    job, checked, states = ev.job, ev.checked, ev.states
    checks = CHECKS | job["checks"]
    for arm, case in pending:
        if arm.status == "ok" and not arm.ended:
            record = step_checks(arm, case, ev.originals[case.id], checks["steps"], ev.seed, job, states)
            survived(arm, record)
            states.release(case)
        else:
            record = {"case": case.id, "error": "the arm failed or ended before its checks"}
        checked[arm.name][case.id] = record | ({"late": True} if late else {})
    cases = {case.id: case for case in ev.cases}
    for arm in arms:
        if arm.name not in checked or arm.status != "ok" or arm.ended:
            continue
        diffs = lambda case_id: [run["diff"] for run in ev.runs[arm.name] if run["case"] == case_id]
        drawn = sorted(case_id for case_id, record in checked[arm.name].items() if "error" not in record
                       and not (limits and limits.steps and rule_b(record, diffs(case_id), limits)))
        count = len(drawn) if checks["loop_cases"] == "all" else min(checks["loop_cases"], len(drawn))
        for case_id in np.random.default_rng(ev.seed).choice(drawn, count, replace=False).tolist():
            record = checked[arm.name][case_id]
            record |= loop_check(arm, cases[case_id], ev.held[arm.name, case_id], record["steps"], job, states)
            record |= {"late": True} if late else {}
            if not survived(arm, record):
                break
