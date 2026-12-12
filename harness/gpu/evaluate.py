"""Runs on the GPU box: makes the original outputs, or runs the arms of an evaluation and measures them.

It writes raw numbers only. The verdict is computed from them elsewhere. A job with ``stop`` ends as soon as its
rule says that the candidate cannot be kept. Nothing here is specific to one cloud.

  python -m harness.gpu.evaluate jobs.json

The file holds one job (``harness.gpu.job``) or a list of jobs.

While the arms start, the job reads the target's weight files ahead (``harness.gpu.weights``).

Each arm runs its code from a fixed folder of the machine, with its compile cache (``harness.gpu.slots``).
"""

import gzip
import io
import json
import secrets
import sys
import tempfile
import time
import traceback
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np

from harness import keys, machine
from harness.config import gpu_type
from harness.errors import HarnessError, entry
from harness.workload import practice_cases
from harness.cases import Case
from harness.compare import Limits, within
from harness.gpu.arm import UNPRIVILEGED, Arm, machine_root
from harness.gpu.job import (CHECKS, DEFAULTS, SPENT, THREADS, difference, load_cases, output_key, spent, to_npy,
                              workload)
from harness.gpu.steps import Stored, late_checks, step_checks, step_count, store_states, survived
from harness.gpu.slots import arm_at, cache_files, locked, pack_caches, save_caches
from harness.gpu.weights import AHEAD, read_ahead, read_weights
from harness.gpu.processes import end_all
from harness.store import open_store
from harness.verdict import Rule, early_stop, judge, outcomes, paired, pool, with_shares, with_stored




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
        key, first = keys.original(job["originals"], case), None
        steps = step_count(arm, case, job)
        if store.exists(key):  # an original is made once and never replaced
            if steps and not store.exists(keys.original_state(job["originals"], case, "chain")):  # nor are its states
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
    original = lambda case: np.load(io.BytesIO(store.get(keys.original(job["originals"], case))))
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
    with locked():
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
