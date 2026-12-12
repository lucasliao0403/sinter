"""The timed outputs of the arms of an evaluation, the stop rule that reads them, and the second look of a test whose
gain is undecided (``stop`` of a job, ``harness.gpu.job``)."""

import time
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from harness.cases import Case
from harness.compare import Limits
from harness.gpu.arm import Arm
from harness.gpu.job import difference, spent
from harness.gpu.slots import arm_at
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
