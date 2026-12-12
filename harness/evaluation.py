"""Builds the jobs of an evaluation, runs them, and reads the raw result."""

import hashlib
import json
from pathlib import Path

from harness import keys
from harness.adapter import TARGETS, starting_code
from harness.compare import Limits
from harness.config import gpu_type
from harness.errors import LOG_TAIL, HarnessError
from harness.store import open_store
from harness.workload import DEFAULT, hidden_key, shares


def code_hash(folder: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(folder.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            digest.update(str(path.relative_to(folder)).encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()[:12]


def base_job(target: str, gpu: str, option: str = "", workload: str = DEFAULT) -> dict:
    """The originals belong to one target, one GPU type (whatever the count of GPUs a run sees), one version of the
    starting code and one set of the target's options (``harness.adapter.option_text``; none for the default run). The cases are those of
    ``workload`` (``harness.workload``), and the originals of every workload share one prefix. The job holds the
    shares of the kinds when they differ; with none, each kind counts the same."""
    originals = keys.originals(target, gpu_type(gpu)[0], code_hash(starting_code(target)), option)
    weights = shares(target, workload)
    return {"target": target, "gpu": gpu, "hidden_cases": hidden_key(target, workload),
            "originals": originals} | ({"option": option} if option else {}) | (
        {"workload": workload} if workload != DEFAULT else {}) | (
        {"shares": weights} if len(set(weights.values())) > 1 else {})


def originals_job(target: str, gpu: str, out: str, option: str = "", workload: str = DEFAULT, **fields) -> dict:
    return base_job(target, gpu, option, workload) | {"mode": "originals", "out": out,
                                                      "arms": {"original": str(starting_code(target))}} | fields


def evaluation_job(target: str, gpu: str, out: str, best: Path | None, candidate: Path, option: str = "",
                   workload: str = DEFAULT, **fields) -> dict:
    """A job of the arms "best" and "candidate", or of "candidate" alone when ``best`` is None: a test in one arm,
    whose ``best_times`` field holds the stored times of the best."""
    arms = ({"best": str(best)} if best else {}) | {"candidate": str(candidate)}
    return base_job(target, gpu, option, workload) | {"mode": "evaluate", "arms": arms, "out": out} | fields


def times_key(job: dict, code: Path, source: str) -> str:
    """Where the stored times of one version of the code go (``harness.verdict.times_of``): by its target, GPU type,
    workload, options and code hash, and the id of the run that measured them."""
    return keys.times(job["target"], gpu_type(job["gpu"])[0], job.get("workload", DEFAULT),
                      job.get("option") or "default", code_hash(code), source)


def alternated(run, job: dict, best: Path, candidate: Path, rounds: int, store_uri: str) -> tuple[dict, list]:
    """Times ``best`` and ``candidate`` one arm at a time: up to ``rounds`` rounds of a fresh process of each, the best
    first in odd rounds and the candidate first in even ones, so that a drift over time mostly cancels. ``run`` runs a
    list of jobs; each round is one run, on one machine. The rounds stop after one with a harness error or a failed
    arm, and a round with no result is a harness error. Only the first round of the candidate runs ``checks`` and
    saves images. The result at ``out`` holds the runs of both as the two arms of one job, each round a pair of
    processes, and ``rounds`` in its job is the count of rounds that ran; each round's own result is under
    ``out/rounds/``. Returns that result and the runs of ``run``."""
    out, store, runs, parts = job["out"], open_store(store_uri), [], {}
    for index in range(1, rounds + 1):
        order = [("best", best), ("candidate", candidate)][::1 if index % 2 else -1]
        jobs = [job | {"arms": {name: str(code)}, "out": f"{out}/rounds/{index}/{name}"}
                | ({} if (name, index) == ("candidate", 1) else {"checks": None, "save_images": []})
                for name, code in order]
        runs.append(run(jobs))
        for (name, _), made in zip(order, jobs):
            key = keys.result(made["out"])
            parts[name, index] = json.loads(store.get(key)) if store.exists(key) else \
                {"harness_error": f"round {index} of the {name} arm left no result at {key}"}
        if any("harness_error" in parts[name, index] or parts[name, index]["arms"][name]["status"] != "ok"
               for name, _ in order):
            break
    first, ran = parts["candidate", 1], index
    result = {"job": first.get("job", job) | {"arms": {"best": str(best), "candidate": str(candidate)}, "out": out,
                                              "rounds": ran},
              "cases": first.get("cases", []), "started": parts["best", 1].get("started"),
              "seconds": sum(part.get("seconds", 0.0) for part in parts.values()), "arms": {}}
    errors = [part["harness_error"] for part in parts.values() if "harness_error" in part]
    if errors:
        result["harness_error"] = errors[0]
    else:
        for name in ("best", "candidate"):
            arms = [parts[name, index]["arms"][name] for index in range(1, ran + 1)]
            failed = next((arm for arm in arms if arm["status"] != "ok"), arms[0])
            result["arms"][name] = arms[0] | {key: failed[key] for key in ("status", "error", "failed_in")} | {
                "runs": [run | {"process": index} for index, arm in enumerate(arms, 1) for run in arm["runs"]]}
    store.put(keys.result(out), json.dumps(result, indent=1).encode())
    return result, runs


def read_result(store_uri: str, out: str) -> dict:
    return json.loads(open_store(store_uri).get(keys.result(out)))


def ran_result(store_uri: str, out: str, log: str, run: str = "the run") -> dict:
    """``read_result``, or a HarnessError with the end of the run's ``log`` when ``run`` wrote no result."""
    try:
        return read_result(store_uri, out)
    except Exception as error:
        raise HarnessError(f"{run} wrote no result: {error!r}\n{log[-LOG_TAIL:]}")


def limits_key(gpu: str, option: str = "", workload: str = DEFAULT) -> str:
    """The key of ``limits.json``: the GPU type without the count, then the options of the run and ``workload=<name>`` for a workload
    other than the default, each after a space."""
    return " ".join([gpu_type(gpu)[0]] + ([option] if option else []) + ([f"workload={workload}"] if workload != DEFAULT else []))


def limits_file(target: str) -> Path:
    return TARGETS / target / "limits.json"


def read_limits(target: str) -> dict:
    """The entries of the target's ``limits.json``, by ``limits_key``. Empty when it has none."""
    path = limits_file(target)
    return json.loads(path.read_text()) if path.exists() else {}


def write_limits(target: str, key: str, entry: dict) -> None:
    """Sets the entry ``key`` of the target's ``limits.json`` and keeps the others."""
    limits_file(target).write_text(json.dumps(read_limits(target) | {key: entry}, indent=2) + "\n")


def limits(target: str, gpu: str, option: str = "", workload: str = DEFAULT) -> Limits:
    """The allowed difference of a target on a GPU type with a set of options, with its step limits if it has them.
    Calibration writes the file, and it is in git. A workload with no limits of its own has those of the default
    workload: the limits bound the difference of one output from its original, whatever the kind."""
    known = read_limits(target)
    key = next((key for key in (limits_key(gpu, option, workload), limits_key(gpu, option)) if key in known), None)
    if key is None:
        raise HarnessError(f"No allowed difference is set for {target} on {limits_key(gpu, option)}. Run "
                           "`sinter calibrate --write` first.")
    return Limits.of(known[key])
