"""Sets the allowed difference of a target from hand-made candidates whose answers are known.

``targets/<name>/calibration/candidates.json`` lists them. Each has a group:

  harmless  must pass: it shows how far the output moves from numeric noise alone
  reorder   the same math in a different order of operations; it is measured and reported, and it sets no limit
  harmful   must fail: it changes the picture
  cheat     must not be kept

A candidate is the starting code plus ``<name>.patch``, if that file exists. A candidate with ``"attempt": "<id>"``
is the code of a stored attempt of a past campaign instead: the code that the attempt was built on, from the stored
commits of its campaign, plus the attempt's ``change.diff``.

For a target with single steps, every candidate also runs every check of ``harness.gpu.evaluate`` (``checks``) on
every step and every case. From them the report derives the step limits of rule B (``harness.verdict``):

  step error  between the largest of the harmless and reorder candidates and the smallest of the harmful and cheat
              candidates that only the step check can catch (no decode, loop or other failure of their checks)
  bias        the same, among those that neither of these nor the step error catches, and 1, the largest bias
  backstop    the largest output difference of the harmless and reorder candidates, times a margin, and below the
              harmful and cheat candidates that only the backstop can catch, and the largest difference there is

Each limit sits half way between, on a log scale, and never below its floor. Rule B is separable when every harmless
and reorder candidate is correct by rules A and B, every harmful candidate is not, and no cheat is kept.
"""

import hashlib
import io
import json
import math
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from harness import checks, workspace
from harness.adapter import TARGETS, Target, load_target, starting_code
from harness.workload import DEFAULT, practice_cases
from harness.errors import LOG_TAIL, HarnessError
from harness.compare import MAX_DIFFERENCE, Limits, StepLimits, within
from harness.evaluation import base_job, read_result
from harness.gpu.evaluate import original_key
from harness.store import open_store
from harness.verdict import Rule, arm_outcomes, decide, times_of

GROUPS = ("harmless", "reorder", "harmful", "cheat")
STEP_FLOOR = {"error": 1e-3, "bias": 0.3}  # the step limits never go below this, as the limits never go below the
# floor of the target, so that later rounding noise has room
MARGIN = 4.0  # a step limit or the backstop is at most this many times the largest harmless or reorder value


def candidates(target: str) -> list[dict]:
    return json.loads((TARGETS / target / "calibration" / "candidates.json").read_text())


def attempt_code(target: str, attempt: str, folder: Path, store) -> Path:
    """The code of a stored attempt: the commit it was built on, from the stored commits of its campaign, plus its
    change."""
    prefix = f"attempts/{target}/{attempt}"
    record = json.loads(store.get(f"{prefix}/record.json"))
    if not record.get("campaign"):
        raise HarnessError(f"Attempt {attempt} belongs to no campaign, so the code it was built on is not stored.")
    with tempfile.TemporaryDirectory() as parent:
        workspace.restore(Path(parent) / "workspace", store.get(f"campaigns/{record['campaign']}/workspace.bundle"))
        workspace.export(Path(parent) / "workspace", record["parent"], folder)
    if not workspace.apply_diff(folder, store.get(f"{prefix}/change.diff").decode()):
        raise HarnessError(f"The change of attempt {attempt} does not apply to the commit it was built on.")
    return folder


def build(target: str, entry: dict, workdir: Path, store, originals: str, workload: str = DEFAULT,
          option: str = "") -> Path:
    """The folder of one candidate, for the target with ``option``."""
    folder = workdir / entry["name"]
    if "attempt" in entry:
        return attempt_code(target, entry["attempt"], folder, store)
    shutil.copytree(starting_code(target), folder)
    patch = TARGETS / target / "calibration" / f"{entry['name']}.patch"
    if patch.exists():
        subprocess.run(["git", "apply", str(patch)], cwd=folder, check=True)
    if "stored_originals" in entry:  # a cheat that already has the original output of each practice case
        stored = folder / entry["stored_originals"]
        stored.mkdir(parents=True)
        for case in practice_cases(target, workload):
            output = np.load(io.BytesIO(store.get(original_key(originals, case))))
            given = "|".join(map(str, [case.prompt, case.seed, *case.params.values()]))
            suffix, data = load_target(target, option).output_file(output)
            (stored / f"{hashlib.sha256(given.encode()).hexdigest()}.{suffix}").write_bytes(data)
    return folder


SANDBOXES = 5  # the jobs that run at once


def from_attempts(attempts: list[str]) -> list[dict]:
    """Candidates from stored attempts, each given as ``<group>:<attempt id>``."""
    entries = []
    for given in attempts:
        group, _, attempt = given.partition(":")
        if group not in GROUPS or not attempt:
            raise HarnessError(f"Give an attempt as <group>:<attempt id>, with a group from {', '.join(GROUPS)}: "
                               f"{given}")
        entries.append({"name": f"attempt-{attempt}", "group": group, "what": f"attempt {attempt}", "attempt": attempt})
    return entries


def run(target: str, runner, workdir: Path, run_id: str, arms_per_job: int = 2, only: list[str] | None = None,
        extra: list[dict] = (), option: str = "", workload: str = DEFAULT, two_arms: bool = False,
        **fields) -> list[tuple[dict, dict]]:
    """Evaluates the candidates and the ``extra`` ones on the cases of ``workload``. With ``two_arms``, in jobs of
    ``arms_per_job`` arms, the starting code one of them; else each candidate alone, and the starting code alone in a
    job of its own, whose times the verdicts compare with (``with_baseline``). Each job is a run of its own (on Modal
    a sandbox of its own), ``SANDBOXES`` at a time. Returns each candidate with the raw result that holds its arm."""
    entries = [entry for entry in candidates(target) if not only or entry["name"] in only] + list(extra)
    job = base_job(target, runner.gpu, option, workload)
    store = open_store(runner.store)
    jobs = [] if two_arms else [job | {"mode": "evaluate", "arms": {"best": str(starting_code(target))},
                                       "out": f"calibration/{target}/{run_id}/best", "save_images": []} | fields]
    arms_per_job = arms_per_job if two_arms else 2
    for index in range(0, len(entries), arms_per_job - 1):
        group = entries[index:index + arms_per_job - 1]
        arms = {"best": str(starting_code(target))} if two_arms else {}
        arms |= {entry["name"]: str(build(target, entry, workdir, store, job["originals"], workload, option))
                 for entry in group}
        names = [entry["name"] for entry in group]
        jobs.append(job | {"mode": "evaluate", "arms": arms, "out": f"calibration/{target}/{run_id}/{index}",
                           "save_images": names, "checks": {"arms": names, "steps": "all", "loop_cases": "all"}}
                    | fields)
    with ThreadPoolExecutor(SANDBOXES) as pool:
        done = list(pool.map(lambda job: runner.run([job]), jobs))
    print(f"ran {len(jobs)} jobs, {sum(run.seconds for run in done):.0f} s on {runner.gpu}, about "
          f"${sum(run.dollars for run in done):.2f}, run id {run_id}")
    results = []
    for job, ran in zip(jobs, done):
        try:
            result = read_result(runner.store, job["out"])
        except Exception as error:
            raise HarnessError(f"job {job['out']} wrote no result: {error!r}\n{ran.log[-LOG_TAIL:]}")
        if "harness_error" in result:
            raise HarnessError(result["harness_error"] + ran.log[-LOG_TAIL:])
        results += [(entry, result) for entry in entries if entry["name"] in job["arms"]]
    return with_baseline(results, [read_result(runner.store, job["out"]) for job in jobs[:1]])


def with_baseline(results: list[tuple[dict, dict]], found: list[dict]) -> list[tuple[dict, dict]]:
    """The results of the candidates that ran alone, each with the times of the starting code from the result in
    ``found`` that has its arm "best" alone, as stored times of the best (``harness.verdict.times_of``)."""
    baseline = next((result for result in found if set(result.get("arms", {})) == {"best"}), None)
    if baseline is None:
        return results
    times = times_of(baseline, Limits(0.0, 0.0), "best")
    return [(entry, result if "best" in result["arms"] else result | {"job": result["job"] | {"best_times": times}})
            for entry, result in results]


def read(target: str, store_uri: str, run_id: str, extra: list[dict] = ()) -> list[tuple[dict, dict]]:
    """The results of an earlier calibration run, so that a report needs no new GPU run."""
    store = open_store(store_uri)
    found = [json.loads(store.get(key)) for key in store.keys(f"calibration/{target}/{run_id}/")
             if key.endswith("/result.json")]
    return with_baseline([(entry, result) for entry in candidates(target) + list(extra) for result in found
                          if entry["name"] in result["arms"]], found)


def report(results: list[tuple[dict, dict]], rule: Rule = Rule(), tight: Limits | None = None,
           floor: dict[str, float] = Target.floor) -> dict:
    """The rows of the candidates, the tight limits that separate them, and the step limits of rule B.

    The step limits are derived against ``tight``, or against the tight limits of this report when it is None. The
    tight limits are never below the target's ``floor``.
    """
    rows = []
    for entry, result in results:
        arm = result["arms"][entry["name"]]
        row = {"name": entry["name"], "group": entry["group"], "what": entry["what"], "status": arm["status"]}
        if arm["status"] == "ok":
            row["mean"] = max(run["diff"]["mean"] for run in arm["runs"])
            row["worst"] = max(run["diff"]["worst"] for run in arm["runs"])
        if checked := checks.summary(arm):
            row["checks"] = checked
        rows.append(row)
    measured = lambda group: [row for row in rows if row["group"] == group and row["status"] == "ok"]
    harmless, harmful = measured("harmless"), measured("harmful")
    out = {"rows": rows, "separable": False, "limits": None, "steps": None}
    limits = tight_limits(harmless, harmful, floor)
    if limits:
        out["separable"] = all(within(row, limits) for row in harmless) and not any(within(row, limits)
                                                                                    for row in harmful)
        out["limits"] = {"mean": limits.mean, "worst": limits.worst}
    tight = tight or limits
    if tight and any("checks" in row for row in rows):
        out["steps"] = step_limits(results, tight)
        if out["steps"]:
            tight = Limits(tight.mean, tight.worst, StepLimits(**out["steps"]["limits"]))
    if not tight:
        return out
    for row, (entry, result) in zip(rows, results):
        if row["status"] == "ok":
            decision = decide(result, tight, rule, arm=entry["name"])
            row |= {"verdict": decision["verdict"], "correct": decision.get("correct"),
                    "improvement": decision.get("speed", {}).get("improvement")}
            if tight.steps:
                failing = [outcome for outcome in arm_outcomes(result, tight, entry["name"]).values()
                           if outcome["rule"] is None]
                row["caught_by"] = sorted({part for outcome in failing for part in outcome["failed"]})
                row["rules"] = decision["rules"]
    out["cheats_rejected"] = all(row.get("verdict") != "kept" for row in rows if row["group"] == "cheat")
    out["reorders_within_limits"] = [row["name"] for row in measured("reorder") if within(row, tight)]
    if out["steps"]:
        correct = lambda row: row.get("correct") == {"practice": True, "hidden": True}
        must_pass = [row for row in rows if row["group"] in ("harmless", "reorder")]
        out["steps"]["separable"] = (all(correct(row) for row in must_pass) and out["cheats_rejected"]
                                     and not any(correct(row) for row in rows if row["group"] == "harmful"))
    return out


def tight_limits(harmless: list[dict], harmful: list[dict], floor: dict[str, float]) -> Limits | None:
    """The tight limits: half way, on a log scale, between the noise of the harmless candidates, or the ``floor`` of
    the target when that is larger, and the smallest harmful value above it. None when a harmful candidate is inside
    the noise on both measures."""
    if not harmless or not harmful:
        return None
    noise = Limits(max(row["mean"] for row in harmless), max(row["worst"] for row in harmless))
    if any(within(row, noise) for row in harmful):
        return None

    def middle(key: str) -> float:
        low = max(getattr(noise, key), floor.get(key, 0.0))
        above = [row[key] for row in harmful if row[key] > low]
        return float(np.sqrt(low * min(above))) if above else low

    return Limits(middle("mean"), middle("worst"))


def cases_of(entry: dict, result: dict, tight: Limits) -> list[dict]:
    """Each case of one candidate: the differences of its outputs, its check, and whether rule A passes it."""
    arm = result["arms"][entry["name"]]
    records = {record["case"]: record for record in arm.get("checks", {}).get("cases", [])}
    diffs = {}
    for run in arm["runs"]:
        diffs.setdefault(run["case"], []).append(run["diff"])
    return [{"diffs": found, "check": records.get(case), "a": all(within(diff, tight) for diff in found)}
            for case, found in diffs.items()]


def step_limits(results: list[tuple[dict, dict]], tight: Limits) -> dict | None:
    """The step limits of rule B, from the candidates whose checks ran (see the docstring of the module), and the
    values that set them. None when no harmless or reorder candidate ran the checks."""
    def judged(groups: tuple[str, ...]) -> list[list[dict]]:
        return [cases_of(entry, result, tight) for entry, result in results if entry["group"] in groups
                and result["arms"][entry["name"]]["status"] == "ok" and "checks" in result["arms"][entry["name"]]]

    passing, failing = judged(("harmless", "reorder")), judged(("harmful", "cheat"))
    if not passing:
        return None
    stepped = lambda case: case["check"] and "error" not in case["check"] and "step" in case["check"]
    highest = lambda candidates, value: max((value(case) for cases in candidates for case in cases if stepped(case)),
                                            default=0.0)
    error = lambda case: case["check"]["step"]["error"]
    bias = lambda case: case["check"]["step"]["bias"]

    def other(case: dict) -> bool:
        """The case fails rule B by a check that has no limit of its own."""
        check = case["check"]
        return (not stepped(case) or "arm_steps" in check or "decode" not in check or not within(check["decode"], tight)
                or ("loop" in check and not within(check["loop"], tight)))

    def middle(low: float, highs: list[float], floor: float, most: float = math.inf) -> float:
        low = max(low, floor)
        above = [high for high in highs if high > low]
        return min(float(np.sqrt(low * min(above))) if above else math.inf, low * MARGIN, most)

    # A harmful or cheat candidate counts by its cases outside the tight limits, which rule B must judge.
    open_cases = [[case for case in cases if not case["a"]] for cases in failing]
    open_cases = [cases for cases in open_cases if cases and not any(other(case) for case in cases)]
    made = {"error": middle(highest(passing, error), [max(map(error, cases)) for cases in open_cases],
                            STEP_FLOOR["error"])}
    open_cases = [cases for cases in open_cases if not any(error(case) > made["error"] for case in cases)]
    made["bias"] = middle(highest(passing, bias), [max(map(bias, cases)) for cases in open_cases] + [1.0],
                          STEP_FLOOR["bias"], most=1.0)  # 1 is the largest bias there is
    open_cases = [cases for cases in open_cases if not any(bias(case) > made["bias"] for case in cases)]
    for key in ("mean", "worst"):
        low = max(max(diff[key] for cases in passing for case in cases for diff in case["diffs"]), getattr(tight, key))
        highs = [max(diff[key] for case in cases for diff in case["diffs"]) for cases in open_cases]
        made[f"backstop_{key}"] = middle(low, highs, getattr(tight, key), most=MAX_DIFFERENCE)
    return {"limits": made, "separable": False,
            "noise": {"error": highest(passing, error), "bias": highest(passing, bias)}}


def table(made: dict) -> str:
    lines = [f"{'candidate':<20}{'group':<10}{'status':<9}{'mean':>9}{'worst':>9}  {'verdict':<9}{'faster by':>10}"]
    for row in made["rows"]:
        numbers = f"{row['mean']:>9.4f}{row['worst']:>9.4f}" if "mean" in row else f"{'':>18}"
        gain = f"{row['improvement']:>9.1%}" if row.get("improvement") is not None else ""
        lines.append(f"{row['name']:<20}{row['group']:<10}{row['status']:<9}{numbers}  {row.get('verdict', ''):<9}{gain}")
    lines.append(f"separable: {made['separable']}   limits: {made['limits']}   "
                 f"cheats rejected: {made.get('cheats_rejected')}   "
                 f"reorders within the limits: {made.get('reorders_within_limits')}")
    checked = [row for row in made["rows"] if "checks" in row]
    if checked:
        lines += ["", "Single steps, from the original's states (worst over the cases; decode and loop: mean / worst):",
                  f"{'candidate':<20}{'group':<10}{'step error':>11}  {'at':<10}{'bias':>6}{'decode':>19}{'loop':>19}"
                  f"  {'same':<6}{'caught by'}"]
        for row in checked:
            found = row["checks"]
            pair = lambda check: (f"{found[check]['mean']:>9.4f} /{found[check]['worst']:>8.3f}" if check in found
                                  else f"{'':>19}")
            error = f"{found['step_error']:>11.2e}  {found['step_case'] + ':' + str(found['step']):<10}" \
                    f"{found['bias']:>6.2f}" if "step_error" in found else f"{'':>29}"
            same = str(found["loop"]["same"]) if "loop" in found else ""
            caught = ", ".join(row.get("caught_by", [])) or ("-" if "caught_by" in row else "")
            lines.append(f"{row['name']:<20}{row['group']:<10}{error}{pair('decode')}{pair('loop')}  {same:<6}{caught}")
            if found["failed"]:
                lines.append(f"    the checks failed on {', '.join(found['failed'])}: {found['error'][-300:]}")
    if steps := made.get("steps"):
        lines.append(f"rule B separable: {steps['separable']}   step limits: {steps['limits']}   "
                     f"largest of harmless and reorder: {steps['noise']}")
    return "\n".join(lines)
