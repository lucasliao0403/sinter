"""What happened in one campaign: the outcomes, the times, the costs and the tests. It reads the store only.

``load`` reads a campaign from the store, and ``text`` turns what it read into the report. A campaign that is still
running has no final measurement, and its report says so. A running campaign saves its state at the end of each
session, but its runs and attempts reach the store as they happen. The report counts only the runs that started
before the last save, so that every number comes from that save, and names the newer runs apart.

A run belongs to the campaign that its job names. A run from before jobs named their campaign belongs to it when it
started between the creation of the campaign and its last save.
"""

import calendar
import json
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from harness import backends, keys
from harness.records import load_state
from harness.verdict import arms, kind_table, measured

RUNS = ("attempts", "checks", "profiles")  # the prefixes of the runs that sessions start
THREADS = 32
HYPOTHESIS_CHARS = 100
VERDICTS = ("kept", "rejected", "unfinished", "checkpoint", "error")
ENDS = ("kept", "closed", "open")  # how a project ends, or that it is open


def named(counts: Counter, names: tuple[str, ...]) -> str:
    """The counts of ``names``, then of any other name that an older campaign stored, such as "abandoned"."""
    return ", ".join(f"{counts[name]} {name}" for name in [*names, *sorted(set(counts) - set(names))])


def host_seconds(state: dict, text: str) -> float:
    """A time that the campaign's host wrote in its local time, as seconds since the epoch. Only records and states
    with no ``created_at`` or ``saved_at`` need it."""
    parsed = time.strptime(text, "%Y-%m-%d %H:%M:%S")
    return calendar.timegm(parsed) if state.get("host") == "modal-cpu" else time.mktime(parsed)  # the sandbox is UTC


def saved_at(state: dict) -> float:
    """The time of the last save, as seconds since the epoch."""
    if state.get("saved_at"):
        return state["saved_at"]
    if not state.get("saved"):
        return time.time()
    return host_seconds(state, state["saved"])


def saved(state: dict, result: dict | None, record: dict | None) -> bool:
    """The run is counted in the saved state: the campaign is stopped, or the run started before the last save."""
    if state["stopped"]:
        return True
    if not state.get("saved"):
        return False
    started = result["started"] if result else record.get("created_at") or host_seconds(state, record["created"])
    return started <= saved_at(state)


def belongs(state: dict, result: dict | None, record: dict | None) -> bool:
    if record is not None:
        return record.get("campaign") == state["id"]
    if result is None:
        return False
    if "campaign" in result["job"]:
        return result["job"]["campaign"] == state["id"]
    return state["created"] <= result["started"] <= saved_at(state)


def load(store, campaign_id: str) -> dict:
    """The state, the session outcomes, the runs and the stored results of the scratch scripts of one campaign. The
    reads run in parallel threads."""
    state = load_state(store.get(keys.state(campaign_id)))
    target, read = state["target"], lambda key: json.loads(store.get(key))
    with ThreadPoolExecutor(THREADS) as pool:
        listed = list(pool.map(store.keys, [keys.session(campaign_id), "spend/", keys.run("scratch", target),
                                            *(keys.run(kind, target) for kind in RUNS)]))
        sessions = [key for key in listed[0] if re.fullmatch(r".*/\d+\.json", key)]
        since = time.strftime("%Y%m%d-%H%M%S", time.gmtime(state["created"]))  # spend keys are in UTC
        spent = [key for key in listed[1] if key.split("/")[-1] >= since]
        scripts = [key for key in listed[2] if key == keys.result(keys.run(*keys.run_of(key)))]
        files = [key for listing in listed[3:] for key in listing
                 if key in (keys.result(out := keys.run(*keys.run_of(key))), keys.record(out))]
        outcome_of = backends.get().outcome_of
        outcomes = list(pool.map(lambda key: outcome_of(store.get(key).decode(errors="replace")), sessions))
        entries = list(pool.map(read, spent))
        found = dict(zip(files, pool.map(read, files)))
        scratch = [result for result in pool.map(read, scripts) if result.get("campaign") == campaign_id]
    by_out = {}
    for entry in entries:
        for out in entry["what"]:
            by_out[out] = {"seconds": entry["seconds"] / len(entry["what"]),
                           "dollars": entry["dollars"] / len(entry["what"])}
    runs, unsaved = [], []
    for kind, _, run_id in sorted({keys.run_of(key) for key in files}):
        out = keys.run(kind, target, run_id)
        result, record = found.get(keys.result(out)), found.get(keys.record(out))
        if belongs(state, result, record):
            paid = by_out.get(out) or {"seconds": result["seconds"] if result else 0.0, "dollars": 0.0}
            (runs if saved(state, result, record) else unsaved).append(
                {"where": kind, "id": run_id, "result": result, "record": record, **paid})
    return {"state": state, "sessions": outcomes, "runs": runs, "unsaved": unsaved, "scratch": scratch}


def percent(value: float) -> str:
    return f"{value:.1%}"


def indent(text: str, by: int) -> list[str]:
    return [" " * by + line for line in text.splitlines()]


def stopped_of(result: dict | None) -> dict:
    return ((result or {}).get("arms") or {}).get("candidate", {}).get("stopped") or {}


def failed(result: dict) -> bool:
    """The harness failed, or an arm did."""
    arms = result.get("arms") or {}
    return "harness_error" in result or any(arm.get("status") != "ok" for arm in arms.values())


def head(state: dict) -> list[str]:
    hours = f"{state['sessions']} sessions, {state['seconds'] / 3600:.1f} hours"
    stopped = f"stopped: {state['stopped']}" if state["stopped"] else f"running; last saved {state['saved']}"
    workload = f"     workload {state['workload']}" if state.get("workload") else ""
    mode = ("two arms side by side (--two-arms)" if state.get("two_arms")
            else "one arm, against stored times of the best")
    return [f"campaign {state['id']}{workload}     tests in {mode}", f"{stopped}     {hours}",
            f"cost: GPU ${state['gpu_dollars']:.2f}, agent ${state['agent_dollars']:.2f}"]


def unsaved_lines(state: dict, unsaved: list[dict]) -> list[str]:
    """The runs of the session that is still running. The other sections leave them out."""
    kinds = Counter("attempt" if run["record"] else run["where"].rstrip("s") for run in unsaved)
    lines = [f"NOT SAVED  session {state['sessions'] + 1} is still running; the campaign saves at the end of each "
             "session", "           the other sections leave out its runs: "
             + ", ".join(f"{n} {kind}{'s' if n > 1 else ''}" for kind, n in sorted(kinds.items()))]
    lines += [f"           attempt {run['id']}: {run['record']['verdict']}" for run in unsaved if run["record"]]
    return lines


def result_lines(state: dict, records: list[dict]) -> list[str]:
    counts = Counter(record["verdict"] for record in records)
    lines = ["RESULT   " + named(counts, VERDICTS)]
    final = state.get("final")
    if final and "improvement" in final["decision"].get("speed", {}):
        speed = final["decision"]["speed"]
        shares = " by their shares" if "share" in speed["kinds"][0] else ""
        lines.append(f"         final: {measured(speed)} faster than the starting code on average over "
                     f"the kinds{shares}, verdict {final['decision']['verdict']}, {arms(final['decision'])}")
        lines += indent(kind_table(speed["kinds"]), 9)
    elif final:
        lines.append(f"         final: no time, verdict {final['decision']['verdict']}")
    elif state["stopped"] and state["best"] == state["base"]:
        lines.append("         final: none, since no change was kept")
    else:
        lines.append(f"         final: not measured{'' if state['stopped'] else ' yet'}")
    return lines


def session_lines(state: dict, runs: list[dict]) -> list[str]:
    count = state["sessions"]
    if not count:
        return ["SESSION  none yet"]
    tests = sum(run["seconds"] for run in runs if run["where"] != "profiles") / count
    profiles = sum(run["seconds"] for run in runs if run["where"] == "profiles") / count
    whole, scratch = state["seconds"] / count, state.get("scratch_seconds", 0.0) / count
    return [f"SESSION  {whole / 60:.1f} min on average",
            f"         GPU runs {tests:.0f} s, agent {whole - tests - profiles - scratch:.0f} s, profile runs "
            f"{profiles:.0f} s, scratch runs {scratch:.0f} s"
            "    (per session; the agent's time is what is left after the GPU runs)",
            f"         GPU cost ${state['gpu_dollars'] / count:.2f} per session"]


def test_lines(runs: list[dict]) -> list[str]:
    """A checkpoint of a project is a quick stage, and one that stored nothing failed."""
    tests = [run for run in runs if run["where"] != "profiles" and run["result"]]
    stored = {run["id"] for run in runs if (run["record"] or {}).get("verdict") == "checkpoint"}
    checkpoints = [run for run in tests if run["where"] == "checks" and run["id"] in stored]
    unstored = [run for run in tests if run["where"] == "checks" and run not in checkpoints]
    unrecorded = [run for run in tests if run["where"] == "attempts" and run["record"] is None]
    at_quick = [run for run in unrecorded if stopped_of(run["result"]).get("stage") == "quick"]
    recorded = [run for run in tests if run["record"] is not None]
    early = [run for run in recorded if stopped_of(run["result"]).get("stage") == "full"]
    broken = [run for run in recorded if run not in early and failed(run["result"])]
    lines = [f"TESTS    {len(checkpoints)} stored checkpoints of projects",
             f"         {len(unstored)} failed checkpoints",
             f"         {len(at_quick)} ended at the quick stage",
             f"         {len(unrecorded) - len(at_quick)} failed before the full stage"]
    if early:
        stops = [stopped_of(run["result"]) for run in early]
        whys = Counter(stop["why"] for stop in stops)
        lines.append(f"         {len(early)} stopped early in the full stage, after "
                     f"{np.mean([stop['kinds'] for stop in stops]):.1f} of {max(stop['of'] for stop in stops)} kinds "
                     "on average")
        lines.append("            (" + "; ".join(f"{n}: {why}" for why, n in sorted(whys.items(),
                                                                                      key=lambda item: -item[1])) + ")")
    else:
        lines.append("         0 stopped early in the full stage")
    if broken:
        lines.append(f"         {len(broken)} failed in the full stage")
    lines.append(f"         {len(recorded) - len(early) - len(broken)} ran all kinds")
    looks = [looks_of(run["result"]) for run in recorded]
    more = [made for made in looks if len(made) > 1]
    line = f"         {len(more)} timed more while undecided"
    if more:
        extra = [made[-1]["extra_seconds"] for made in more]
        ends = Counter(made[-1]["outcome"] for made in more)
        line += (f", {np.mean(extra):.0f} s more on average and {max(extra):.0f} s at most; then "
                 + ", ".join(f"{n} {outcome}" for outcome, n in sorted(ends.items())))
    pooled = [run for run in recorded if run["record"].get("pooled")]
    return lines + [line, f"         {len(pooled)} pooled their runs with earlier tests of the same files"]


def looks_of(result: dict | None) -> list[dict]:
    """The looks of a test at its gain."""
    return ((result or {}).get("arms") or {}).get("candidate", {}).get("looks") or []


def medians(scripts: list[dict]) -> str:
    """The median wall time of ``scripts``, from the start of their run to its answer, and the median time in the
    script itself: the rest is the start of its process or warm session."""
    own = [script["seconds"] for script in scripts if "seconds" in script]
    return (f"median {np.median([script['paid_seconds'] for script in scripts]):.1f} s"
            + (f", {np.median(own):.1f} s in the script" if own else ""))


def scratch_lines(state: dict, scripts: list[dict]) -> list[str]:
    """The agent's scripts on the GPU. Their GPU time is that of their sandbox, with its start and its idle time. A
    warm script runs in a warm session that is running, or starts one: new, or restored from its snapshot."""
    lines = [f"SCRATCH  {state.get('scratch_runs', 0)} runs, {state.get('scratch_seconds', 0.0):.0f} s of GPU, "
             f"${state.get('scratch_dollars', 0.0):.2f}"]
    cold = [script for script in scripts if not script.get("warm")]
    warm = [script for script in scripts if script.get("warm")]
    if cold:
        lines.append(f"         {len(cold)} cold, {medians(cold)}")
    if warm:
        running = [script for script in warm if not script["warm"]["new"]]
        started = [script for script in warm if script["warm"]["new"]]
        restored = sum(bool(script["warm"].get("restored")) for script in started)
        lines.append(f"         {len(warm)} warm, {medians(warm)}")
        if running:
            lines.append(f"            {len(running)} in a running warm session, {medians(running)}")
        if started:
            lines.append(f"            {len(started)} started a warm session ({len(started) - restored} new, "
                         f"{restored} restored), {medians(started)}")
    return lines


def rejected_lines(records: list[dict]) -> list[str]:
    rejected = [record for record in records if record["verdict"] == "rejected"]
    gains = [record["decision"]["speed"]["improvement"] for record in rejected
             if "improvement" in record["decision"].get("speed", {})]
    bands = [(f"slower than -1%", lambda gain: gain < -0.01), ("from -1% to 0", lambda gain: -0.01 <= gain < 0),
             ("from 0 to +0.5%", lambda gain: 0 <= gain < 0.005), ("from +0.5% to +1%", lambda gain: 0.005 <= gain < 0.01)]
    counts = [f"{sum(map(test, gains))} {name}" for name, test in bands]
    if faster := sum(gain >= 0.01 for gain in gains):
        counts.append(f"{faster} at +1% or more")
    wrong = sum(any("differs from its original" in reason for reason in record["reasons"]) for record in rejected)
    lines = ["REJECTED " + ", ".join(counts), f"         {wrong} with a wrong output"]
    barred = [record["decision"]["speed"] for record in rejected if "needed" in record["decision"].get("speed", {})]
    if barred:
        within = sum(0 <= speed["improvement"] < speed["needed"] for speed in barred)
        lines.append(f"         {within} faster, but by less than the noise bar of their test")
    if untimed := len(rejected) - len(gains):
        lines.append(f"         {untimed} with no time, since the candidate failed")
    return lines


def long_summary(state: dict) -> list[str]:
    """The strategy sessions, the lists of directions and the projects of a campaign, from its state. Any session
    may store a list. Older states do not name their strategy sessions."""
    lists, projects = state.get("strategies") or [], state.get("projects") or []
    counted = lambda what, numbers: f"{len(numbers)} {what}" + (
        f", in sessions {', '.join(map(str, numbers))}" if numbers else "")
    sessions = counted("lists of directions", [listed["session"] for listed in lists])
    if "strategy_sessions" in state:
        sessions = f"{counted('strategy sessions', state['strategy_sessions'])}; {sessions}"
    ends = Counter(project["status"] for project in projects)
    line = f"{len(projects)} projects: " + named(ends, ENDS)
    line += f"; {sum(project['step'] for project in projects)} project steps"
    if (current := next((project for project in projects if project["status"] == "open"), None)):
        line += f"; open: {current['name']!r}, {current['step']} steps done"
    return [sessions, line]


def long_lines(state: dict) -> list[str]:
    first, *rest = long_summary(state)
    scratch = lambda project, key: sum(step.get(key, 0) for step in project["steps"])
    return [f"LONG     {first}", *(f"         {line}" for line in rest)] + [
        f"         {project['name']!r}: {project['status']} after {project['step']} steps, "
        f"{scratch(project, 'scratch_runs')} scratch runs (${scratch(project, 'scratch_dollars'):.2f})"
        + (f", {project['reason']}" if project["reason"] else "") for project in state.get("projects") or []]


def kept_lines(records: list[dict]) -> list[str]:
    lines = ["KEPT"]
    for record in sorted((record for record in records if record["verdict"] == "kept"),
                         key=lambda record: (record["created"], record["id"])):
        hypothesis = " ".join(record["hypothesis"].split())
        if len(hypothesis) > HYPOTHESIS_CHARS:
            hypothesis = hypothesis[:HYPOTHESIS_CHARS - 3] + "..."
        rules = record["decision"].get("rules") or {}
        by_steps = sum(group["B"] for group in rules.values())
        speed = record["decision"]["speed"]
        spread = f" ± {percent(speed['uncertainty'])}" if "uncertainty" in speed else ""
        lines.append(f"         {record['id']}  {percent(speed['improvement']):>6}{spread} faster  "
                     + ("one arm  " if record["decision"].get("one_arm") else "two arms  ")
                     + (f"project step {record['step']}  " if record.get("project") else "")
                     + (f"rule B on {by_steps} cases  " if by_steps else "") + hypothesis)
    if len(lines) == 1:
        lines[0] += "     none"
    return lines


def problem_lines(sessions: list[dict], runs: list[dict]) -> list[str]:
    errors = sum(bool(session.get("is_error")) for session in sessions)
    harness = sum("harness_error" in run["result"] or (run["result"].get("arms") or {}).get("best", {}).get("status",
                  "ok") != "ok" for run in runs if run["result"])
    return [f"PROBLEMS {errors} sessions with an error, {harness} harness errors"]


def geomean(values: list[float]) -> float:
    return float(np.exp(np.mean(np.log(values))))


def compare_lines(state: dict, other: dict) -> list[str]:
    lines = [f"COMPARE  against {other['id']}: the final measurement of each"]
    if state.get("workload") != other.get("workload"):
        return lines + ["         the campaigns are for different workloads, whose kinds are different requests"]
    mine, theirs = ((s.get("final") or {}).get("decision", {}).get("speed", {}).get("kinds") for s in (state, other))
    if not mine or not theirs:
        return lines + ["         needs a final measurement of both campaigns"]
    theirs = {row["kind"]: row for row in theirs}
    rows = [(row, theirs[row["kind"]]) for row in mine if row["kind"] in theirs]
    size = max([11] + [len(row["size"]) + 2 for row, _ in rows])
    lines.append(f"         {'kind':<6}{'size':<{size}}{'start s':>9}{'other':>9}{'ratio':>7}"
                 f"{'best s':>9}{'other':>9}{'ratio':>7}")
    for row, them in rows:
        lines.append(f"         {row['kind']:<6}{row['size']:<{size}}{row['best_s']:>9.3f}{them['best_s']:>9.3f}"
                     f"{row['best_s'] / them['best_s']:>7.3f}{row['candidate_s']:>9.3f}{them['candidate_s']:>9.3f}"
                     f"{row['candidate_s'] / them['candidate_s']:>7.3f}")
    best = geomean([row["candidate_s"] / them["candidate_s"] for row, them in rows])
    start = geomean([row["best_s"] / them["best_s"] for row, them in rows])
    change = f"{1 - best:.1%} less time" if best <= 1 else f"{best - 1:.1%} more time"
    lines.append(f"         final best, this campaign / the other: {best:.3f} as a geometric mean over "
                 f"{len(rows)} kinds, so {change}")
    lines.append(f"         starting code, this campaign / the other: {start:.3f} as a geometric mean")
    apart = [f"kind {row['kind']} {row['best_s'] / them['best_s']:.1f} times" for row, them in rows
             if abs(np.log(row["best_s"] / them["best_s"])) > np.log(1.1)]
    if apart:
        lines.append(f"         the starting code differs by more than 10% on: {', '.join(apart)}. The gains "
                     "against the starting code are then not comparable between the two campaigns.")
    return lines


def text(loaded: dict, other: dict | None = None) -> str:
    """The report. ``other`` is the state of a second campaign to compare with."""
    state, runs = loaded["state"], loaded["runs"]
    records = [run["record"] for run in runs if run["record"]]
    sections = [head(state), *([unsaved_lines(state, loaded["unsaved"])] if loaded.get("unsaved") else []),
                result_lines(state, records), session_lines(state, runs), test_lines(runs),
                scratch_lines(state, loaded["scratch"]),
                rejected_lines(records), long_lines(state), kept_lines(records),
                problem_lines(loaded["sessions"], runs)]
    if other is not None:
        sections.append(compare_lines(state, other))
    return "\n\n".join("\n".join(section) for section in sections)
