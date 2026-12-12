import importlib.util
import io
import json
import shutil
import subprocess
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
from conftest import FAST, HIDDEN, base_job, edited

from harness.adapter import TARGETS, Target, load_target, starting_code
from harness.workload import practice_cases
from harness.compare import Limits, StepLimits, within
from harness.gpu import evaluate as gpu_evaluate
from harness.gpu import timing
from harness.gpu.evaluate import evaluate, run_job
from harness.gpu.job import DEFAULTS
from harness.gpu.steps import Stored
from harness import keys
from harness.gpu.worker import handle
from harness.store import LocalStore
from harness.verdict import Rule, decide


def fakemodel():
    """The fake model's starting code, as a module of its own."""
    spec = importlib.util.spec_from_file_location("fakemodel_start", starting_code("fake") / "fakemodel.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_chain_of_single_steps_of_the_fake_model_is_its_image(tmp_path):
    target = load_target("fake")
    handle(target, starting_code("fake"), {"op": "load"})
    case = asdict(practice_cases("fake")[1])
    image = tmp_path / "image.npy"
    handle(target, None, {"op": "generate", "case": case, "save": str(image)})
    steps = handle(target, None, {"op": "steps", "case": case})["steps"]
    state = tmp_path / "state.npy"
    assert handle(target, None, {"op": "start", "case": case, "save": str(state)}) == {}
    for index in range(steps):
        handle(target, None, {"op": "step", "case": case, "index": index, "load": str(state), "save": str(state)})
    handle(target, None, {"op": "decode", "case": case, "load": str(state), "save": str(state)})
    assert steps == 8 and np.array_equal(np.load(state), np.load(image))


def test_a_target_with_no_single_steps_says_so_and_a_failed_step_leaves_the_worker_running():
    case = asdict(practice_cases("fake")[0])
    assert handle(Target(), None, {"op": "steps", "case": case}) == {"steps": 0}
    failed = handle(Target(), None, {"op": "start", "case": case, "save": "unused.npy"})
    assert "NotImplementedError" in failed["failed"]


def test_an_originals_run_stores_the_state_before_each_step_and_the_chain_gives_the_original(store):
    made = json.loads(store.get("originals-run/result.json"))
    chains = made["arms"]["original"]["chains"]
    assert [chain["case"] for chain in chains] == [case["id"] for case in made["cases"]]
    assert all(chain["same"] and chain["steps"] == 8 for chain in chains)
    case = practice_cases("fake")[0]
    first = np.load(io.BytesIO(store.get(keys.original_state("originals", case, 0))))
    pipeline = fakemodel().Pipeline()
    assert np.array_equal(first, pipeline.start(case.prompt, case.seed, *case.params.values()))
    final = np.load(io.BytesIO(store.get(keys.original_state("originals", case, 8))))
    assert np.array_equal(pipeline.decode(final), np.load(io.BytesIO(store.get(keys.original("originals", case)))))
    assert len(store.keys(keys.original_states("originals", case))) == 9 + 1  # 9 states and the chain


def test_an_originals_run_adds_the_states_of_originals_that_exist(store, tmp_path):
    case = practice_cases("fake")[0]
    folder = keys.original_states("originals", case)
    for key in store.keys(folder):
        (store.root / key).unlink()
    image = store.get(keys.original("originals", case))
    (tmp_path / "again").mkdir()
    run_job(base_job(store, mode="originals", arms={"original": str(starting_code("fake"))}, out="again"),
            tmp_path / "again")
    made = json.loads(store.get("again/result.json"))["arms"]["original"]
    assert made["runs"] == [] and [chain["case"] for chain in made["chains"]] == [case.id]
    assert made["chains"][0]["same"] and store.get(keys.original("originals", case)) == image


ALL = {"arms": ["candidate"], "steps": "all", "loop_cases": "all"}
TIGHT = Limits(mean=0.01, worst=0.5)


def calibration_code(tmp_path: Path, name: str) -> Path:
    code = tmp_path / name
    shutil.copytree(starting_code("fake"), code)
    subprocess.run(["git", "apply", str(TARGETS / "fake" / "calibration" / f"{name}.patch")], cwd=code, check=True)
    return code


def evaluated(store, tmp_path: Path, candidate: Path, **fields) -> dict:
    out = f"attempt-{len(list(tmp_path.glob('attempt-*')))}"
    (tmp_path / out).mkdir()
    job = base_job(store, mode="evaluate", out=out, arms={"best": str(starting_code("fake")), "candidate": str(candidate)})
    run_job(job | fields, tmp_path / out)
    return json.loads(store.get(f"{out}/result.json"))["arms"]["candidate"]


def test_a_change_of_rounding_leaves_the_tight_limits_but_its_single_steps_stay_close(store, tmp_path):
    candidate = evaluated(store, tmp_path, calibration_code(tmp_path, "reorder"), checks=ALL)
    assert not all(within(run["diff"], TIGHT) for run in candidate["runs"])
    cases = candidate["checks"]["cases"]
    assert [case["case"] for case in cases] == ["p1", "p2", "p3", "hid1", "hid2", "hid3"]
    assert all(len(case["step"]["steps"]) == 8 and 0 < case["step"]["error"] < 0.005 for case in cases)
    assert all(case["decode"]["mean"] == 0 and case["loop"]["same"] for case in cases)


def test_a_step_that_reuses_the_change_of_the_step_before_is_caught_by_the_loop_check_only(store, tmp_path):
    candidate = evaluated(store, tmp_path, calibration_code(tmp_path, "step_cache"), checks=ALL)
    cases = candidate["checks"]["cases"]
    assert all(case["step"]["error"] == 0 and case["step"]["bias"] == 0 and case["decode"]["mean"] == 0
               for case in cases)
    assert all(not case["loop"]["same"] and case["loop"]["mean"] > 1 for case in cases)


def test_fewer_steps_show_in_the_step_check(store, tmp_path):
    candidate = evaluated(store, tmp_path, calibration_code(tmp_path, "steps_7"), checks=ALL)
    cases = candidate["checks"]["cases"]
    assert all(case["arm_steps"] == 7 and case["step"]["error"] > 0.03 for case in cases)


def test_the_checks_change_no_run_and_check_every_step_and_a_few_cases_at_random(store, tmp_path):
    candidate = calibration_code(tmp_path, "reorder")
    plain = evaluated(store, tmp_path, candidate)
    checked = evaluated(store, tmp_path, candidate, checks={}, practice_repeats=2)
    again = evaluated(store, tmp_path, candidate, checks={}, practice_repeats=2, passes=1)
    few = evaluated(store, tmp_path, candidate, checks={"steps": 4}, practice_repeats=2)
    more = evaluated(store, tmp_path, candidate, checks={"steps": 4}, practice_repeats=2, passes=1)
    assert "checks" not in plain
    assert [run["case"] for run in checked["runs"]] == ["p1", "p1", "p2", "p2", "p3", "p3", "hid1", "hid2", "hid3"]
    assert [run["seconds"] for run in checked["runs"][1::2][:3]] == pytest.approx([run["seconds"] for run in plain["runs"][:3]])
    cases = checked["checks"]["cases"]
    steps = lambda arm: [[row["step"] for row in case["step"]["steps"]] for case in arm["checks"]["cases"]]
    assert len(cases) == 6 and all(found == list(range(8)) for found in steps(checked))
    assert sum("loop" in case for case in cases) == 3
    assert checked["checks"]["seed"] != again["checks"]["seed"]
    assert all(len(found) == 4 for found in steps(few)) and steps(few) != steps(more)


def test_code_with_no_single_steps_is_measured_as_before(store, tmp_path):
    code = tmp_path / "plain"
    shutil.copytree(starting_code("fake"), code)
    source = (code / "fakemodel.py").read_text().replace("def step(", "def one_step(").replace("self.step(", "self.one_step(")
    (code / "fakemodel.py").write_text(source)
    candidate = evaluated(store, tmp_path, code, checks=ALL)
    assert all(run["diff"]["worst"] == 0 for run in candidate["runs"]) and len(candidate["runs"]) == 6
    assert all(case["error"] == "the code offers no single steps" for case in candidate["checks"]["cases"])
    (tmp_path / "originals").mkdir()
    run_job(base_job(store, mode="originals", arms={"original": str(code)}, out="plain-originals",
                     originals="plain-originals"), tmp_path / "originals")
    made = json.loads(store.get("plain-originals/result.json"))["arms"]["original"]
    assert made["chains"] == [] and not [key for key in store.keys("plain-originals/") if "/states/" in key]


# The backstop is loose here, so that each test shows one check at work.
STEP_LIMITS = Limits(0.01, 0.5, StepLimits(error=0.007, bias=0.5, backstop_mean=10.0, backstop_worst=20.0))
CHECKED = {"checks": {"limits": asdict(STEP_LIMITS)}}
TESTED = CHECKED | {"stop": {"limits": asdict(STEP_LIMITS), "rule": asdict(Rule())}, "quick": ["1"],
                    "practice_repeats": 3}


def faster(code: Path, old: str = FAST[0], new: str = FAST[1]) -> Path:
    """The code with one more edit: by default, each row is computed once, which makes it faster."""
    source = (code / "fakemodel.py").read_text()
    assert old in source
    (code / "fakemodel.py").write_text(source.replace(old, new))
    return code


def single_steps_fail(code: Path, failure: str) -> Path:
    """The code with ``failure`` at the start of a single step, but not of a step inside ``generate``."""
    code = faster(code, "        x = self.start(prompt, seed, width, height)\n",
                  "        self.busy = True\n        x = self.start(prompt, seed, width, height)\n")
    code = faster(code, "        return self.decode(x)\n", "        self.busy = False\n        return self.decode(x)\n")
    return faster(code, '        """The state after step ``index``',
                  f'        if not getattr(self, "busy", False):\n            {failure}\n'
                  '        """The state after step ``index``')


def judged(store, tmp_path: Path, candidate: Path, limits: Limits = STEP_LIMITS, **fields) -> tuple[dict, dict]:
    """The candidate's arm in the result, and the decision."""
    arm = evaluated(store, tmp_path, candidate, **fields)
    out = f"attempt-{len(list(tmp_path.glob('attempt-*'))) - 1}"
    return arm, decide(json.loads(store.get(f"{out}/result.json")), limits)


def test_a_faster_reordering_passes_by_rule_b_and_is_kept(store, tmp_path):
    code = faster(calibration_code(tmp_path, "reorder"))
    arm, made = judged(store, tmp_path, code, **TESTED)
    outside = {run["case"] for run in arm["runs"] if not within(run["diff"], STEP_LIMITS)}
    assert "stopped" not in arm and made["verdict"] == "kept" and outside
    assert {record["case"] for record in arm["checks"]["cases"]} == outside  # only a case outside the limits
    assert sum("loop" in record for record in arm["checks"]["cases"]) == min(3, len(outside))
    assert made["rules"]["hidden"]["B"] + made["rules"]["practice"]["B"] == len(outside)
    assert made["practice"][0]["rule"] == ("B" if "p1" in outside else "A")
    assert not any(case.id in json.dumps(made) for case in HIDDEN)
    # By the tight pixel limits alone, the quick stage ends it.
    arm, made = judged(store, tmp_path, code, TIGHT,
                       **TESTED | {"stop": {"limits": asdict(TIGHT), "rule": asdict(Rule())}, "checks": None})
    assert arm["stopped"]["why"] == "an output differs from its original" and "checks" not in arm


def test_a_step_cache_passes_the_quick_stage_and_fails_by_the_loop_check(store, tmp_path):
    arm, made = judged(store, tmp_path, calibration_code(tmp_path, "step_cache"), **TESTED)
    looped = [record for record in arm["checks"]["cases"] if "loop" in record]
    assert "stopped" not in arm and len(arm["checks"]["cases"]) == 4 and len(looped) == 3
    assert all(record["late"] and not record["loop"]["same"] for record in looped)
    assert made["verdict"] == "rejected" and made["correct"]["hidden"] is False
    assert "an output of a hidden case differs from its original, and its single steps do not pass the checks" \
        in made["reasons"]


def test_a_lossy_single_step_fails_by_the_step_check_at_the_quick_stage(store, tmp_path):
    lossy = faster(edited(tmp_path, "lossy", "rate = 0.3 + 0.4 * index / steps", "rate = 1.02 * (0.3 + 0.4 * index / steps)"))
    arm, made = judged(store, tmp_path, lossy, **TESTED)
    assert arm["stopped"] == {"stage": "quick", "kinds": 0, "of": 3,
                              "why": "an output differs from its original, and its single steps do not pass the checks"}
    assert "step" in made["practice"][0]["checks"]["failed"] and made["practice"][0]["checks"]["step_error"] > 0.019


def test_a_check_that_fails_or_crashes_leaves_the_images_to_rule_a(store, tmp_path):
    for name, failure in (("raises", "raise RuntimeError('no step today')"), ("crashes", "import os; os._exit(3)")):
        broken = single_steps_fail(faster(edited(tmp_path, name, "STEPS = 8", "STEPS = 8")), failure)
        arm, made = judged(store, tmp_path, broken, checks=ALL)  # every case is checked
        assert arm["status"] == "ok" and len(arm["runs"]) == 6 and made["verdict"] == "kept"
        assert made["rules"]["hidden"] == {"A": 3, "B": 0, "failed": 0}
        errors = [record["error"] for record in arm["checks"]["cases"]]
        assert len(errors) == 6 and ("no step today" in errors[0] if name == "raises" else
                                     errors[0].startswith("crash during the checks"))


def test_a_crash_in_a_check_that_the_stop_rule_needs_stops_the_test(store, tmp_path):
    broken = single_steps_fail(faster(calibration_code(tmp_path, "reorder")), "import os; os._exit(3)")
    arm, made = judged(store, tmp_path, broken, **TESTED | {"quick": ["2"]})  # p2 is outside the tight limits
    assert arm["status"] == "ok" and arm["stopped"]["stage"] == "quick" and len(arm["runs"]) == 3
    assert arm["stopped"]["why"] == "an output differs from its original, and its single-step checks did not finish"
    assert made["verdict"] == "rejected" and made["practice"][0]["checks"]["error"].startswith("crash during")


def test_the_checks_that_the_stop_rule_needs_run_after_the_outputs_of_both_arms(store, tmp_path, monkeypatch):
    events, run_case, step_checks = [], timing.run_case, gpu_evaluate.step_checks
    monkeypatch.setattr(timing, "run_case", lambda arm, case, job: events.append(("run", case.id))
                        or run_case(arm, case, job))
    monkeypatch.setattr(gpu_evaluate, "step_checks", lambda arm, case, *rest: events.append(("check", case.id))
                        or step_checks(arm, case, *rest))
    arm = evaluated(store, tmp_path, faster(calibration_code(tmp_path, "reorder")), **TESTED | {"passes": 2})
    last_run = max(index for index, event in enumerate(events) if event[0] == "run")
    needed = [index for index, event in enumerate(events[:last_run]) if event[0] == "check"]
    assert "stopped" not in arm and needed
    for index in needed:  # every run of the case, in both arms, came before its checks
        assert events[:index].count(("run", events[index][1])) == events.count(("run", events[index][1]))


class CountingStore(LocalStore):
    """A store that counts the reads of each key."""

    def __init__(self, root: Path):
        super().__init__(root)
        self.reads = Counter()

    def get(self, key: str) -> bytes:
        self.reads[key] += 1
        return super().get(key)


@pytest.mark.parametrize("fields", [TESTED, {"checks": {"arms": ["best", "candidate"], "loop_cases": "all"}}])
def test_each_stored_state_is_read_once(store, tmp_path, fields):
    counting = CountingStore(store.root)
    job = DEFAULTS | base_job(store, mode="evaluate", out="counted", arms={
        "best": str(starting_code("fake")), "candidate": str(faster(calibration_code(tmp_path, "reorder")))}) | fields
    (tmp_path / "counted").mkdir()
    arms = evaluate(job, counting, tmp_path / "counted")
    records = [record for arm in arms.values() for record in arm.get("checks", {}).get("cases", [])]
    assert records and all("error" not in record for record in records)
    read = {key: count for key, count in counting.reads.items() if "/states/" in key}
    assert read and set(read.values()) == {1}


def test_the_stored_states_that_are_read_ahead_stay_within_the_budget(store):
    cases = practice_cases("fake") + HIDDEN
    size = np.load(io.BytesIO(store.get(keys.original_state("originals", cases[0], 0)))).nbytes
    states = Stored(store, "originals", cases, budget=3 * size)
    quiet = lambda: [future.result() for future in list(states.chains.values()) + list(states.states.values())]
    quiet()
    assert states.held <= 3 * size and len(states.states) < 9 * len(cases)
    assert np.array_equal(states.state(cases[-1], 8), np.load(io.BytesIO(store.get(keys.original_state("originals", cases[-1], 8)))))
    states.release(cases[0])
    quiet()
    assert list(states.states)[0] == (cases[0].id, 0) and states.held <= 4 * size  # its first state stays
    states.close()
