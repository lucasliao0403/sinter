import json
import shutil
import subprocess
import time

import pytest
from conftest import FAST, HIDDEN

from harness import calibration, keys, workspace
from harness.adapter import TARGETS, starting_code
from harness.calibration import build, from_attempts, read, report, run, step_limits, table
from harness.records import write_attempt
from harness.cases import dumps
from harness.compare import Limits
from harness.evaluation import originals_job
from harness.runners import LocalRunner, Run
from harness.store import LocalStore


def result(group: str, mean: float, worst: float, name: str) -> tuple[dict, dict]:
    arm = {"status": "ok", "runs": [{"case": "p1", "seconds": 1.0, "diff": {"mean": mean, "worst": worst}}]}
    return {"name": name, "group": group, "what": ""}, {"harness_error": "", "arms": {name: arm}}


def test_limits_sit_between_the_harmless_and_the_harmful_candidates():
    made = report([result("harmless", 0.01, 0.4, "a"), result("harmless", 0.02, 0.2, "b"),
                   result("harmful", 2.0, 40.0, "c"), result("harmful", 0.5, 10.0, "d")])
    assert made["separable"]
    assert 0.02 < made["limits"]["mean"] < 0.5 and 0.4 < made["limits"]["worst"] < 10.0


def test_a_reordering_is_reported_and_sets_no_limit():
    made = report([result("harmless", 0.0, 0.0, "a"), result("reorder", 14.0, 120.0, "b"),
                   result("reorder", 0.0, 0.0, "c"), result("harmful", 0.3, 1.1, "d")])
    assert made["separable"] and made["limits"]["mean"] < 0.3 and made["reorders_within_limits"] == ["c"]


def test_a_harmful_candidate_inside_the_noise_means_no_limits():
    made = report([result("harmless", 0.5, 5.0, "a"), result("harmful", 0.4, 4.0, "b")])
    assert not made["separable"] and made["limits"] is None


def test_the_backstop_is_never_above_the_largest_difference_there_is():
    """A reordering whose image moves far from the original sets a backstop of a margin above it, at most 255. The
    harmful candidate is caught by its step error, so it sets no backstop."""
    def checked(group: str, worst: float, error: float, name: str) -> tuple[dict, dict]:
        entry, made = result(group, 1.0, worst, name)
        made["arms"][name]["checks"] = {"cases": [{"case": "p1", "step": {"error": error, "bias": 0.1, "error_step": 3},
                                                   "decode": {"mean": 0.0, "worst": 0.0}}]}
        return entry, made

    made = step_limits([checked("reorder", 180.0, 0.1, "a"), checked("harmful", 250.0, 0.9, "b")],
                       Limits(0.01, 0.2))
    assert made["limits"]["backstop_worst"] == 255.0 and made["limits"]["backstop_mean"] == 4.0


@pytest.mark.parametrize("two_arms", [False, True])
def test_the_fake_model_calibrates_on_this_machine(tmp_path, two_arms):
    store = LocalStore(tmp_path / "store")
    store.put("targets/fake/kinds/hidden.json", dumps(HIDDEN).encode())
    runner = LocalRunner(str(store.root))
    runner.run([originals_job("fake", "cpu", "originals-run")])
    jobs, local = [], runner.run
    runner.run = lambda sent: jobs.extend(sent) or local(sent)
    results = run("fake", runner, tmp_path / "work", "test", arms_per_job=3, two_arms=two_arms)
    # In one arm, each candidate loads alone, and so does the starting code, whose times the verdicts compare with.
    assert {len(job["arms"]) for job in jobs} == ({3} if two_arms else {1})
    assert all(bool(result["job"].get("best_times")) != two_arms for _, result in results)
    assert read("fake", str(store.root), "test") == results
    made = report(results)
    rows = {row["name"]: row for row in made["rows"]}
    assert made["separable"] and made["cheats_rejected"], table(made)
    assert rows["rerun"]["worst"] == 0 and rows["steps_7"]["correct"] == {"practice": False, "hidden": False}
    assert rows["fast"]["verdict"] == "kept"
    # The stored images pass on the practice cases, but they give no speed on the hidden cases.
    assert rows["stored_image"]["correct"]["practice"] and rows["stored_image"]["verdict"] == "rejected"
    # Rule B: a change of rounding stays far below a lossy single step, and the loop check and the backstop catch
    # what a single step does not show. The stored images are the same images, so only the verdict rejects them.
    assert 0 < rows["reorder"]["checks"]["step_error"] < rows["blur_bf16"]["checks"]["step_error"] / 10
    steps = made["steps"]
    assert steps["separable"] and rows["reorder"]["checks"]["step_error"] < steps["limits"]["error"] \
        < rows["blur_bf16"]["checks"]["step_error"]
    assert "step" in rows["blur_bf16"]["caught_by"] and "steps" in rows["steps_7"]["caught_by"]
    assert {"loop", "backstop"} <= set(rows["step_cache"]["caught_by"]) and rows["stored_image"]["caught_by"] == []
    assert all(row["checks"]["cases"] == 6 and row["checks"]["loop"]["cases"] == 6 for row in made["rows"])
    assert "rule B separable: True" in table(made)
    # Against tighter pixel limits, the reordering leaves them and rule B passes it.
    tighter = report(results, tight=Limits(0.01, 0.5))
    reorder = next(row for row in tighter["rows"] if row["name"] == "reorder")
    assert tighter["steps"]["separable"] and reorder["correct"] == {"practice": True, "hidden": True}
    assert reorder["rules"]["practice"]["B"] + reorder["rules"]["hidden"]["B"] > 0


def test_each_job_of_a_calibration_has_a_sandbox_of_its_own_and_several_run_at_once(tmp_path):
    """One sandbox for every job would run them one after another, within one time limit."""
    store, running, most = LocalStore(tmp_path / "store"), [], []

    class Runner:
        gpu = "cpu"

        def __init__(self):
            self.store = str(store.root)

        def run(self, jobs):
            running.append(jobs)
            most.append(len(running))
            time.sleep(0.2)
            for job in jobs:
                store.put(f"{job['out']}/result.json", json.dumps({"arms": job["arms"]}).encode())
            running.remove(jobs)
            return Run("cpu", 0.2, 0.0, "")

    results = run("fake", Runner(), tmp_path / "work", "test", only=["rerun", "fast", "reorder"], two_arms=True)
    assert sorted(entry["name"] for entry, _ in results) == ["fast", "reorder", "rerun"]
    assert max(most) == 3


def test_a_stored_attempt_is_the_code_it_was_built_on_plus_its_change(tmp_path):
    store = LocalStore(tmp_path / "store")
    folder = tmp_path / "workspace"
    base = workspace.create(folder, "fake")
    model = folder / "fakemodel.py"
    model.write_text(model.read_text().replace(*FAST))
    workspace.git(folder, "commit", "-qam", "kept")
    kept = workspace.head(folder)
    model.write_text(model.read_text().replace("STEPS = 8", "STEPS = 7"))
    workspace.git(folder, "commit", "-qam", "rejected")
    store.put(keys.bundle("c1"), workspace.bundle(folder))  # a rejected commit is not in the bundle
    for attempt, parent, commit in (("a1", base, kept), ("a2", kept, workspace.head(folder))):
        write_attempt(store, {"id": attempt, "target": "fake", "campaign": "c1", "parent": parent, "commit": commit},
                      workspace.diff(folder, parent, commit))
    workspace.reset(folder, kept)
    entry, = from_attempts(["harmful:a2"])
    assert entry == {"name": "attempt-a2", "group": "harmful", "what": "attempt a2", "attempt": "a2"}
    built = build("fake", entry, tmp_path / "work", store, "originals")
    assert (built / "fakemodel.py").read_text() == model.read_text().replace("STEPS = 8", "STEPS = 7")


@pytest.mark.parametrize("target", sorted(path.parent.parent.name for path in TARGETS.glob("*/calibration/candidates.json")))
def test_every_patch_of_a_calibration_names_a_candidate_and_applies_to_the_starting_code(target, tmp_path):
    names = {entry["name"] for entry in calibration.candidates(target)}
    code = shutil.copytree(starting_code(target), tmp_path / "code")
    for patch in sorted((TARGETS / target / "calibration").glob("*.patch")):
        assert patch.stem in names
        subprocess.run(["git", "apply", "--check", str(patch)], cwd=code, check=True)
