import json
import os
from dataclasses import asdict

import numpy as np
import pytest
from conftest import FAST, FAST_BUT_ONE_KIND_SLOW, FEWER_STEPS, base_job, edited

from harness.adapter import Target, starting_code
from harness.workload import practice_cases
from harness.compare import Limits
from harness import verdict
from harness.gpu import evaluate
from harness.gpu import job as gpu_job
from harness.gpu.arm import UNPRIVILEGED
from harness.gpu.evaluate import run_job
from harness.gpu.processes import of_user, running
from harness.gpu.worker import handle
from harness.store import LocalStore
from harness.verdict import Rule, decide, hidden_report


def result(store, tmp_path, **fields) -> dict:
    run_job(base_job(store, mode="evaluate", out="attempt", **fields), tmp_path)
    return json.loads(store.get("attempt/result.json"))


def test_originals_are_stored_and_repeat_exactly(store):
    made = json.loads(store.get("originals-run/result.json"))
    runs = made["arms"]["original"]["runs"]
    assert len(runs) == 2 * len(made["cases"]) == 12
    assert all(run["diff"]["worst"] == 0 for run in runs)
    assert len([key for key in store.keys("originals/") if "/states/" not in key]) == 6
    seconds = [run["seconds"] for run in runs]
    assert seconds[::2] == pytest.approx(seconds[1::2]) and min(seconds) > 0  # the fake model's time is counted, so it repeats


def test_a_faster_arm_with_the_same_output_shows_no_difference(store, tmp_path):
    arms = {"best": str(starting_code("fake")), "candidate": str(edited(tmp_path, "fast", *FAST))}
    made = result(store, tmp_path, arms=arms)
    assert {"load", "originals", "generate", "compare", "save_images"} <= set(made["harness_seconds"])
    assert sum(made["harness_seconds"].values()) - made["harness_seconds"]["originals"] <= made["seconds"]
    best, candidate = made["arms"]["best"]["runs"], made["arms"]["candidate"]["runs"]
    assert [run["case"] for run in best] == [run["case"] for run in candidate]
    assert all(run["diff"]["worst"] == 0 for run in candidate)
    assert sum(run["seconds"] for run in candidate) < sum(run["seconds"] for run in best)
    assert [run["case"] for run in best] == ["p1", "p2", "p3", "hid1", "hid2", "hid3"]  # practice warms each kind
    assert store.exists("attempt/images/candidate/hid1.png") and not store.exists("attempt/images/best/hid1.png")


def test_fewer_steps_changes_the_images(store, tmp_path):
    arms = {"best": str(starting_code("fake")), "candidate": str(edited(tmp_path, "steps", *FEWER_STEPS))}
    candidate = result(store, tmp_path, arms=arms)["arms"]["candidate"]
    assert all(run["diff"]["mean"] > 0 for run in candidate["runs"])


# Starts a sleeper in a session of its own, from a child that ends at once, and writes its pid to the arm's folder.
LEAVES_A_SLEEPER = """STEPS = 8
import os
if os.fork() == 0:
    os.setsid()
    if os.fork() == 0:
        open("sleeper.pid", "w").write(str(os.getpid()))
        os.execvp("sleep", ["sleep", "600"])
    os._exit(0)
os.wait()
"""


@pytest.mark.skipif(os.geteuid() != 0, reason="only root runs the code under test as a user of its own")
def test_a_process_that_the_code_under_test_leaves_behind_ends_with_the_job(store, tmp_path):
    leaves = edited(tmp_path, "leaves", "STEPS = 8", LEAVES_A_SLEEPER)
    made = result(store, tmp_path, arms={"best": str(starting_code("fake")), "candidate": str(leaves)})
    sleeper = int((tmp_path / "candidate" / "sleeper.pid").read_text())
    assert made["arms"]["candidate"]["status"] == "ok" and "harness_error" not in made
    assert of_user(UNPRIVILEGED).get(sleeper, "Z") == "Z" and not running(UNPRIVILEGED)  # init may reap it later


def test_a_job_as_root_of_a_user_namespace_gives_no_file_to_the_user_of_the_code_under_test(store, tmp_path,
                                                                                              monkeypatch):
    from harness.gpu import arm, slots

    chown = os.chown

    def one_user(path, uid, gid, **kwargs):  # as in a user namespace that maps one user
        if uid == UNPRIVILEGED:
            raise OSError(22, "Invalid argument")
        chown(path, uid, gid, **kwargs)

    for module in (arm, evaluate, slots):
        monkeypatch.setattr(module, "machine_root", lambda: False)
    monkeypatch.setattr(os, "chown", one_user)
    made = result(store, tmp_path, arms={"best": str(starting_code("fake")), "candidate": str(starting_code("fake"))})
    assert "harness_error" not in made and made["arms"]["candidate"]["status"] == "ok"


def test_a_crash_is_a_recorded_result(store, tmp_path):
    broken = edited(tmp_path, "broken", "STEPS = 8", "STEPS = 8\nraise RuntimeError('broken on purpose')")
    made = result(store, tmp_path, arms={"best": str(starting_code("fake")), "candidate": str(broken)})
    candidate = made["arms"]["candidate"]
    assert candidate["status"] == "crash" and candidate["failed_in"] == "load"
    assert "broken on purpose" in candidate["error"]
    assert b"broken on purpose" in store.get("attempt/logs/candidate.log")


def test_a_job_stopped_by_ctrl_c_writes_its_result_and_stops(store, tmp_path, monkeypatch):
    def interrupted(*_):
        raise KeyboardInterrupt

    monkeypatch.setitem(evaluate.MODES, "evaluate", interrupted)
    with pytest.raises(KeyboardInterrupt):
        result(store, tmp_path)
    assert "KeyboardInterrupt" in json.loads(store.get("attempt/result.json"))["harness_error"]


def test_a_reply_that_is_not_json_is_a_crash_of_its_arm(store, tmp_path):
    junk = edited(tmp_path, "junk", "STEPS = 8", "STEPS = 8\nimport os, sys\n"
                  "os.write(int(sys.argv[sys.argv.index('--reply-fd') + 1]), b'not json\\n')")
    made = result(store, tmp_path, arms={"best": str(starting_code("fake")), "candidate": str(junk)})
    assert "harness_error" not in made and made["arms"]["candidate"]["status"] == "crash"
    assert "not JSON" in made["arms"]["candidate"]["error"] and made["arms"]["best"]["status"] == "ok"


def test_practice_only_runs_no_hidden_case(store, tmp_path):
    arms = {"best": str(starting_code("fake")), "candidate": str(starting_code("fake"))}
    made = result(store, tmp_path, arms=arms, groups=["practice"])
    assert {case["group"] for case in made["cases"]} == {"practice"}


def test_chosen_kinds_run_alone_and_a_practice_case_can_repeat(store, tmp_path):
    arms = {"best": str(starting_code("fake")), "candidate": str(starting_code("fake"))}
    made = result(store, tmp_path, arms=arms, groups=["practice"], kinds=["2", "3"], practice_repeats=2)
    assert [run["case"] for run in made["arms"]["candidate"]["runs"]] == ["p2", "p2", "p3", "p3"]
    (tmp_path / "second").mkdir()
    made = result(store, tmp_path / "second", arms=arms, kinds=["3"], passes=2)
    assert [run["case"] for run in made["arms"]["candidate"]["runs"]] == ["p3", "hid3", "hid3"]


def test_a_job_leaves_no_file_of_its_arms_open(store, tmp_path):
    before = set(os.listdir("/proc/self/fd"))
    broken = edited(tmp_path, "broken", "STEPS = 8", "STEPS = 8\nraise RuntimeError('broken on purpose')")
    result(store, tmp_path, arms={"best": str(starting_code("fake")), "candidate": str(broken)})
    assert set(os.listdir("/proc/self/fd")) <= before


def test_a_failed_arm_does_not_stop_the_other_arms(store, tmp_path):
    broken = edited(tmp_path, "broken", "STEPS = 8", "STEPS = 8\nraise RuntimeError('broken on purpose')")
    arms = {"best": str(starting_code("fake")), "broken": str(broken), "fast": str(edited(tmp_path, "fast", *FAST))}
    made = result(store, tmp_path, arms=arms, save_images=[])["arms"]
    assert made["broken"]["status"] == "crash" and len(made["fast"]["runs"]) == len(made["best"]["runs"]) == 6


def test_a_short_warmup_takes_the_place_of_the_practice_image(store, tmp_path):
    arms = {"best": str(starting_code("fake")), "candidate": str(starting_code("fake"))}
    made = result(store, tmp_path, arms=arms, short_warmup=["candidate"])["arms"]
    assert [run["case"] for run in made["candidate"]["runs"]] == ["hid1", "hid2", "hid3"]
    assert len(made["best"]["runs"]) == 6 and made["best"]["warmup_seconds"] == 0
    assert 0 < made["candidate"]["warmup_seconds"] < sum(run["seconds"] for run in made["best"]["runs"][:3])


STOP = {"limits": asdict(Limits(mean=0.01, worst=0.5)), "rule": asdict(Rule())}


def test_a_job_with_a_stop_rule_runs_kind_by_kind_and_ends_when_the_candidate_cannot_be_kept(store, tmp_path):
    best = str(starting_code("fake"))
    made = result(store, tmp_path, arms={"best": best, "candidate": str(edited(tmp_path, "fast", *FAST))}, stop=STOP)
    candidate = made["arms"]["candidate"]
    assert [run["case"] for run in candidate["runs"]] == ["hid2", "hid3", "hid1"]  # the smallest image first
    assert candidate["warmup_seconds"] > 0 and "stopped" not in candidate
    (tmp_path / "slow").mkdir()
    slow = str(edited(tmp_path, "one-kind-slow", *FAST_BUT_ONE_KIND_SLOW))
    candidate = result(store, tmp_path / "slow", arms={"best": best, "candidate": slow}, stop=STOP)["arms"]["candidate"]
    assert [run["case"] for run in candidate["runs"]] == ["hid2"]
    assert candidate["stopped"] == {"stage": "full", "kinds": 1, "of": 3, "why": "a kind is more than 10% slower"}
    (tmp_path / "passes").mkdir()
    candidate = result(store, tmp_path / "passes", arms={"best": best, "candidate": slow}, stop=STOP,
                       passes=3)["arms"]["candidate"]
    assert [run["case"] for run in candidate["runs"]] == ["hid2"] * 3  # the runs of a case follow each other
    assert candidate["stopped"]["kinds"] == 1


def test_a_quick_stage_runs_the_named_kinds_first_and_ends_the_job_when_an_image_differs(store, tmp_path):
    best = str(starting_code("fake"))
    fields = {"stop": STOP, "practice_repeats": 3}
    made = result(store, tmp_path, arms={"best": best, "candidate": str(edited(tmp_path, "fast", *FAST))}, quick=["1"],
                  **fields)
    candidate = made["arms"]["candidate"]
    assert [run["case"] for run in candidate["runs"]] == ["p1", "p1", "p1", "hid1", "hid2", "hid3"]
    assert "stopped" not in candidate and candidate["warmup_seconds"] > 0  # kinds 2 and 3 are warmed, kind 1 is not
    (tmp_path / "slow").mkdir()
    slow = str(edited(tmp_path, "one-kind-slow", *FAST_BUT_ONE_KIND_SLOW))
    candidate = result(store, tmp_path / "slow", arms={"best": best, "candidate": slow}, quick=["2"],
                       **fields)["arms"]["candidate"]
    assert [run["case"] for run in candidate["runs"]] == ["p2", "p2", "p2", "hid2"]  # the full stage stops it
    assert candidate["stopped"] == {"stage": "full", "kinds": 1, "of": 3, "why": "a kind is more than 10% slower"}
    (tmp_path / "lossy").mkdir()
    lossy = str(edited(tmp_path, "steps", *FEWER_STEPS))
    candidate = result(store, tmp_path / "lossy", arms={"best": best, "candidate": lossy}, quick=["1"],
                       **fields)["arms"]["candidate"]
    assert candidate["stopped"]["why"] == "an output differs from its original" and len(candidate["runs"]) == 3


def test_the_arm_that_goes_first_alternates_between_the_runs_of_a_case_and_between_cases(store, tmp_path,
                                                                                         monkeypatch):
    order, run_case = [], evaluate.run_case
    monkeypatch.setattr(evaluate, "run_case", lambda arm, case, job: order.append(arm.name) or run_case(arm, case, job))
    same = str(starting_code("fake"))
    never = STOP | {"rule": STOP["rule"] | {"min_effect": -1.0}}
    result(store, tmp_path, arms={"best": same, "candidate": same}, stop=never, passes=2)
    firsts = order[::2]  # the arm that went first in each run of the hidden cases, two runs each
    assert firsts == ["best", "candidate", "candidate", "best", "best", "candidate"]


def test_after_a_hidden_case_a_failure_shows_as_one_on_a_hidden_case(store, tmp_path):
    # Faster, and it fails on the first image that is 64 pixels wide: the warm-up of the second kind that runs.
    late = edited(tmp_path, "late", *FAST) / "fakemodel.py"
    source = late.read_text().replace("        key = int(", "        assert width != 64, prompt\n        key = int(")
    late.write_text(source)
    made = result(store, tmp_path, arms={"best": str(starting_code("fake")), "candidate": str(late.parent)}, stop=STOP)
    candidate = made["arms"]["candidate"]
    assert [run["case"] for run in candidate["runs"]] == ["hid2"] and candidate["failed_in"] == "hidden"


def test_each_arm_profiles_one_practice_image_before_any_hidden_case(store, tmp_path):
    never = STOP | {"rule": STOP["rule"] | {"min_effect": -1.0}}  # no average is out of reach, so every kind runs
    loud = edited(tmp_path, "loud", "        key = int(", "        print(prompt, flush=True)\n        key = int(")
    arms = {"best": str(starting_code("fake")), "candidate": str(loud)}
    made = result(store, tmp_path, arms=arms, quick=["2", "1"], stop=never, practice_repeats=3, profile="2")
    candidate = made["arms"]["candidate"]
    assert [run["case"] for run in candidate["runs"]] == ["p1"] * 3 + ["p2"] * 3 + ["hid2", "hid1", "hid3"]
    assert "profile_error" not in candidate and made["harness_seconds"]["profile"] > 0
    for arm in ("best", "candidate"):
        profile = json.loads(store.get(f"attempt/profiles/{arm}.json"))
        assert (profile["case"], profile["kind"], profile["size"]) == ("p2", "2", "128x64") and profile["total_seconds"] > 0
    prompts = {case.id: case.prompt for case in practice_cases("fake")}
    public = store.get("attempt/logs/candidate.log")[:candidate["public_log_bytes"]].decode().splitlines()
    assert public == [prompts["p1"]] * 3 + [prompts["p2"]] * 4  # the profiled image is the last

    (tmp_path / "quick").mkdir()
    made = result(store, tmp_path / "quick", arms=arms, groups=["practice"], kinds=["3"], practice_repeats=3,
                  profile="3")
    assert [run["case"] for run in made["arms"]["candidate"]["runs"]] == ["p3"] * 3
    assert json.loads(store.get("attempt/profiles/candidate.json"))["case"] == "p3"


def test_a_profile_that_fails_leaves_the_worker_running():
    class Broken(Target):
        def profile(self, case, trace_path):
            raise RuntimeError("no profiler here")

    case = asdict(practice_cases("fake")[0])
    assert "no profiler here" in handle(Broken(), None, {"op": "profile", "case": case, "trace": None})["failed"]


def test_a_test_times_again_in_a_fresh_pair_of_processes_while_its_gain_is_undecided(store, tmp_path, monkeypatch):
    """The candidate gains 0.8%, and its runs spread by 1% on either side: four runs of each kind leave that
    undecided, and more runs in a second pair of processes keep it."""
    counts, run_case, order = {}, evaluate.run_case, {}

    def noisy(arm, case, job):
        order.setdefault(case.id, []).append((arm.name, arm.out.parent.name))
        made = run_case(arm, case, job)
        if made and arm.name == "candidate" and case.group == "hidden":
            counts[case.id] = counts.get(case.id, 0) + 1
            made["seconds"] *= 1 - 0.008 + 0.01 * (-1) ** counts[case.id]
        return made

    monkeypatch.setattr(evaluate, "run_case", noisy)
    monkeypatch.setattr(verdict, "plan", lambda kinds, seconds: [6] * len(kinds))  # whatever a run of the fake costs
    same = str(starting_code("fake"))
    stop = STOP | {"rule": STOP["rule"] | {"extra_seconds": 120.0}}
    made = result(store, tmp_path, arms={"best": same, "candidate": same}, stop=stop, passes=4)
    candidate = made["arms"]["candidate"]
    looks = candidate["looks"]
    assert [look["outcome"] for look in looks] == ["undecided", "kept"] and looks[0]["timings"] == 12
    assert looks[0]["runs"] == [6, 6, 6] and looks[1]["timings"] == 30 and looks[1]["extra_seconds"] > 0
    assert candidate["status"] == "ok" and "stopped" not in candidate
    assert {run.get("process", 1) for run in candidate["runs"]} == {1, 2}
    assert len(candidate["runs"]) == len(made["arms"]["best"]["runs"]) == looks[1]["timings"]
    assert store.exists("attempt/logs/candidate-again.log")
    again = next(case for case, arms in order.items() if len(arms) > 8)
    assert order[again][8][1] == "again" and order[again][8][0] != order[again][0][0]  # the other arm goes first
    decision = decide(made, Limits(**STOP["limits"]), Rule(**stop["rule"]))
    assert decision["verdict"] == "kept" and decision["speed"]["look"] == 2
    assert decision["speed"]["needed"] == pytest.approx(looks[1]["needed"])


def test_the_looks_of_a_job_pool_the_runs_of_earlier_tests_and_go_on_from_their_last_look(store, tmp_path):
    same, limits = str(starting_code("fake")), Limits(**STOP["limits"])
    first = result(store, tmp_path, arms={"best": same, "candidate": same}, stop=STOP, passes=2)
    earlier = [{"test": "t0", "kinds": [{key: row[key] for key in ("kind", "best_runs", "candidate_runs", "processes")}
                                         for row in hidden_report(first, limits)]}]
    (tmp_path / "again").mkdir()
    made = result(store, tmp_path / "again", arms={"best": same, "candidate": same}, stop=STOP, passes=2,
                  pooled=earlier, first_look=2)
    assert [look["look"] for look in made["arms"]["candidate"]["looks"]] == [2]
    assert made["arms"]["candidate"]["looks"][0]["timings"] == 12  # 2 runs of 3 kinds in this job and in t0
    speed = decide(made, limits)["speed"]
    assert speed["look"] == 2 and speed["timings"] == [4, 4]
    assert set(speed["kinds"][0]["processes"]) == {"1", "t0/1"}


def test_a_fake_target_takes_its_hidden_cases_from_the_repository_and_a_real_one_only_from_the_store(tmp_path):
    empty = LocalStore(tmp_path / "empty")
    job = {"target": "fake", "groups": ["hidden"], "kinds": None, "hidden_cases": "targets/fake/kinds/hidden.json"}
    assert [case.id for case in gpu_job.load_cases(job, empty)] == ["hid1", "hid2", "hid3"]
    with pytest.raises(FileNotFoundError):
        gpu_job.load_cases(job | {"target": "flux3_klein"}, empty)


def test_the_looks_and_the_verdict_weigh_each_kind_by_the_share_of_the_job(store, tmp_path):
    shares = {"1": 0.6, "2": 0.3, "3": 0.1}
    candidate = str(edited(tmp_path, "fast", *FAST))
    made = result(store, tmp_path, arms={"best": str(starting_code("fake")), "candidate": candidate}, stop=STOP,
                  shares=shares)
    decision = decide(made, Limits(**STOP["limits"]))
    kinds = decision["speed"]["kinds"]
    assert {row["kind"]: row["share"] for row in kinds} == shares
    mean = sum(shares[row["kind"]] * verdict.change(row) for row in kinds)
    assert decision["speed"]["improvement"] == pytest.approx(1 - np.exp(mean))
    assert made["arms"]["candidate"]["looks"][0]["improvement"] == pytest.approx(decision["speed"]["improvement"])


def test_a_job_in_one_arm_loads_only_the_candidate_and_compares_it_with_stored_times_of_the_best(store, tmp_path):
    limits, same = Limits(**STOP["limits"]), str(starting_code("fake"))
    baseline = result(store, tmp_path, arms={"best": same}, practice_repeats=3, passes=3)
    assert set(baseline["arms"]) == {"best"} and len(baseline["arms"]["best"]["runs"]) == 18
    times = verdict.times_of(baseline, limits, "best")
    assert set(times["kinds"]) == {"1", "2", "3"} and times["kinds"]["1"]["best_processes"] == [1, 1, 1]
    assert set(times["practice"]) == {"1", "2", "3"}
    fields = {"stop": STOP, "quick": ["1"], "practice_repeats": 3, "passes": 3, "best_times": times}
    (tmp_path / "one").mkdir()
    fast = result(store, tmp_path / "one", arms={"candidate": str(edited(tmp_path, "fast", *FAST))}, **fields)
    assert set(fast["arms"]) == {"candidate"}
    assert [look["outcome"] for look in fast["arms"]["candidate"]["looks"]] == ["kept"]
    decision = decide(fast, limits)
    assert decision["verdict"] == "kept" and decision["one_arm"] == "stored"
    assert decision["speed"]["uncertainty"] == pytest.approx(1 - np.exp(-Rule().drift))  # the fake's times repeat
    assert all(row["best_seconds"] == times["practice"]["1"] for row in decision["practice"])
    (tmp_path / "same").mkdir()
    unchanged = result(store, tmp_path / "same", arms={"candidate": same}, **fields)
    assert decide(unchanged, limits)["verdict"] == "rejected"
    assert unchanged["arms"]["candidate"]["stopped"]["why"].endswith("out of reach")


def test_a_job_on_another_gpu_than_it_asked_for_stops_at_once(store, tmp_path, nvidia_smi):
    nvidia_smi("NVIDIA H200")
    made = result(store, tmp_path, gpu="H100", arms={"candidate": str(starting_code("fake"))})
    assert "asked for H100 and runs on H200" in made["harness_error"]
    assert "arms" not in made and "host" not in made
    made = result(store, tmp_path, gpu="H200:2", arms={"candidate": str(starting_code("fake"))})
    assert "asked for H200:2 and runs on H200" in made["harness_error"]


def test_a_job_on_its_gpu_records_the_host_and_a_cpu_job_records_none(store, tmp_path, nvidia_smi):
    nvidia_smi("NVIDIA H200")
    arms = {"original": str(starting_code("fake"))}
    run_job(base_job(store, mode="originals", arms=arms, out="on-gpu", gpu="H200", groups=["practice"], repeats=1),
            tmp_path / "on-gpu")
    made = json.loads(store.get("on-gpu/result.json"))
    assert "harness_error" not in made
    assert made["host"]["driver"] == "595.45.04" and made["host"]["gpus"][0]["name"] == "NVIDIA H200"
    assert "host" not in json.loads(store.get("originals-run/result.json"))  # the store's originals ran on the CPU


def test_a_job_whose_host_cannot_be_read_records_none(store, tmp_path, nvidia_smi, monkeypatch):
    nvidia_smi("NVIDIA H200")
    monkeypatch.setattr(evaluate.machine, "host", lambda: evaluate.machine.smi("--unknown"))
    arms = {"original": str(starting_code("fake"))}
    run_job(base_job(store, mode="originals", arms=arms, out="on-gpu", gpu="H200", groups=["practice"], repeats=1),
            tmp_path / "on-gpu")
    made = json.loads(store.get("on-gpu/result.json"))
    assert "harness_error" not in made and made["host"] is None and made["arms"]["original"]["status"] == "ok"


def test_outputs_are_compared_and_written_by_the_adapter_with_the_jobs_option(monkeypatch):
    configured = []
    monkeypatch.setattr(Target, "configure", lambda self, chosen: configured.append(chosen))
    gpu_job.adapter.cache_clear()
    output = np.zeros((2, 2, 3), dtype=np.uint8)
    gpu_job.difference({"target": "fake", "option": "size=2"}, output, output)
    gpu_job.output_key({"target": "fake", "option": "size=2", "out": "x"}, "best", practice_cases("fake")[0], output)
    gpu_job.difference({"target": "fake"}, output, output)
    assert configured == [{"size": "2"}]
    gpu_job.adapter.cache_clear()
