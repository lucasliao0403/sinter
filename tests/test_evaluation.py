import json
from pathlib import Path

import pytest

from harness.compare import Limits
from harness.errors import LOG_TAIL, HarnessError
from harness.evaluation import alternated, ran_result
from harness.store import open_store
from harness.verdict import decide


def rounds_of(tmp_path, status, missing=()):
    """Runs ``alternated`` with a fake runner whose candidate ends with ``status``, and whose rounds in ``missing``
    write no result. Returns the result and the jobs of each run."""
    store, sent = open_store(str(tmp_path)), []

    def run(jobs):
        sent.append(jobs)
        for job in jobs:
            name = next(iter(job["arms"]))
            ok = name == "best" or status == "ok"
            arm = {"status": status if not ok else "ok", "error": None if ok else "it broke",
                   "failed_in": None if ok else "load", "runs": []}
            if len(sent) not in missing:
                store.put(f"{job['out']}/result.json", json.dumps(
                    {"job": job, "cases": [], "started": 0, "seconds": 1.0, "arms": {name: arm}}).encode())

    job = {"mode": "evaluate", "out": "attempts/fake/1", "arms": {}}
    return alternated(run, job, Path("best"), Path("candidate"), 3, str(tmp_path))[0], sent


def test_the_rounds_in_turns_stop_after_a_failed_arm(tmp_path):
    result, sent = rounds_of(tmp_path, "error")
    assert len(sent) == 1 and result["job"]["rounds"] == 1
    assert result["arms"]["candidate"]["status"] == "error" and result["arms"]["best"]["status"] == "ok"
    decision = decide(result, Limits(1.0, 2.0))
    assert decision["verdict"] == "rejected" and decision["candidate_error"] == "it broke"
    passed, sent = rounds_of(tmp_path / "ok", "ok")
    assert len(sent) == 3 and passed["job"]["rounds"] == 3


def test_a_round_with_no_result_is_a_harness_error_and_the_last(tmp_path):
    result, sent = rounds_of(tmp_path, "ok", missing=(2,))
    assert len(sent) == 2 and "round 2 of the candidate arm left no result" in result["harness_error"]
    assert decide(result, Limits(1.0, 2.0))["verdict"] == "error"
    lost, sent = rounds_of(tmp_path / "first", "ok", missing=(1,))
    assert len(sent) == 1 and "harness_error" in lost and lost["job"]["out"] == "attempts/fake/1"


def test_a_run_that_wrote_no_result_stops_with_the_end_of_its_log(tmp_path):
    store = open_store(str(tmp_path))
    store.put("run-1/result.json", b'{"arms": {}}')
    assert ran_result(str(tmp_path), "run-1", "log") == {"arms": {}}
    with pytest.raises(HarnessError, match="^job run-2 wrote no result: FileNotFoundError") as stopped:
        ran_result(str(tmp_path), "run-2", "x" * LOG_TAIL + "the end", "job run-2")
    assert str(stopped.value).endswith("\n" + ("x" * LOG_TAIL + "the end")[-LOG_TAIL:])
