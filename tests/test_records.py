import json
import time

import pytest

from harness import keys
from harness.records import all_correct, attempts, gain, load_state, record_spend, spend, write_attempt
from harness.store import LocalStore


def test_attempts_and_spend_are_read_back(tmp_path):
    store = LocalStore(tmp_path)
    write_attempt(store, {"id": "a1", "target": "fake", "verdict": "kept"}, "--- a\n+++ b\n")
    write_attempt(store, {"id": "a2", "target": "fake", "verdict": "rejected"}, "")
    store.put(keys.result(keys.attempt("fake", "a2")), b"{}")
    assert [record["verdict"] for record in attempts(store, "fake")] == ["kept", "rejected"]
    assert store.get(keys.change(keys.attempt("fake", "a1"))) == b"--- a\n+++ b\n"
    record_spend(store, "B200", 100.0, 0.17, ["attempts/fake/a1"])
    record_spend(store, "B200", 1.0, 0.01, ["scratch/fake/s1"])  # in the same second
    assert sum(entry["dollars"] for entry in spend(store)) == pytest.approx(0.18)
    assert spend(store, since=time.time() + 3600) == []


def test_a_state_that_counts_iterations_reads_as_sessions():
    stored = {"iterations": 3, "strategies": [{"n": 1, "iteration": 1}], "handoffs": [{"iteration": 2, "text": "t"}],
              "projects": [{"id": "p", "iteration": 3}]}
    state = load_state(json.dumps(stored).encode())
    assert state | {"quick_repeats": 0, "timed_passes": 0} == {
        "sessions": 3, "strategies": [{"n": 1, "session": 1}], "handoffs": [{"session": 2, "text": "t"}],
        "projects": [{"id": "p", "session": 3}], "quick_repeats": 0, "timed_passes": 0}
    assert load_state(json.dumps(state)) == state


def test_a_state_keeps_its_runs_per_case_and_an_older_one_takes_those_of_this_process(monkeypatch):
    monkeypatch.setattr("harness.records.QUICK_REPEATS", 2)
    monkeypatch.setattr("harness.records.TIMED_PASSES", 5)
    assert load_state(json.dumps({"sessions": 1})) == {"sessions": 1, "quick_repeats": 2, "timed_passes": 5}
    kept = {"sessions": 1, "quick_repeats": 1, "timed_passes": 1}
    assert load_state(json.dumps(kept)) == kept


def test_the_gain_and_the_correctness_of_an_attempt_read_from_its_decision():
    tested = {"decision": {"speed": {"improvement": 0.03}, "correct": {"practice": True, "hidden": False}}}
    assert gain(tested) == 0.03 and all_correct(tested) is False
    assert gain({"decision": {}}) is None and all_correct({"decision": {}}) is None and all_correct({}) is None
    assert all_correct({"decision": {"correct": {"practice": True, "hidden": True}}}) is True
