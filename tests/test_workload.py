"""A workload: the kinds of request with the share of each, and the cases of each workload apart."""

import json
import shutil

import pytest

from harness import workload
from harness.adapter import TARGETS
from harness.cases import Case, dumps
from harness.errors import HarnessError
from harness.evaluation import base_job
from harness.gpu import evaluate
from harness.store import LocalStore

KINDS = [{"kind": "a", "share": 3, "width": 64, "height": 64, "batch": 2},
         {"kind": "b", "share": 1, "width": 96, "height": 96}]


def case(group: str, kind: dict) -> Case:
    params = {name: value for name, value in kind.items() if name not in ("kind", "share")}
    return Case(f"{group[0]}{kind['kind']}", "a cat", 7, group, kind["kind"], params)


@pytest.fixture
def targets(tmp_path, monkeypatch):
    """The fake target with a workload "busy" of two kinds, its cases in git."""
    root = tmp_path / "targets"
    shutil.copytree(TARGETS / "fake", root / "fake", ignore=shutil.ignore_patterns("code"))
    (root / "fake" / "workloads").mkdir(exist_ok=True)
    (root / "fake" / "workloads" / "busy.json").write_text(json.dumps({"about": "test", "kinds": KINDS}))
    (root / "fake" / "cases" / "busy").mkdir()
    for group in ("practice", "hidden"):
        (root / "fake" / "cases" / "busy" / f"{group}.json").write_text(dumps([case(group, kind) for kind in KINDS]))
    monkeypatch.setattr(workload, "TARGETS", root)
    return root


def test_the_default_workload_is_the_kinds_of_the_practice_cases_each_with_the_same_share():
    assert workload.names("flux3_klein")[0] == "default"
    assert workload.shares("fake") == {"1": 1 / 3, "2": 1 / 3, "3": 1 / 3}
    assert workload.hidden_key("fake") == "targets/fake/kinds/hidden.json"
    workload.check("fake")
    with pytest.raises(HarnessError, match="no workload"):
        workload.shares("fake", "busy")


def test_a_workload_file_gives_its_kinds_their_shares_and_its_cases_are_apart(targets, tmp_path):
    assert workload.names("fake") == ["default", "batched", "busy"]
    assert workload.shares("fake", "busy") == {"a": 0.75, "b": 0.25}
    assert [c.params for c in workload.practice_cases("fake", "busy")] == [
        {"width": 64, "height": 64, "batch": 2}, {"width": 96, "height": 96}]
    workload.check("fake", "busy")
    job = base_job("fake", "cpu", workload="busy")
    assert job["hidden_cases"] == "targets/fake/kinds/busy/hidden.json" and job["workload"] == "busy"
    assert job["originals"] == base_job("fake", "cpu")["originals"]  # one prefix: keys name the case by its digest
    assert job["shares"] == {"a": 0.75, "b": 0.25}  # a job holds the shares when they differ
    assert "workload" not in base_job("fake", "cpu") and "shares" not in base_job("fake", "cpu")
    empty = LocalStore(tmp_path / "empty")
    found = evaluate.load_cases(job | {"kinds": None, "groups": ["practice", "hidden"]}, empty)
    assert [c.id for c in found] == ["pa", "pb", "ha", "hb"]


def test_practice_cases_that_are_not_the_kinds_of_the_workload_stop_it(targets):
    (targets / "fake" / "cases" / "busy" / "practice.json").write_text(dumps([case("practice", KINDS[0])]))
    with pytest.raises(HarnessError, match="not one case of each"):
        workload.check("fake", "busy")
    (targets / "fake" / "workloads" / "busy.json").write_text(json.dumps({"kinds": [KINDS[0] | {"share": 0}]}))
    with pytest.raises(HarnessError, match="share above 0"):
        workload.shares("fake", "busy")


def test_a_workload_with_no_practice_cases_stops_with_a_message(targets):
    (targets / "fake" / "cases" / "busy" / "practice.json").unlink()
    with pytest.raises(HarnessError, match="not one case of each"):
        workload.check("fake", "busy")
