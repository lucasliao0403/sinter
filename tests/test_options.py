"""Options of a target: a run with options has its own originals and limits, the default run keeps today's keys, and a
campaign keeps its options."""

import json

import pytest

from harness.adapter import option_text
from harness.campaign import Campaign
from harness.cases import dumps
from harness.errors import HarnessError
from harness.evaluation import base_job, code_hash, limits, limits_key, originals_job
from harness.adapter import starting_code
from harness.runners import LocalRunner
from harness.store import LocalStore

CAPS = {"gpu_dollars": 10.0, "agent_dollars": 10.0, "hours": 1.0, "max_failures_in_a_row": 2}


def test_the_default_selection_of_layers_is_no_option_and_two_ways_to_write_one_selection_are_one():
    assert option_text("ergo", []) == option_text("ergo", ["layers=2-3"]) == option_text("ergo", ["layers=2,3"]) == ""
    assert option_text("ergo", ["layers=all"]) == option_text("ergo", ["layers=0-63"]) == "layers=0-63"
    assert option_text("ergo", ["layers=5"]) == "layers=5"
    for wrong in (["layers=60-64"], ["layers=1,3"], ["width=8"]):
        with pytest.raises(HarnessError):
            option_text("ergo", wrong)


def test_two_selections_have_their_own_originals_and_limits_and_the_default_keeps_its_keys():
    default = base_job("ergo", "B200")
    assert default == {"target": "ergo", "gpu": "B200", "hidden_cases": "targets/ergo/kinds/hidden.json",
                       "originals": f"originals/ergo/B200/{code_hash(starting_code('ergo'))}"}
    one, other = (base_job("ergo", "B200:8", given) for given in ("layers=0-63", "layers=0-7"))
    assert len({default["originals"], one["originals"], other["originals"]}) == 3
    assert one["originals"].endswith("/layers=0-63") and one["option"] == "layers=0-63"
    assert limits_key("B200") == "B200" and limits_key("B200:8", "layers=0-63") == "B200 layers=0-63"
    assert base_job("ergo", "B200:8")["originals"] == default["originals"]  # a type, whatever the count
    assert "B200" in json.loads((starting_code("ergo").parent / "limits.json").read_text())


def test_a_campaign_keeps_its_options_when_it_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr("harness.campaign.limits", lambda target, gpu, option, workload: option)
    store = LocalStore(tmp_path / "store")
    store.put("targets/fake/kinds/hidden.json", dumps([]).encode())
    runner = LocalRunner(str(store.root), homes=tmp_path / "homes")
    made = Campaign.create(tmp_path / "fake-1", "fake", runner, dict(CAPS), option="size=small")
    made.backup()
    again = Campaign.restore(tmp_path / "again" / "fake-1", runner)
    assert again.option == again.limits == "size=small"
    assert originals_job("fake", "cpu", "x", again.option)["originals"].endswith("/size=small")


def test_a_workload_has_limits_of_its_own_when_calibration_wrote_them_and_else_those_of_its_gpu(tmp_path, monkeypatch):
    assert limits_key("B200", "", "batched") == "B200 workload=batched"
    assert limits_key("B200:8", "layers=0-63", "batched") == "B200 layers=0-63 workload=batched"
    assert limits_key("B200") == limits_key("B200", "", "default") == "B200"
    monkeypatch.setattr("harness.evaluation.TARGETS", tmp_path)
    (tmp_path / "fake").mkdir()
    (tmp_path / "fake" / "limits.json").write_text(json.dumps({"cpu": {"mean": 1, "worst": 2},
                                                               "cpu workload=w": {"mean": 3, "worst": 4}}))
    assert limits("fake", "cpu", "", "w").mean == 3 and limits("fake", "cpu", "", "other").mean == 1
