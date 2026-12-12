import sys

from harness import smoke, strategy

KEEP = '''
import json, pathlib, subprocess
source = pathlib.Path("fakemodel.py")
source.write_text(source.read_text().replace({old!r}, {new!r}))
subprocess.run([".harness/bin/test", "1", "compute each row once"], capture_output=True)
print(json.dumps({{"is_error": False, "total_cost_usd": 0.0, "result": "done"}}))
'''

DIRECTIONS = "\n\n".join(f"## {n}. a direction\n" + "\n".join(f"{field}: something" for field in strategy.FIELDS)
                          for n in (1, 2))
PROJECT = '''
import json, pathlib, subprocess
if "This is a strategy session" in pathlib.Path(".harness/briefing.md").read_text():
    if {directions}:
        pathlib.Path("directions.md").write_text({text!r})
        subprocess.run([".harness/bin/directions"], capture_output=True)
else:
    subprocess.run([".harness/bin/project", "row blur", "compute each row once"], capture_output=True)
    source = pathlib.Path("fakemodel.py")
    source.write_text(source.read_text().replace({old!r}, {new!r}))
    subprocess.run([".harness/bin/checkpoint", "1", "compute each row once"], capture_output=True)
print(json.dumps({{"is_error": False, "total_cost_usd": 0.0, "result": "done"}}))
'''


def test_a_session_that_records_a_verdict_passes(tmp_path):
    from conftest import FAST

    script = tmp_path / "agent.py"
    script.write_text(KEEP.format(old=FAST[0], new=FAST[1]))
    ok, text = smoke.run("laptop", str(tmp_path / "store"), arguments=[sys.executable, str(script)])
    assert ok and text.startswith("PASS: the session ran a test, verdict kept")


def test_a_session_with_an_error_fails(tmp_path, monkeypatch):
    monkeypatch.setattr("harness.campaign.RETRY_S", 0)
    failed = [sys.executable, "-c", "print('{\"is_error\": true, \"result\": \"every command was denied\"}')"]
    ok, text = smoke.run("laptop", str(tmp_path / "store"), arguments=failed)
    assert not ok and text.startswith("FAIL: the session ended with an error") and "every command was denied" in text


def test_a_session_with_no_test_fails(tmp_path):
    ok, text = smoke.run("laptop", str(tmp_path / "store"), arguments=[sys.executable, "-c", "print('{}')"])
    assert not ok and text.startswith("FAIL: the session has no recorded verdict")


def test_the_store_of_a_sandbox_is_in_the_bucket_of_the_store(monkeypatch):
    monkeypatch.setenv("HARNESS_STORE", "s3://b/runs")
    assert smoke.store_for("modal-cpu") == "s3://b/harness-smoke"


def project_agent(tmp_path, directions: bool = True) -> list[str]:
    from conftest import FAST

    script = tmp_path / "agent.py"
    script.write_text(PROJECT.format(directions=directions, text=DIRECTIONS, old=FAST[0], new=FAST[1]))
    return [sys.executable, str(script)]


def test_a_strategy_session_and_a_project_step_with_a_checkpoint_pass(tmp_path):
    ok, text = smoke.run("laptop", str(tmp_path / "store"), arguments=project_agent(tmp_path), projects=True)
    assert ok and text.startswith("PASS: the strategy session stored a list of directions, and the project step a "
                                  "checkpoint")


def test_a_strategy_session_with_no_list_fails(tmp_path):
    ok, text = smoke.run("laptop", str(tmp_path / "store"), arguments=project_agent(tmp_path, directions=False),
                         projects=True)
    assert not ok and text.startswith("FAIL: the strategy session stored no list of directions")


def test_a_campaign_without_a_sandbox_is_waited_for_at_once(monkeypatch):
    monkeypatch.setattr(smoke.hosts, "find", lambda campaign_id: None)
    assert smoke.wait("c1") == "the campaign has no sandbox"
