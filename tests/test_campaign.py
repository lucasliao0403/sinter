import json
import re
import shutil
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import FAST, FAST_BUT_ONE_KIND_SLOW, FEWER_STEPS, HIDDEN, ends
from test_caches import CACHING

from harness import strategy, workspace
from harness.adapter import starting_code
from harness.backends import claude
from harness.campaign import STOPPING, Campaign, printed_failure, scratch, stop_key
from harness.cases import dumps
from harness.cli import main
from harness.compare import Limits
from harness.config import GPU_DOLLARS_PER_SECOND, ROUNDS
from harness.errors import HarnessError
from harness.evaluation import originals_job
from harness.export import code_patches, export_branch
from harness.records import attempts
from harness.runners import LocalRunner, Run
from harness.store import LocalStore

CAPS = {"gpu_dollars": 10.0, "agent_dollars": 10.0, "hours": 1.0, "max_failures_in_a_row": 2}
AGENT = '''
import json, pathlib, subprocess, sys
if "--resume" in sys.argv:  # a nudge: this scripted agent has nothing more to do
    print('{{"type": "result"}}')
    raise SystemExit
run = lambda *line: subprocess.run(line, capture_output=True, text=True).stdout
source = pathlib.Path("fakemodel.py")
source.write_text(source.read_text().replace({old!r}, {new!r}))
unknown = run(".harness/bin/test", "9", "a hypothesis")
diff = run(".harness/bin/git", "diff", "--stat")
no_hypothesis = run(".harness/bin/test")
tested = run(".harness/bin/test", {kind!r}, {subject!r})
run(".harness/bin/note", "the row loop ran four times. " + "x" * 5000)
again = run(".harness/bin/test", "another hypothesis")
print(json.dumps({{"type": "result", "total_cost_usd": 0.25, "unknown": unknown, "tested": tested, "again": again, "diff": diff, "no_hypothesis": no_hypothesis}}))
'''


@pytest.fixture
def campaign(tmp_path) -> Campaign:
    store = LocalStore(tmp_path / "store")
    store.put("targets/fake/kinds/hidden.json", dumps(HIDDEN).encode())
    runner = LocalRunner(str(store.root), homes=tmp_path / "homes")
    runner.run([originals_job("fake", "cpu", "originals-run")])
    return Campaign.create(tmp_path / "fake-1", "fake", runner, dict(CAPS))


def session(campaign: Campaign, tmp_path, edit, subject: str, kind: str = "1") -> dict:
    script = tmp_path / "agent.py"
    script.write_text(AGENT.format(old=edit[0], new=edit[1], subject=subject, kind=kind))
    return campaign.session(arguments=[sys.executable, str(script)])


def test_a_hypothesis_of_several_lines_is_kept_whole_on_one_line(campaign):
    kinds, hypothesis, wrong = campaign.named_kinds(["2", "1", "fuse the norms;\n\n  cache the rotation\n"])
    assert (kinds, hypothesis, wrong) == (["2", "1"], "fuse the norms; cache the rotation", "")


def test_a_good_change_is_kept_and_profiled(campaign, tmp_path):
    report = session(campaign, tmp_path, FAST, "compute each row once")
    state, (record,) = campaign.state, attempts(campaign.store, "fake")
    test = record["id"]
    assert report["tested"].startswith(f"Test {test}. `.harness/bin/kb test {test}` shows this answer again.\n"
                                       "Verdict: kept.")
    assert "on average over the 3 kinds" in report["tested"]
    assert "Each hidden prompt ran 3 times of your commit. The looks at the gain: look 1 after 9 timings of your " \
           "commit: " \
           in report["tested"] and "While the gain is neither kept nor out of reach" in report["tested"]
    assert campaign.answer({"command": "kb", "arguments": ["test", test]})[0] + "\n" == report["tested"]
    assert report["tested"].strip().endswith("Verdict: kept. This commit is the current best, and the next test "
                                             "measures against it.")
    assert "The practice prompts of the quick stage:" in report["tested"]
    assert "Each practice prompt ran 3 times" in report["tested"]
    assert "One profiled output of your commit, next to the profile of the best from the start of the session: kind " \
           "1, 96x96" in report["tested"]
    assert "stage step" in report["tested"] and "kb profile" in report["tested"]
    assert "No kind 9" in report["unknown"] and campaign.tests == 1
    assert "Nothing to test. The files are the same as the current best." in report["again"]
    assert "fakemodel.py" in report["diff"] and "Give your hypothesis" in report["no_hypothesis"]
    assert state["best"] == workspace.head(campaign.workspace) != state["base"]
    assert state["streak"] == 0 and state["kept"] == 1 and state["agent_dollars"] == 0.25 and state["profile"]
    assert record["verdict"] == "kept" and record["hypothesis"] == "compute each row once"
    assert record["special_note"] == "the row loop ran four times. " + "x" * 5000 and record["parent"] == state["base"]
    assert "if True" in campaign.store.get(f"attempts/fake/{record['id']}/change.diff").decode()
    assert "kind 1, 96x96" in campaign.answer({"command": "kb", "arguments": ["profile", record["id"]]})[0]
    assert "No profile" in campaign.answer({"command": "kb", "arguments": ["profile", "../x"]})[0]

    final = campaign.finish(passes=3)
    assert len(final["decision"]["speed"]["kinds"]) == 3 and final["decision"]["correct"]["hidden"]

    repo = tmp_path / "repo"
    shutil.copytree(starting_code("fake"), repo / "targets" / "fake" / "code")
    for line in (["init", "-q", "-b", "main"], ["add", "-A"], ["commit", "-q", "-m", "start"]):
        workspace.git(repo, *line)
    assert export_branch(campaign.state, campaign.workspace, repo) == "campaign/fake-1"
    assert workspace.git(repo, "log", "--format=%s", "campaign/fake-1").splitlines() == ["compute each row once", "start"]
    assert "if True" in workspace.git(repo, "show", "campaign/fake-1:targets/fake/code/fakemodel.py")

    later = Campaign.create(tmp_path / "fake-2", "fake", campaign.runner, dict(CAPS),
                            start=code_patches("campaign/fake-1", "fake", repo))
    assert later.state["base"] != later.state["best"] == workspace.head(later.workspace)
    assert workspace.subject(later.workspace, later.state["best"]) == "compute each row once"
    assert "if True" in (later.workspace / "fakemodel.py").read_text() and later.state["kept"] == 0
    assert later.state["strategy_due"] and not campaign.state["strategy_due"]  # a start from a best begins with one


def kept_edit(campaign: Campaign, tmp_path, kind: str, lose_profile: bool = False) -> list[str]:
    """Keeps an edit that is faster and writes a compile cache. Returns the modes of the jobs that ran."""
    modes, run = [], campaign.runner.run

    def watched(jobs, *turn):
        made = run(jobs, *turn)
        modes.extend(job["mode"] for job in jobs)
        if lose_profile and jobs[0]["mode"] == "evaluate":
            (campaign.store.root / jobs[0]["out"] / "profiles" / "candidate.json").unlink()
        return made

    campaign.runner.run = watched
    report = scripted(campaign, tmp_path, f"edit({FAST[0]!r}, {FAST[1]!r})\nedit({CACHING[0]!r}, {CACHING[1]!r})\n"
                      f"out['tested'] = run('.harness/bin/test', {kind!r}, 'compute each row once')")
    assert "Verdict: kept." in report["tested"]
    return modes


def test_a_kept_change_keeps_its_cache_and_the_next_session_profiles_it_on_every_kind(campaign, tmp_path):
    # The one profile job is of the first best, and the first evaluation times it alone for the tests in one arm.
    assert kept_edit(campaign, tmp_path, "2") == ["profile", "evaluate", "evaluate"]
    state, store = campaign.state, campaign.store
    assert state["profile_commit"] == state["base"] != state["best"]
    assert store.get(f"caches/fake-1/{state['best']}.tar") == store.get("caches/fake-1/session-1.tar")
    results = [json.loads(store.get(key)) for key in store.keys("") if key.endswith("/result.json")]
    assert {result["job"]["mode"]: result["job"].get("campaign") for result in results} == \
        {"originals": None, "profile": "fake-1", "evaluate": "fake-1"}
    text = campaign.answer({"command": "profile", "arguments": []})[0]
    assert "a best before the current one" in text and "The next session profiles the current best" in text
    jobs, run = [], campaign.runner.run
    campaign.runner.run = lambda given, *turn: jobs.extend(given) or run(given, *turn)
    for _ in range(2):
        campaign.session(arguments=ends())
    assert [job["mode"] for job in jobs] == ["profile"]  # only the first session on a best profiles it
    assert state["profile_commit"] == state["best"] and state["profile"].startswith("profiles/fake/")
    text = campaign.answer({"command": "profile", "arguments": []})[0]
    assert f"the current best, commit {state['best'][:12]}" in text and "Kind 1:" in text
    assert text.splitlines()[4].split()[:2] == ["2", "128x64"]
    files = campaign.workspace / ".harness" / "profiles"
    assert sorted(path.name for path in files.iterdir()) == ["1.json", "1.txt", "2.json", "2.txt", "3.json", "3.txt"]
    assert "8 times: " in (files / "2.txt").read_text() and state["best"] in (files / "2.txt").read_text()


def test_another_machine_continues_a_campaign_from_the_store(campaign, tmp_path, capsys, monkeypatch):
    session(campaign, tmp_path, FAST, "compute each row once")
    assert campaign.run(max_sessions=0) == "0 sessions are done"
    store = str(campaign.store.root)
    main(["status", "--campaign", "fake-1", "--store", store])
    out = capsys.readouterr().out
    assert "stopped: 0 sessions are done" in out and "attempts: 1 kept, 0 rejected" in out
    assert "1 sessions, 1 kept" in out and "compute each row once" in out
    assert len(campaign.store.keys("campaigns/fake-1/sessions/")) == 4
    assert campaign.store.exists("campaigns/fake-1/sessions/001.transcript.jsonl")

    monkeypatch.setattr("harness.cli.CAMPAIGNS", tmp_path / "elsewhere")
    passes = campaign.state["timed_passes"]
    monkeypatch.setattr("harness.records.TIMED_PASSES", passes + 1)  # a shell with other runs per case
    main(["campaign", "--resume", "fake-1", "--store", store, "--max-sessions", "0", "--effort", "low"])
    other = Campaign(tmp_path / "elsewhere" / "fake-1", campaign.runner)
    assert (other.state["model"], other.state["effort"]) == (claude.AGENT_MODEL["claude"], "low")
    assert other.state["timed_passes"] == passes
    assert other.state["best"] == campaign.state["best"] == workspace.head(other.workspace)
    assert workspace.is_clean(other.workspace) and (other.workspace / ".harness" / "bin" / "test").exists()
    assert (other.workspace / ".harness" / "bench.py").read_text().startswith('"""')
    other.session(arguments=ends())
    stored = json.loads(campaign.store.get("campaigns/fake-1/state.json"))
    assert stored["sessions"] == 2 and stored["streak"] == 1 and stored["kept"] == 1

    repo = tmp_path / "repo"
    shutil.copytree(starting_code("fake"), repo / "targets" / "fake" / "code")
    for line in (["init", "-q", "-b", "main"], ["add", "-A"], ["commit", "-q", "-m", "start"]):
        workspace.git(repo, *line)
    monkeypatch.setattr("harness.export.ROOT", repo)
    main(["export", "--campaign", "fake-1", "--store", store])
    assert "branch: campaign/fake-1" in capsys.readouterr().out
    assert "if True" in workspace.git(repo, "show", "campaign/fake-1:targets/fake/code/fakemodel.py")


def test_a_lossy_change_is_reverted(campaign, tmp_path):
    report = session(campaign, tmp_path, FEWER_STEPS, "seven steps are enough")
    assert ("The test ended after the quick stage: an output differs from its original, and its single steps do not "
            "pass the checks.") in report["tested"]
    assert "No attempt is recorded" in report["tested"] and "hid1" not in json.dumps(report)
    assert campaign.state["best"] == campaign.state["base"] == workspace.head(campaign.workspace)
    (record,) = attempts(campaign.store, "fake")  # a session with no verdict keeps its files as an attempt
    assert campaign.state["streak"] == 1 and record["verdict"] == "unfinished"
    assert record["hypothesis"] == "seven steps are enough"
    assert "STEPS = 7" in campaign.store.get(f"attempts/fake/{record['id']}/change.diff").decode()


def test_a_change_that_passes_the_quick_stage_and_fails_later_is_rejected(campaign, tmp_path):
    # Faster, and wrong only on images that are 64 pixels wide. The quick stage runs kind 1, which is 96 wide.
    wrong_on_one_kind = (FAST[0], "        if x.shape[1] == 64:\n            x = x * 0\n" + FAST[1])
    report = session(campaign, tmp_path, wrong_on_one_kind, "compute each row once")
    # The files stay after the verdict, so the agent's second test runs them again: two attempts, one failure.
    again, record = sorted(attempts(campaign.store, "fake"), key=lambda record: record["hypothesis"])
    assert again["verdict"] == "rejected" and again["hypothesis"] == "another hypothesis"
    assert "Verdict: rejected." in report["tested"] and not any(case.id in json.dumps(report) for case in HIDDEN)
    stream = (campaign.folder / "sessions" / "001.transcript.jsonl").read_text()
    assert "Verdict: rejected." in stream and not any(case.id in stream or case.prompt in stream for case in HIDDEN)
    assert record["verdict"] == "rejected"
    assert ("an output of a hidden case differs from its original, and its single steps do not pass the checks"
            in record["reasons"])
    assert campaign.state["streak"] == 1 and campaign.state["best"] == workspace.head(campaign.workspace)
    assert campaign.state["best"] == campaign.state["base"] == workspace.head(campaign.workspace)
    assert "STEPS = 8" in (campaign.workspace / "fakemodel.py").read_text()
    assert campaign.state["streak"] == 1 and campaign.finish() is None


def test_a_session_with_no_submit_counts_as_a_failure_in_a_row(campaign):
    campaign.session(arguments=ends())
    assert campaign.state["streak"] == 1 and attempts(campaign.store, "fake") == []
    campaign.state["streak"] = 2
    assert campaign.run() == "2 evaluations in a row kept no change"


def test_the_gpu_budget_stops_a_campaign(campaign):
    campaign.state["gpu_dollars"] = 10.0
    assert campaign.stop_reason() == "the GPU budget is used" and campaign.test([])[1] == 1


@pytest.mark.parametrize("two_arms", [False, True])
def test_the_final_measurement_fits_in_the_gpu_cap(campaign, tmp_path, two_arms):
    campaign.state["two_arms"] = two_arms
    local, cap = campaign.runner.run, 10.0 if two_arms else 9.0
    campaign.state["caps"]["gpu_dollars"] = cap
    # each run costs this
    campaign.runner.run = lambda jobs, *turn: replace(local(jobs, *turn), dollars=3.0 if two_arms else 1.0)
    assert campaign.final_dollars() == cap / 10  # a tenth of the cap, before any test has run its full stage
    report = scripted(campaign, tmp_path, f"edit({FAST[0]!r}, {FAST[1]!r})\n"
                      "out['kept'] = run('.harness/bin/test', '1', 'compute each row once')\n"
                      f"edit({FEWER_STEPS[0]!r}, {FEWER_STEPS[1]!r})\n"
                      "out['refused'] = run('.harness/bin/test', '1', 'one step less')")
    # In two arms the first profile and the test cost $6, and the final measurement is expected to cost what the test
    # did. In one arm the profile, the times of the best and the test cost $3, and the final measurement loads each
    # version alone ROUNDS times: 2 ROUNDS times what the test cost.
    assert "Verdict: kept." in report["kept"] and campaign.final_dollars() == (3.0 if two_arms else 2 * ROUNDS)
    assert report["refused"].startswith("The GPU budget is used")
    assert campaign.state["gpu_dollars"] == (6.0 if two_arms else 3.0)
    assert campaign.run() == "the GPU budget is used"
    campaign.finish()
    assert campaign.state["final"] and campaign.state["gpu_dollars"] == (9.0 if two_arms else 3.0 + ROUNDS)


def test_the_stored_state_shows_the_gpu_spend_during_a_session(campaign):
    campaign.backup()
    local = campaign.runner.run
    campaign.runner.run = lambda jobs, *turn: replace(local(jobs, *turn), dollars=3.0)
    campaign.started = time.time() - 60  # a session in progress
    campaign.profile_best()
    stored = json.loads(campaign.store.get("campaigns/fake-1/state.json"))
    assert stored["gpu_dollars"] == stored["run_dollars"] == 3.0 and stored["seconds"] >= 60
    campaign.state["best"] = "a commit that the stored bundle does not have"
    campaign.charge_scratch(Run("cpu", 10.0, 0.5, ""), "scratch/fake/s1", ran=True)
    stored = json.loads(campaign.store.get("campaigns/fake-1/state.json"))
    assert stored["gpu_dollars"] == 3.5 and stored["scratch_runs"] == 1 and stored["scratch_dollars"] == 0.5
    assert stored["best"] == stored["base"] and stored["sessions"] == 0


def test_a_gpu_cap_of_0_stops_a_paid_campaign_and_not_a_free_one(campaign):
    campaign.state["caps"]["gpu_dollars"] = 0.0
    assert campaign.stop_reason() is None and campaign.spent() is None  # a local run costs $0
    campaign.runner.gpu = "L40S"
    assert campaign.stop_reason() == "the GPU budget is used"


def test_the_gpu_commands_refuse_once_the_budget_or_the_time_is_used(campaign):
    campaign.state |= {"gpu_dollars": 9.0, "run_dollars": 1.5}  # $1 is left, and the last run cost $1.50
    text, code = campaign.answer({"command": "test", "arguments": ["1", "a change"]})
    assert code == 1 and text.startswith("The GPU budget is used, so the campaign is ending") and "handoff" in text
    assert campaign.answer({"command": "checkpoint", "arguments": ["1", "a step"]})[1] == 1
    campaign.state |= {"gpu_dollars": 0.0, "seconds": 3000.0}
    assert campaign.spent() is None
    campaign.started = time.time() - 600  # a session in progress brings the campaign to its hour
    assert campaign.answer({"command": "scratch", "arguments": ["x.py"]})[0].startswith("The time limit is reached")
    assert campaign.stop_reason() == "the time limit is reached"


def test_a_gpu_run_in_progress_counts_toward_the_budget(campaign):
    campaign.state |= {"gpu_dollars": 7.5, "run_dollars": 1.0}  # $1.50 is left, and the last run cost $1
    assert campaign.spent() is None
    campaign.running = 1  # a run in progress may cost $1 too
    assert campaign.spent() == "the GPU budget is used"


def test_a_session_ends_soon_after_the_time_of_the_campaign_is_used(campaign, monkeypatch):
    monkeypatch.setattr("harness.campaign.GRACE_S", 1)
    monkeypatch.setattr("harness.campaign.RETRY_S", 0)  # the stopped session gave no result
    campaign.state["seconds"] = campaign.state["caps"]["hours"] * 3600
    started = time.time()
    campaign.session(arguments=[sys.executable, "-c", "import time; time.sleep(60)"])
    assert time.time() - started < 30 and campaign.state["sessions"] == 1



def test_a_session_with_no_result_failed_unless_the_harness_ended_it_at_its_deadline(campaign, monkeypatch):
    monkeypatch.setattr("harness.campaign.GRACE_S", 1)
    stream = '{"type": "system", "subtype": "init"}'
    crashed = campaign.session(arguments=[sys.executable, "-c", f"print({stream!r})"])
    assert crashed["is_error"] and crashed["lost"] and "nudged" not in crashed
    campaign.state["seconds"] = campaign.state["caps"]["hours"] * 3600
    ended = campaign.session(arguments=[sys.executable, "-c", f"import time; print({stream!r}, flush=True); "
                                        "time.sleep(60)"])
    assert ended["is_error"] and not ended["lost"] and not ended["unstarted"]


STOPPED = """
import json, pathlib, subprocess, sys, time
run = lambda *line: subprocess.run(line, capture_output=True, text=True).stdout
pathlib.Path(sys.argv[1]).parent.mkdir(parents=True, exist_ok=True)
pathlib.Path(sys.argv[1]).write_text('{"id": "stop-1"}')  # sinter stop --finish, during the session
time.sleep(0.5)
out = {"tested": run(".harness/bin/test", "1", "a change")}
run(".harness/bin/handoff", "stopped before the change")
print(json.dumps(out), flush=True)
time.sleep(60)  # the session goes on until the harness ends it
"""


def test_a_stop_request_ends_the_session_as_the_time_limit_does_and_then_the_campaign(campaign, tmp_path,
                                                                                         monkeypatch):
    monkeypatch.setattr("harness.campaign.GRACE_S", 1)
    monkeypatch.setattr("harness.campaign.STOP_POLL_S", 0)
    monkeypatch.setattr("harness.campaign.RETRY_S", 0)
    script, request = tmp_path / "stopped.py", campaign.store.root / stop_key(campaign.state["id"])
    script.write_text(STOPPED)
    campaign.worked = True  # the ended session reports no cost, which is no failure to reach the model
    session = campaign.session
    campaign.session = lambda model, effort=None: session(model, arguments=[sys.executable, str(script), str(request)])
    started = time.time()
    assert campaign.run() == STOPPING
    assert time.time() - started < 30 and campaign.state["sessions"] == 1
    assert campaign.state["handoffs"][-1]["text"] == "stopped before the change"
    assert campaign.state["stopped"] == STOPPING and campaign.state["saved"]
    assert campaign.state["stops_handled"] == ["stop-1"]
    assert campaign.stop_reason() is None  # a campaign that continues does not stop at once on the same request
    request.write_text('{"id": "stop-2"}')
    assert campaign.stop_reason() == STOPPING


def test_a_stop_request_is_read_from_the_store_at_most_every_poll(campaign, monkeypatch):
    looked = []
    exists = campaign.store.exists
    monkeypatch.setattr(campaign.store, "exists", lambda key: looked.append(key) or exists(key))
    assert campaign.spent() is None and campaign.spent() is None and len(looked) == 1
    campaign.store.put(stop_key(campaign.state["id"]), b'{"id": "stop-1"}')
    campaign.stop_looked = 0.0
    text, code = campaign.answer({"command": "test", "arguments": ["1", "a change"]})
    assert code == 1 and text.startswith("A stop is requested, so the campaign is ending") and "handoff" in text


def test_a_gpu_budget_that_cannot_pay_for_one_more_session_stops_a_campaign(campaign):
    cap = campaign.state["caps"]["gpu_dollars"]
    campaign.state |= {"sessions": 10, "gpu_dollars": 0.5 * cap}  # a session costs a twentieth of the budget
    assert campaign.stop_reason() is None
    campaign.state["gpu_dollars"] = 0.94 * cap  # 6% is left, and a session costs 9.4%
    assert campaign.stop_reason() == "the GPU budget is used"
    campaign.state |= {"sessions": 0, "gpu_dollars": 0.2 * cap}  # the first profile, before any session
    assert campaign.stop_reason() is None


# A scripted agent for the tests of a change that takes several sessions. ``body`` is Python that uses ``run``
# and ``edit`` and fills ``out``.
STEPS = '''
import json, pathlib, subprocess, sys
if "--resume" in sys.argv:  # a nudge: this scripted agent has nothing more to do
    print('{{"type": "result"}}')
    raise SystemExit
run = lambda *line: subprocess.run(line, capture_output=True, text=True).stdout
source = pathlib.Path("fakemodel.py")
edit = lambda old, new: source.write_text(source.read_text().replace(old, new))
out = {{}}
{body}
print(json.dumps({{"type": "result", "total_cost_usd": 0.0, "source": source.read_text()}} | out))
'''
WRONG = "        x = x * 0\n"  # a line that makes every image black


def scripted(campaign: Campaign, tmp_path, body: str) -> dict:
    script = tmp_path / "steps.py"
    script.write_text(STEPS.format(body=body))
    return campaign.session(arguments=[sys.executable, str(script)])


WHEN_COMMITTED = ("import time\n"
                  "while run('.harness/bin/git', 'log', '-1', '--format=%s').strip() != {subject!r}:\n"
                  "    time.sleep(0.05)\n")


def test_commands_run_while_a_test_runs_and_edits_do_not_change_it(campaign, tmp_path, monkeypatch):
    # The run of the test ends once the agent has looked whether the test still runs.
    looked, run = tmp_path / "looked", campaign.runner.run

    def held(jobs, *arguments):
        done = run(jobs, *arguments)
        deadline = time.monotonic() + 600
        while jobs[0].get("out", "").startswith("attempts/") and not looked.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        return done

    monkeypatch.setattr(campaign.runner, "run", held)
    report = scripted(campaign, tmp_path, f"edit({FAST[0]!r}, {FAST[1]!r})\n"
                      "test = subprocess.Popen(['.harness/bin/test', '1', 'compute each row once'], "
                      "stdout=subprocess.PIPE, text=True)\n"
                      + WHEN_COMMITTED.format(subject="compute each row once") +
                      f"edit({FAST[1]!r}, {WRONG!r} + {FAST[1]!r})\n"
                      "out['kb'] = run('.harness/bin/kb', 'attempts')\n"
                      "out['running'] = test.poll() is None\n"
                      f"pathlib.Path({str(looked)!r}).touch()\n"
                      "out['tested'] = test.communicate()[0]\n"
                      "out['status'] = run('.harness/bin/git', 'status', '--porcelain')")
    assert report["running"] and "Verdict: kept." in report["tested"]  # kb answered before the test ended
    record, unfinished = sorted(attempts(campaign.store, "fake"), key=lambda record: record["created"])
    assert record["verdict"] == "kept" and campaign.state["best"] == record["commit"]
    assert unfinished["verdict"] == "unfinished" and WRONG in campaign.store.get(
        f"attempts/fake/{unfinished['id']}/change.diff").decode()
    assert WRONG not in campaign.store.get(f"attempts/fake/{record['id']}/change.diff").decode()
    assert WRONG in report["source"] and "fakemodel.py" in report["status"]  # the edit stays, not committed


def test_a_test_measures_against_the_best_at_its_start(campaign, tmp_path, monkeypatch):
    # The run of the first test ends once the run of the second has started, so that the second starts before the
    # first is kept.
    tests, second, run = [], threading.Event(), campaign.runner.run

    def in_order(jobs, *arguments):
        if not jobs[0].get("out", "").startswith("attempts/"):
            return run(jobs, *arguments)
        tests.append(jobs[0]["out"])
        if len(tests) > 1:
            second.set()
            return run(jobs, *arguments)
        done = run(jobs, *arguments)
        second.wait(timeout=600)
        return done

    monkeypatch.setattr(campaign.runner, "run", in_order)
    started = ("tests.append(subprocess.Popen(['.harness/bin/test', '1', {subject!r}], stdout=subprocess.PIPE, "
               "text=True))\n")
    report = scripted(campaign, tmp_path, f"edit({FAST[0]!r}, {FAST[1]!r})\ntests = []\n"
                      + started.format(subject="compute each row once") + WHEN_COMMITTED.format(
                          subject="compute each row once")
                      + "out['same'] = run('.harness/bin/test', '1', 'the same files')\n"
                      + "edit('Slow on purpose', 'Slow, on purpose')\n"
                      + started.format(subject="the same with a comma") + WHEN_COMMITTED.format(
                          subject="the same with a comma")
                      + "out['tested'] = [test.communicate()[0] for test in tests]")
    assert report["same"].startswith("A test of the same files against the same best is running.")
    kept, rejected = sorted([record for record in attempts(campaign.store, "fake") if record["verdict"] != "unfinished"],
                            key=lambda record: record["verdict"])
    assert kept["parent"] == rejected["parent"] == campaign.state["base"]
    assert (kept["verdict"], rejected["verdict"]) == ("kept", "rejected") and campaign.state["best"] == kept["commit"]
    assert rejected["reasons"][0].startswith("another test was kept while this test ran")
    assert rejected["decision"]["speed"]["improvement"] > 0.5  # it was faster, against the earlier best


def test_a_session_goes_on_after_a_verdict(campaign, tmp_path):
    slow = FAST_BUT_ONE_KIND_SLOW
    report = scripted(campaign, tmp_path, f"edit({slow[0]!r}, {slow[1]!r})\n"
                      "out['rejected'] = run('.harness/bin/test', '1', 'one pass, but twelve on wide images')\n"
                      "out['after_rejected'] = source.read_text()\n"
                      "out['status'] = run('.harness/bin/git', 'status', '--porcelain')\n"
                      "edit('12 if x.shape[1] == 128 else 1', '1')\n"
                      "out['kept'] = run('.harness/bin/test', '1', 'one pass on every image')\n"
                      "out['noted'] = run('.harness/bin/note', 'the wide images were the slow ones')\n"
                      f"edit('        for _ in range(1):\\n', {WRONG!r} + '        for _ in range(1):\\n')\n"
                      "out['quick'] = run('.harness/bin/test', '1', 'a black image is fast')")
    assert "Verdict: rejected." in report["rejected"] and "Your files stay in this folder" in report["rejected"]
    assert "range(12" in report["after_rejected"] and "fakemodel.py" in report["status"]
    assert "Verdict: kept." in report["kept"] and "The test ended after the quick stage" in report["quick"]
    rejected, kept, unfinished = sorted(attempts(campaign.store, "fake"), key=lambda record: record["created"])
    state = campaign.state
    assert [rejected["verdict"], kept["verdict"], unfinished["verdict"]] == ["rejected", "kept", "unfinished"]
    assert rejected["parent"] == kept["parent"] == state["base"] and unfinished["parent"] == state["best"]
    assert workspace.subject(campaign.workspace, state["best"]) == "one pass on every image"
    assert kept["special_note"] == "the wide images were the slow ones" and unfinished["hypothesis"] == "a black image is fast"
    assert "range(1)" in campaign.store.get(f"attempts/fake/{kept['id']}/change.diff").decode()
    assert state["streak"] == 0 and state["kept"] == 1 and state["sessions"] == 1
    assert workspace.head(campaign.workspace) == state["best"] and workspace.is_clean(campaign.workspace)
    gain = kept["decision"]["speed"]  # each test times both arms on one host; two tests may not share one
    assert state["baseline_s"] == rejected["decision"]["speed"]["best_s"]
    assert state["best_s"] == pytest.approx(state["baseline_s"] * gain["candidate_s"] / gain["best_s"])


def test_a_repeat_of_the_same_files_pools_its_runs_with_the_earlier_test(campaign, tmp_path):
    report = scripted(campaign, tmp_path, "source.write_text(source.read_text() + '# the same code\\n')\n"
                      "out['first'] = run('.harness/bin/test', '1', 'a comment')\n"
                      "out['again'] = run('.harness/bin/test', '1', 'the same comment again')")
    records = attempts(campaign.store, "fake")
    first, again = sorted(records, key=lambda record: len(record["pooled"]))
    assert first["pooled"] == [] and again["pooled"] == [first["id"]] and first["tree"] == again["tree"]
    assert first["commit"] != again["commit"] and "Verdict: rejected." in report["first"]
    assert f"pooled its runs with those of 1 earlier test of the same files against the same best ({first['id']})" \
           in report["again"] and "test looked first at look 2" in report["again"]
    assert [first["decision"]["speed"]["look"], again["decision"]["speed"]["look"]] == [1, 2]
    runs = lambda record: len(record["decision"]["speed"]["kinds"][0]["candidate_runs"])
    assert runs(again) == 2 * runs(first)
    query = "select pooled from attempts where pooled != ''"
    listing = campaign.answer({"command": "kb", "arguments": ["attempts", query]})
    assert first["id"] in listing[0]


def test_a_session_that_fails_before_a_test_is_not_a_failure(campaign, monkeypatch):
    monkeypatch.setattr("harness.campaign.RETRY_S", 0)
    failed = ends(is_error=True, result="usage limit reached")
    campaign.session(arguments=failed)
    assert campaign.state["streak"] == 0 and campaign.state["sessions"] == 1


# The result that Claude Code 2.1.42 prints when the API answers 404 for its model, at no cost.
REFUSED = {"type": "result", "subtype": "success", "is_error": True, "num_turns": 1, "total_cost_usd": 0,
           "result": "There's an issue with the selected model (claude-fable-5-2[1m]). It may not exist or you may "
                     "not have access to it. Run --model to pick a different model."}


def test_a_campaign_stops_when_the_agent_cannot_start(campaign, monkeypatch):
    monkeypatch.setattr("harness.campaign.RETRY_S", 3600)  # the campaign must not wait for a model it cannot use
    session = campaign.session
    refused = [sys.executable, "-c", f"print({json.dumps(json.dumps(REFUSED))})"]
    campaign.session = lambda model, effort=None: session(model, arguments=refused)
    campaign.state["model"] = "claude-fable-5-2[1m]"
    assert campaign.run() == (
        "the agent's first session failed before it reached model claude-fable-5-2[1m]: There's an issue with the selected model "
        "(claude-fable-5-2[1m]). It may not exist or you may not have access to it. Run --model to pick a different "
        "model. Check the agent's login, or pass --model to choose another model")
    assert campaign.state["streak"] == 0


def test_a_failed_session_after_one_that_worked_waits(campaign, monkeypatch):
    monkeypatch.setattr("harness.campaign.RETRY_S", 0)
    campaign.worked = True
    report = campaign.session(arguments=[sys.executable, "-c", f"print({json.dumps(json.dumps(REFUSED))})"])
    assert report["is_error"] and not report["unstarted"]


def test_the_wait_after_a_failed_session_comes_before_the_next_session(campaign, monkeypatch):
    monkeypatch.setattr("harness.campaign.RETRY_S", 1000)
    monkeypatch.setattr("harness.campaign.STOP_POLL_S", 400)
    slept = []
    monkeypatch.setattr("harness.campaign.time.sleep", lambda seconds: slept.append(seconds))
    campaign.worked = True  # a session of this process reached the model, so the failure is worth a wait
    session = campaign.session
    failed = ends(is_error=True, result="usage limit reached")
    campaign.session = lambda model, effort=None: session(model, arguments=failed)
    assert campaign.run(max_sessions=1) == "1 sessions are done" and 400 not in slept
    assert campaign.run(max_sessions=2) == "2 sessions are done" and [s for s in slept if s >= 200] == [400, 400, 200]
    assert campaign.state["seconds"] >= 1000  # the wait counts toward the time limit
    # A stop request is seen within one poll of the wait.
    def sleep(seconds):  # sinter stop --finish during the first poll of the wait, which then looks again
        if seconds >= 200:
            slept.append(seconds)
            campaign.store.put(stop_key(campaign.state["id"]), b'{"id": "stop-1"}')
            campaign.stop_looked = 0.0

    slept.clear()
    monkeypatch.setattr("harness.campaign.time.sleep", sleep)
    assert campaign.run(max_sessions=4) == STOPPING and slept == [400]


def test_the_time_of_a_session_includes_the_first_profile(campaign):
    profile_best = campaign.profile_best
    campaign.profile_best = lambda: time.sleep(1) or profile_best()
    campaign.session(arguments=ends())
    assert campaign.state["profile"] and campaign.state["seconds"] >= 1


DIRECTIONS = "\n\n".join(f"## {n}. {title}\n" + "\n".join(f"{field}: something" for field in
                                                          ("What", "Where the time is", "Expected gain",
                                                           "Why not done yet", "Risk", "Sessions"))
                         for n, title in ((1, "one blur for all rows"), (2, "a vectorized step")))


def strategy_session(campaign: Campaign, tmp_path, text: str = DIRECTIONS) -> dict:
    return scripted(campaign, tmp_path, f"pathlib.Path('directions.md').write_text({text!r})\n"
                    f"edit({FAST[0]!r}, {FAST[1]!r})\n"
                    "out['tested'] = run('.harness/bin/test', '1', 'compute each row once')\n"
                    "out['stored'] = run('.harness/bin/directions')\n"
                    "out['lists'] = run('.harness/bin/kb', 'strategy')")


def test_a_strategy_session_follows_failures_and_writes_no_code(campaign, tmp_path, monkeypatch):
    monkeypatch.setattr("harness.campaign.STRATEGY_EVERY", 2)
    campaign.state["caps"]["max_failures_in_a_row"] = 10
    for _ in range(2):
        campaign.session(arguments=ends())
    assert campaign.state["streak"] == 2 and campaign.state["strategy_due"]
    session = strategy_session(campaign, tmp_path)
    state = campaign.state
    assert "strategy session" in session["tested"] and "List 1 is stored, with 2 directions" in session["stored"]
    assert "## 2. a vectorized step" in session["lists"] and "if True" in session["source"]  # the agent's edit
    assert state["streak"] == 2 and not state["strategy_due"] and state["sessions"] == 3
    assert state["best"] == state["base"] == workspace.head(campaign.workspace) and workspace.is_clean(campaign.workspace)
    assert attempts(campaign.store, "fake") == []  # no commit and no attempt
    assert [entry["title"] for entry in state["strategies"][0]["directions"]] == ["one blur for all rows",
                                                                               "a vectorized step"]
    page = (campaign.folder / "sessions" / "003.briefing.md").read_text()
    assert "This is a strategy session" in page and "The last 2 evaluations in a row kept no change" in page
    assert "Small local edits are used up" in page and "Earlier lists" not in page

    chosen = scripted(campaign, tmp_path, "out['wrong'] = run('.harness/bin/direction', '3')\n"
                      "out['chosen'] = run('.harness/bin/direction', '2')\n"
                      f"edit({FAST[0]!r}, {WRONG!r} + {FAST[1]!r})\n"
                      "out['tested'] = run('.harness/bin/test', '1', 'a black image is fast')")
    assert "a number from 1 to 2" in chosen["wrong"] and "direction 1.2" in chosen["chosen"]
    (unfinished,) = attempts(campaign.store, "fake")
    assert unfinished["direction"] == "1.2" and unfinished["verdict"] == "unfinished"
    page = (campaign.folder / "sessions" / "004.briefing.md").read_text()
    assert "# Directions" in page and "## 2. a vectorized step" in page and "1.2 a vectorized step: not tried" in page
    campaign.session(arguments=ends())
    page = (campaign.folder / "sessions" / "005.briefing.md").read_text()
    assert "1.2 a vectorized step: 1 attempts: unfinished" in page and "1.1 one blur for all rows: not tried" in page
    assert state["streak"] == 4 and state["strategy_due"]
    again = strategy_session(campaign, tmp_path, DIRECTIONS.replace("## 2.", "## 3."))
    assert "Number the directions" in again["stored"] and len(state["strategies"]) == 2  # stored at the end anyway
    page = (campaign.folder / "sessions" / "006.briefing.md").read_text()
    assert "Earlier lists" in page and "1.2 a vectorized step: 1 attempts: unfinished" in page
    assert "Directions" not in (campaign.folder / "sessions" / "003.briefing.md").read_text().split("# Profile")[0]


def test_any_session_can_store_a_new_list_of_directions(campaign, tmp_path):
    first = scripted(campaign, tmp_path, f"pathlib.Path('directions.md').write_text({DIRECTIONS!r})\n"
                     "out['stored'] = run('.harness/bin/directions')\n"
                     f"edit({FAST[0]!r}, {FAST[1]!r})\n"
                     "out['tested'] = run('.harness/bin/test', '1', 'compute each row once')")
    assert "List 1 is stored, with 2 directions" in first["stored"] and "Verdict: kept." in first["tested"]
    (record,) = attempts(campaign.store, "fake")
    assert "directions.md" not in campaign.store.get(f"attempts/fake/{record['id']}/change.diff").decode()
    second = scripted(campaign, tmp_path, "out['left'] = str(pathlib.Path('directions.md').exists())\n"
                      f"pathlib.Path('directions.md').write_text({DIRECTIONS.replace('a vectorized step', 'a fused step')!r})"
                      "\nout['stored'] = run('.harness/bin/directions')")
    assert second["left"] == "False" and "List 2 is stored" in second["stored"]
    page = (campaign.folder / "sessions" / "002.briefing.md").read_text()
    assert "Session 1 wrote this ranked list of directions (list 1)" in page and "Any session can store" in page
    assert [listed["session"] for listed in campaign.state["strategies"]] == [1, 2]
    assert campaign.state["strategy_sessions"] == []  # neither session was a strategy session
    assert "## 2. a fused step" in campaign.answer({"command": "kb", "arguments": ["strategy", "2"]})[0]


def test_a_list_with_problems_at_the_end_of_the_session_keeps_the_list_of_the_session(campaign):
    (campaign.workspace / "directions.md").write_text(DIRECTIONS)
    assert campaign.directions()[1] == 0
    (campaign.workspace / "directions.md").write_text(DIRECTIONS.replace("## 2.", "## 3."))
    text, code = campaign.directions(final=True)
    assert code == 1 and "Number the directions" in text and len(campaign.state["strategies"]) == 1
    assert campaign.store.get(strategy.key(campaign.state["id"], 1)).decode() == DIRECTIONS


def test_a_strategy_session_with_no_list_that_failed_runs_again(campaign, monkeypatch):
    monkeypatch.setattr("harness.campaign.RETRY_S", 0)
    campaign.state["strategy_due"] = True
    failed = ends(is_error=True, result="usage limit reached")
    campaign.session(arguments=failed)
    assert campaign.state["strategy_due"] and campaign.state["streak"] == 0
    campaign.session(arguments=ends())  # no list, but no error either
    assert not campaign.state["strategy_due"] and campaign.state["streak"] == 0 and not campaign.state["strategies"]


def step(campaign: Campaign, tmp_path, n: int, extra: str = "", end: str = "checkpoint") -> dict:
    """One step of a project: notes the files it starts from, adds a line, and ends with a checkpoint."""
    body = (f"out['start'] = source.read_text()\n{extra}\n"
            f"source.write_text(source.read_text() + '# step {n}\\n')\n")
    if end == "checkpoint":
        body += f"out['end'] = run('.harness/bin/checkpoint', '1', 'step {n}')"
    return scripted(campaign, tmp_path, body)


def project_records(campaign: Campaign) -> list[dict]:
    return sorted((record for record in attempts(campaign.store, "fake") if record.get("project")),
                  key=lambda record: record["step"])


def test_a_project_runs_past_four_steps_and_goes_on_after_a_kept_test(campaign, tmp_path):
    first = step(campaign, tmp_path, 1, "out['opened'] = run('.harness/bin/project', 'one pass', 'blur each row once')")
    (project,) = campaign.state["projects"]
    assert "Project 'one pass' is open" in first["opened"] and "The checkpoint is stored: step 1 of 15" in first["end"]
    assert project["step"] == 1 and project["status"] == "open" and campaign.state["streak"] == 0
    for n in range(2, 6):
        later = step(campaign, tmp_path, n)
        assert f"# step {n - 1}" in later["start"] and f"step {n} of 15" in later["end"]
    page = (campaign.folder / "sessions" / "005.briefing.md").read_text()
    assert "# The open project" in page and "This session is step 5 of 15" in page and "blur each row once" in page
    assert (campaign.workspace / ".harness" / "briefing.md").read_text() == page and "`.harness/briefing.md`" in page
    assert f"- step 1, checkpoint, attempt {project_records(campaign)[0]['id']}: step 1" in page
    assert "# Projects: one change over many sessions" in page
    records = project_records(campaign)
    assert [r["verdict"] for r in records] == ["checkpoint"] * 5 and [r["step"] for r in records] == [1, 2, 3, 4, 5]
    assert campaign.state["streak"] == 0 and campaign.state["best"] == campaign.state["base"]
    listing = campaign.answer({"command": "kb", "arguments": ["attempts", "select step, verdict from attempts "
                                                                     "where project is not null order by step"]})[0]
    assert listing.splitlines()[1:] == [f"{n}\tcheckpoint" for n in range(1, 6)]

    kept = scripted(campaign, tmp_path, f"edit({FAST[0]!r}, {FAST[1]!r})\n"
                    "out['tested'] = run('.harness/bin/test', '1', 'blur each row once')")
    assert "Verdict: kept." in kept["tested"] and "# step 5" in kept["source"]
    assert project["status"] == "open" and project["kept"] and project["step"] == 6 and campaign.state["kept"] == 1
    assert "# step 5" in (campaign.workspace / "fakemodel.py").read_text() and campaign.open_project() is project
    ended = scripted(campaign, tmp_path, "out['start'] = source.read_text()\n"
                     "out['empty'] = run('.harness/bin/end-project')\n"
                     "out['ended'] = run('.harness/bin/end-project', 'the plan is done')")
    page = (campaign.folder / "sessions" / "007.briefing.md").read_text()
    assert "The last step ended with a kept test" in page and "A test of it was kept." in page
    assert "if True" in ended["start"] and "Say why" in ended["empty"]
    assert "Project 'one pass' is closed. A test of it was kept." in ended["ended"]
    assert project["status"] == "kept" and project["reason"] == "the plan is done" and project["step"] == 6
    assert campaign.state["streak"] == 0 and not campaign.open_project()
    scripted(campaign, tmp_path, "pass")
    assert "# The open project" not in (campaign.folder / "sessions" / "008.briefing.md").read_text()
    assert campaign.state["streak"] == 1


def test_a_project_whose_checkpoints_fail_is_closed_as_one_failure(campaign, tmp_path):
    campaign.state["caps"]["max_failures_in_a_row"] = 10
    wrong = f"edit({FAST[0]!r}, {WRONG!r} + {FAST[1]!r})"
    first = step(campaign, tmp_path, 1, "run('.harness/bin/project', 'black', 'a black image')\n" + wrong)
    assert "The checkpoint failed" in first["end"]
    (project,) = campaign.state["projects"]
    for n in (2, 3):
        assert project["status"] == "open" and project["misses"] == n - 1 and campaign.state["streak"] == 0
        assert "x * 0" in step(campaign, tmp_path, n)["start"]  # the stored files of the failed step
    assert project["status"] == "closed" and "3 steps in a row" in project["reason"]
    assert campaign.state["streak"] == 1 and [r["verdict"] for r in project_records(campaign)] == ["unfinished"] * 3
    later = step(campaign, tmp_path, 1, "out['opened'] = run('.harness/bin/project', 'second', 'another plan')")
    assert "Project 'second' is open" in later["opened"] and "# step" not in later["start"]  # from the best


def test_a_project_at_its_step_limit_counts_as_one_failure(campaign, tmp_path, monkeypatch):
    campaign.state["caps"]["max_failures_in_a_row"] = 10
    monkeypatch.setattr("harness.campaign.STEPS_PER_PROJECT", 2)
    step(campaign, tmp_path, 1, "run('.harness/bin/project', 'first', 'a plan')")
    monkeypatch.setattr("harness.campaign.RETRY_S", 0)
    campaign.session(arguments=ends(is_error=True, result="limit"))
    assert campaign.state["projects"][0]["step"] == 1 and len(project_records(campaign)) == 1  # no step
    step(campaign, tmp_path, 2)
    (first,) = campaign.state["projects"]
    assert first["status"] == "closed" and "used its 2 steps" in first["reason"] and campaign.state["streak"] == 1
    campaign.session(arguments=ends())  # an ordinary session again
    assert campaign.state["streak"] == 2 and not campaign.open_project()


def test_a_new_project_closes_the_open_one_as_one_failure(campaign, tmp_path):
    step(campaign, tmp_path, 1, "run('.harness/bin/project', 'first', 'a plan')")
    second = step(campaign, tmp_path, 1, "out['opened'] = run('.harness/bin/project', 'second', 'another plan')\n"
                  "out['again'] = run('.harness/bin/project', 'third', 'a third plan')")
    first, opened = campaign.state["projects"]
    assert "Project 'first' is closed" in second["opened"] and "# step 1" in second["start"]
    assert "This session opened project 'second'" in second["again"] and len(campaign.state["projects"]) == 2
    assert first["status"] == "closed" and first["reason"] == "project 'second' replaced it"
    assert opened["status"] == "open" and opened["step"] == 1 and campaign.state["streak"] == 1
    assert "step 2 of 15" in step(campaign, tmp_path, 2)["end"]


def test_a_new_project_has_only_a_direction_that_its_session_named(campaign, tmp_path):
    step(campaign, tmp_path, 1, f"pathlib.Path('directions.md').write_text({DIRECTIONS!r})\n"
         "run('.harness/bin/directions')\nrun('.harness/bin/direction', '2')\nrun('.harness/bin/project', 'a', 'a plan')")
    step(campaign, tmp_path, 2)  # a step works on the direction of its project
    step(campaign, tmp_path, 1, "run('.harness/bin/project', 'b', 'another plan')")
    step(campaign, tmp_path, 1, "run('.harness/bin/direction', '1')\nrun('.harness/bin/project', 'c', 'a third plan')")
    assert [project["direction"] for project in campaign.state["projects"]] == ["1.2", None, "1.1"]
    records = sorted(attempts(campaign.store, "fake"), key=lambda record: record["created_at"])
    assert [record["direction"] for record in records] == ["1.2", "1.2", None, "1.1"]


def test_a_rejected_full_test_with_correct_images_is_a_good_step(campaign, tmp_path):
    slow = f"edit({FAST_BUT_ONE_KIND_SLOW[0]!r}, {FAST_BUT_ONE_KIND_SLOW[1]!r})"
    first = scripted(campaign, tmp_path, f"run('.harness/bin/project', 'rows', 'a plan')\n{slow}\n"
                     "out['tested'] = run('.harness/bin/test', '1', 'fewer rows')")
    (project,) = campaign.state["projects"]
    assert "Verdict: rejected." in first["tested"] and project["misses"] == 0 and project["status"] == "open"
    assert "range(12" in step(campaign, tmp_path, 2)["start"] and campaign.state["streak"] == 0


REORDER = ("            out[row] = (x[row] + above + below + left + right) / 5",
           "            out[row] = (left + right + above + below + x[row]) / 5")
FAST_REORDER = f"edit({FAST[0]!r}, {FAST[1]!r})\nedit({REORDER[0]!r}, {REORDER[1]!r})\n"


def test_a_faster_reordering_is_kept_by_rule_b_and_the_agent_sees_its_single_steps(campaign, tmp_path):
    report = scripted(campaign, tmp_path, FAST_REORDER + "out['tested'] = run('.harness/bin/test', '2', 'add the five values in another order')")
    (record,) = attempts(campaign.store, "fake")
    assert "Verdict: kept." in report["tested"] and record["decision"]["rules"]["practice"]["B"] == 1
    hidden = record["decision"]["rules"]["hidden"]
    assert hidden["B"] >= 1 and f"images pass ({hidden['A']} by rule A, {hidden['B']} by rule B)" in report["tested"]
    assert "single steps: step error" in report["tested"] and "backstop" in report["tested"]
    assert "Rule B passes" in report["tested"]
    assert not any(case.id in json.dumps(report) or case.prompt in json.dumps(report) for case in HIDDEN)


def test_a_target_with_no_step_limits_runs_no_checks(campaign, tmp_path):
    campaign.limits = Limits(campaign.limits.mean, campaign.limits.worst)
    assert campaign.checks() == {}
    report = scripted(campaign, tmp_path, FAST_REORDER + "out['tested'] = run('.harness/bin/test', '2', 'reorder')")
    assert "The test ended after the quick stage: an output differs from its original." in report["tested"]
    assert "single steps" not in report["tested"] and "rule" not in report["tested"]


def test_a_checkpoint_passes_a_reordering_by_rule_b(campaign, tmp_path):
    report = scripted(campaign, tmp_path, "run('.harness/bin/project', 'reorder', 'add in another order')\n"
                      + FAST_REORDER + "out['end'] = run('.harness/bin/checkpoint', '2', 'another order')")
    assert "The checkpoint is stored" in report["end"] and "single steps: step error" in report["end"]
    (record,) = project_records(campaign)
    assert record["verdict"] == "checkpoint" and record["decision"]["practice"][0]["rule"] == "B"
    assert "kind 2, 128x64" in campaign.answer({"command": "kb", "arguments": ["profile", record["id"]]})[0]
    page = scripted(campaign, tmp_path, "out['start'] = source.read_text()")
    assert REORDER[1] in page["start"]  # the next step starts from the stored files


def test_a_checkpoint_where_the_harness_failed_says_only_that(campaign, tmp_path, monkeypatch):
    evaluate = campaign.evaluate

    def broken(*args, **fields):
        out, result, run = evaluate(*args, **fields)
        return out, result | {"harness_error": "the GPU fell off"}, run

    monkeypatch.setattr(campaign, "evaluate", broken)
    report = step(campaign, tmp_path, 1, "run('.harness/bin/project', 'p', 'a plan')")
    assert "The harness failed. This is not a fault of your change. Try again." in report["end"]
    assert "must all be correct" not in report["end"]
    assert [record["verdict"] for record in project_records(campaign)] == ["unfinished"]


def test_a_project_step_of_scratch_runs_only_ends_with_a_checkpoint(campaign, tmp_path):
    bench = ("pathlib.Path('scratch').mkdir(exist_ok=True)\npathlib.Path('scratch/b.py').write_text('print(3)')\n")
    first = scripted(campaign, tmp_path, "run('.harness/bin/project', 'kernel', 'benchmark, then write it')\n"
                     "out['none'] = run('.harness/bin/checkpoint', 'the old kernel takes 3 ms')\n" + bench +
                     "out['ran'] = run('.harness/bin/scratch', 'scratch/b.py')\n"
                     "out['end'] = run('.harness/bin/checkpoint', 'the old kernel takes 3 ms')")
    assert "needs a scratch run" in first["none"] and "Exit code 0" in first["ran"]
    assert "stored, with no change of the code and no test: step 1 of 15" in first["end"]
    (project,) = campaign.state["projects"]
    assert project["misses"] == 0 and project["steps"][0]["outcome"] == "checkpoint" and campaign.tests == 0
    second = step(campaign, tmp_path, 2)
    assert "step 2 of 15" in second["end"] and project["misses"] == 0
    page = (campaign.folder / "sessions" / "002.briefing.md").read_text()
    assert "changed no file" in page and "the old kernel takes 3 ms" in page


def test_each_step_counts_only_its_own_scratch_runs(campaign, tmp_path, monkeypatch):
    monkeypatch.setitem(GPU_DOLLARS_PER_SECOND, "cpu", 0.01)
    step(campaign, tmp_path, 1, "run('.harness/bin/project', 'a', 'a plan')")
    bench = "pathlib.Path('scratch').mkdir(exist_ok=True)\npathlib.Path('scratch/b.py').write_text('print(3)')\n"
    report = step(campaign, tmp_path, 2, bench + "out['ran'] = run('.harness/bin/scratch', 'scratch/b.py')\n"
                  "out['a'] = run('.harness/bin/checkpoint', '1', 'step 2')\n"
                  "run('.harness/bin/project', 'b', 'another plan')\n"
                  "run('.harness/bin/git', 'reset', '--hard', 'HEAD~1')\n"
                  "out['none'] = run('.harness/bin/checkpoint', 'no change')", end="")
    assert "Exit code 0" in report["ran"] and "checkpoint is stored" in report["a"]
    assert "needs a scratch run" in report["none"]  # the scratch run was a step of project a
    (_, a), (b,) = (project["steps"] for project in campaign.state["projects"])
    assert a["scratch_runs"] == 1 and a["scratch_dollars"] == campaign.state["scratch_dollars"] > 0
    assert b["scratch_runs"] == 0 and b["scratch_dollars"] == 0


# A scripted agent whose first session runs ``first`` and whose resumed session runs ``then``. Each prints its own
# result, with the arguments that it got.
RESUMED = '''
import json, pathlib, subprocess, sys
run = lambda *line: subprocess.run(line, capture_output=True, text=True).stdout
source = pathlib.Path("fakemodel.py")
out = {{"argv": sys.argv[1:]}}
if "--resume" in sys.argv:
    out["cost"] = 0.5
{then}
else:
    out["cost"] = 0.25
{first}
print(json.dumps({{"type": "result", "total_cost_usd": out["cost"], "result": "done"}} | out))
'''


def resumed(campaign: Campaign, tmp_path, first: str = "    pass", then: str = "    pass") -> dict:
    script = tmp_path / "resumed.py"
    script.write_text(RESUMED.format(first=first, then=then))
    return campaign.session(arguments=[sys.executable, str(script)])


def sessions_of(campaign: Campaign) -> list[dict]:
    log = sorted((campaign.folder / "sessions").glob("[0-9][0-9][0-9].json"))[-1]
    return [json.loads(line) for line in log.read_text().splitlines() if line.startswith("{")]


def test_a_session_that_ends_with_nothing_is_resumed_once_and_opens_a_project(campaign, tmp_path):
    report = resumed(campaign, tmp_path, then="    out['opened'] = run('.harness/bin/project', 'kernel', 'a plan')\n"
                     "    source.write_text(source.read_text() + '# step 1\\n')\n"
                     "    out['end'] = run('.harness/bin/checkpoint', '1', 'a first step')")
    first, second = sessions_of(campaign)
    assert first["argv"] == [] and second["argv"][0] == "--resume" and "Nobody reads this session" in second["argv"][2]
    assert "Project 'kernel' is open" in second["opened"] and "checkpoint is stored" in second["end"]
    assert report["nudged"] and report["dollars"] == 0.75 and campaign.state["agent_dollars"] == 0.75
    assert campaign.state["projects"][0]["step"] == 1 and campaign.state["streak"] == 0


def test_a_resumed_session_that_ends_with_nothing_again_ends_the_session(campaign, tmp_path):
    report = resumed(campaign, tmp_path)
    assert len(sessions_of(campaign)) == 2 and report["nudged"]  # resumed once, not twice
    assert campaign.state["streak"] == 1 and campaign.state["agent_dollars"] == 0.75


def test_a_session_with_a_verdict_or_a_checkpoint_is_not_resumed(campaign, tmp_path):
    report = resumed(campaign, tmp_path, first=f"    source.write_text(source.read_text().replace({FAST[0]!r}, "
                     f"{FAST[1]!r}))\n    out['tested'] = run('.harness/bin/test', '1', 'compute each row once')")
    assert len(sessions_of(campaign)) == 1 and "nudged" not in report and campaign.state["kept"] == 1
    resumed(campaign, tmp_path, first="    run('.harness/bin/project', 'p', 'a plan')\n"
            "    source.write_text(source.read_text() + '# step 1\\n')\n"
            "    out['end'] = run('.harness/bin/checkpoint', '1', 'a step')")
    assert len(sessions_of(campaign)) == 1 and campaign.state["agent_dollars"] == 0.5
    resumed(campaign, tmp_path)  # a step of the open project that ends with nothing is not resumed
    assert len(sessions_of(campaign)) == 1


def test_a_strategy_session_with_no_list_is_resumed_and_one_with_a_list_is_not(campaign, tmp_path):
    campaign.state["strategy_due"] = True
    write = f"    pathlib.Path('directions.md').write_text({DIRECTIONS!r})\n    run('.harness/bin/directions')"
    resumed(campaign, tmp_path, then=write)
    first, second = sessions_of(campaign)
    assert "stored no list of directions" in second["argv"][2] and len(campaign.state["strategies"]) == 1
    campaign.state["strategy_due"] = True
    resumed(campaign, tmp_path, first=write)
    assert len(sessions_of(campaign)) == 1 and len(campaign.state["strategies"]) == 2


def test_a_handoff_or_else_the_closing_message_reaches_the_next_briefings(campaign, tmp_path):
    campaign.state["caps"]["max_failures_in_a_row"] = 10
    wrote = scripted(campaign, tmp_path, "out['empty'] = run('.harness/bin/handoff')\n"
                     "out['saved'] = run('.harness/bin/handoff', 'the row loop is the cost; do not retry the cache')")
    assert "Give the note" in wrote["empty"] and "handoff is saved" in wrote["saved"]
    closing = json.dumps({"type": "result", "total_cost_usd": 0.0, "result": "I would fuse the blur next. " * 200})
    campaign.session(arguments=[sys.executable, "-c", f"print({closing!r})"])  # no handoff: its closing message
    page = (campaign.folder / "sessions" / "002.briefing.md").read_text()
    assert "# The last handoff" in page and "do not retry the cache" in page and "kb handoffs" not in page
    (second,) = [entry for entry in campaign.state["handoffs"] if entry["session"] == 2]
    assert second["by"] == "closing message" and second["text"] == ("I would fuse the blur next. " * 200).strip()
    campaign.session(arguments=ends())
    page = (campaign.folder / "sessions" / "003.briefing.md").read_text()
    assert "## Session 2 (its closing message" in page and "do not retry the cache" not in page
    assert "earlier sessions (1) are in `.harness/bin/kb handoffs`" in page
    every = campaign.answer({"command": "kb", "arguments": ["handoffs"]})[0]
    assert every.index("## Session 2 (its closing") < every.index("## Session 1\n") and "do not retry" in every
    assert "do not retry the cache" in campaign.answer({"command": "kb", "arguments": ["handoffs", "1"]})[0]
    assert "No handoff of session 7" in campaign.answer({"command": "kb", "arguments": ["handoffs", "7"]})[0]
    campaign.session(arguments=ends())
    campaign.state["strategy_due"] = True
    campaign.session(arguments=ends())
    page = (campaign.folder / "sessions" / "005.briefing.md").read_text()
    assert "This is a strategy session" in page and "## Session 4" in page
    assert "The session ended with no message." in page and "(1, 2, 3)" in page


def test_a_campaign_passes_its_effort_to_the_agent(campaign, monkeypatch):
    efforts, started = [], claude.start
    monkeypatch.setattr(claude, "start", lambda *args, **kwargs: efforts.append(args[4]) or started(*args, **kwargs))
    campaign.session(arguments=ends(), effort="medium")
    assert efforts and set(efforts) == {"medium"}  # the resumed session too


def test_a_session_may_spend_what_is_left_of_the_agent_dollars(campaign, monkeypatch):
    caps, started = [], claude.start
    monkeypatch.setattr(claude, "start",
                        lambda *args, **kwargs: caps.append(kwargs["max_dollars"]) or started(*args, **kwargs))
    campaign.state["agent_dollars"] = 2.5
    campaign.session(arguments=ends())
    assert caps[0] == campaign.state["caps"]["agent_dollars"] - 2.5


def test_a_campaign_that_releases_memory_asks_it_of_every_gpu_run(tmp_path):
    store = LocalStore(tmp_path / "store")
    runner = LocalRunner(str(store.root), homes=tmp_path / "homes")
    made = Campaign.create(tmp_path / "fake-1", "fake", runner, dict(CAPS), release_memory=True)
    jobs = []
    made.runner.run = lambda sent, *turn: jobs.extend(sent) or type("Run", (), {"dollars": 0.0, "seconds": 0.0,
                                                                                 "log": ""})()
    made.paid({"mode": "profile"})
    assert jobs[0]["release_memory"] is True
    plain = Campaign.create(tmp_path / "fake-2", "fake", runner, dict(CAPS))
    plain.runner = made.runner
    plain.paid({"mode": "profile"})
    assert "release_memory" not in jobs[1]


def test_a_campaign_of_a_workload_tests_its_kinds_weighs_them_and_keeps_it(tmp_path, capsys):
    store = LocalStore(tmp_path / "store")
    runner = LocalRunner(str(store.root), homes=tmp_path / "homes")
    runner.run([originals_job("fake", "cpu", "originals-run", workload="batched")])
    made = Campaign.create(tmp_path / "fake-1", "fake", runner, dict(CAPS), workload="batched")
    report = session(made, tmp_path, FAST, "compute each row once", kind="2")
    (record,) = attempts(made.store, "fake")
    assert record["verdict"] == "kept" and record["workload"] == "batched"
    assert {row["kind"]: row["share"] for row in record["decision"]["speed"]["kinds"]} == {"1": 0.6, "2": 0.3, "3": 0.1}
    assert "64x64x4" in report["tested"]
    made.backup()
    again = Campaign.restore(tmp_path / "again" / "fake-1", runner)
    assert again.workload == "batched"
    with pytest.raises(SystemExit, match="workload"):
        main(["campaign", "--resume", "fake-1", "--workload", "batched", "--store", str(store.root)])
    with pytest.raises(HarnessError, match="no workload"):
        Campaign.create(tmp_path / "fake-2", "fake", runner, dict(CAPS), workload="rush")


@pytest.mark.parametrize("two_arms", [False, True])
def test_a_campaign_keeps_a_speed_up_and_rejects_unchanged_code_in_one_arm_or_in_two(tmp_path, two_arms):
    store = LocalStore(tmp_path / "store")
    store.put("targets/fake/kinds/hidden.json", dumps(HIDDEN).encode())
    runner = LocalRunner(str(store.root), homes=tmp_path / "homes")
    runner.run([originals_job("fake", "cpu", "originals-run")])
    made = Campaign.create(tmp_path / "fake-1", "fake", runner, dict(CAPS), two_arms=two_arms)
    sent, run = [], runner.run
    runner.run = lambda jobs, *turn: sent.append(jobs) or run(jobs, *turn)
    report = scripted(made, tmp_path, "source.write_text(source.read_text() + '# the same code\\n')\n"
                      "out['same'] = run('.harness/bin/test', '1', 'a comment')\n"
                      f"edit({FAST[0]!r}, {FAST[1]!r})\n"
                      "out['fast'] = run('.harness/bin/test', 'all', 'compute each row once')\n"
                      "out['kb'] = run('.harness/bin/kb', 'attempts')")
    assert "Verdict: rejected." in report["same"] and "Verdict: kept." in report["fast"]
    assert re.search(r"Your commit loaded in [\d.]+ s, the current best in [\d.]+ s\.", report["fast"])
    every = lambda: [job for jobs in sent for job in jobs if job["mode"] == "evaluate"]
    tests = every()
    if two_arms:
        assert [set(job["arms"]) for job in tests] == [{"best", "candidate"}] * 2
        assert "loaded your commit and the current best side by side" in report["fast"]
    else:  # the best alone first, then each candidate alone
        assert [set(job["arms"]) for job in tests] == [{"best"}, {"candidate"}, {"candidate"}]
        assert tests[0]["out"].startswith("baselines/") and tests[1]["best_times"]["commit"] == made.state["base"]
        assert "loaded your commit alone" in report["fast"] and "of your commit." in report["fast"]
        assert "One profiled output of your commit, next to the profile of the best" in report["fast"]
        stored = json.loads(store.get(made.times["key"]))  # the kept test's runs time the new best
        assert made.times["commit"] == stored["commit"] == made.state["best"]
        assert set(stored["kinds"]) == {"1", "2", "3"}
        assert made.times["key"].startswith("times/fake/cpu/default/default/")
    rows = [line.split("\t") for line in report["kb"].splitlines()]
    assert rows[0][2] == "arms" and {row[2] for row in rows[1:]} == {"2" if two_arms else "1"}

    final = made.finish()
    assert final["decision"]["verdict"] == "kept"
    finals = every()[len(tests):]
    assert all(job["caches"] == {"best": {"read": [f"caches/fake-1/{made.state['base']}.tar"]},
                                 "candidate": {"read": [f"caches/fake-1/{made.state['best']}.tar"]}} for job in finals)
    if two_arms:
        assert [set(job["arms"]) for job in finals] == [{"best", "candidate"}] and "one_arm" not in final["decision"]
    else:  # one arm at a time, the first in turns, each round in a run of its own
        assert [list(job["arms"]) for job in finals] == [["best"], ["candidate"], ["candidate"], ["best"], ["best"],
                                                         ["candidate"]]
        assert [len(jobs) for jobs in sent[-3:]] == [2, 2, 2] and final["decision"]["one_arm"] == "alternated"
        assert {row["processes"][0] for row in final["decision"]["speed"]["kinds"]} == {1}
        assert set(final["decision"]["speed"]["kinds"][0]["processes"]) == {1, 2, 3}


def test_a_test_in_one_arm_that_cannot_time_the_best_says_so_and_runs_nothing(campaign, tmp_path, monkeypatch):
    def broken():
        raise RuntimeError("no GPU left")

    monkeypatch.setattr(campaign, "measure_best", broken)
    report = scripted(campaign, tmp_path, f"edit({FAST[0]!r}, {FAST[1]!r})\n"
                      "out['tested'] = run('.harness/bin/test', '1', 'compute each row once')")
    assert report["tested"].startswith("The harness could not time the current best, which a test compares with: "
                                       "no GPU left.") and campaign.tests == 0
    assert campaign.state["best"] == campaign.state["base"]


def test_a_failure_that_the_campaign_survives_is_printed(capsys):
    with printed_failure("save the spend"):
        raise OSError("disk full")
    assert capsys.readouterr().out == "could not save the spend: OSError('disk full')\n"

def test_a_bug_in_the_timing_of_the_best_is_raised_and_not_taken_for_a_failed_run(campaign, monkeypatch):
    def broken():
        raise KeyError("arms")

    monkeypatch.setattr(campaign, "measure_best", broken)
    with pytest.raises(KeyError):
        campaign.timed_best()
