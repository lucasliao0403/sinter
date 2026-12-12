import json
import sys

from conftest import FAST, FEWER_STEPS
from test_campaign import WRONG, campaign, scripted, step, strategy_session  # noqa: F401  (campaign is a fixture)

from harness import keys, report
from harness.cli import main
from harness.records import attempts, write_attempt


def sessions(campaign, tmp_path) -> dict:
    """Four sessions: kept, rejected after the quick stage, ended at the quick stage, an edit with no verdict."""
    campaign.state["caps"]["max_failures_in_a_row"] = 10
    kept = scripted(campaign, tmp_path, f"edit({FAST[0]!r}, {FAST[1]!r})\n"
                    "out['tested'] = run('.harness/bin/test', '1', 'compute each row once')")
    # Wrong only on images that are 128 pixels wide (kind 2), which the full stage runs second.
    wrong = scripted(campaign, tmp_path, f"edit({FAST[1]!r}, '        if x.shape[1] == 128:\\n    ' + {WRONG!r} + "
                     f"{FAST[1]!r})\nout['tested'] = run('.harness/bin/test', '1', 'black rows')")
    lossy = scripted(campaign, tmp_path, f"edit({FEWER_STEPS[0]!r}, {FEWER_STEPS[1]!r})\n"
                     "out['tested'] = run('.harness/bin/test', '1', 'seven steps are enough')")
    assert "Verdict: kept." in kept["tested"] and "Verdict: rejected." in wrong["tested"]
    assert "ended after the quick stage" in lossy["tested"]
    scripted(campaign, tmp_path, "source.write_text(source.read_text() + '# later\\n')")  # an edit and no test
    return report.load(campaign.store, "fake-1")


def section(text: str, name: str) -> list[str]:
    """The lines of one section of a report, without the indent."""
    block = next(part for part in text.split("\n\n") if part.startswith(name))
    return [line.strip() for line in block.splitlines()]


def test_the_report_of_a_campaign_that_is_running(campaign, tmp_path):
    loaded = sessions(campaign, tmp_path)
    text = report.text(loaded)
    assert text == report.text(report.load(campaign.store, "fake-1"))  # the same text for the same store
    lines = text.splitlines()
    assert lines[0] == "campaign fake-1     tests in one arm, against stored times of the best"
    assert lines[1].startswith("running; last saved ")
    assert lines[1].endswith("4 sessions, 0.0 hours") and lines[2] == "cost: GPU $0.00, agent $0.00"
    assert section(text, "RESULT") == ["RESULT   1 kept, 1 rejected, 2 unfinished, 0 checkpoint, 0 error",
                                      "final: not measured yet"]
    assert section(text, "SESSION")[1].startswith("GPU runs ")
    assert "the agent's time is what is left after the GPU runs" in section(text, "SESSION")[1]
    assert section(text, "TESTS") == [
        "TESTS    0 stored checkpoints of projects", "0 failed checkpoints", "1 ended at the quick stage",
        "0 failed before the full stage", "1 stopped early in the full stage, after 2.0 of 3 kinds on average",
        "(1: an output differs from its original, and its single steps do not pass the checks)",
        "1 ran all kinds", "0 timed more while undecided", "0 pooled their runs with earlier tests of the same files"]
    assert section(text, "REJECTED")[1] == "1 with a wrong output"
    (kept,) = section(text, "KEPT")[1:]
    kept_id = next(run["id"] for run in loaded["runs"] if run["record"] and run["record"]["verdict"] == "kept")
    assert kept.startswith(kept_id) and kept.endswith("faster  one arm  compute each row once")
    assert section(text, "PROBLEMS") == ["PROBLEMS 0 sessions with an error, 0 harness errors"]
    # Every run of the campaign is found by the campaign that its job names: the first profile, the three tests and
    # the profile reused from the kept test, which is a copy and not a run.
    assert sorted(run["where"] for run in loaded["runs"]) == ["attempts"] * 5 + ["profiles"] * 2  # the first best, and the kept one


def test_report_and_status_of_a_running_campaign_count_up_to_its_last_save(campaign, tmp_path, capsys):
    scripted(campaign, tmp_path, "pass")
    campaign.backup = lambda: None  # the store keeps the state of the first session, and gets the runs of the second
    scripted(campaign, tmp_path, f"edit({FAST[0]!r}, {FAST[1]!r})\n"
             "out['tested'] = run('.harness/bin/test', '1', 'compute each row once')")
    main(["report", "--campaign", "fake-1", "--store", str(campaign.store.root)])
    text = capsys.readouterr().out
    (kept,) = [record for record in attempts(campaign.store, "fake") if record["verdict"] == "kept"]
    assert text.splitlines()[1].endswith(" 1 sessions, 0.0 hours")
    assert section(text, "NOT SAVED") == [
        "NOT SAVED  session 2 is still running; the campaign saves at the end of each session",
        "the other sections leave out its runs: 1 attempt", f"attempt {kept['id']}: kept"]
    assert section(text, "RESULT")[0] == "RESULT   0 kept, 0 rejected, 0 unfinished, 0 checkpoint, 0 error"
    assert section(text, "TESTS")[:3] == ["TESTS    0 stored checkpoints of projects", "0 failed checkpoints",
                                          "0 ended at the quick stage"]
    assert section(text, "KEPT") == ["KEPT     none"]
    agent = int(section(text, "SESSION")[1].split("agent ")[1].split(" s")[0])
    assert agent >= 0

    main(["status", "--campaign", "fake-1", "--store", str(campaign.store.root)])
    lines = capsys.readouterr().out.splitlines()
    none = "0 unfinished, 0 checkpoint, 0 error"
    assert lines[1] == (f"attempts: 0 kept, 0 rejected, {none}; after the last save: 1 kept, 0 rejected, {none}; "
                        "evaluations in a row with no kept change: 1 of 2")
    assert lines[2] == "0 strategy sessions; 0 lists of directions; 0 projects: 0 kept, 0 closed, 0 open; 0 project steps"
    assert lines[4].startswith("campaign fake-1: 1 sessions, 0 kept") and len(lines) == 5


def test_the_report_of_a_finished_campaign_compares_with_another(campaign, tmp_path, capsys):
    scripted(campaign, tmp_path, f"edit({FAST[0]!r}, {FAST[1]!r})\n"
             "out['tested'] = run('.harness/bin/test', '1', 'compute each row once')")
    campaign.state["streak"] = 2
    assert campaign.run() == "2 evaluations in a row kept no change"
    campaign.finish(passes=1)
    store = str(campaign.store.root)
    main(["report", "--campaign", "fake-1", "--compare", "fake-1", "--store", store])
    text = capsys.readouterr().out
    assert text.splitlines()[1].startswith("stopped: 2 evaluations in a row kept no change")
    result = section(text, "RESULT")
    assert result[1].startswith("final: ") and "faster than the starting code" in result[1]
    assert result[2].split() == ["kind", "size", "best", "s", "yours", "s", "faster", "±"] and len(result) == 6
    compare = section(text, "COMPARE")
    assert compare[0] == "COMPARE  against fake-1: the final measurement of each" and len(compare) == 7
    assert compare[5] == "final best, this campaign / the other: 1.000 as a geometric mean over 3 kinds, so 0.0% less time"


def test_a_run_whose_job_names_no_campaign_belongs_by_its_time():
    state = {"id": "c", "created": 100.0, "saved_at": 200.0}
    old = lambda started: {"job": {}, "started": started}
    assert report.belongs(state, old(150.0), None) and not report.belongs(state, old(250.0), None)
    assert not report.belongs(state, {"job": {"campaign": "other"}, "started": 150.0}, None)
    assert report.belongs(state, None, {"campaign": "c"}) and not report.belongs(state, None, None)
    assert report.saved_at({"saved": "1970-01-01 00:01:40", "host": "modal-cpu"}) == 100


def test_an_attempt_counts_as_saved_by_its_time_since_the_epoch():
    state = {"stopped": None, "saved": "1970-01-01 00:03:20", "saved_at": 200.0, "host": "laptop"}
    record = lambda created_at: {"created": "2099-01-01 00:00:00", "created_at": created_at}  # another time zone
    assert report.saved(state, None, record(150.0)) and not report.saved(state, None, record(250.0))


def test_the_comparison_names_the_kinds_whose_starting_code_differs():
    rows = lambda start, best: [{"kind": "1", "size": "8x8", "best_s": start, "candidate_s": best},
                                {"kind": "2", "size": "8x8", "best_s": 1.0, "candidate_s": 0.5}]
    final = lambda start, best: {"final": {"decision": {"speed": {"kinds": rows(start, best)}}}}
    lines = report.compare_lines(final(2.0, 0.5), final(1.0, 0.5) | {"id": "other"})
    assert "1.000 as a geometric mean" in lines[4] and "kind 1 2.0 times" in lines[-1]
    assert report.compare_lines({}, {"id": "other"})[1].strip() == "needs a final measurement of both campaigns"
    apart = report.compare_lines(final(2.0, 0.5) | {"workload": "batched"}, final(1.0, 0.5) | {"id": "other"})
    assert "different workloads" in apart[1]
    assert json.dumps(lines)  # plain text
    long = lambda: {"final": {"decision": {"speed": {"kinds": [{"kind": "1", "size": "16x2048x512x8", "best_s": 1.0,
                                                                 "candidate_s": 0.5}]}}}}
    table = report.compare_lines(long(), long() | {"id": "other"})[1:3]
    assert len(table[0]) == len(table[1]) and "16x2048x512x8  " in table[1]



def test_the_report_counts_strategy_sessions_and_projects_apart(campaign, tmp_path, capsys):
    campaign.state["caps"]["max_failures_in_a_row"] = 10
    campaign.state["strategy_due"] = True
    strategy_session(campaign, tmp_path)
    probe = ("pathlib.Path('scratch').mkdir()\npathlib.Path('scratch/p.py').write_text('print(1)')\n"
             "out['scratch'] = run('.harness/bin/scratch', 'scratch/p.py')")
    campaign.state["strategy_due"] = True  # a second strategy session, which refuses a scratch run
    assert "strategy session" in scripted(campaign, tmp_path, "out['scratch'] = run('.harness/bin/scratch', 'x.py')"
                                          )["scratch"]
    assert "Exit code 0" in step(campaign, tmp_path, 1, "run('.harness/bin/project', 'rows', 'a plan')\n"
                                 + probe)["scratch"]
    step(campaign, tmp_path, 2, f"edit({FAST[0]!r}, {WRONG!r} + {FAST[1]!r})")  # a failed checkpoint
    step(campaign, tmp_path, 1, "run('.harness/bin/project', 'again', 'another plan')\n"  # closes 'rows'
         "run('.harness/bin/git', 'reset', '--hard')\nrun('.harness/bin/git', 'clean', '-fd')")
    store = str(campaign.store.root)
    main(["report", "--campaign", "fake-1", "--store", store])
    text = capsys.readouterr().out
    assert section(text, "RESULT")[0] == "RESULT   0 kept, 0 rejected, 1 unfinished, 2 checkpoint, 0 error"
    assert section(text, "TESTS")[:2] == ["TESTS    2 stored checkpoints of projects", "1 failed checkpoints"]
    assert section(text, "LONG") == [
        "LONG     2 strategy sessions, in sessions 1, 2; 1 lists of directions, in sessions 1",
        "2 projects: 0 kept, 1 closed, 1 open; 3 project steps; "
        "open: 'again', 1 steps done", "'rows': closed after 2 steps, 1 scratch runs ($0.00), project 'again' replaced it",
        "'again': open after 1 steps, 0 scratch runs ($0.00)"]
    assert section(text, "SCRATCH")[0].startswith("SCRATCH  1 runs")
    main(["status", "--campaign", "fake-1", "--store", store])
    lines = capsys.readouterr().out.splitlines()
    assert lines[1].startswith("attempts: 0 kept, 0 rejected, 1 unfinished, 2 checkpoint, 0 error;")
    assert lines[2].startswith("2 strategy sessions, in sessions 1, 2; 1 lists of directions, in sessions 1; 2 projects: 0 kept, 1 closed")


def test_report_and_status_read_the_records_of_an_older_campaign(campaign, tmp_path, capsys):
    """Older campaigns stored fields and verdicts that no campaign makes now."""
    campaign.session(arguments=[sys.executable, "-c", "print('{}')"])
    state = json.loads(campaign.store.get(keys.state("fake-1")))
    del state["strategy_sessions"]
    state["projects"] = [{"id": "p", "name": "old", "plan": "a plan", "direction": None, "session": 1, "step": 2,
                          "misses": 1, "last": "o2", "status": "abandoned", "reason": "black images", "steps": []}]
    campaign.store.put(keys.state("fake-1"), json.dumps(state).encode())
    old = {"target": "fake", "campaign": "fake-1", "created": "2026-01-01 00:00:00", "decision": {}, "reasons": [],
           "hypothesis": "old work", "seconds": 0.0, "dollars": 0.0}
    write_attempt(campaign.store, old | {"id": "o1", "verdict": "unfinished", "continues": "o0", "change": "o0",
                                         "step": 2}, "")
    write_attempt(campaign.store, old | {"id": "o2", "verdict": "abandoned", "project": "p", "step": 2}, "")
    store = str(campaign.store.root)
    main(["report", "--campaign", "fake-1", "--store", store])
    text = capsys.readouterr().out
    assert section(text, "RESULT")[0] == "RESULT   0 kept, 0 rejected, 1 unfinished, 0 checkpoint, 0 error, 1 abandoned"
    assert "1 projects: 0 kept, 0 closed, 0 open, 1 abandoned" in text
    assert "LONG     0 lists of directions" in text  # an older state names no strategy sessions
    main(["status", "--campaign", "fake-1", "--store", store])
    assert "1 unfinished, 0 checkpoint, 0 error, 1 abandoned;" in capsys.readouterr().out
    assert "o1\tunfinished" in campaign.answer({"command": "kb", "arguments": ["attempts"]})[0]


def test_a_kept_change_shows_how_many_cases_rule_b_passed():
    kept = lambda rules: {"id": "a1", "verdict": "kept", "created": "1", "hypothesis": "reorder",
                          "decision": {"speed": {"improvement": 0.1}} | ({"rules": rules} if rules else {})}
    rules = {"practice": {"A": 0, "B": 1, "failed": 0}, "hidden": {"A": 1, "B": 2, "failed": 0}}
    assert report.kept_lines([kept(rules)])[1].endswith("faster  two arms  rule B on 3 cases  reorder")
    assert report.kept_lines([kept(None)])[1].endswith("faster  two arms  reorder")
    in_project = kept(None) | {"project": "p1", "step": 3}
    assert report.kept_lines([in_project])[1].endswith("faster  two arms  project step 3  reorder")
    one_arm = kept(None)
    one_arm["decision"]["one_arm"] = "stored"
    assert report.kept_lines([one_arm])[1].endswith("faster  one arm  reorder")


def test_the_report_counts_the_tests_that_timed_more_while_undecided():
    looks = lambda *ends: [{"outcome": "undecided", "extra_seconds": 0.0}] + [
        {"outcome": end, "extra_seconds": seconds} for end, seconds in ends]
    runs = [{"where": "attempts", "id": str(index), "record": {"verdict": "rejected"},
             "result": {"arms": {"best": {"status": "ok"}, "candidate": {"status": "ok", "looks": made}}}}
            for index, made in enumerate([looks(("kept", 100.0)), looks(("undecided", 80.0), ("out of reach", 240.0)),
                                          [{"outcome": "kept", "extra_seconds": 0.0}]])]
    runs[1]["record"]["pooled"] = ["0"]
    assert report.test_lines(runs)[-1] == "         1 pooled their runs with earlier tests of the same files"
    assert report.test_lines(runs)[-2] == ("         2 timed more while undecided, 170 s more on average and 240 s "
                                           "at most; then 1 kept, 1 out of reach")


def test_the_scratch_section_splits_warm_scripts_by_how_their_session_started():
    state = {"scratch_runs": 6, "scratch_seconds": 120.0, "scratch_dollars": 0.5}
    warm = lambda paid, new, restored=False: {"paid_seconds": paid, "seconds": paid - 1,
                                              "warm": {"new": new, "restored": restored, "ended": None}}
    scripts = [warm(30.0, True), warm(12.0, True, True), warm(3.0, False), warm(5.0, False),
               {"paid_seconds": 40.0, "seconds": 20.0}, {"paid_seconds": 2.0, "harness_error": "lost"}]
    assert report.scratch_lines(state, scripts) == [
        "SCRATCH  6 runs, 120 s of GPU, $0.50", "         2 cold, median 21.0 s, 20.0 s in the script",
        "         4 warm, median 8.5 s, 7.5 s in the script",
        "            2 in a running warm session, median 4.0 s, 3.0 s in the script",
        "            2 started a warm session (1 new, 1 restored), median 21.0 s, 20.0 s in the script"]
    assert report.scratch_lines(state, []) == ["SCRATCH  6 runs, 120 s of GPU, $0.50"]
