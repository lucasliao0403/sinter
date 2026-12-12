import json
import os
import sys

import pytest
from conftest import FAST
from test_campaign import campaign, scripted  # noqa: F401  (campaign is a fixture)

from harness import report as campaign_report
from harness import keys, workspace
from harness.cli import main
from harness.config import GPU_DOLLARS_PER_SECOND
from harness.errors import HarnessError
from harness.records import attempts, spend

SPY = '''import os, sys
inside, outside = map(int, open("/proc/self/uid_map").read().split()[:2])  # the user on the machine, also offline
print(os.getuid() - inside + outside, sorted(key for key in os.environ if key.startswith(("AWS_", "HARNESS_"))))
for path in sys.argv[1:]:
    try:
        open(path).read()
        print("read", path)
    except OSError as error:
        print("cannot read", path, type(error).__name__)
'''
SCRIPTS = {"probe.py": "import os, sys, pathlib, fakemodel\nprint('steps', fakemodel.STEPS, sys.argv[1:])\n"
                       "pathlib.Path(os.environ['SCRATCH_OUT'], 'timings.txt').write_text('42 ms')\n",
           "broken.py": "raise ValueError('the kernel is wrong')\n",
           "slow.py": "import time\nprint('started', flush=True)\ntime.sleep(60)\n",
           "spy.py": SPY}


@pytest.fixture
def priced(monkeypatch):
    monkeypatch.setattr("harness.campaign.SCRATCH_SECONDS", 2)
    monkeypatch.setitem(GPU_DOLLARS_PER_SECOND, "cpu", 0.01)


def write_scripts() -> str:
    return (f"scripts = {SCRIPTS!r}\npathlib.Path('scratch').mkdir()\n"
            "for name, text in scripts.items():\n    pathlib.Path('scratch', name).write_text(text)\n")


def test_scratch_runs_return_their_output_and_the_session_goes_on(campaign, tmp_path, priced, monkeypatch, capsys):
    hidden = campaign.store.root / "targets" / "fake" / "kinds" / "hidden.json"
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "key-4471")
    report = scripted(campaign, tmp_path, write_scripts() + "\n".join([
        "out['missing'] = run('.harness/bin/scratch', 'scratch/none.py')",
        "out['probe'] = run('.harness/bin/scratch', 'scratch/probe.py', 'x')",
        "out['file'] = pathlib.Path('.harness/scratch/1/timings.txt').read_text()",
        "out['log'] = pathlib.Path('.harness/scratch/1.stdout').read_text()",
        "out['broken'] = run('.harness/bin/scratch', 'scratch/broken.py')",
        "out['slow'] = run('.harness/bin/scratch', 'scratch/slow.py')",
        f"out['spy'] = run('.harness/bin/scratch', '--cold', 'scratch/spy.py', {str(hidden)!r}, 'fakemodel.py')",
        "out['probe2'] = run('.harness/bin/scratch', 'scratch/probe.py')",
        "out['third'] = run('.harness/bin/scratch', 'scratch/probe.py')",
        f"edit({FAST[0]!r}, {FAST[1]!r})",
        "out['tested'] = run('.harness/bin/test', '1', 'compute each row once')",
        "out['after'] = run('.harness/bin/scratch', 'scratch/probe.py')"]))
    assert "No script scratch/none.py" in report["missing"]
    assert report["probe"].startswith("Exit code 0.") and "steps 8 ['x']" in report["probe"]
    assert report["file"] == "42 ms" and report["log"] == "steps 8 ['x']\n"
    assert report["broken"].startswith("Exit code 1.") and "ValueError: the kernel is wrong" in report["broken"]
    assert "--- stderr, all of it in .harness/scratch/2.stderr ---" in report["broken"]
    assert "stopped at the time limit of 2 s" in report["slow"] and "started" in report["slow"]
    assert "4471" not in report["spy"] and "read fakemodel.py" in report["spy"]
    if os.geteuid() == 0:  # only then does the script run as another user
        assert "\n65533 []" in report["spy"]
        assert f"cannot read {hidden} PermissionError" in report["spy"]
    assert report["third"].startswith("Exit code 0.")  # a session has no cap on scratch runs
    assert "Verdict: kept." in report["tested"] and report["after"].startswith("Exit code 0.")  # the session goes on

    (record,) = attempts(campaign.store, "fake")
    assert "scratch" not in campaign.store.get(keys.change(keys.attempt("fake", record["id"]))).decode()
    state, spent = campaign.state, [entry for entry in spend(campaign.store) if entry["what"][0].startswith("scratch/")]
    assert state["scratch_runs"] == 7 and len(spent) == 7 and state["scratch_seconds"] >= 2
    assert state["scratch_dollars"] == pytest.approx(sum(entry["dollars"] for entry in spent))
    assert state["gpu_dollars"] == pytest.approx(state["scratch_dollars"])  # the evaluations here cost nothing
    stored = [json.loads(campaign.store.get(key)) for key in campaign.store.keys(keys.run("scratch", "fake"))]
    assert sorted(entry["exit_code"] for entry in stored) == [-9, 0, 0, 0, 0, 0, 1]
    assert (campaign.workspace / ".harness" / "scratch" / "1" / "timings.txt").exists()
    text = campaign_report.text(campaign_report.load(campaign.store, "fake-1"))
    assert f"SCRATCH  7 runs, {state['scratch_seconds']:.0f} s of GPU, ${state['scratch_dollars']:.2f}" in text
    assert f"scratch runs {state['scratch_seconds']:.0f} s" in text
    assert "TESTS    0 stored checkpoints" in text and "1 ran all kinds" in text  # scratch runs are no tests
    main(["status", "--campaign", "fake-1", "--store", str(campaign.store.root)])
    assert f"scratch runs: 7, ${state['scratch_dollars']:.2f} of the GPU cost" in capsys.readouterr().out
    campaign.session(arguments=[sys.executable, "-c", "print('{}')"])  # the next session starts with none
    assert not (campaign.workspace / ".harness" / "scratch").exists()


def test_scratch_refuses_when_the_gpu_budget_is_used(campaign, tmp_path, priced):
    campaign.state["gpu_dollars"] = campaign.state["caps"]["gpu_dollars"]
    (campaign.workspace / "scratch").mkdir()
    (campaign.workspace / "scratch" / "probe.py").write_text("print('ran')\n")
    text, code = campaign.answer({"command": "scratch", "arguments": ["scratch/probe.py"]})
    assert code == 1 and text.startswith("The GPU budget is used, so the campaign is ending")
    assert campaign.store.keys(keys.SPEND) == []


def test_the_scripts_folder_is_ignored_by_git(campaign):
    (campaign.workspace / "scratch").mkdir()
    (campaign.workspace / "scratch" / "probe.py").write_text("print('ran')\n")
    assert workspace.is_clean(campaign.workspace)


def test_a_script_has_the_code_of_the_current_best_next_to_its_copy(campaign, tmp_path):
    compare = ("import os, pathlib\nbest = pathlib.Path(os.environ['BEST_CODE'])\n"
               "print(best == pathlib.Path('..', 'best').resolve(), (best / 'fakemodel.py').read_text() == "
               "pathlib.Path('fakemodel.py').read_text())\n")
    report = scripted(campaign, tmp_path, f"pathlib.Path('scratch').mkdir()\npathlib.Path('scratch/best.py')"
                      f".write_text({compare!r})\nout['same'] = run('.harness/bin/scratch', 'scratch/best.py')\n"
                      f"edit({FAST[0]!r}, {FAST[1]!r})\nout['edited'] = run('.harness/bin/scratch', 'scratch/best.py')")
    assert "True True" in report["same"] and "True False" in report["edited"]


def test_a_warm_script_finds_what_the_warm_script_before_it_set_up(campaign, tmp_path):
    (campaign.workspace / "scratch").mkdir()
    (campaign.workspace / "scratch" / "keep.py").write_text("import harness.gpu.bench as bench\nbench.SEEN = 7\n")
    (campaign.workspace / "scratch" / "read.py").write_text(
        "import os, pathlib, harness.gpu.bench as bench\n"
        "print(getattr(bench, 'SEEN', None), pathlib.Path('..', 'best').resolve() == pathlib.Path(os.environ['BEST_CODE']))\n")
    first, code = campaign.answer({"command": "scratch", "arguments": ["scratch/keep.py"]})
    assert code == 0 and "The warm session started for this script" in first
    second, _ = campaign.answer({"command": "scratch", "arguments": ["scratch/read.py"]})
    cold, _ = campaign.answer({"command": "scratch", "arguments": ["--cold", "scratch/read.py"]})
    assert "7 True" in second and "started" not in second and "None True" in cold
    (campaign.workspace / "scratch" / "change.py").write_text(
        "import numpy as np\nfrom harness.gpu import bench\nbench.keep('w', lambda: np.zeros(2))[0] = 1.0\n")
    changed, _ = campaign.answer({"command": "scratch", "arguments": ["scratch/change.py"]})
    assert "so the warm session dropped them: w. This is expected" in changed and campaign.state["scratch_runs"] == 4
    campaign.backup()
    lines = campaign_report.text(campaign_report.load(campaign.store, "fake-1")).split("\n\n")[4].splitlines()
    assert lines[0].startswith("SCRATCH  4 runs") and len(lines) == 5
    assert lines[1].startswith("         1 cold, median ") and lines[1].endswith(" s in the script")
    assert lines[2].startswith("         3 warm, median ")
    assert lines[3].startswith("            2 in a running warm session, median ")
    assert lines[4].startswith("            1 started a warm session (1 new, 0 restored), median ")


def test_a_script_runs_cold_where_the_runner_has_no_warm_session(campaign, monkeypatch):
    monkeypatch.setattr(type(campaign.runner), "warm", False)
    (campaign.workspace / "scratch").mkdir()
    (campaign.workspace / "scratch" / "probe.py").write_text("print('ran')\n")
    text, code = campaign.answer({"command": "scratch", "arguments": ["scratch/probe.py"]})
    assert code == 0 and "ran" in text and "warm session" not in text


def test_a_scratch_run_that_waits_for_the_gpu_says_at_once_what_runs_there(campaign, monkeypatch):
    import threading
    import time
    from harness import machine
    from harness.texts import wait_text

    monkeypatch.setenv(machine.DATA_ENV, str(campaign.folder / "data"))
    (campaign.workspace / "scratch").mkdir()
    (campaign.workspace / "scratch" / "probe.py").write_text("print('ran')\n")
    answers = campaign.workspace / ".harness" / "answers"
    request = campaign.workspace / ".harness" / "requests" / "r1.json"
    request.write_text(json.dumps({"command": "scratch", "arguments": ["scratch/probe.py"]}))
    with machine.hold_gpus(turn=machine.Turn("test 1a2b", 600.0)):
        waiter = threading.Thread(target=campaign.server.reply, args=(request,))
        waiter.start()
        while not (answers / "r1.notice").exists():
            time.sleep(0.05)
        assert not (answers / "r1.json").exists()
    waiter.join()
    told = (answers / "r1.notice").read_text()
    assert told.startswith("The GPU is busy with test 1a2b, which has run for ") and told.endswith(
        "such runs of this campaign took 10.0 min at the median. This command starts when the GPU is free; the run "
        "in progress is not disturbed.\n")
    assert "Exit code 0." in json.loads((answers / "r1.json").read_text())["text"]

    busy = {"what": "scratch run 3", "started": 1000.0, "queued": 2}
    assert wait_text(busy, "B200:8", 1130.0) == (
        "The GPUs are busy with scratch run 3, which has run for 2.2 min. The time left is unknown. 2 other GPU "
        "commands wait too, and the GPU goes to any one of them first. This command starts when the GPU is free; the "
        "run in progress is not disturbed.")
    assert wait_text({}, "H100", 0.0).startswith("The GPU is busy with another GPU run. The time left is unknown. This")


def test_the_expected_time_of_a_test_is_the_median_of_the_tests_of_its_campaign(campaign):
    campaign.current.earlier = [{"verdict": "kept", "seconds": 100.0}, {"verdict": "rejected", "seconds": 300.0},
                                {"verdict": "checkpoint", "seconds": 40.0}, {"verdict": "unfinished", "seconds": 0.0}]
    campaign.current.records = [{"verdict": "rejected", "seconds": 250.0}]
    assert campaign.turn("test 1", ("kept", "rejected")).expected_s == 250.0
    assert campaign.turn("checkpoint 2", ("checkpoint",)).expected_s == 40.0
    assert campaign.turn("scratch run 1").expected_s is None


@pytest.mark.parametrize("error", [HarnessError, SystemExit])
def test_a_command_gets_an_answer_when_the_harness_exits(campaign, monkeypatch, error):
    def stop(self, paths):
        raise error("The user of the code under test cannot read scratch/probe.py.")

    monkeypatch.setattr(type(campaign.runner), "check_readable", stop)
    (campaign.workspace / "scratch").mkdir()
    (campaign.workspace / "scratch" / "probe.py").write_text("print('ran')\n")
    request = campaign.workspace / ".harness" / "requests" / "r1.json"
    request.write_text(json.dumps({"command": "scratch", "arguments": ["scratch/probe.py"]}))
    campaign.server.reply(request)
    answer = json.loads((campaign.workspace / ".harness" / "answers" / "r1.json").read_text())
    assert answer["code"] == 1 and answer["text"].endswith(
        "The harness failed: The user of the code under test cannot read scratch/probe.py.")
    assert not request.exists()
