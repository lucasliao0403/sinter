import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from harness.adapter import starting_code
from harness.gpu.arm import HARNESS_ROOT, machine_root
from harness.gpu import snapshot
from harness.gpu.processes import SCRATCH_USER, of_user, running
from harness.gpu.warm import WarmSession

ROOT = machine_root()


class Scripts:
    """A warm session of the fake target, and a copy of the workspace for each script."""

    def __init__(self, folder: Path):
        self.folder, self.count = folder, 0
        home = folder / "home"
        home.mkdir(parents=True)
        if ROOT:
            os.chown(home, SCRATCH_USER, SCRATCH_USER)
        env = {"PATH": os.environ["PATH"], "PYTHONPATH": str(HARNESS_ROOT), "HOME": str(home), "TMPDIR": str(home),
               "PYTHONDONTWRITEBYTECODE": "1"}
        self.session = WarmSession(folder / "session", sys.executable, "fake", "", env)
        (folder / "session").mkdir()

    def run(self, text: str, *arguments: str, seconds: float = 30, edit: tuple[str, str] | None = None) -> dict:
        self.count += 1
        run = self.session.runs / str(self.count)
        code = shutil.copytree(starting_code("fake"), run / "code")
        if edit:
            (code / "fakemodel.py").write_text((code / "fakemodel.py").read_text().replace(*edit))
        (code / "try.py").write_text(text)
        out = run / "out"
        out.mkdir()
        if ROOT:  # the script writes what it prints there
            for folder in (run, out):
                os.chown(folder, SCRATCH_USER, SCRATCH_USER)
        done = self.session.run({"code": str(code), "script": "try.py", "arguments": list(arguments),
                                 "stdout": str(run / "stdout"), "stderr": str(run / "stderr"),
                                 "variables": {"SCRATCH_OUT": str(out)}}, seconds)
        return done | {"stdout": (run / "stdout").read_text(), "stderr": (run / "stderr").read_text()}


@pytest.fixture
def scripts(tmp_path):
    made = Scripts(tmp_path)
    yield made
    made.session.stop()


def test_what_a_script_sets_up_stays_for_the_next_and_the_agents_code_is_imported_again(scripts):
    first = scripts.run("import os, sys, fakemodel\nimport harness.gpu.processes as kept\n"
                        "kept.FROM_FIRST = os.getpid()\nprint(fakemodel.STEPS, sys.argv[1:])\n", "a")
    second = scripts.run("import os, fakemodel\nimport harness.gpu.processes as kept\n"
                         "print(kept.FROM_FIRST == os.getpid(), fakemodel.STEPS)\n", edit=("STEPS = 8", "STEPS = 7"))
    assert first["new"] and first["exit_code"] == 0 and first["stdout"] == "8 ['a']\n"
    assert not second["new"] and second["stdout"] == "True 7\n" and second["ended"] is None


def test_a_script_gets_its_variables_and_its_working_folder(scripts):
    done = scripts.run("import os, pathlib\npathlib.Path(os.environ['SCRATCH_OUT'], 'a.txt').write_text('x')\n"
                       "print(pathlib.Path.cwd().name, pathlib.Path('fakemodel.py').exists())\n")
    assert done["stdout"] == "code True\n" and (scripts.session.runs / "1" / "out" / "a.txt").read_text() == "x"


def test_an_exit_code_and_an_error_come_back_and_the_session_goes_on(scripts):
    assert scripts.run("import sys\nsys.exit(3)\n")["exit_code"] == 3
    failed = scripts.run("print('before')\nraise ValueError('broken kernel')\n")
    assert failed["exit_code"] == 1 and "ValueError: broken kernel" in failed["stderr"]
    assert failed["stdout"] == "before\n" and not failed["new"] and failed["ended"] is None
    assert not scripts.run("print('again')\n")["new"]


def test_a_script_past_its_time_and_a_process_that_ends_end_the_session(scripts):
    slow = scripts.run("import time\nprint('started', flush=True)\ntime.sleep(60)\n", seconds=1)
    assert slow["timed_out"] and slow["seconds"] < 10 and "time limit" in slow["ended"] and slow["stdout"] == "started\n"
    assert scripts.run("print(1)\n")["new"]
    crashed = scripts.run("import os\nos._exit(5)\n")
    assert crashed["exit_code"] == 5 and not crashed["timed_out"] and "ended" in crashed["ended"]
    assert scripts.run("print(1)\n")["new"]


def test_a_reply_that_is_not_json_ends_the_session(scripts):
    replies = scripts.session.folder / "replies"
    bad = scripts.run(f"open({str(replies)!r}, 'w').write('not json\\n')\nimport time\ntime.sleep(60)\n")
    assert "not JSON" in bad["ended"] and not bad["timed_out"] and not scripts.session.alive()
    assert scripts.run("print(1)\n")["new"]


@pytest.mark.skipif(not ROOT, reason="only as root does the session run as a user of its own")
def test_nothing_of_the_session_runs_between_scripts(scripts):
    # A thread and a process of their own that each write the time, every 10 ms.
    writer = "import time\nwhile True:\n    open({!r}, 'a').write('x')\n    time.sleep(0.01)\n"
    beats, child = scripts.folder / "beats", scripts.folder / "child"
    for path in (beats, child):
        path.touch()
        path.chmod(0o666)
    scripts.run(f"import subprocess, sys, threading\nthreading.Thread(target=exec, args=({writer.format(str(beats))!r},),"
                f" daemon=True).start()\nsubprocess.Popen([sys.executable, '-c', {writer.format(str(child))!r}], "
                "start_new_session=True)\nimport time\ntime.sleep(0.3)\n")
    sizes = beats.stat().st_size, child.stat().st_size
    time.sleep(0.5)
    assert (beats.stat().st_size, child.stat().st_size) == sizes and sizes[0] > 0 and sizes[1] > 0
    assert not running(SCRATCH_USER)
    scripts.run("import time\ntime.sleep(0.3)\n")
    assert beats.stat().st_size > sizes[0]  # the next script continues them
    session = set(scripts.session.stopped)
    scripts.session.stop()
    left = of_user(SCRATCH_USER)  # a process that is left waits for its parent to read its end
    assert len(session) >= 2 and all(left.get(pid, "Z") == "Z" for pid in session)


def test_a_held_value_lasts_until_a_script_changes_it_in_place(scripts):
    keep = ("import numpy as np\nfrom harness.gpu import bench\n"
            "w = bench.keep('w', lambda: print('made') or np.zeros(4))\n")
    assert scripts.run(keep)["stdout"] == "made\n"
    changed = scripts.run(keep + "w[0] = 1.0\n")
    assert changed["stdout"] == "" and changed["dropped"] == ["w"]
    assert scripts.run(keep)["stdout"] == "made\n"


def test_without_the_tools_of_a_snapshot_a_session_set_aside_ends(scripts, monkeypatch):
    monkeypatch.setattr(snapshot, "available", lambda *tools: False)
    scripts.run("print(1)\n")
    scripts.session.set_aside()
    assert not scripts.session.alive()
    again = scripts.run("print(1)\n")
    assert again["new"] and not again["restored"]


def test_a_session_whose_gpu_state_moves_to_host_memory_stays_warm(scripts, monkeypatch):
    moved = []
    monkeypatch.setattr(snapshot, "suspend", lambda pid: moved.append(("suspend", pid)) or True)
    monkeypatch.setattr(snapshot, "resume", lambda pid: moved.append(("resume", pid)) or True)
    scripts.run("import harness.gpu.processes as kept\nkept.MARK = 1\n")
    scripts.session.set_aside()
    scripts.session.set_aside()  # once is enough
    again = scripts.run("import harness.gpu.processes as kept\nprint(kept.MARK)\n")
    pid = scripts.session.process.pid
    assert not again["new"] and again["stdout"] == "1\n" and moved == [("suspend", pid), ("resume", pid)]


def test_a_session_that_ends_starts_again_from_its_snapshot_or_anew(scripts, monkeypatch):
    dumped, restored = [], []
    monkeypatch.setattr(snapshot, "dump", lambda pid, folder: dumped.append(pid) or True)
    monkeypatch.setattr(snapshot, "restore", lambda folder: restored.append(folder))  # a snapshot that does not start
    first = scripts.run("print(1)\n")
    scripts.run("print(2)\n")
    saved = scripts.session.saved
    assert dumped == [scripts.session.process.pid] and saved is not None  # after the first script only
    assert saved or not ROOT  # without root, the session stops its process group and lists no process
    scripts.run("import os\nos._exit(1)\n")
    after = scripts.run("print(3)\n")
    assert first["new"] and after["new"] and not after["restored"] and after["stdout"] == "3\n" and len(restored) == 1


def test_a_session_whose_gpu_state_does_not_come_back_starts_anew(scripts, monkeypatch):
    dumped, restored = [], []
    monkeypatch.setattr(snapshot, "dump", lambda pid, folder: dumped.append(pid) or True)
    monkeypatch.setattr(snapshot, "restore", lambda folder: restored.append(folder))
    monkeypatch.setattr(snapshot, "suspend", lambda pid: True)
    monkeypatch.setattr(snapshot, "resume", lambda pid: False)
    monkeypatch.setattr(snapshot, "cuda_state", lambda pid: "checkpointed")
    scripts.run("print(1)\n")
    scripts.session.set_aside()
    again = scripts.run("print(2)\n")
    assert again["new"] and not again["restored"] and again["stdout"] == "2\n"
    assert restored == [] and len(dumped) == 2  # its snapshot is not restored, and the new session makes one


def test_a_restored_process_is_seen_to_end_though_it_is_no_child(tmp_path):
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    restored = snapshot.Restored(process.pid)
    assert restored.poll() is None
    process.kill()
    assert restored.wait() == -9
    process.wait()


def test_a_session_keeps_the_timings_of_triton_autotune(scripts):
    assert scripts.run("import os\nprint(os.environ['TRITON_CACHE_AUTOTUNING'])\n")["stdout"] == "1\n"


# A harness that runs a warm script, which starts a sleeper in a session of its own, and then waits to be killed.
KILLED_HARNESS = """import json, shutil, sys, time
from pathlib import Path
from harness.adapter import starting_code
from harness.runners import LocalRunner
work = Path(sys.argv[1])
code = shutil.copytree(starting_code("fake"), work / "code")
(code / "try.py").write_text("import subprocess\\n"
                             "print(subprocess.Popen(['sleep', '600'], start_new_session=True).pid)\\n")
runner = LocalRunner(str(work / "store"), homes=work / "homes")
result, _ = runner.scratch({"target": "fake", "campaign": "c1", "code": str(code), "script": "try.py",
                            "arguments": [], "seconds": 60, "warm": True})
session = runner.sessions["c1"]
print(json.dumps({"folder": str(session.folder), "session": session.process.pid, "sleeper": int(result["stdout"])}),
      flush=True)
time.sleep(600)
"""


@pytest.mark.skipif(not ROOT, reason="only as root does a warm session run as a user of its own")
def test_a_runner_ends_the_warm_sessions_of_a_harness_that_was_killed(tmp_path):
    from harness.runners import LocalRunner

    harness = subprocess.Popen([sys.executable, "-c", KILLED_HARNESS, str(tmp_path)], stdout=subprocess.PIPE,
                               env=os.environ | {"PYTHONPATH": str(HARNESS_ROOT)})
    try:
        left = json.loads(harness.stdout.readline())
    finally:
        harness.kill()
        harness.wait()
    folder, pids = Path(left["folder"]), {left["session"], left["sleeper"]}
    assert folder.name.startswith(f"sinter-warm-{harness.pid}-")
    assert all(of_user(SCRATCH_USER).get(pid) == "T" for pid in pids)  # stopped, with what they hold
    LocalRunner(str(tmp_path / "store"), homes=tmp_path / "homes")
    assert not folder.exists() and all(of_user(SCRATCH_USER).get(pid, "Z") == "Z" for pid in pids)
