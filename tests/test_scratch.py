import base64
import os
import shutil

import pytest

from harness.adapter import starting_code
from harness.config import GPU_DOLLARS_PER_SECOND
from harness.gpu.arm import isolated, machine_root
from harness.gpu.processes import SCRATCH_NAME, SCRATCH_USER, running
from harness.gpu.scratch import FILE_BYTES, LOG_BYTES, run
from harness.runners import LocalRunner


def script_run(tmp_path, text: str, *arguments: str, seconds: float = 30) -> dict:
    code = tmp_path / "code"
    if not code.exists():
        shutil.copytree(starting_code("fake"), code)
    (code / "try.py").write_text(text)
    return run({"target": "fake", "code": str(code), "script": "try.py", "arguments": list(arguments),
                "seconds": seconds})


def test_a_script_imports_the_code_and_its_output_comes_back(tmp_path):
    made = script_run(tmp_path, "import sys, fakemodel\nprint('steps', fakemodel.STEPS, sys.argv[1:])\n"
                                "print('warned', file=sys.stderr)\n", "a", "b")
    assert made["exit_code"] == 0 and not made["timed_out"]
    assert made["stdout"] == "steps 8 ['a', 'b']\n" and made["stderr"] == "warned\n"


def test_a_failing_script_returns_its_error(tmp_path):
    made = script_run(tmp_path, "print('before')\nraise ValueError('broken kernel')\n")
    assert made["exit_code"] == 1 and "ValueError: broken kernel" in made["stderr"] and made["stdout"] == "before\n"


def test_a_script_that_runs_too_long_is_stopped(tmp_path):
    made = script_run(tmp_path, "import time\nprint('started', flush=True)\ntime.sleep(60)\n", seconds=1)
    assert made["timed_out"] and made["exit_code"] != 0 and made["seconds"] < 10 and made["stdout"] == "started\n"


def test_only_the_tail_of_a_long_output_comes_back(tmp_path):
    made = script_run(tmp_path, "print('x' * 100000 + 'end')\n")
    assert made["stdout"].endswith("end\n") and len(made["stdout"]) < 10000 and made["stdout_bytes"] > 100000
    assert base64.b64decode(made["logs"]["stdout"]) == b"x" * 100000 + b"end\n"


def test_the_whole_output_comes_back_up_to_its_limit(tmp_path):
    made = script_run(tmp_path, f"import sys\nsys.stderr.write('a' * {LOG_BYTES} + 'tail')\n")
    assert base64.b64decode(made["logs"]["stderr"]) == b"a" * (LOG_BYTES - 4) + b"tail"


def test_files_in_the_output_folder_come_back_within_the_limit(tmp_path):
    made = script_run(tmp_path, "import os, pathlib\nout = pathlib.Path(os.environ['SCRATCH_OUT'])\n"
                                "(out / 'small.txt').write_text('timings')\n"
                                f"(out / 'large.bin').write_bytes(bytes({FILE_BYTES + 1}))\n")
    assert base64.b64decode(made["files"]["small.txt"]) == b"timings" and made["skipped_files"] == ["large.bin"]


def test_a_script_gets_no_secret(tmp_path, monkeypatch):
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "key-4471")
    monkeypatch.setenv("HARNESS_STORE", "store-4471")
    made = script_run(tmp_path, "import os\nprint(sorted(os.environ.items()))\n")
    assert made["exit_code"] == 0 and "4471" not in made["stdout"]


MACHINE_UID = ("inside, outside = map(int, open('/proc/self/uid_map').read().split()[:2])\n"
               "print(os.getuid() - inside + outside)\n")  # the user of the script on the machine, also offline


@pytest.mark.skipif(not machine_root(), reason="only a harness that runs as root runs the script as another user")
def test_a_script_cannot_read_the_files_of_the_harness(tmp_path, store):
    hidden = store.root / "hidden.json"
    made = script_run(tmp_path, f"import os\n{MACHINE_UID}open({str(hidden)!r}).read()\n")
    assert made["stdout"] == "65533\n" and "PermissionError" in made["stderr"]


@pytest.mark.skipif(not (machine_root() and isolated()), reason="only as root, where the machine allows it")
def test_a_script_has_no_network(tmp_path):
    made = script_run(tmp_path, "import socket\nsocket.create_connection(('1.1.1.1', 53), timeout=5)\n")
    assert made["exit_code"] == 1 and "OSError" in made["stderr"] and "unreachable" in made["stderr"]


@pytest.mark.skipif(not (machine_root() and isolated()), reason="only as root, where the machine allows it")
def test_a_script_without_the_network_loads_code_in_a_worker(tmp_path):
    made = script_run(tmp_path, "import os\nfrom harness.gpu import bench\n"
                                "arm = bench.load(worker=True)\nprint(arm.status)\narm.stop()\n")
    assert made["exit_code"] == 0 and made["stdout"] == "ok\n", made["stderr"]


@pytest.mark.skipif(not machine_root(), reason="only a harness that runs as root runs the script as a user of its own")
def test_a_process_that_leaves_the_scripts_process_group_ends_with_the_script(tmp_path):
    made = script_run(tmp_path, "import os, subprocess, sys\n"
                                "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'], "
                                "start_new_session=True)\nprint(child.pid)\n")
    pid = int(made["stdout"])
    assert made["exit_code"] == 0 and pid not in running(SCRATCH_USER)


def test_the_local_runner_runs_a_script_and_prices_its_time(tmp_path, monkeypatch):
    monkeypatch.setitem(GPU_DOLLARS_PER_SECOND, "cpu", 2.0)
    code = shutil.copytree(starting_code("fake"), tmp_path / "code")
    (code / "try.py").write_text("print('hello')\n")
    runner = LocalRunner(str(tmp_path / "store"), homes=tmp_path / "homes")
    result, paid = runner.scratch({"target": "fake", "campaign": "c1", "code": str(code), "script": "try.py",
                                   "arguments": [], "seconds": 30})
    assert result["stdout"] == "hello\n" and paid.dollars == pytest.approx(2 * paid.seconds) and paid.seconds > 0


@pytest.mark.skipif(not machine_root(), reason="only a harness that runs as root runs the script as a user of its own")
def test_a_script_whose_user_has_no_account_finds_a_user_name(tmp_path):
    code = shutil.copytree(starting_code("fake"), tmp_path / "code")
    (code / "name.py").write_text("import getpass, os\n"
                                  "print(os.environ['USER'], os.environ['LOGNAME'], getpass.getuser())\n")
    runner = LocalRunner(str(tmp_path / "store"), homes=tmp_path / "homes")
    request = {"target": "fake", "campaign": "c1", "code": str(code), "script": "name.py", "arguments": [],
               "seconds": 30}
    for warm in (False, True):
        made, _ = runner.scratch(request | {"warm": warm})
        assert made["stdout"] == f"{SCRATCH_NAME} {SCRATCH_NAME} {SCRATCH_NAME}\n", made["stderr"]
    runner.close()


def test_the_compile_caches_of_the_kernel_tools_are_in_the_home_folder(tmp_path):
    code, home = shutil.copytree(starting_code("fake"), tmp_path / "code"), tmp_path / "home"
    (code / "try.py").write_text("import os\nfor key in ('CUTE_DSL_CACHE_DIR', 'QUACK_CACHE_DIR', "
                                 "'FLASH_ATTENTION_CUTE_DSL_CACHE_DIR'):\n    print(os.environ[key])\n")
    made = run({"target": "fake", "code": str(code), "script": "try.py", "arguments": [], "seconds": 30,
                "home": str(home)})
    assert made["stdout"].split() == [str(home / ".cache" / name) for name in ("cute_dsl", "quack", "flash_attn_cute")]


def test_the_scripts_of_one_campaign_share_a_home_folder_that_lasts(tmp_path):
    code = shutil.copytree(starting_code("fake"), tmp_path / "code")
    (code / "save.py").write_text("import os, pathlib\npathlib.Path(os.environ['HOME'], 'kept.txt').write_text('1')\n")
    (code / "read.py").write_text("import os, pathlib\nprint(pathlib.Path(os.environ['HOME'], 'kept.txt').exists())\n")
    runner = LocalRunner(str(tmp_path / "store"), homes=tmp_path / "homes")
    request = {"target": "fake", "campaign": "c1", "code": str(code), "arguments": [], "seconds": 30}
    runner.scratch(request | {"script": "save.py"})
    assert runner.scratch(request | {"script": "read.py"})[0]["stdout"] == "True\n"
    assert runner.scratch(request | {"script": "read.py", "campaign": "c2"})[0]["stdout"] == "False\n"
    runner.drop_scratch("c1")
    assert not runner.home("c1").exists()


def test_a_warm_local_run_keeps_what_the_script_before_set_up(tmp_path, monkeypatch):
    code = shutil.copytree(starting_code("fake"), tmp_path / "code")
    (code / "keep.py").write_text("import os\nimport harness.gpu.bench as bench\nbench.FIRST = os.getpid()\n")
    (code / "check.py").write_text("import os\nimport harness.gpu.bench as bench\n"
                                   "print(bench.FIRST == os.getpid(), os.environ['BEST_CODE'].endswith('best'))\n")
    best = shutil.copytree(starting_code("fake"), tmp_path / "best")
    runner = LocalRunner(str(tmp_path / "store"), homes=tmp_path / "homes")
    request = {"target": "fake", "campaign": "c1", "code": str(code), "best": str(best), "arguments": [],
               "seconds": 30, "warm": True}
    first, _ = runner.scratch(request | {"script": "keep.py"})
    second, _ = runner.scratch(request | {"script": "check.py"})
    assert first["exit_code"] == 0 and first["warm"]["new"] and second["stdout"] == "True True\n"
    assert not second["warm"]["new"] and second["warm"]["ended"] is None
    folder = runner.sessions["c1"].folder
    monkeypatch.setattr(runner, "weights", tmp_path)  # a GPU run sets the session aside, to free its memory
    runner.set_aside()
    third, _ = runner.scratch(request | {"script": "check.py"})
    assert third["warm"]["new"] and "AttributeError" in third["stderr"]
    runner.drop_scratch("c1")
    assert not folder.exists() and "c1" not in runner.sessions


# Builds kernel.cu of the working folder with ninja, from a build file that names the source by its absolute path, as
# torch.utils.cpp_extension writes it, in the home folder; prints whether it built, and the folder of the source.
NINJA = ("import os, pathlib, subprocess\nbuild = pathlib.Path(os.environ['HOME'], 'build')\nbuild.mkdir(exist_ok=True)\n"
         "kernel = pathlib.Path('kernel.cu').resolve()\n"
         "(build / 'build.ninja').write_text(f'rule copy\\n  command = cp $in $out\\nbuild kernel.o: copy {kernel}\\n')\n"
         "done = subprocess.run(['ninja', '-C', str(build)], capture_output=True, text=True, check=True)\n"
         "print('cached' if 'no work to do' in done.stdout else 'built', kernel.parent)\n")


@pytest.mark.skipif(not shutil.which("ninja"), reason="needs ninja")
@pytest.mark.parametrize("warm", [False, True])
def test_a_scripts_kernel_builds_again_only_when_its_source_changed(tmp_path, warm):
    runner = LocalRunner(str(tmp_path / "store"), homes=tmp_path / "homes")

    def built(name: str, kernel: str) -> list[str]:
        code = shutil.copytree(starting_code("fake"), tmp_path / name)  # a new copy each time, as a campaign makes
        (code / "kernel.cu").write_text(kernel)
        (code / "build.py").write_text(NINJA)
        made, _ = runner.scratch({"target": "fake", "campaign": "c1", "code": str(code), "script": "build.py",
                                  "arguments": [], "seconds": 30, "warm": warm})
        assert made["exit_code"] == 0, made["stderr"]
        return made["stdout"].split()

    runs = [built("a", "one"), built("b", "one"), built("c", "two"), built("d", "two")]
    runner.close()
    assert [done for done, _ in runs] == ["built", "cached", "built", "cached"]
    assert {folder for _, folder in runs} == {str(runner.home("c1").parent / "code")}
