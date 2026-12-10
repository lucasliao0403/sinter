import io
import json
import os
import subprocess
import sys
import shutil
import tarfile
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from harness.adapter import TARGETS
from harness import hosts
from harness.config import AWS_KEYS, GPU_DOLLARS_PER_SECOND, MODAL_PREFIX, gpu_type
from harness.gpu import arm as arm_module
from harness.gpu.arm import UNPRIVILEGED, Arm, offline, unreadable, unreadable_message
from harness.runners import (RESTORE_HOME, SAVE_HOME, LocalRunner, ModalRunner, harness_tar, scratch_volume,
                             tool_commands)


def test_the_kernel_tools_install_next_to_the_pinned_packages():
    commands = tool_commands({"pip": ["ninja==1.13.2", "cuda-toolkit[nvcc]==13.0.2"], "cuda": "cu13"})
    install = next(command for command in commands if command.startswith("pip install"))
    assert "-c /opt/pinned.txt" in install and "'cuda-toolkit[nvcc]==13.0.2'" in install
    # The build fails when a package that was there before has another version after.
    assert commands.index(install) < next(index for index, command in enumerate(commands) if "/opt/tools.txt" in
                                          command and command.startswith("python"))
    assert any("/usr/local/cuda" in command and "cu13" in command for command in commands)


def test_the_cuda_runtime_is_linked_whatever_its_major_version(tmp_path):
    cuda = tmp_path / "cuda"
    (tmp_path / "wheel" / "lib").mkdir(parents=True)
    for name in ("libcudart.so.12", "libcudart.so.12.8.90"):
        (tmp_path / "wheel" / "lib" / name).write_text(name)
    command, = [command for command in tool_commands({"pip": [], "cuda": "cu12"}) if "libcudart" in command]
    command = command.replace("/usr/local/cuda", str(cuda))
    subprocess.run(["bash", "-c", f"ln -s {tmp_path / 'wheel'} {cuda} && {command}"], check=True)
    assert (cuda / "lib64" / "libcudart.so").read_text() == "libcudart.so.12"


def test_the_commands_of_the_kernel_tools_run_last_for_the_debian_of_the_modal_image():
    tools = {"pip": ["ninja==1.13.2"], "cuda": "cu13", "commands": ["apt-get install -y x", "wget repos/{distro}/k"]}
    assert tool_commands(tools)[-2:] == ["apt-get install -y x", "wget repos/debian12/k"]
    assert tool_commands(tools, distro="ubuntu2204")[-1] == "wget repos/ubuntu2204/k"


@pytest.mark.parametrize("runtime", sorted(TARGETS.glob("*/runtime.json")), ids=lambda path: path.parent.name)
def test_every_package_of_a_gpu_image_but_boto3_is_pinned_and_the_kernel_tools_are_there(runtime):
    settings = json.loads(runtime.read_text())
    assert all("==" in package for package in settings["pip"] if package != "boto3")
    tools = settings["kernel_tools"]
    assert all("==" in package for package in tools["pip"])
    names = " ".join(tools["pip"])
    for wanted in ("nvcc", "ninja", "nvidia-cutlass-dsl", "flash-attn-4", "quack-kernels"):
        assert wanted in names
    assert "g++" in tools["apt"]
    assert not any("debian12" in command for command in tools["commands"])  # the system's own repository: {distro}


class FakeBox:
    """A Modal sandbox that records what the runner asks of it and prints a script's result."""

    def __init__(self, made: list, **settings):
        self.settings, self.commands, self.files, self.ended = settings, [], {}, False
        self.object_id = "sb-1"
        self.filesystem = SimpleNamespace(make_directory=lambda path: None,
                                          write_bytes=lambda data, path: self.files.__setitem__(path, data),
                                          write_text=lambda text, path: self.files.__setitem__(path, text))
        made.append(self)

    def exec(self, *command, timeout=None):
        self.commands.append(command)
        printed = json.dumps({"exit_code": 0, "seconds": 0.1})
        return SimpleNamespace(stdout=io.StringIO(printed + "\n"), stderr=io.StringIO(""), wait=lambda: 0)

    def terminate(self):
        self.ended = True


def fake_modal(made: list):
    volume = lambda name, **options: SimpleNamespace(name=name, options=options,
                                                     read_only=lambda: SimpleNamespace(name=name, read_only=True))
    deleted = lambda name, **options: made.append(("deleted", name, options))
    return SimpleNamespace(App=SimpleNamespace(lookup=lambda name, **k: name),
                           Volume=SimpleNamespace(from_name=volume, objects=SimpleNamespace(delete=deleted)),
                           Sandbox=SimpleNamespace(create=lambda **settings: FakeBox(made, **settings)))


def test_a_modal_prefix_starts_the_name_of_the_app_and_of_every_volume(tmp_path, monkeypatch):
    made = []
    monkeypatch.setitem(sys.modules, "modal", fake_modal(made))
    monkeypatch.setenv(MODAL_PREFIX, "me-")
    runner = ModalRunner("fake", "store", gpu="L40S")
    monkeypatch.setattr(runner, "image", lambda: "image")
    monkeypatch.setattr("harness.runners.runtime", lambda target: {})
    runner.open_box("fake-1").terminate()
    settings = made[0].settings
    assert settings["app"] == "me-inference-testing"
    assert {volume.name for volume in settings["volumes"].values()} == {"me-hf-cache", "me-scratch-fake-1"}
    assert MODAL_PREFIX in hosts.PASSED  # the harness in the CPU sandbox uses the same names

def test_each_script_has_a_sandbox_of_its_own_with_the_campaigns_home_and_no_network(tmp_path, monkeypatch):
    made = []
    monkeypatch.setitem(sys.modules, "modal", fake_modal(made))
    runner = ModalRunner("fake", "store", gpu="L40S")
    monkeypatch.setattr(runner, "image", lambda: "image")
    monkeypatch.setattr("harness.runners.runtime", lambda target: {})  # the fake target has no image
    (tmp_path / "try.py").write_text("print(1)\n")
    request = {"target": "fake", "campaign": "fake-1", "code": str(tmp_path), "best": str(tmp_path),
               "script": "try.py", "arguments": [], "seconds": 30}
    for _ in range(2):
        result, paid = runner.scratch(request)
        assert result["exit_code"] == 0 and paid.seconds > 0 and paid.gpu == "L40S"
    assert len(made) == 2 and all(box.ended for box in made)  # no sandbox outlives its script
    settings = made[1].settings
    assert settings["block_network"] and "secrets" not in settings and settings["app"] == "inference-testing"
    assert settings["volumes"]["/weights"].name == "hf-cache"
    assert settings["volumes"]["/scratch/kept"].name == scratch_volume("fake-1") == "scratch-fake-1"
    assert settings["volumes"]["/weights"].read_only
    command = made[1].commands[-1][-1]  # the home comes from the volume first and goes back to it last
    assert command.index(RESTORE_HOME) < command.index("harness.gpu.scratch") < command.index(SAVE_HOME)
    assert command.endswith("sync /scratch/kept; }")
    sent = json.loads(made[1].files["/scratch/run/request.json"])
    assert sent["code"] == "/scratch/run/code" and sent["best"] == "/scratch/run/best"  # the best is next to the code
    assert sent["kept"] == "/scratch/campaign" and sent["home"] == "/scratch/campaign/home"  # kept on the volume
    assert "tar -xf /scratch/run/best.tar -C /scratch/run/best" in command


def test_a_sandbox_that_fails_is_ended_and_paid(tmp_path, monkeypatch):
    made = []
    monkeypatch.setitem(sys.modules, "modal", fake_modal(made))
    runner = ModalRunner("fake", "store", gpu="L40S")
    monkeypatch.setattr(runner, "image", lambda: "image")
    monkeypatch.setattr("harness.runners.runtime", lambda target: {})  # the fake target has no image
    monkeypatch.setattr(runner, "run_in_box", lambda box, request: 1 / 0)
    result, paid = runner.scratch({"target": "fake", "campaign": "fake-1", "code": str(tmp_path)})
    assert "ZeroDivisionError" in result["harness_error"] and made[0].ended and paid.seconds > 0


def test_several_gpus_in_one_sandbox_are_paid_each(tmp_path, monkeypatch):
    made = []
    monkeypatch.setitem(sys.modules, "modal", fake_modal(made))
    runner = ModalRunner("fake", "store", gpu="B200:8")
    monkeypatch.setattr(runner, "image", lambda: "image")
    monkeypatch.setattr("harness.runners.runtime", lambda target: {})  # the fake target has no image
    monkeypatch.setattr(runner, "run_in_box", lambda box, request: {})
    _, paid = runner.scratch({"target": "fake", "campaign": "fake-1", "code": str(tmp_path)})
    assert made[0].settings["gpu"] == "B200:8" and paid.gpu == "B200:8"
    assert paid.dollars == pytest.approx(8 * GPU_DOLLARS_PER_SECOND["B200"] * paid.seconds)
    assert gpu_type("B200:8") == ("B200", 8) and gpu_type("H100") == ("H100", 1)


def test_the_volume_of_an_ended_campaign_is_removed(monkeypatch):
    made = []
    monkeypatch.setitem(sys.modules, "modal", fake_modal(made))
    ModalRunner("fake", "store", gpu="L40S").drop_scratch("fake-1")
    assert made == [("deleted", "scratch-fake-1", {"allow_missing": True})]


def test_weights_download_at_the_pinned_revision_and_return_once_the_volume_shows_every_file(monkeypatch):
    made, looks = [], []
    modal = fake_modal(made)

    class Box(FakeBox):
        def exec(self, *command, timeout=None):
            self.commands.append(command)
            printed = "vae/a.safetensors 10\nconfig.json 2\n" if command[0] == "find" else ""
            return SimpleNamespace(stdout=io.StringIO(printed), wait=lambda: 0)

    def listdir(path, recursive=False):  # the volume commits the files of a sandbox some time after it ended
        looks.append(path)
        shown = [("model/config.json", 2), ("model/vae/a.safetensors", 4 if len(looks) < 3 else 10)]
        return [SimpleNamespace(path=name, size=size, type=1) for name, size in shown]

    modal.Volume.from_name = lambda name, **options: SimpleNamespace(name=name, listdir=listdir)
    modal.Sandbox.create = lambda **settings: Box(made, **settings)
    monkeypatch.setitem(sys.modules, "modal", modal)
    monkeypatch.setattr("harness.runners.time.sleep", lambda seconds: None)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr("harness.runners.runtime",
                        lambda target: {"weights": {"repo": "maker/model", "files": ["vae/*"], "folder": "model",
                                                    "revision": "abc123"}})
    runner = ModalRunner("fake", "store", gpu="L40S")
    monkeypatch.setattr(runner, "image", lambda: "image")
    runner.download_weights()
    box, = made
    assert box.settings["secrets"] == [] and box.ended  # a token is passed only when one is set
    assert box.commands[0][-4:] == ("maker/model", '["vae/*"]', "/weights/model", "abc123")
    assert looks == ["model"] * 3


def test_a_python_script_runs_on_a_cpu_or_on_the_runners_gpu(monkeypatch):
    made = []
    monkeypatch.setitem(sys.modules, "modal", fake_modal(made))
    monkeypatch.setattr("harness.runners.runtime", lambda target: {"cpu": 8})
    runner = ModalRunner("fake", "", gpu="H100")
    monkeypatch.setattr(runner, "image", lambda: "image")
    runner.python("print(1)", {"pkg/a.py": "x = 1"})
    runner.python("print(1)", {}, gpu=True)
    assert "gpu" not in made[0].settings and (made[1].settings["gpu"], made[1].settings["cpu"]) == ("H100", 8)
    assert made[0].files["/job/pkg/a.py"] == "x = 1" and all(box.ended for box in made)


def test_the_harness_tar_holds_the_adapter_and_the_shared_target_code_but_not_the_starting_code():
    with tarfile.open(fileobj=io.BytesIO(harness_tar("ergo"))) as tar:
        names = tar.getnames()
    assert "targets/ergo/adapter.py" in names and "targets/shared/llm.py" in names and "harness/cli.py" in names
    assert not any(name.startswith("targets/ergo/code/") or name.startswith("targets/fake/") for name in names)


@pytest.mark.skipif(os.geteuid() != 0, reason="only root runs the code under test as another user")
def test_a_local_scratch_run_ends_at_once_when_the_user_of_the_script_cannot_read_its_code(tmp_path):
    hidden = tmp_path / "private"
    (hidden / "code").mkdir(parents=True)
    hidden.chmod(0o700)
    assert unreadable([TARGETS / "fake" / "code", tmp_path / "missing"]) is None
    with pytest.raises(SystemExit, match=f"cannot read {hidden / 'code'}"):
        LocalRunner(str(tmp_path / "store")).scratch({"target": "fake", "campaign": "c1", "code": str(hidden / "code"),
                                                      "script": "try.py", "arguments": [], "seconds": 30})


@pytest.mark.skipif(os.geteuid() != 0, reason="only root runs the code under test as another user")
def test_the_check_of_what_the_code_under_test_reads_runs_with_its_python_not_the_harnesss(tmp_path, monkeypatch):
    closed = tmp_path / "home"  # a home folder of Ubuntu, which other users cannot enter
    closed.mkdir()
    closed.chmod(0o750)
    hidden = closed / "python"
    hidden.symlink_to(Path(sys.executable).resolve())
    monkeypatch.setattr(arm_module.sys, "executable", str(hidden))
    gpu_python = str(Path(sys.executable).resolve())
    assert unreadable([TARGETS / "fake" / "code"], gpu_python) is None
    assert unreadable([TARGETS / "fake" / "code"], str(hidden)) == str(hidden)
    runner = LocalRunner(str(tmp_path / "store"))
    runner.interpreter = Path(gpu_python)
    runner.check_readable([TARGETS / "fake" / "code"])
    assert "chmod o+x" in unreadable_message(str(hidden)) and str(closed) in unreadable_message(str(hidden))


@pytest.mark.skipif(os.geteuid() != 0, reason="only root runs the code under test as another user")
def test_a_local_run_gives_the_arms_a_copy_that_their_user_reads_wherever_the_code_is(tmp_path):
    hidden = tmp_path / "private"
    shutil.copytree(TARGETS / "fake" / "code", hidden / "code")
    hidden.chmod(0o700)
    runner = LocalRunner(str(tmp_path / "store"))
    run = runner.run([{"target": "fake", "mode": "load", "out": "load-run", "arms": {"original": str(hidden / "code")},
                       "hidden_cases": "none.json", "originals": "originals"}])
    assert "cannot read" not in run.log and "PermissionError" not in run.log


def test_a_local_gpu_run_uses_the_targets_gpu_python_the_machines_gpus_and_costs_nothing(monkeypatch):
    monkeypatch.setattr("harness.install.gpu_python", lambda target: Path("/gpu/bin/python"))
    monkeypatch.setattr("harness.machine.gpu_name", lambda: "B200:8")
    runner = LocalRunner("store", "flux3_klein")
    assert (runner.interpreter, runner.gpu, runner.price) == (Path("/gpu/bin/python"), "B200:8", 0.0)
    with pytest.raises(SystemExit, match="for H100, and this machine has B200:8"):
        LocalRunner("store", "flux3_klein", gpu="H100")
    monkeypatch.setattr("harness.install.gpu_python", lambda target: None)
    with pytest.raises(SystemExit, match="sinter setup --target flux3_klein"):
        LocalRunner("store", "flux3_klein")
    assert LocalRunner("store", "fake").gpu == "cpu"  # a target with no runtime runs on the CPU


def test_a_local_run_that_reaches_its_time_limit_ends_with_every_process_it_started(tmp_path):
    folder = tmp_path / "run"
    (folder / "harness").mkdir(parents=True)
    child = tmp_path / "child.pid"
    (folder / "harness" / "slow.py").write_text(
        "import subprocess, sys, time\n"
        f"open({str(child)!r}, 'w').write(str(subprocess.Popen(['sleep', '60']).pid))\n"
        "print('started', flush=True)\ntime.sleep(60)\n")
    runner = LocalRunner("store", timeout_s=2)
    printed, timed_out = runner.call(folder, "slow", folder / "none.json")
    assert timed_out and printed == "started\n"
    status = Path(f"/proc/{child.read_text()}/status")
    time.sleep(0.2)
    assert not status.exists() or "zombie" in status.read_text()  # a zombie waits only for its parent to reap it


def test_a_cold_script_that_reaches_the_runners_time_limit_says_so(tmp_path):
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "slow.py").write_text("import time\ntime.sleep(60)\n")
    runner = LocalRunner(str(tmp_path / "store"), timeout_s=2, homes=tmp_path / "homes")
    result, _ = runner.scratch({"target": "fake", "campaign": "c1", "code": str(tmp_path / "code"), "script": "slow.py",
                                "arguments": [], "seconds": 60})
    assert "time limit of 2 s" in result["harness_error"]


def test_one_gpu_run_at_a_time_holds_the_machines_gpus(monkeypatch):
    import threading
    from harness import machine

    inside, most = [], []

    def hold():
        with machine.hold_gpus():
            inside.append(1)
            most.append(len(inside))
            time.sleep(0.2)
            inside.pop()

    threads = [threading.Thread(target=hold) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert max(most) == 1



def test_a_gpu_run_that_must_wait_is_told_at_once_what_holds_the_gpus(tmp_path, monkeypatch):
    import threading
    from harness import machine

    monkeypatch.setenv(machine.DATA_ENV, str(tmp_path))
    held, release, told, then = threading.Event(), threading.Event(), [], []

    def hold():
        with machine.hold_gpus(turn=machine.Turn("test 1a2b", 180.0)):
            held.set()
            release.wait()

    def wait():
        turn = machine.Turn("scratch run", waiting=lambda busy: told.append(busy) or release.set())
        with machine.hold_gpus(turn=turn):
            then.append(machine.holder())

    first = threading.Thread(target=hold)
    first.start()
    held.wait()
    waiter = threading.Thread(target=wait)
    waiter.start()
    first.join()
    waiter.join()
    (busy,) = told
    assert busy["what"] == "test 1a2b" and busy["expected_s"] == 180.0 and busy["queued"] == 0
    assert time.time() - 5 < busy["started"] <= time.time()
    assert then[0]["what"] == "scratch run" and machine.holder() == {}  # the waiter held the GPUs, and let them go
    with machine.hold_gpus(turn=machine.Turn(waiting=told.append)):  # a free lock: no wait to tell of
        pass
    assert len(told) == 1


class TimedOutBox(FakeBox):
    """A sandbox that Modal stopped at its time limit, with exit code 124, after the run printed two lines."""
    stdout = io.StringIO("loaded\ncase 3\n")

    def poll(self):
        return 124


def test_a_run_stopped_by_the_time_limit_of_its_sandbox_says_so_after_its_log(tmp_path, monkeypatch):
    made = []
    modal = fake_modal(made)
    modal.Sandbox.create = lambda *command, **settings: TimedOutBox(made, **settings)
    modal.Secret = SimpleNamespace(from_dict=lambda keys: keys)
    monkeypatch.setitem(sys.modules, "modal", modal)
    for key in AWS_KEYS:
        monkeypatch.setenv(key, "x")
    monkeypatch.setattr("harness.runners.runtime", lambda target: {})
    runner = ModalRunner("fake", str(tmp_path / "store"), gpu="L40S", timeout_s=30)
    monkeypatch.setattr(runner, "image", lambda: "image")
    log = runner.run([{"arms": {"best": str(tmp_path / "code")}, "out": "attempts/fake/1"}]).log
    assert log.startswith("loaded\ncase 3\n") and "time limit of 30 s" in log and made[0].ended


@pytest.mark.skipif(os.geteuid() != 0, reason="only root runs the code under test as another user")
def test_as_root_an_arm_runs_in_a_network_of_its_own_that_has_only_the_loopback(tmp_path):
    arm = Arm("candidate", "fake", TARGETS / "fake" / "code", tmp_path / "work")
    try:
        assert arm.request({"op": "load"}, 60) is not None, arm.log_tail()
        assert os.readlink(f"/proc/{arm.process.pid}/ns/net") != os.readlink("/proc/self/ns/net")
        environ = Path(f"/proc/{arm.process.pid}/environ").read_bytes().split(b"\0")
        assert b"USER=arm" in environ and b"LOGNAME=arm" in environ  # a user with no account has its name there
    finally:
        arm.stop()
    probe = ("import socket; server = socket.create_server(('127.0.0.1', 0)); "
             "socket.create_connection(server.getsockname()); print(socket.if_nameindex())")
    done = subprocess.run(offline([sys.executable, "-c", probe]), capture_output=True, text=True, user=UNPRIVILEGED,
                          group=UNPRIVILEGED, extra_groups=[])
    assert done.stdout.strip() == "[(1, 'lo')]", done.stderr


@pytest.mark.skipif(os.geteuid() != 0, reason="only root runs the code under test as another user")
def test_where_the_machine_allows_no_network_of_its_own_an_arm_runs_with_the_network_and_a_warning(tmp_path,
                                                                                                   monkeypatch):
    fake = tmp_path / "bin" / "unshare"
    fake.parent.mkdir()
    fake.write_text("#!/bin/sh\necho 'unshare: unshare failed: Operation not permitted' >&2\nexit 1\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake.parent}:{os.environ['PATH']}")
    arm_module.isolated.cache_clear()
    try:
        assert not arm_module.isolated() and "keeps the network" in arm_module.isolation_warning()
        arm = Arm("candidate", "fake", TARGETS / "fake" / "code", tmp_path / "work")
        try:
            assert arm.request({"op": "load"}, 60) is not None, arm.log_tail()
            assert os.readlink(f"/proc/{arm.process.pid}/ns/net") == os.readlink("/proc/self/ns/net")
        finally:
            arm.stop()
    finally:
        arm_module.isolated.cache_clear()


def test_a_stopped_arm_leaves_no_file_open(tmp_path):
    opened = set(os.listdir("/proc/self/fd"))
    arm = Arm("candidate", "fake", TARGETS / "fake" / "code", tmp_path / "work")
    try:
        assert arm.request({"op": "load"}, 60) is not None, arm.log_tail()
    finally:
        arm.stop()
        arm.stop()  # a request that failed already stopped it
    assert not set(os.listdir("/proc/self/fd")) - opened
    # a request to an arm that was stopped on purpose is not a crash of the worker
    assert arm.request({"op": "load"}, 60) is None and arm.status == "ok", arm.status


def test_a_harness_that_does_not_run_as_root_warns_that_the_code_under_test_runs_as_its_user(monkeypatch):
    monkeypatch.setattr(arm_module.os, "geteuid", lambda: 1000)
    assert "does not run as root" in arm_module.isolation_warning()


def test_a_local_script_gets_its_files_beside_it_and_the_machines_weights(tmp_path):
    runner = LocalRunner("store")
    runner.weights = tmp_path / "weights"
    script = "import sys, pathlib; print(sys.argv[1:], pathlib.Path(sys.argv[2]).read_text())"
    printed = runner.python(script, {"pkg/a.txt": "x"}, "{weights}/model", "{job}/pkg/a.txt")
    assert printed.startswith(f"['{tmp_path / 'weights' / 'model'}', '") and printed.endswith("/pkg/a.txt'] x\n")
    with pytest.raises(RuntimeError, match="ValueError"):
        runner.python("raise ValueError", {})
