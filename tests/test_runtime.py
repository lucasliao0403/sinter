import json
import subprocess

import pytest

from harness.adapter import TARGETS
from harness.runtime import tool_commands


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
