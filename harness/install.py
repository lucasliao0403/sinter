"""Installs what a GPU run of a target needs on this machine, from the target's ``runtime.json``: the list that the
Modal image is built from too (``harness.runners.gpu_image``).

The GPU Python is a virtual environment of the runtime's Python version in the machine's folder
(``harness.machine.python_env``), with the pinned packages and the kernel tools next to them. The CUDA toolkit of the
pip wheels is its ``cuda`` folder, which ``harness.gpu.arm.tool_env`` puts on the path. The system packages and the
commands of the kernel tools change the machine itself, so they run only as root, and a failure of one is a warning:
the harness runs without them, and only the agent's tools miss them. They are for this machine's system, which
``/etc/os-release`` names (``distro``).
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

from harness import machine
from harness.adapter import TARGETS, load_target
from harness.errors import HarnessError
from harness.runners import DOWNLOAD, for_distro, tool_commands

READY = ".ready"  # written last, when the GPU Python is complete


def runtime_file(target: str) -> Path:
    return TARGETS / target / "runtime.json"


def env_folder(target: str) -> Path:
    return machine.python_env(target, runtime_file(target).read_bytes())


def gpu_python(target: str) -> Path | None:
    """The Python of the GPU runs of a target, once ``install`` has made it. None before."""
    folder = env_folder(target)
    return folder / "bin" / "python" if (folder / READY).exists() else None


def uv() -> str:
    try:
        from uv import find_uv_bin

        return find_uv_bin()
    except (ImportError, FileNotFoundError):
        if found := shutil.which("uv"):
            return found
        raise HarnessError("The setup needs uv: pip install uv")


def python_commands(settings: dict, folder: Path) -> list[str]:
    """The commands that make the GPU Python in ``folder``. They run with its ``bin`` first on the path. The
    interpreter goes to the machine's folder too, where the user of the code under test reads it."""
    interpreters = machine.data() / "python" / "interpreters"
    index = f" --extra-index-url {settings['extra_index_url']}" if settings.get("extra_index_url") else ""
    made = [f"UV_PYTHON_INSTALL_DIR={interpreters} {uv()} venv --seed --managed-python --python {settings['python']} {folder}",
            "pip install --no-cache-dir" + index + " " + " ".join(f"'{package}'" for package in settings["pip"])]
    if tools := settings.get("kernel_tools"):
        made += tool_commands(tools | {"commands": []}, str(folder), str(folder / "cuda"))
    return made


def distro(release: Path = Path("/etc/os-release")) -> str:
    """This machine's system as NVIDIA's package repositories name it: its ID and its version without dots, such as
    debian12, ubuntu2204 or ubuntu2404."""
    fields = dict(line.split("=", 1) for line in release.read_text().splitlines() if "=" in line)
    return "".join(fields.get(key, "").strip().strip('"').replace(".", "") for key in ("ID", "VERSION_ID"))


def system_commands(settings: dict) -> list[str]:
    """The system packages and the commands of the kernel tools, for this machine's system."""
    tools = settings.get("kernel_tools") or {}
    apt = [f"apt-get update && apt-get install -y --no-install-recommends {' '.join(tools['apt'])}"] if tools.get("apt") else []
    return apt + for_distro(tools.get("commands", []), distro())


def shell(command: str, folder: Path) -> int:
    print(f"$ {command}", flush=True)
    path = f"{folder / 'bin'}{os.pathsep}{os.environ.get('PATH', os.defpath)}"
    return subprocess.run(["bash", "-c", command], env=os.environ | {"PATH": path, "VIRTUAL_ENV": str(folder)}).returncode


def install(target: str) -> Path:
    """Makes the GPU Python of a target, when it is not there yet, and returns it."""
    if not runtime_file(target).exists():
        raise HarnessError(f"{target} has no runtime.json: it runs with the harness's own Python and needs no setup.")
    if found := gpu_python(target):
        print(f"The GPU Python of {target} is there: {found}")
        return found
    settings, folder = json.loads(runtime_file(target).read_text()), env_folder(target)
    shutil.rmtree(folder, ignore_errors=True)  # what an install that stopped left behind
    folder.parent.mkdir(parents=True, exist_ok=True)
    for command in python_commands(settings, folder):
        if shell(command, folder):
            raise HarnessError(f"The setup failed at: {command}")
    if os.geteuid() == 0:
        missed = [command for command in system_commands(settings) if shell(command, folder)]
    else:
        missed = system_commands(settings)
        print("Not root: the system packages and the commands of the kernel tools are left out.")
    for command in missed:
        print(f"WARNING: not done: {command}")
    folder.mkdir(exist_ok=True)
    (folder / READY).write_text("")
    print(f"The GPU Python of {target}: {folder / 'bin' / 'python'}")
    return folder / "bin" / "python"


def weights(target: str, option: str = "") -> Path:
    """Downloads the weight files of a target to the machine's weights folder with its GPU Python, as
    ``harness.runners.ModalRunner.download_weights`` does to the Modal volume. Files that are there already are not
    downloaded again."""
    python = gpu_python(target) or install(target)
    spec = load_target(target, option).weights(json.loads(runtime_file(target).read_text())["weights"])
    folder = machine.weights_dir() / spec["folder"]
    folder.mkdir(parents=True, exist_ok=True)
    done = subprocess.run([str(python), "-c", DOWNLOAD, spec["repo"], json.dumps(spec["files"]), str(folder),
                           spec.get("revision", "")])
    if done.returncode:
        raise HarnessError(f"The download of the weights of {target} failed.")
    return folder
