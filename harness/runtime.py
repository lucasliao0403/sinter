"""The GPU runtime of a target, ``targets/<target>/runtime.json``: its GPU, its Python version and pinned packages,
its kernel tools and its weight files. The Modal image of the GPU box is built from it (``gpu_image``), and so is
the GPU Python of a machine (``harness.install``).
"""

import json
import shlex
from pathlib import Path

from harness.adapter import TARGETS

FILE = "runtime.json"

# Downloads the weight files: the repository, the file patterns as JSON, the folder, and the revision or "".
DOWNLOAD = ("from huggingface_hub import snapshot_download; import sys, json; "
            "print(snapshot_download(sys.argv[1], allow_patterns=json.loads(sys.argv[2]), local_dir=sys.argv[3], "
            "revision=sys.argv[4] or None))")


def path(target: str) -> Path:
    return TARGETS / target / FILE


def exists(target: str) -> bool:
    """Whether the target has a GPU runtime. A target without one runs on the CPU, in the harness's own Python."""
    return path(target).exists()


def read(target: str) -> dict:
    return json.loads(path(target).read_text())


# Fails the image build when installing the kernel tools changed the version of any package that was there before.
SAME_PACKAGES = ("import sys; before, after = (set(open(name).read().split()) for name in sys.argv[1:]); "
                 "sys.exit(f'the kernel tools changed {sorted(before - after)}' if before - after else 0)")


DISTRO = "debian12"  # the system of the Modal image (debian_slim), as NVIDIA's package repositories name it


def for_distro(commands: list[str], distro: str) -> list[str]:
    """The commands of the kernel tools for one system: ``{distro}`` becomes its name in NVIDIA's package
    repositories, such as debian12 or ubuntu2204."""
    return [command.replace("{distro}", distro) for command in commands]


def tool_commands(tools: dict, folder: str = "/opt", cuda_home: str = "/usr/local/cuda",
                  distro: str = DISTRO) -> list[str]:
    """The commands that install the kernel tools of a runtime next to its pinned packages, with the lists of
    packages in ``folder``.

    Every package that is installed already is a constraint, so pip installs only packages that are new. The CUDA
    toolkit of the pip wheels (``nvidia/<cuda>``, for example ``nvidia/cu13``) becomes ``cuda_home``, where
    ``torch.utils.cpp_extension`` looks for ``nvcc`` and the headers, and ``libcudart.so`` links to the CUDA runtime
    that it holds, of any major version. The runtime's own ``commands`` run last, for tools that pip does not have,
    for the system ``distro`` (``for_distro``).
    """
    packages = " ".join(shlex.quote(package) for package in tools["pip"])
    cuda = f"$(python -c 'import nvidia, os; print(os.path.join(nvidia.__path__[0], \"{tools['cuda']}\"))')"
    pinned, made = shlex.quote(f"{folder}/pinned.txt"), shlex.quote(f"{folder}/tools.txt")
    home = shlex.quote(cuda_home)
    return [f"pip freeze --all > {pinned}",
            f"pip install --no-cache-dir -c {pinned} {packages}",
            f"pip freeze --all > {made}",
            f"python -c {shlex.quote(SAME_PACKAGES)} {pinned} {made}",
            f"ln -s {cuda} {home}",
            f"ln -s lib {home}/lib64 && "
            f"ln -s \"$(cd {home}/lib && ls libcudart.so.* | head -1)\" {home}/lib/libcudart.so",
            *for_distro(tools.get("commands", []), distro)]


def gpu_image(target: str):
    """The image of the GPU box of a target: its pinned packages, and its kernel tools in layers on top."""
    import modal

    settings = read(target)
    image = modal.Image.debian_slim(python_version=settings["python"]).pip_install(
        *settings["pip"], extra_index_url=settings.get("extra_index_url"))
    if tools := settings.get("kernel_tools"):  # layers on top, so the layer of the pinned packages stays as it is
        image = image.apt_install(*tools["apt"]).run_commands(*tool_commands(tools))
    return image
