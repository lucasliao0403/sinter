"""Where the campaign loop and the agent run. ``sinter campaign --host <name>`` picks one.

  laptop      this machine
  modal-cpu   one Modal CPU sandbox, which the command starts and then leaves

The CPU sandbox runs the image of the target's GPU box, without the GPU. On every host an evaluation runs where the
runner puts it: on the host itself, or with ``--modal`` in a fresh Modal GPU sandbox. The CPU sandbox has no GPU, so
there a target with a GPU runtime runs on Modal. A new host is one more ``Host`` in ``HOSTS``.

In the CPU sandbox the harness runs as root and holds the keys. The agent runs as the user ``agent``, which owns only
its workspace. ``harness/agent.py`` makes that separation.
"""

import os
import re
import shlex
import tomllib
from dataclasses import dataclass
from typing import Callable

from harness import runtime
from harness.config import AWS_KEYS, MODAL_APP, MODAL_PREFIX, ROOT, modal_name
from harness.gpu.arm import CUDA_BIN
from harness.runners import modal_app, tar_bytes

CLAUDE_CODE = "2.1.310"  # the flags in harness/backends/claude.py are those of this version
LOGIN_SECRET = "claude-code"  # the Modal secret that holds CLAUDE_CODE_OAUTH_TOKEN
AGENT_USER = "agent"
MAX_SANDBOX_S = 24 * 3600  # Modal ends a sandbox after this long
# What the harness in the sandbox needs from this machine's environment: the store's keys, the Modal token and prefix.
# The store itself comes as --store.
PASSED = (*AWS_KEYS, "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", MODAL_PREFIX)
UPLOADED = ("harness", "targets", "knowledge")
VENV = "/opt/harness-python"  # the harness's own Python; plain `python` is the one of the image
PATH = f"{CUDA_BIN}:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"  # with the CUDA tools of the image


def sandbox_name(campaign_id: str) -> str:
    return f"campaign-{campaign_id}"


def harness_packages() -> list[str]:
    """The packages of pyproject.toml, with Modal pinned to the version on this machine."""
    import modal

    packages = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"]
    return [f"modal=={modal.__version__}" if re.match(r"[\w.-]+", package)[0] == "modal" else package
            for package in packages]


def image(target: str):
    """The image of the target's GPU box, without the GPU, so that the agent can read and run its packages; a plain
    Python for a target with no GPU box. On top: a Python of the harness's own, with its packages, so that they
    change no package of the target; git, Node and Claude Code; and the user of the agent."""
    import modal

    packages = harness_packages()
    base = runtime.gpu_image(target) if runtime.exists(target) else \
        modal.Image.debian_slim(python_version="3.12")
    return (base.apt_install("git", "nodejs", "npm", "bubblewrap", "socat", "ripgrep")
            .run_commands(f"python -m venv {VENV}", f"{VENV}/bin/pip install --no-cache-dir {shlex.join(packages)}",
                          f"npm install -g @anthropic-ai/claude-code@{CLAUDE_CODE}",
                          f"useradd --create-home {AGENT_USER}"))


def modal_cpu(campaign_id: str, arguments: list[str], hours: float, target: str) -> str:
    """Starts the sandbox that continues the campaign from the store. Returns the id of the sandbox.

    ``arguments`` are added to ``sinter campaign --resume <id>`` in the sandbox.
    """
    import modal

    line = shlex.join([f"{VENV}/bin/python", "-m", "harness.cli", "campaign", "--resume", campaign_id, *arguments])
    # The harness folder is closed to the agent's user, and the group "nogroup" can read it. For a target with no GPU
    # runtime, the code under test runs in this sandbox as user 65532, from a copy of the harness (LocalRunner.stage).
    steps = ["mkdir -m 750 /harness", "chgrp nogroup /harness", "until [ -f /ready ]; do sleep 0.5; done",
             "tar -xf /harness.tar -C /harness",
             "rm /harness.tar", "cd /harness", f"{line} 2>&1"]
    keys = {key: os.environ[key] for key in PASSED if key in os.environ}
    sandbox = modal.Sandbox.create(
        "bash", "-c", " && ".join(steps), app=modal_app(),
        name=sandbox_name(campaign_id), image=image(target), cpu=2, memory=4096,
        runtime="vm",  # in the default runtime, the shell sandbox of Claude Code cannot cut off its network
        timeout=int(min(MAX_SANDBOX_S, hours * 3600 + 1800)),
        secrets=[modal.Secret.from_dict(keys), modal.Secret.from_name(modal_name(LOGIN_SECRET))],
        env={"HARNESS_CAMPAIGNS": "/campaigns", "HARNESS_AGENT_USER": AGENT_USER, "PATH": PATH})
    keep = lambda path: path.relative_to(ROOT).parts[0] in UPLOADED
    sandbox.filesystem.write_bytes(tar_bytes(ROOT, keep), "/harness.tar")
    sandbox.filesystem.write_text("", "/ready")
    return sandbox.object_id


def find(campaign_id: str):
    """The sandbox of a campaign, or None when the campaign never had one."""
    import modal

    try:
        return modal.Sandbox.from_name(modal_name(MODAL_APP), sandbox_name(campaign_id), include_terminated=True)
    except modal.exception.NotFoundError:
        return None


def stop(campaign_id: str) -> bool:
    """Ends the sandbox of a campaign. False when no sandbox is running."""
    sandbox = find(campaign_id)
    if sandbox is None or sandbox.poll() is not None:
        return False
    sandbox.terminate(wait=True)  # a new sandbox of this campaign can start only when this one has ended
    return True


@dataclass(frozen=True)
class Host:
    """A place where the campaign loop and the agent run, by the name that the command line and the state use.

    ``start`` starts the Modal sandbox that continues a campaign from the store, as ``modal_cpu`` does; None for this
    machine, where the command itself is the loop. ``without_gpu``: the host runs the image of the target's GPU box
    without the GPU, so that a target with a GPU runtime runs its GPU runs on Modal."""

    name: str
    start: Callable[[str, list[str], float, str], str] | None = None
    without_gpu: bool = False

    @property
    def sandbox(self) -> bool:
        """Whether the loop runs in a Modal sandbox, which ``find`` finds and ``stop`` ends. Its clock is UTC."""
        return self.start is not None


HOSTS = {host.name: host for host in (Host("laptop"), Host("modal-cpu", modal_cpu, without_gpu=True))}


def of(state: dict) -> Host:
    """The host of a campaign. A state with no host is of this machine."""
    return HOSTS[state.get("host", "laptop")]
