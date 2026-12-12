"""What every backend of the coding agent shares: the harness's commands in the workspace, the hosts that its shell
may reach, and the user that it runs as. ``harness.backends`` holds the backends.

When the harness runs as root and ``HARNESS_AGENT_USER`` names a user, the session runs as that user; with no such
user, a harness started with sudo runs it as the user that ran sudo, whose Claude Code login it uses. The user owns
only the workspace, so it cannot write the harness's files and cannot read the environment of the harness, which
holds the keys.
"""

import os
import pwd
import shutil
import subprocess
from collections.abc import Iterable
from pathlib import Path

from harness.workspace import PRIVATE

# The hosts that a shell command can reach: code, packages, papers and documentation. Claude Code has no setting
# that opens every host to the sandbox.
SHELL_DOMAINS = ["github.com", "*.github.com", "*.githubusercontent.com", "pypi.org", "files.pythonhosted.org",
                 "pytorch.org", "*.pytorch.org", "huggingface.co", "*.huggingface.co", "*.nvidia.com", "arxiv.org"]
# The only variables of the user's shell that a session gets, with those that its backend names. Any other variable
# can hold a key.
KEPT = ("PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "TERM", "TMPDIR", "TZ",
        "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "https_proxy", "http_proxy", "no_proxy",
        "NODE_EXTRA_CA_CERTS", "SSL_CERT_FILE")
USER_ENV = "HARNESS_AGENT_USER"


def install_commands(workspace: Path, commands: Iterable[str]) -> None:
    """Puts the harness's commands, named by ``commands``, in the workspace."""
    home = workspace / PRIVATE
    shutil.rmtree(home / "bin", ignore_errors=True)  # a campaign that continues in its folder drops old commands
    for folder in ("bin", "requests", "answers"):
        (home / folder).mkdir(parents=True, exist_ok=True)
    for command in commands:
        shutil.copy(Path(__file__).parent / "client.py", home / "bin" / command)
        (home / "bin" / command).chmod(0o755)
    # Claude Code removes GIT_CONFIG_GLOBAL from a shell command's environment, and the sandbox cannot read the
    # settings in the home folder. So the agent gets a git that reads none of them.
    (home / "bin" / "git").write_text('#!/bin/sh\nGIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 exec git "$@"\n')
    (home / "bin" / "git").chmod(0o755)
    # The module that a scratch script imports, to read: the agent's machine does not have the harness.
    shutil.copy(Path(__file__).parent / "gpu" / "bench.py", home / "bench.py")


def other_user() -> pwd.struct_passwd | None:
    """The user that the session runs as, when that is not the user of the harness."""
    name = os.environ.get(USER_ENV) or os.environ.get("SUDO_USER")
    return pwd.getpwnam(name) if name and name != "root" and os.geteuid() == 0 else None


def give(workspace: Path) -> None:
    """Makes the session's user the owner of every file in the workspace, after the harness has written there."""
    if user := other_user():
        subprocess.run(["chown", "-R", f"{user.pw_uid}:{user.pw_gid}", str(workspace)], check=True)


def environment(kept: tuple[str, ...] = ()) -> dict:
    """The variables of a session: those of ``KEPT`` and ``kept`` in the user's shell, the session's user, and a git
    that reads no settings."""
    env = {key: value for key, value in os.environ.items() if key in KEPT or key in kept or key.startswith("LC_")}
    if user := other_user():  # Claude Code's own installer puts it in ~/.local/bin, which sudo leaves off the path
        env |= {"HOME": user.pw_dir, "USER": user.pw_name, "LOGNAME": user.pw_name,
                "PATH": os.pathsep.join([f"{user.pw_dir}/.local/bin", env.get("PATH", os.defpath)])}
    # The sandbox cannot read the user's git settings, so git is told to use none.
    return env | {"GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1"}


def launch(line: list[str], workspace: Path, env: dict, log: Path, append: bool = False) -> subprocess.Popen:
    """Runs the command ``line`` of a session in the workspace, as the session's user. Its output goes to the
    transcript of ``log``, and with ``append`` adds to it."""
    give(workspace)
    user = other_user()
    identity = {"user": user.pw_uid, "group": user.pw_gid, "extra_groups": []} if user else {}
    return subprocess.Popen(line, cwd=workspace, env=env, stdin=subprocess.DEVNULL,
                            stdout=transcript(log).open("a" if append else "w"), stderr=subprocess.STDOUT, **identity)


def transcript(log: Path) -> Path:
    """The file that holds the whole stream of the sessions whose results ``log`` holds."""
    return log.with_suffix(".transcript.jsonl")
