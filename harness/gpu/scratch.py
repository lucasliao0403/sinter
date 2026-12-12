"""Runs one Python script of the agent on the GPU box and returns what it printed. It is no evaluation: no model
load by the harness, no case, no comparison.

The script runs under the same rules as the code under test in an arm (``harness.gpu.arm``): without the harness's
secrets, and as root as an unprivileged user of its own (``harness.gpu.processes``), whose processes all end with the
script, in a network that has only the loopback where the machine allows one (``offline``). Its working folder is
a copy of the workspace, and the import paths of the target's code (``Target.import_paths``) and the harness are
importable. Its whole output comes back, up to ``LOG_BYTES`` of each stream, and so do the files that it writes to
``$SCRATCH_OUT``, within limits. ``$WEIGHTS_DIR`` names the weights, where the box has them.

The request is a JSON file:

  target     the target, for its import paths
  code       the folder of the copy of the workspace
  best       optional: the folder of the code of the current best, for ``$BEST_CODE``
  gpu        optional: the GPU type of the campaign, whose limits a script checks against
  option     optional: the options of the target in the campaign
  workload   optional: the workload of the campaign, whose practice cases a script reads
  practice   optional: a folder that holds the stored originals of the practice cases only (``harness.practice``)
  originals  the store prefix of those originals in that folder
  script     the path of the script in that folder
  arguments  the script's arguments
  seconds    the time limit of the script
  home       optional: a home folder to use, so that compile caches last between runs
  kept       optional: a folder that lasts between runs, whose ``code`` and ``best`` take a copy of ``code`` and
             ``best``, which the script runs from: a file whose bytes did not change keeps its time, so that a kernel
             tool builds again only what changed (``harness.gpu.place``)
"""

import base64
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from harness.adapter import load_target
from harness.errors import entry
from harness.gpu.arm import HARNESS_ROOT, SECRET_PREFIXES, isolated, machine_root, offline, tool_env
from harness.gpu.place import latest, sync
from harness.gpu.processes import SCRATCH_NAME, SCRATCH_USER, end_running

STDOUT_CHARS = 8000  # the tail of stdout that comes back
STDERR_CHARS = 4000
LOG_BYTES = 4 << 20  # the end of each stream that comes back whole
FILES = 20  # files from $SCRATCH_OUT that come back
FILE_BYTES = 1 << 20  # in all


def tail(path: Path, chars: int) -> str:
    text = path.read_bytes()[-4 * chars:].decode(errors="replace")
    return text[-chars:]


def returned_files(out: Path) -> tuple[dict[str, str], list[str]]:
    """The files of ``out`` that fit in the limits, as base64, and the names of those that do not."""
    files, left, skipped = {}, FILE_BYTES, []
    for path in sorted(item for item in out.rglob("*") if item.is_file() and not item.is_symlink()):
        name, size = str(path.relative_to(out)), path.stat().st_size
        if len(files) < FILES and size <= left:
            files[name], left = base64.b64encode(path.read_bytes()).decode(), left - size
        else:
            skipped.append(name)
    return files, skipped


NAMED = {"SCRATCH_TARGET": "target", "SCRATCH_OPTION": "option", "SCRATCH_WORKLOAD": "workload", "SCRATCH_GPU": "gpu",
         "BEST_CODE": "best", "PRACTICE_STORE": "practice", "PRACTICE_ORIGINALS": "originals"}


def environment(request: dict, paths: list[str], home: Path, out: Path) -> dict[str, str]:
    """The variables of a script: those of this process without the secrets, and those that name what it has. As
    root, ``USER`` and ``LOGNAME`` name ``SCRATCH_USER``, which has no account, for the libraries that look up the
    user's name, such as ``getpass.getuser()``."""
    env = {key: value for key, value in os.environ.items() if not key.startswith(SECRET_PREFIXES)}
    env |= {"USER": SCRATCH_NAME, "LOGNAME": SCRATCH_NAME} if machine_root() else {}
    env |= {"PYTHONPATH": os.pathsep.join(paths), "HOME": str(home), "TMPDIR": str(home),
            "SCRATCH_OUT": str(out), "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    return env | {variable: request[field] for variable, field in NAMED.items() if request.get(field)}


def collect(exit_code: int, timed_out: bool, seconds: float, stdout: Path, stderr: Path, out: Path) -> dict:
    """The result of a script from what it printed to ``stdout`` and ``stderr`` and the files it wrote to ``out``."""
    files, skipped = returned_files(out)
    return {"exit_code": exit_code, "timed_out": timed_out, "seconds": seconds,
            "stdout": tail(stdout, STDOUT_CHARS), "stderr": tail(stderr, STDERR_CHARS),
            "stdout_bytes": stdout.stat().st_size, "stderr_bytes": stderr.stat().st_size,
            "files": files, "skipped_files": skipped,
            "logs": {name: base64.b64encode(path.read_bytes()[-LOG_BYTES:]).decode()
                     for name, path in (("stdout", stdout), ("stderr", stderr))}}


def own(folder: Path, user: int) -> None:
    """Makes ``user`` the owner of ``folder`` and, when it was not, of everything in it."""
    if folder.stat().st_uid != user:
        for path in [folder, *folder.rglob("*")]:
            os.chown(path, user, user, follow_symlinks=False)


def kept(request: dict, home: Path) -> dict:
    """``code`` and ``best`` of the request, copied to their fixed folders in ``kept`` (``harness.gpu.place``)."""
    folder = Path(request["kept"])
    folder.mkdir(parents=True, exist_ok=True)
    folder.chmod(0o755)  # the user of the scripts reads the code
    after = latest(home)
    return {name: str(sync(Path(request[name]), folder / name, after)) for name in ("code", "best") if request.get(name)}


def run(request: dict) -> dict:
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        work.chmod(0o755)
        out, home = work / "out", Path(request.get("home") or work / "home")
        for folder in (out, home):
            folder.mkdir(exist_ok=True)
        request = request | (kept(request, home) if request.get("kept") else {})
        code = Path(request["code"])
        paths = [str(path) for path in load_target(request["target"]).import_paths(code)] + [str(HARNESS_ROOT)]
        env = environment(request, paths, home, out) | tool_env(home)
        command, identity = [sys.executable, str(code / request["script"]), *request["arguments"]], {}
        if machine_root():  # as root, the script runs as a user that cannot read the harness's files
            for folder in (out, home):
                own(folder, SCRATCH_USER)
            identity = {"user": SCRATCH_USER, "group": SCRATCH_USER, "extra_groups": []}
            if isolated():  # and cannot reach the network
                command = offline(command)
        stdout, stderr = work / "stdout", work / "stderr"
        start, timed_out = time.monotonic(), False
        with stdout.open("wb") as printed, stderr.open("wb") as errors:
            process = subprocess.Popen(command, cwd=code, env=env, stdin=subprocess.DEVNULL, stdout=printed,
                                       stderr=errors, start_new_session=True, **identity)
            try:
                exit_code = process.wait(timeout=request["seconds"])
            except subprocess.TimeoutExpired:
                timed_out = True
            # The script's own children end with it, also those that left its process group.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            if identity:
                end_running(SCRATCH_USER)
            exit_code = process.wait()
        result = collect(exit_code, timed_out, time.monotonic() - start, stdout, stderr, out)
        if not request.get("home"):
            shutil.rmtree(home, ignore_errors=True)
    return result


@entry
def main() -> None:
    """Prints the result as the last line, for a runner that reads it from the box."""
    print(json.dumps(run(json.loads(Path(sys.argv[1]).read_text()))))


if __name__ == "__main__":
    main()
