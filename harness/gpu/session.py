"""A warm session: one process that runs the agent's scripts one after another, so that what one script set up stays
for the next: the imported libraries, the CUDA setup, the kernels compiled in the process and whatever the scripts
hold. The agent's code is imported again for each script: before a script starts, every module imported from its
code folder, from the best's or from a folder under ``--runs`` is dropped.

``harness.gpu.warm`` starts it and sends one JSON line per script on the ``--requests`` FIFO; it answers each with one
JSON line on the ``--replies`` FIFO. A request:

  code       the copy of the workspace: the working folder of the script
  script     the path of the script in that folder
  arguments  its arguments
  stdout     the file that takes what it prints, and ``stderr`` the file of its errors
  variables  the variables of this script, such as ``SCRATCH_OUT``; an empty value removes the variable

The answer has its ``exit_code``, ``dropped``: the held values that the script changed in place, which were dropped
(``harness.gpu.held``), and ``healthy``: false when the process can run no more GPU work, after which the session
must end.
"""

import argparse
import gc
import importlib
import json
import os
import runpy
import sys
import traceback
from pathlib import Path

from harness.adapter import Target, load_target
from harness.errors import HarnessError, entry
from harness.gpu import held
from harness.gpu.arm import tool_env


def drop_modules(folders: list[str]) -> None:
    """Drops every module imported from ``folders`` or a folder under them, so that the next import of its name
    imports it again. What holds the module keeps it. The harness and the adapters stay."""
    roots = tuple(folder.rstrip(os.sep) + os.sep for folder in folders)
    for name, module in list(sys.modules.items()):
        if name.partition(".")[0] in ("harness", "targets"):
            continue
        file = getattr(module, "__file__", None)
        if any(str(path).startswith(roots) for path in ([file] if file else list(getattr(module, "__path__", None) or []))):
            del sys.modules[name]
    importlib.invalidate_caches()


def exit_code(code) -> int:
    """The exit code of a process that ends with ``sys.exit(code)``."""
    if code is None or isinstance(code, int):
        return code or 0
    print(code, file=sys.stderr)
    return 1


def execute(script: Path, stdout: str, stderr: str) -> int:
    """Runs ``script`` as ``python script`` would, with what it prints going to the files ``stdout`` and ``stderr``."""
    sys.stdout.flush(), sys.stderr.flush()
    saved = os.dup(1), os.dup(2)
    with open(stdout, "wb") as printed, open(stderr, "wb") as errors:
        os.dup2(printed.fileno(), 1), os.dup2(errors.fileno(), 2)
        try:
            runpy.run_path(str(script), run_name="__main__")
            code = 0
        except SystemExit as stop:
            code = exit_code(stop.code)
        except HarnessError as error:
            code = exit_code(str(error))
        except BaseException:
            traceback.print_exc()
            code = 1
        finally:
            sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
            sys.stdout.flush(), sys.stderr.flush()
            os.dup2(saved[0], 1), os.dup2(saved[1], 2)
            os.close(saved[0]), os.close(saved[1])
    return code


def healthy() -> bool:
    """Whether the process can still run GPU work: a CUDA error, such as an illegal memory access, stays."""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_initialized():
        return True
    try:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    except Exception:
        traceback.print_exc()
        return False
    return True


class Session:
    def __init__(self, target: Target, runs: Path):
        self.target, self.runs = target, str(runs.resolve())
        self.path = sys.path[1:]  # the import path without the working folder of the process
        self.given: set[str] = set()

    def run(self, request: dict) -> dict:
        code = Path(request["code"])
        drop_modules([self.runs, str(code), *filter(None, [request["variables"].get("BEST_CODE")])])
        script = code / request["script"]
        sys.path[:] = [str(script.parent), *map(str, self.target.import_paths(code)), *self.path]
        for name, value in request["variables"].items():
            if value:
                os.environ[name] = value
            else:
                os.environ.pop(name, None)
        os.chdir(code)
        sys.argv = [str(script), *request["arguments"]]
        ended = execute(script, request["stdout"], request["stderr"])
        gc.collect()
        return {"exit_code": ended, "dropped": held.changed(), "healthy": healthy()}


@entry
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", required=True)
    parser.add_argument("--option", default="")
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--requests", required=True)
    parser.add_argument("--replies", required=True)
    args = parser.parse_args()
    os.environ |= tool_env(Path(os.environ["HOME"]))  # the tools of this Python, before a library reads them
    # Triton keeps the timings of triton.autotune in its cache, keyed by the source of the kernel, so a script tunes
    # again only a kernel whose source changed.
    os.environ.setdefault("TRITON_CACHE_AUTOTUNING", "1")
    held.install()
    session = Session(load_target(args.target, args.option), args.runs)
    with open(args.requests) as requests, open(args.replies, "w") as replies:
        for line in requests:
            replies.write(json.dumps(session.run(json.loads(line))) + "\n")
            replies.flush()


if __name__ == "__main__":
    main()
