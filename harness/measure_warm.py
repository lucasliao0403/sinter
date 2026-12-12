"""Times the warm session on a GPU machine, for the check in ``docs/aws.md``: a trial that checks one block of the
model, a trial that checks one step, the same step in a cold process, and a session set aside and started again.

  sudo .venv/bin/python -m harness.measure_warm --target flux3_klein --block <module> [--trials 5]

It runs scripts as a campaign does (``LocalRunner.scratch``) on the starting code, against the stored originals of
the machine's GPU type, which ``sinter originals`` makes. It prints one JSON line per trial, then the median of each
kind of trial. It stores nothing.

- ``block``: loads the code in the warm session and runs one module (``--block``, a name as ``--list`` prints it;
  by default the first module of the longest ``ModuleList``) on the inputs it had in one step of the first trial,
  which the session keeps. It compares the output with that of the first trial and times it.
- ``step``: loads the code in the warm session and runs one single step from the original's stored state, compares
  it with the original's next state and times it.
- ``cold step``: the step trial in a process of its own, as ``scratch --cold`` runs.
- ``aside``: sets the session aside as a test does; ``after aside`` is the step trial after it.
- ``crash``: a script that ends the session's process; ``after crash`` is the step trial after it.
"""

import argparse
import base64
import json
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

from harness import machine
from harness.adapter import starting_code
from harness.errors import ERROR_TAIL, entry
from harness.evaluation import base_job
from harness.gpu import snapshot
from harness.config import store_uri
from harness.records import new_id
from harness.runners import LocalRunner

STEP = '''import json, time
import numpy as np
from harness.gpu import bench

began = time.perf_counter()
code = bench.load()
loaded = time.perf_counter()
case, target = bench.cases()[0], code.target
index = target.steps(case) // 2
given, wanted = bench.state(case, index), bench.state(case, index + 1)
times = []
for _ in range(3):
    target.sync()
    start = time.perf_counter()
    made = target.step(case, given, index)
    target.sync()
    times.append(time.perf_counter() - start)
rms = lambda x: float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
print(json.dumps({"load": loaded - began, "first": times[0], "seconds": min(times[1:]),
                  "error": rms(made - wanted) / rms(wanted - given)}))
'''

BLOCK = '''import json, statistics, sys, time
from harness.gpu import bench

try:
    import torch
except ImportError:
    print(json.dumps({"skipped": "no torch"}))
    sys.exit()


def modules(target):
    """Every torch module that the adapter holds, by its path from the adapter."""
    tops, seen = {}, set()

    def walk(item, path, depth):
        if id(item) in seen or depth > 4 or isinstance(item, type(torch)):
            return
        seen.add(id(item))
        if isinstance(item, torch.nn.Module):
            tops[path] = item
            return
        items = item.items() if isinstance(item, dict) else vars(item).items() if hasattr(item, "__dict__") else ()
        for key, value in items:
            walk(value, f"{path}.{key}" if path else str(key), depth + 1)

    walk(target, "", 0)
    return {f"{top}.{name}" if name else top: module for top, root in tops.items()
            for name, module in root.named_modules()}


def clone(value):
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, (list, tuple)):
        return type(value)(clone(item) for item in value)
    if isinstance(value, dict):
        return {key: clone(item) for key, item in value.items()}
    return value


def first_tensor(value):
    return value if isinstance(value, torch.Tensor) else next(first_tensor(item) for item in value)


began = time.perf_counter()
code = bench.load()
loaded = time.perf_counter()
found = modules(code.target)
if sys.argv[1:] == ["--list"]:
    for name, module in found.items():
        print(name, type(module).__name__, len(module) if isinstance(module, torch.nn.ModuleList) else "")
    sys.exit()
name = sys.argv[1] if sys.argv[1:] else max((len(module), name) for name, module in found.items()
                                             if isinstance(module, torch.nn.ModuleList))[1] + ".0"
block = found[name]


def record():
    seen = {}

    def hook(module, args, kwargs, output):
        if not seen:
            seen.update(args=clone(args), kwargs=clone(kwargs), output=clone(output))

    handle = block.register_forward_hook(hook, with_kwargs=True)
    case = bench.cases()[0]
    code.target.step(case, bench.state(case, 0), 0)
    handle.remove()
    return seen


start = time.perf_counter()
reference = bench.keep("reference " + name, record)
recorded = time.perf_counter() - start
times = []
with torch.inference_mode():
    for _ in range(11):
        torch.cuda.synchronize()
        start = time.perf_counter()
        made = block(*reference["args"], **reference["kwargs"])
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
made, wanted = first_tensor(made).float(), first_tensor(reference["output"]).float()
error = float((made - wanted).square().mean().sqrt() / wanted.square().mean().sqrt())
print(json.dumps({"block": name, "load": loaded - began, "record": recorded, "first": times[0],
                  "seconds": statistics.median(times[1:]), "error": error}))
'''

CRASH = "import os\nos._exit(3)\n"


def timed(spent: dict, name: str) -> None:
    """Adds the seconds of each call of ``snapshot.<name>`` to ``spent``."""
    inner = getattr(snapshot, name)

    def call(*args):
        start = time.time()
        try:
            return inner(*args)
        finally:
            spent.setdefault(name, []).append(round(time.time() - start, 2))

    setattr(snapshot, name, call)


class Trials:
    def __init__(self, target: str, option: str, workload: str, store: str, folder: Path):
        self.runner = LocalRunner(store, target)
        code = shutil.copytree(starting_code(target), folder / "code")
        (code / "scratch").mkdir()
        for name, text in (("step.py", STEP), ("block.py", BLOCK), ("crash.py", CRASH)):
            (code / "scratch" / name).write_text(text)
        self.request = {"target": target, "option": option, "workload": workload, "campaign": f"measure-{new_id()}",
                        "code": str(code), "best": str(shutil.copytree(starting_code(target), folder / "best")),
                        "gpu": self.runner.gpu, "originals": base_job(target, self.runner.gpu, option)["originals"],
                        "seconds": 900}
        self.rows: list[dict] = []

    def script(self, script: str, *arguments: str, warm: bool = True) -> dict:
        """The result of one script (``harness.gpu.scratch``)."""
        return self.runner.scratch(self.request | {"script": f"scratch/{script}", "arguments": list(arguments),
                                                   "warm": warm})[0]

    def run(self, kind: str, script: str, *arguments: str, warm: bool = True) -> dict:
        start = time.time()
        result = self.script(script, *arguments, warm=warm)
        row = {"kind": kind, "wall": round(time.time() - start, 2), "exit_code": result.get("exit_code"),
               "session": result.get("warm")}
        lines = result.get("stdout", "").strip().splitlines()
        try:
            row |= json.loads(lines[-1])
        except (IndexError, ValueError):
            row["stderr"] = result.get("stderr", result.get("harness_error", ""))[-ERROR_TAIL:]
        print(json.dumps(row), flush=True)
        self.rows.append(row)
        return row

    def set_aside(self) -> None:
        start = time.time()
        with machine.hold_gpus():
            self.runner.set_aside()
        row = {"kind": "aside", "wall": round(time.time() - start, 2)}
        print(json.dumps(row), flush=True)
        self.rows.append(row)

    def close(self) -> None:
        self.runner.drop_scratch(self.request["campaign"])


@entry
def main(argv: list[str] | None = None) -> list[dict]:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--target", required=True)
    parser.add_argument("--option", default="")
    parser.add_argument("--workload", default="default")
    parser.add_argument("--store", default=None, help="the store of the originals; the machine's by default")
    parser.add_argument("--block", default="", help="the module of the block trial")
    parser.add_argument("--list", action="store_true", help="print the modules that --block can name, and stop")
    parser.add_argument("--trials", type=int, default=5, help="of each kind")
    args = parser.parse_args(argv)
    spent: dict[str, list[float]] = {}
    functions = {name: getattr(snapshot, name) for name in ("suspend", "resume", "dump", "restore")}
    for name in functions:
        timed(spent, name)
    with tempfile.TemporaryDirectory() as folder:
        Path(folder).chmod(0o755)
        trials = Trials(args.target, args.option, args.workload, args.store or store_uri(machine.default_store()),
                        Path(folder))
        try:
            if args.list:  # what the script printed, whole: one line per module
                result = trials.script("block.py", "--list")
                logs = result.get("logs", {})
                sys.stdout.write(base64.b64decode(logs.get("stdout", "")).decode(errors="replace"))
                if result.get("exit_code") != 0:
                    sys.stderr.write(base64.b64decode(logs.get("stderr", "")).decode(errors="replace")
                                     or result.get("harness_error", ""))
                return trials.rows
            for _ in range(args.trials):
                trials.run("block", "block.py", *([args.block] if args.block else []))
            for _ in range(args.trials):
                trials.run("step", "step.py")
            for _ in range(2):
                trials.run("cold step", "step.py", warm=False)
            trials.set_aside()
            trials.run("after aside", "step.py")
            trials.run("crash", "crash.py")
            trials.run("after crash", "step.py")
        finally:
            trials.close()
            for name, function in functions.items():
                setattr(snapshot, name, function)
    print(json.dumps({"snapshot_seconds": spent}))
    for kind in dict.fromkeys(row["kind"] for row in trials.rows):
        walls = [row["wall"] for row in trials.rows if row["kind"] == kind]
        print(f"{kind}: median {statistics.median(walls):.2f} s of {len(walls)}, first {walls[0]:.2f} s")
    return trials.rows


if __name__ == "__main__":
    main()
