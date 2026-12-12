"""One process that holds one version of the inference code. The evaluator sends it requests as JSON lines on
stdin and reads one JSON line per request from the reply pipe. Everything the model code prints goes to the log.

Outputs and the states of single steps cross the pipe as ``.npy`` files: a request names the file to ``save`` its
answer to, and the file to ``load`` a state from. A single step that fails leaves the process running, like a
profile: no request about single steps is part of what the code under test must do to make an output."""

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from harness.adapter import Target, load_code, load_target
from harness.cases import Case
from harness.errors import entry
from harness.gpu.stacks import sampled


def handle(target: Target, code: Path, request: dict) -> dict:
    if request["op"] == "load":
        def load() -> None:
            load_code(target, code)
            target.sync()

        start = time.perf_counter()
        functions = sampled(load, request["profile"]) if request.get("profile") else load()
        answer = {"seconds": time.perf_counter() - start, "device": target.device()}
        return answer | ({"functions": functions} if functions is not None else {})
    if request["op"] == "generate":
        case = Case(**request["case"])
        target.sync()
        start = target.clock()
        output = target.generate(case)
        target.sync()
        seconds = target.clock() - start
        np.save(request["save"], np.asarray(output))
        answer = {"seconds": seconds, "stages": target.stage_seconds(), "peak_memory_bytes": target.peak_memory_bytes()}
        if request.get("release_memory"):
            target.release_memory()
        return answer
    if request["op"] == "warm":
        target.sync()
        start = target.clock()
        target.warm(Case(**request["case"]))
        target.sync()
        return {"seconds": target.clock() - start}
    if request["op"] in STEP_OPS:
        try:
            return STEP_OPS[request["op"]](target, Case(**request["case"]), request)
        except Exception:
            traceback.print_exc()
            return {"failed": traceback.format_exc(limit=8)}
    if request["op"] == "profile":
        try:
            profile = target.profile(Case(**request["case"]), request["trace"])
        except Exception:  # the process goes on: a profile is no part of what the code under test must do
            traceback.print_exc()
            return {"failed": traceback.format_exc(limit=8)}
        return profile | {"peak_memory_bytes": target.peak_memory_bytes()}
    raise ValueError(f"unknown request: {request['op']}")


def state_op(make):
    """A request about single steps: ``make`` computes an array from the target, the case and the loaded state."""
    def run(target: Target, case: Case, request: dict) -> dict:
        state = np.load(request["load"]) if "load" in request else None
        np.save(request["save"], np.asarray(make(target, case, state, request)))
        return {}
    return run


STEP_OPS = {
    "steps": lambda target, case, request: {"steps": target.steps(case)},
    "start": state_op(lambda target, case, state, request: target.start(case)),
    "step": state_op(lambda target, case, state, request: target.step(case, state, request["index"])),
    "decode": state_op(lambda target, case, state, request: target.decode(case, state)),
}


@entry
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", required=True)
    parser.add_argument("--option", default="")
    parser.add_argument("--code", required=True, type=Path)
    parser.add_argument("--reply-fd", required=True, type=int)
    args = parser.parse_args()
    reply = os.fdopen(args.reply_fd, "w")
    target = load_target(args.target, args.option)
    for line in sys.stdin:
        try:
            answer = handle(target, args.code, json.loads(line))
        except Exception:
            traceback.print_exc()
            answer = {"error": traceback.format_exc(limit=8)}
        reply.write(json.dumps(answer) + "\n")
        reply.flush()


if __name__ == "__main__":
    main()
