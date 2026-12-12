"""How much the time of one output drifts over half an hour in one process, on this machine (issue 157).

A test times its two arms in turns, so that a drift over time moves both alike. If the time of the same code in one
process stays flat, a test could time the best once and then only the candidate. This loads the starting code once,
in a scratch script on this machine's GPU, and times a small, a middle and a large practice case of the workload in
turns for ``--minutes``. No originals are needed: it compares nothing.

  sudo .venv/bin/python -m harness.measure_drift --target flux3_klein [--minutes 30] [--windows 6]

It prints, for each case, the median time of each window of the run and how far each window is from the first, then
the largest drift of any case. It stores nothing.
"""

import argparse
import base64
import json
import statistics
import tempfile
from pathlib import Path

from harness import machine
from harness.config import store_uri
from harness.errors import entry
from harness.measure_warm import Trials

DRIFT = '''import json, os, sys, time
from harness.gpu import bench
from harness.gpu.evaluate import run_case

minutes = float(sys.argv[1])
code = bench.load()
cases = bench.cases()
by_size = sorted(cases, key=lambda case: case.size)
chosen = [by_size[0], by_size[len(by_size) // 2], by_size[-1]]
for case in chosen:
    bench.warm(code, case)
runs = {case.id: [] for case in chosen}
began = time.perf_counter()
while time.perf_counter() - began < minutes * 60:
    for case in chosen:
        made = run_case(code, case, bench.job())
        runs[case.id].append([round(time.perf_counter() - began, 2), made["seconds"]])
with open(os.path.join(os.environ["SCRATCH_OUT"], "drift.json"), "w") as out:
    json.dump({"cases": {case.id: case.label for case in chosen}, "runs": runs}, out)
print(json.dumps({"runs": sum(map(len, runs.values()))}))
'''


def summary(runs: dict[str, list[list[float]]], minutes: float, windows: int) -> dict:
    """For each case, the median time of each window and its drift from the first window, in percent."""
    found = {}
    for case, timed in runs.items():
        width = minutes * 60 / windows
        medians = [statistics.median(seconds for at, seconds in timed if index * width <= at < (index + 1) * width)
                   for index in range(windows) if any(index * width <= at < (index + 1) * width for at, _ in timed)]
        found[case] = {"runs": len(timed), "medians": [round(value, 5) for value in medians],
                       "drift_percent": [round(100 * (value / medians[0] - 1), 2) for value in medians]}
    return found


@entry
def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--target", required=True)
    parser.add_argument("--option", default="")
    parser.add_argument("--workload", default="default")
    parser.add_argument("--store", default=None, help="the store of the practice cases; the machine's by default")
    parser.add_argument("--minutes", type=float, default=30)
    parser.add_argument("--windows", type=int, default=6)
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory() as folder:
        Path(folder).chmod(0o755)
        trials = Trials(args.target, args.option, args.workload, args.store or store_uri(machine.default_store()), Path(folder))
        (Path(folder) / "code" / "scratch" / "drift.py").write_text(DRIFT)
        trials.request["seconds"] = int(args.minutes * 60) + 1800
        trials.runner.timeout_s = trials.request["seconds"]  # the runner's own limit is 30 minutes
        try:
            result = trials.script("drift.py", str(args.minutes), warm=False)
        finally:
            trials.close()
    if "drift.json" not in result.get("files", {}):
        raise SystemExit(f"The script failed: {result.get('stderr') or result.get('harness_error')}")
    raw = json.loads(base64.b64decode(result["files"]["drift.json"]))
    found = summary(raw["runs"], args.minutes, args.windows)
    for case, row in found.items():
        print(f"{case} ({raw['cases'][case]}), {row['runs']} runs: medians {row['medians']} s, "
              f"drift from the first window {row['drift_percent']} %")
    largest = max(abs(value) for row in found.values() for value in row["drift_percent"])
    print(json.dumps({"largest_drift_percent": largest, "cases": found}))
    return found


if __name__ == "__main__":
    main()
