"""The record of every attempt and of every paid run, kept in the store.

  attempts/<target>/<id>/record.json   the attempt: what was tried, the verdict, the cost
  attempts/<target>/<id>/change.diff   the change against the code it was built on
  attempts/<target>/<id>/result.json   the raw numbers, written by the evaluator
  spend/<time>-<gpu>-<n>.json          one paid run; <n> tells apart the runs of one second

A record holds nothing about a single hidden case, so the agent may see all of it.
"""

import json
import secrets
import time

from harness.config import QUICK_REPEATS, TIMED_PASSES


def new_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(2)


def load_state(text: str | bytes) -> dict:
    """The state of a campaign from the text of its ``state.json``."""
    state = json.loads(text)
    # Reads the keys "iterations" and "iteration" as "sessions" and "session".
    if "iterations" in state:
        state["sessions"] = state.pop("iterations")
    for entry in state.get("strategies", []) + state.get("handoffs", []) + state.get("projects", []):
        if "iteration" in entry:
            entry["session"] = entry.pop("iteration")
    # A state stored before it held the runs per case takes the numbers of this process.
    return {"quick_repeats": QUICK_REPEATS, "timed_passes": TIMED_PASSES} | state


def record_spend(store, gpu: str, seconds: float, dollars: float, what: list[str]) -> None:
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    entry = {"time": stamp, "gpu": gpu, "seconds": seconds, "dollars": dollars, "what": what}
    store.put(f"spend/{stamp}-{gpu}-{secrets.token_hex(2)}.json", json.dumps(entry).encode())


def spend(store, since: str = "") -> list[dict]:
    """Every paid run at or after ``since``, a time in the form of the keys."""
    entries = [json.loads(store.get(key)) for key in store.keys("spend/")]
    return [entry for entry in entries if entry["time"] >= since]


def write_attempt(store, record: dict, diff: str) -> None:
    prefix = f"attempts/{record['target']}/{record['id']}"
    store.put(f"{prefix}/change.diff", diff.encode())
    store.put(f"{prefix}/record.json", json.dumps(record, indent=1).encode())


def attempts(store, target: str) -> list[dict]:
    keys = [key for key in store.keys(f"attempts/{target}/") if key.endswith("/record.json")]
    return [json.loads(store.get(key)) for key in keys]
