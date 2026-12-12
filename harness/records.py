"""The record of every attempt and of every paid run, kept in the store.

  attempts/<target>/<id>/record.json   the attempt: what was tried, the verdict, the cost
  attempts/<target>/<id>/change.diff   the change against the code it was built on
  spend/<time>-<gpu>-<n>.json          one paid run; <n> tells apart the runs of one second

A record holds nothing about a single hidden case, so the agent may see all of it.
"""

import json
import secrets
import time

from harness import keys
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


def stamp(seconds: float | None = None) -> str:
    """A time in the form of the spend keys: UTC to the second, so that the keys sort by time."""
    return time.strftime("%Y%m%d-%H%M%S", time.gmtime(seconds))


def record_spend(store, gpu: str, seconds: float, dollars: float, what: list[str]) -> None:
    now = stamp()
    entry = {"time": now, "gpu": gpu, "seconds": seconds, "dollars": dollars, "what": what}
    store.put(keys.spend(f"{now}-{gpu}-{secrets.token_hex(2)}"), json.dumps(entry).encode())


def spend(store, since: float = 0.0, reads=map) -> list[dict]:
    """Every paid run recorded in the second of ``since``, seconds since the epoch, or later. ``reads`` maps a
    function over the keys, for example in threads."""
    found = [key for key in store.keys(keys.SPEND) if key.removeprefix(keys.SPEND) >= stamp(since)]
    return list(reads(lambda key: json.loads(store.get(key)), found))


def write_attempt(store, record: dict, diff: str) -> None:
    out = keys.attempt(record["target"], record["id"])
    store.put(keys.change(out), diff.encode())
    store.put(keys.record(out), json.dumps(record, indent=1).encode())


def gain(record: dict) -> float | None:
    """The gain over the best that the test of an attempt measured, or None when it measured none."""
    return record.get("decision", {}).get("speed", {}).get("improvement")


def all_correct(record: dict) -> bool | None:
    """Whether the test of an attempt found every output correct, or None when it judged no output."""
    correct = record.get("decision", {}).get("correct")
    return all(correct.values()) if correct else None


def attempts(store, target: str) -> list[dict]:
    found = [key for key in store.keys(keys.attempt(target)) if key.endswith("/record.json")]
    return [json.loads(store.get(key)) for key in found]
