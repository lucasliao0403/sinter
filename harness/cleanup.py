"""The Modal volumes that the harness made and no longer needs, which ``sinter cleanup`` removes.

  scratch-<campaign>                the scratch home of a campaign (``harness.runners.scratch_volume``): not needed
                                    once the campaign is not running
  practice-<target>-<gpu>-<hash>    the practice originals of a starting code (``harness.runners.practice_volume``):
                                    not needed once the target's starting code has another hash

Each name starts with the prefix that ``HARNESS_MODAL_PREFIX`` sets. A scratch volume goes only when the store holds
its campaign, and a practice volume only when its name has the form above with a target of this repository. The
weights volume and every other volume stay.
"""

import json
import re
import sys
import time

from harness import hosts, keys
from harness.adapter import names, starting_code
from harness.config import GRACE_S, SESSION_S, modal_name
from harness.evaluation import code_hash

PRACTICE = re.compile(r"(?P<target>\w+)-(?P<gpu>.+?)-(?P<hash>[0-9a-f]{12})(?:-.*)?")


def running(state: dict, now: float) -> bool:
    """Whether a campaign may be running: its sandbox has not ended, or, on a laptop, it is not stopped and it saved
    within the time of one session."""
    if state["host"] != "laptop":
        sandbox = hosts.find(state["id"])
        return sandbox is not None and sandbox.poll() is None
    return not state["stopped"] and now - state["saved_at"] < SESSION_S + GRACE_S


def unneeded(volumes: list[str], store, now: float | None = None) -> dict[str, str]:
    """The volumes among ``volumes`` that the harness no longer needs, each with the reason."""
    now = now or time.time()
    hashes = {target: code_hash(starting_code(target)) for target in names()}
    scratch, practice = modal_name("scratch-"), modal_name("practice-")
    found = {}
    for name in volumes:
        if name.startswith(scratch):
            key = keys.state(name.removeprefix(scratch))
            if store.exists(key) and not running(json.loads(store.get(key)), now):
                found[name] = "the scratch home of a campaign that is not running"
        elif name.startswith(practice) and (match := PRACTICE.fullmatch(name.removeprefix(practice))):
            if match["target"] in hashes and match["hash"] != hashes[match["target"]]:
                found[name] = f"the practice originals of an earlier starting code of {match['target']}"
    return found


def modal_volumes() -> list[str]:
    import modal

    return [volume.name for volume in modal.Volume.objects.list()]


def remove(volumes: list[str]) -> None:
    import modal

    for name in volumes:
        modal.Volume.objects.delete(name, allow_missing=True)


def ask(question: str, yes: bool) -> None:
    """Asks the person at the terminal to go on. ``yes`` skips the question; with no terminal the command stops."""
    if yes:
        return
    if not sys.stdin.isatty():
        raise SystemExit(f"{question} No terminal to ask on: pass --yes.")
    if input(f"{question} [y/N] ").strip().lower() not in ("y", "yes"):
        raise SystemExit("Nothing was deleted.")
