"""The layout of the store: every key that the harness reads or writes is made here.

  campaigns/<id>/state.json             the state of a campaign
  campaigns/<id>/workspace.bundle       the commits of its workspace, as a git bundle
  campaigns/<id>/sessions/<file>        the briefing, the settings and the log of each session
  campaigns/<id>/strategy/<n>.md        the list of directions of each strategy session
  campaigns/<id>/stop.json              the request of ``sinter stop --finish``
  caches/<id>/<name>.tar                a compile cache of a campaign
  <kind>/<target>/<run id>/             one run of a kind such as attempts, checks or scratch
    result.json                         the raw numbers, written by the evaluator or a scratch run
    record.json                         an attempt: what was tried, the verdict, the cost (``harness.records``)
    change.diff                         an attempt's change against the code it was built on
    answer.txt                          the answer that the agent got for a test or a checkpoint
  originals/<target>/<gpu type>/<code hash>[/<options>]/
    <case>-<digest>.npy                 the original output of a case
    states/<case>-<digest>/<index>.npy  its state before each single step, and chain.json
  times/<target>/<gpu type>/<workload>/<options>/<code hash>/<run id>.json
                                        the stored times of one version of the code (``harness.verdict.times_of``)
  spend/<name>.json                     one paid run (``harness.records``)
"""

import hashlib
import json

from harness.cases import Case

SPEND = "spend/"


def campaign(campaign_id: str) -> str:
    return f"campaigns/{campaign_id}"


def state(campaign_id: str) -> str:
    return f"{campaign(campaign_id)}/state.json"


def bundle(campaign_id: str) -> str:
    return f"{campaign(campaign_id)}/workspace.bundle"


def session(campaign_id: str, name: str = "") -> str:
    """The file ``name`` of the sessions of a campaign; with no name, the prefix of all of them."""
    return f"{campaign(campaign_id)}/sessions/{name}"


def strategy(campaign_id: str, number: int | None = None) -> str:
    """The list ``number`` of a campaign; with no number, the prefix of all of them."""
    return f"{campaign(campaign_id)}/strategy/" + ("" if number is None else f"{number}.md")


def stop(campaign_id: str) -> str:
    """Where ``sinter stop --finish`` leaves its request for the campaign loop: its id and the time it was made."""
    return f"{campaign(campaign_id)}/stop.json"


def cache(campaign_id: str, name: str) -> str:
    return f"caches/{campaign_id}/{name}.tar"


def run(kind: str, target: str, run_id: str = "") -> str:
    """The folder of one run of ``kind``, such as attempts, checks or scratch; with no id, the prefix of every run of
    the kind for ``target``."""
    return f"{kind}/{target}/{run_id}"


def attempt(target: str, attempt_id: str = "") -> str:
    return run("attempts", target, attempt_id)


def result(out: str) -> str:
    return f"{out}/result.json"


def record(out: str) -> str:
    return f"{out}/record.json"


def change(out: str) -> str:
    return f"{out}/change.diff"


def answer(out: str) -> str:
    return f"{out}/answer.txt"


def run_of(key: str) -> tuple[str, str, str]:
    """The kind, the target and the id of the run whose folder holds ``key``."""
    kind, target, run_id = key.split("/", 3)[:3]
    return kind, target, run_id


def originals(target: str, gpu_type: str, code_hash: str, option: str = "") -> str:
    """The prefix of the originals of one starting code of a target on one GPU type, with a set of options."""
    return f"originals/{target}/{gpu_type}/{code_hash}" + (f"/{option}" if option else "")


def case_digest(case: Case) -> str:
    """What an original belongs to: the case with its parameters, but not its kind."""
    fields = {"id": case.id, "prompt": case.prompt, "seed": case.seed, "group": case.group} | case.params
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:12]


def original(prefix: str, case: Case) -> str:
    """The key changes when the case changes, so an original can never belong to a different input."""
    return f"{prefix}/{case.id}-{case_digest(case)}.npy"


def original_states(prefix: str, case: Case) -> str:
    """The prefix of the states of the single steps of ``case``."""
    return f"{prefix}/states/{case.id}-{case_digest(case)}/"


def original_state(prefix: str, case: Case, index: int | str) -> str:
    """The original's state before step ``index`` of ``case``. The index that equals the number of steps is the
    final state, and the index "chain" holds the number of steps; it is written after the states. Like the original
    output, the key changes when the case changes."""
    return original_states(prefix, case) + f"{index}." + ("json" if index == "chain" else "npy")


def times(target: str, gpu_type: str, workload: str, option: str, code_hash: str, run_id: str) -> str:
    """The stored times of one version of the code, measured by the run ``run_id``. ``option`` is "default" for a
    run with no options."""
    return f"times/{target}/{gpu_type}/{workload}/{option}/{code_hash}/{run_id}.json"


def spend(name: str) -> str:
    return f"{SPEND}{name}.json"
