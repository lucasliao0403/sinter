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
"""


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
