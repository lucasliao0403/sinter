"""The layout of the store: every key that the harness reads or writes is made here.

  campaigns/<id>/state.json             the state of a campaign
  campaigns/<id>/workspace.bundle       the commits of its workspace, as a git bundle
  campaigns/<id>/sessions/<file>        the briefing, the settings and the log of each session
  campaigns/<id>/strategy/<n>.md        the list of directions of each strategy session
  campaigns/<id>/stop.json              the request of ``sinter stop --finish``
  caches/<id>/<name>.tar                a compile cache of a campaign
  <kind>/<target>/<run id>/             one run of a kind such as attempts, checks or scratch: the evaluator's
                                        result.json, and what the harness adds, such as record.json, change.diff
                                        and answer.txt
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
