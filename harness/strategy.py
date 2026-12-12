"""Strategy sessions: a session that writes no code, only a ranked list of directions for the next sessions.

The agent writes the list to ``directions.md`` in the workspace. The campaign stores each list in the store
(``harness.keys.strategy``), and its state holds the number, the session and the titles of each list. An
attempt that works on a direction names it as ``<list>.<direction>``, for example ``2.1``.
"""

import re
from collections import Counter

from harness import keys
from harness.records import all_correct, attempts, gain

FILE = "directions.md"
FIELDS = ("What", "Where the time is", "Expected gain", "Why not done yet", "Risk", "Sessions")
LIMITS = (2, 8)  # the fewest and the most directions in one list
HEADING = re.compile(r"^## (\d+)\.\s+(.+?)\s*$", re.M)
RECENT = 20  # the attempts that the pattern of a strategy session counts

TEMPLATE = "\n".join(["## 1. <a short title>", *(f"{field}: <...>" for field in FIELDS)])


def parse(text: str) -> list[dict]:
    """The directions of a list, in order: number, title and the text of the section."""
    found = list(HEADING.finditer(text))
    ends = [match.start() for match in found[1:]] + [len(text)]
    return [{"n": int(match.group(1)), "title": match.group(2), "text": text[match.start():end]}
            for match, end in zip(found, ends)]


def problems(text: str) -> list[str]:
    """What is wrong with the form of a list. Empty when it is right."""
    directions = parse(text)
    if not LIMITS[0] <= len(directions) <= LIMITS[1]:
        return [f"The list has {len(directions)} directions. Give {LIMITS[0]} to {LIMITS[1]}, each under a heading "
                "`## <number>. <title>`."]
    found = []
    if [direction["n"] for direction in directions] != list(range(1, len(directions) + 1)):
        found.append("Number the directions 1, 2, 3 and so on, in order.")
    for direction in directions:
        missing = [field for field in FIELDS
                   if not re.search(rf"^{re.escape(field)}:", direction["text"], re.M | re.I)]
        if missing:
            found.append(f"Direction {direction['n']} has no line for: {', '.join(missing)}.")
    return found


def entry(number: int, session: int, text: str) -> dict:
    """What the state of the campaign holds of one list."""
    return {"n": number, "session": session,
            "directions": [{"n": direction["n"], "title": direction["title"]} for direction in parse(text)]}


def plan(state: dict, store) -> str:
    """The section of the briefing on the current list of directions of a campaign, with what happened to each
    since."""
    lists = state.get("strategies", [])
    if not lists:
        return ""
    listed = lists[-1]
    text = store.get(keys.strategy(state["id"], listed["n"])).decode().strip()
    mine = [record for record in attempts(store, state["target"]) if record.get("campaign") == state["id"]]
    return (f"# Directions\n\nSession {listed['session']} wrote this ranked list of directions (list "
            f"{listed['n']}). Choose a direction from it, or one of your own. When you work on one, run "
            "`.harness/bin/direction <number>` before your test, so that the list shows how it ended. Any session "
            f"can store a new list: write it to `{FILE}` and run `.harness/bin/directions`. "
            f"`.harness/bin/kb strategy` shows the earlier lists.\n\n{text}\n\nThe attempts since, by "
            f"direction:\n{progress(listed, mine, state.get('projects', []))}")


def earlier_lists(state: dict, store) -> str:
    """The lists of earlier strategy sessions of a campaign for a strategy session: what happened to each direction,
    and the whole of the latest list."""
    lists = state.get("strategies", [])
    if not lists:
        return ""
    mine = [record for record in attempts(store, state["target"]) if record.get("campaign") == state["id"]]
    parts = ["# Earlier lists\n\nThe strategy sessions of this campaign wrote these lists before. Revise them: "
             "use what the attempts since have shown, drop or change the directions that failed, and add new "
             "ones. Do not write the same list again. `.harness/bin/kb strategy <list>` shows a whole list."]
    projects = state.get("projects", [])
    parts += [f"List {listed['n']}, from session {listed['session']}:\n"
              f"{progress(listed, mine, projects)}" for listed in lists]
    latest = store.get(keys.strategy(state["id"], lists[-1]["n"])).decode().strip()
    return "\n\n".join(parts + [f"The whole of list {lists[-1]['n']}:\n\n{latest}"])


def outcome(record: dict) -> str:
    gained = gain(record)
    return f"{record['verdict']} ({gained:+.1%})" if gained is not None else record["verdict"]


def progress(listed: dict, records: list[dict], projects: list[dict] = ()) -> str:
    """One line for each direction of a list: the attempts and the projects that named it, and how they ended."""
    lines = []
    for direction in listed["directions"]:
        tag = f"{listed['n']}.{direction['n']}"
        tried = sorted((record for record in records if record.get("direction") == tag),
                       key=lambda record: (record["created"], record["id"]))
        done = f"{len(tried)} attempts: " + ", ".join(map(outcome, tried)) if tried else "not tried yet"
        done += "".join(f"; project {project['name']!r} {project['status']} after {project['step']} steps"
                        for project in projects if project.get("direction") == tag)
        lines.append(f"- {tag} {direction['title']}: {done}")
    return "\n".join(lines)


def pattern(records: list[dict], min_effect: float) -> str:
    """How the recent attempts ended, counted by kind of outcome. A gain is measured against the bar of its own test,
    or ``min_effect`` for a record that has none."""
    recent = sorted(records, key=lambda record: (record["created"], record["id"]))[-RECENT:]
    if not recent:
        return "No attempts yet."
    kinds, close = Counter(), []
    for record in recent:
        gained, bar = gain(record), record.get("decision", {}).get("speed", {}).get("needed", min_effect)
        if record["verdict"] != "rejected":
            kinds[record["verdict"]] += 1
        elif all_correct(record) is False:
            kinds["rejected with a wrong output"] += 1
        elif gained is None:
            kinds["rejected with no time, since the code failed"] += 1
        elif abs(gained) < bar:
            kinds["rejected within the noise bar of its test"] += 1
            close.append(gained)
        elif gained < 0:
            kinds["rejected, slower by more than the noise bar of its test"] += 1
        else:
            kinds["rejected although faster than the noise bar of its test, for another reason"] += 1
    text = f"Of the last {len(recent)} attempts: " + ", ".join(f"{n} {what}" for what, n in kinds.most_common()) + "."
    if close:
        text += f" The changes within the bar moved the time by {min(close):+.2%} to {max(close):+.2%}."
    return text
