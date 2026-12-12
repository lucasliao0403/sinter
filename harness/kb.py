"""The knowledge base that the agent queries: the pages in ``knowledge/`` and the records of past attempts.

  kb index                 one line per page
  kb show <page>           one page, for example hardware/b200.md
  kb search <words>        the sections that match the words best
  kb attempts [<sql>]      past attempts; the table is named "attempts"
  kb diff <attempt id>     the change of one past attempt
  kb test <test id>        the whole answer of one past test or checkpoint
  kb profile <test id>     the profiles of the two arms of one past test, side by side
  kb strategy [<list>]     the lists of directions that the strategy sessions of this campaign wrote
  kb handoffs [<session>]  the handoffs of this campaign, newest first, or the one of a session
"""

import json
import re
from pathlib import Path

from harness import keys, records
from harness.profiler import comparison, read_test_profiles
from harness.config import ROOT
from harness.texts import handoff_text
from harness.workload import DEFAULT

PAGES = ROOT / "knowledge"
COLUMNS = ("id", "created", "gpu", "verdict", "improvement", "slowest_change", "rule_b_cases", "reasons", "hypothesis",
           "special_note", "dollars", "parent", "commit", "tree", "pooled", "campaign", "step", "direction",
           "project", "workload", "arms")
LISTING = ("select id, verdict, arms, round(improvement * 100, 1) as faster_percent, hypothesis, reasons from attempts "
           "order by created")


def pages(root: Path = PAGES) -> list[Path]:
    """The pages for the agent. A README.md holds rules for the people who edit the folder."""
    return sorted(page for page in root.rglob("*.md") if page.name != "README.md") if root.exists() else []


def index(root: Path = PAGES) -> str:
    lines = []
    for page in pages(root):
        title = next((line.lstrip("# ").strip() for line in page.read_text().splitlines() if line.startswith("#")), "")
        lines.append(f"{page.relative_to(root)}: {title}")
    return "\n".join(lines) or "The knowledge base has no pages."


def show(name: str, root: Path = PAGES) -> str:
    page = (root / name).resolve()
    if root.resolve() not in page.parents or not page.is_file():
        return f"No page {name}. Run `kb index`."
    return page.read_text()


def sections(page: Path) -> list[tuple[str, str]]:
    """(heading, text) for each part of a page that starts with a heading."""
    parts, heading, lines = [], "", []
    for line in page.read_text().splitlines():
        if line.startswith("#"):
            if lines:
                parts.append((heading, "\n".join(lines)))
            heading, lines = line.lstrip("# ").strip(), []
        lines.append(line)
    return parts + [(heading, "\n".join(lines))]


def search(words: list[str], root: Path = PAGES, limit: int = 4) -> str:
    wanted = [word.lower() for word in words]
    found = []
    for page in pages(root):
        for heading, text in sections(page):
            low = text.lower()
            score = sum(len(re.findall(re.escape(word), low)) for word in wanted)
            if score:
                found.append((score, f"== {page.relative_to(root)}: {heading}\n{text[:3000]}"))
    found.sort(key=lambda item: item[0], reverse=True)
    return "\n\n".join(text for _, text in found[:limit]) or "No section matches. Try other words, or `kb index`."


def row(record: dict) -> dict:
    """One attempt as a flat row. rule_b_cases counts the cases whose outputs rule B passed, when the verdict had step
    limits."""
    speed, rules = record.get("decision", {}).get("speed", {}), record.get("decision", {}).get("rules")
    flat = {column: record.get(column) for column in COLUMNS}
    return flat | {"improvement": speed.get("improvement"), "slowest_change": speed.get("slowest_change"),
                   "rule_b_cases": sum(group["B"] for group in rules.values()) if rules else None,
                   "reasons": "; ".join(record.get("reasons", [])), "pooled": ", ".join(record.get("pooled") or []),
                   "workload": record.get("workload") or DEFAULT,
                   "arms": (1 if record.get("decision", {}).get("one_arm") else 2) if speed else None}


def attempts(store, target: str, sql: str | None = None) -> str:
    """The agent's query runs with no access to files and with the settings locked."""
    import duckdb

    rows = [row(record) for record in records.attempts(store, target)]
    if not rows:
        return "No attempts yet."
    connection = duckdb.connect()
    connection.execute("create table attempts as select unnest($rows, recursive := true)", {"rows": rows})
    connection.execute("set enable_external_access = false")
    connection.execute("set lock_configuration = true")
    try:
        result = connection.execute(sql or LISTING)
    except duckdb.Error as error:
        return f"The query failed: {error}\nColumns: {', '.join(COLUMNS)}"
    names = [item[0] for item in result.description]
    return "\n".join(["\t".join(names)] + ["\t".join(str(value) for value in line) for line in result.fetchall()])


def diff(store, target: str, attempt: str) -> str:
    key = keys.change(keys.attempt(target, attempt))
    return store.get(key).decode() if re.fullmatch(r"[\w-]+", attempt) and store.exists(key) else f"No attempt {attempt}."


def answer_of(store, target: str, test: str) -> str:
    """The answer that the agent got for a test or a checkpoint. A test from before the harness stored answers shows
    its record."""
    if re.fullmatch(r"[\w-]+", test):
        for what in ("attempts", "checks"):
            if store.exists(key := keys.answer(keys.run(what, target, test))):
                return store.get(key).decode()
        if store.exists(key := keys.record(keys.attempt(target, test))):
            return f"No answer is stored for {test}. Its record:\n{json.dumps(json.loads(store.get(key)), indent=1)}"
    return f"No test {test}."


def profile(store, target: str, test: str) -> str:
    """A test that gave a verdict is under attempts/, and a checkpoint under checks/."""
    if re.fullmatch(r"[\w-]+", test):
        for what in ("attempts", "checks"):
            if text := comparison(read_test_profiles(store, keys.run(what, target, test))):
                return text
    return f"No profile of a test {test}."


def strategy(store, campaign: str, number: str | None = None) -> str:
    """One list of directions, or all of them, oldest first."""
    stored = sorted(store.keys(keys.strategy(campaign)) if campaign else [],
                    key=lambda key: int(re.sub(r"\D", "", key.rsplit("/", 1)[1]) or 0))
    if number is not None:
        key = keys.strategy(campaign, int(number)) if number.isdigit() else ""
        return store.get(key).decode() if key in stored else f"No list {number}. Run `kb strategy`."
    lists = [f"# List {key.rsplit('/', 1)[1].removesuffix('.md')}\n\n{store.get(key).decode().strip()}"
             for key in stored]
    return "\n\n".join(lists) or "No strategy session has stored a list yet."


def handoffs(kept: list[dict], session: list[str]) -> str:
    """Every handoff of a campaign, newest first, or the one of the session that ``session`` names."""
    if session:
        found = [entry for entry in kept if [str(entry["session"])] == session]
        return handoff_text(found[0]) if found else f"No handoff of session {' '.join(session)}."
    return "\n\n".join(map(handoff_text, reversed(kept))) or "No handoff yet."


def answer(arguments: list[str], store, target: str, campaign: str = "", kept: list[dict] = ()) -> str:
    """``kept`` holds the handoffs of the campaign."""
    match arguments:
        case ["index"]:
            return index()
        case ["show", name]:
            return show(name)
        case ["search", *words] if words:
            return search(words)
        case ["attempts", *sql]:
            return attempts(store, target, " ".join(sql) or None)
        case ["diff", attempt]:
            return diff(store, target, attempt)
        case ["test", test]:
            return answer_of(store, target, test)
        case ["profile", test]:
            return profile(store, target, test)
        case ["strategy", *number] if len(number) <= 1:
            return strategy(store, campaign, *number)
        case ["handoffs", *session]:
            return handoffs(list(kept), session)
    return __doc__
