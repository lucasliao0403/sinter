"""The command of each target's `make_cases.py`: it puts the hidden cases in the store, at
`targets/<target>/kinds/hidden.json`, one for each kind of the practice cases in `cases/practice.json`. A target that
draws the cases of other workloads takes `--workload <name>`; their cases are apart, as `harness/workload.py` says.

The practice cases are fixed: they are in git, and the command keeps them. It draws them only when the file is
missing or with `--new-practice`. So each store gets its own hidden cases, of the same kinds as the practice ones.
"""

import argparse
import json
import secrets

from harness.adapter import TARGETS
from harness.cases import GROUPS, Case, dumps, loads
from harness.config import load_env, store_uri
from harness.errors import entry
from harness.machine import default_store
from harness.runners import confirm
from harness.workload import DEFAULT, hidden_key
from harness.store import open_store


@entry
def main(target: str, draw, table, argv: list[str] | None = None, again: bool = False,
         modal: str | None = None, workloads: bool = False) -> None:
    """``draw(groups, avoid=prompts)`` draws a case of each kind in each of ``groups``, with no hidden prompt among
    ``prompts``, those of the practice cases the command keeps; ``choose`` picks such prompts. With ``workloads``,
    ``draw(groups, workload, avoid=prompts)`` draws those of a workload, which the command then takes as
    ``--workload``. ``table()`` is the table of the kinds, for README.md, and with ``workloads``
    ``table(workload)``. ``again`` offers the command that draws new hidden cases in place of those in the store.
    ``modal`` says what ``draw`` runs in the target's Python: ``draw`` then also gets ``modal``, true when it runs that
    in a paid Modal CPU sandbox, with ``--modal``, and false on this machine. The command asks before a paid sandbox,
    unless given ``--yes``."""
    parser = argparse.ArgumentParser(prog=f"python -m targets.{target}.make_cases")
    commands = ["table", "again"] if again else ["table"]
    parser.add_argument("command", nargs="?", choices=commands,
                        help="table: print the table of the kinds" + ("; again: draw new hidden cases in place of "
                                                                      "those in the store" if again else ""))
    parser.add_argument("--new-practice", action="store_true",
                        help="draw new practice cases too, in place of cases/practice.json")
    if workloads:
        parser.add_argument("--workload", default=DEFAULT, help="the workload whose kinds to draw (default: default)")
    if modal:
        parser.add_argument("--modal", action="store_true", help="run it in a Modal CPU sandbox, and not in the "
                                                                 "target's GPU Python on this machine")
        parser.add_argument("--yes", action="store_true", help="start the paid Modal CPU sandbox without asking")
    args = parser.parse_args(argv)
    workload = getattr(args, "workload", DEFAULT)
    if args.command == "table":
        print(table(workload) if workloads else table())
        return
    key = hidden_key(target, workload)
    load_env()
    on_modal = bool(getattr(args, "modal", False))
    store = open_store(store_uri(None if on_modal else default_store()))
    if store.exists(key) and args.command != "again":
        raise SystemExit("The hidden cases exist. The originals belong to them, so they are made once."
                         + (" 'again' draws new ones, whose originals are made anew." if again else ""))
    path = TARGETS / target / "cases" / ("" if workload == DEFAULT else workload) / "practice.json"
    keep = path.exists() and not args.new_practice
    practice = loads(path.read_text()) if keep else []
    if on_modal:
        confirm(None, args.yes, modal)
    groups = ("hidden",) if keep else GROUPS
    given = {"avoid": frozenset(case.prompt for case in practice if case.prompt)}
    given |= {"modal": on_modal} if modal else {}
    cases = practice + (draw(groups, workload, **given) if workloads else draw(groups, **given))
    check(cases)
    if not keep:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(dumps([case for case in cases if case.group == "practice"]))
    store.put(key, dumps([case for case in cases if case.group == "hidden"]).encode())
    print(f"{'kept' if keep else 'wrote'} {path} and wrote {key}")


def check(cases: list[Case]) -> None:
    """Stops unless each kind has one practice case and one hidden case with the same parameters, and no hidden prompt
    is a practice prompt."""
    practice, hidden = ([(case.kind, json.dumps(case.params, sort_keys=True)) for case in cases if case.group == group]
                        for group in GROUPS)
    if sorted(practice) != sorted(hidden) or len(set(hidden)) != len(hidden):
        raise SystemExit("The kinds of cases/practice.json are not those of make_cases.py. --new-practice draws new "
                         "practice cases of its kinds.")
    if {case.prompt for case in cases if case.group == "practice" and case.prompt} & \
            {case.prompt for case in cases if case.group == "hidden"}:
        raise SystemExit("A hidden prompt is a practice prompt. Run it again.")


def choose(drawn: list[tuple[str, list[str]]], avoid: frozenset[str] = frozenset()) -> list[str | None]:
    """A prompt at random for each ``(group, prompts)`` of ``drawn``, or ``None`` where none is left. A hidden prompt is
    never one of ``avoid`` or a practice prompt chosen here, so ``check`` passes without a second draw."""
    chosen = [secrets.choice(prompts) if group == "practice" and prompts else None for group, prompts in drawn]
    avoid = avoid | {prompt for prompt in chosen if prompt}
    return [prompt if group == "practice" else
            secrets.choice(left) if (left := [text for text in prompts if text not in avoid]) else None
            for (group, prompts), prompt in zip(drawn, chosen)]
