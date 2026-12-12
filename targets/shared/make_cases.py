"""Puts one hidden case for each kind of workload of a language model in the store, of the kinds of the practice cases
in its cases/practice.json (see `command.py`). A model's `make_cases.py` names its kinds and calls `main`:

  python -m targets.<model>.make_cases                   the hidden cases
  python -m targets.<model>.make_cases again             new seeds for the hidden cases, in place of those in the store
  python -m targets.<model>.make_cases --new-practice    new practice cases too, in place of cases/practice.json
  python -m targets.<model>.make_cases table             the table of the kinds, for README.md

A kind is one batch size with one prompt length and one number of new tokens: (kind, batch, prompt tokens, new
tokens, why the kind is in the set). A case differs from the other case of its kind only in its seed, which picks where
each request starts in the text (see `llm.Workload`). The seeds are drawn at random, and the hidden ones are never
printed, so no person and no agent has seen the hidden workloads.
"""

import secrets

from harness.cases import GROUPS, Case
from harness.errors import entry
from targets.shared import command

Kind = tuple[str, int, int, int, str]


def draw(kinds: list[Kind], groups=GROUPS) -> list[Case]:
    """A case of each kind in each of ``groups``."""
    cases = []
    for group in groups:
        for kind, batch, prompt, new, _ in kinds:
            cases.append(Case(command.case_id(group, kind), "", secrets.randbelow(2**32), group, kind,
                              {"batch": batch, "prompt_tokens": prompt, "new_tokens": new}))
    return cases


def table(kinds: list[Kind]) -> str:
    lines = ["| Kind | Batch | Prompt tokens | New tokens | Why |", "| --- | --- | --- | --- | --- |"]
    lines += [f"| {kind} | {batch} | {prompt:,} | {new} | {why} |" for kind, batch, prompt, new, why in kinds]
    return "\n".join(lines)


@entry
def main(target: str, kinds: list[Kind], argv: list[str] | None = None) -> None:
    command.main(target, lambda groups, *, workload, modal, avoid: draw(kinds, groups), lambda: table(kinds), argv,
                 again=True)  # one workload and no prompts
