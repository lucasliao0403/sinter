"""The workload of a campaign: the kinds of request that a model serves, and the share of the traffic of each.

A campaign is for one target, one GPU type and one workload. A workload is a file,
``targets/<target>/workloads/<name>.json``:

  {"about": "what traffic this is",
   "kinds": [{"kind": "1", "share": 3, <the target's own parameters of the kind>, "why": "why it is in the set"}]}

The shares are relative: a kind counts by its share over the sum of the shares. The target's ``make_cases.py`` reads
the parameters of the kinds; the harness reads only the kind, its share and why. A target with no file for its
default workload has the kinds of its practice cases, each with the same share. The cases of a workload:

  practice  in git: ``targets/<target>/cases/practice.json`` for the default workload, and
            ``targets/<target>/cases/<name>/practice.json`` for another, one case of each kind
  hidden    in the store: ``targets/<target>/kinds/hidden.json`` for the default workload, and
            ``targets/<target>/kinds/<name>/hidden.json`` for another. A target whose hidden cases are no secret, such
            as a fake one, keeps them in git next to its practice cases, as ``hidden.json``.

The originals of all workloads share one store prefix: the key of an original names its case by a digest of its
fields, so two workloads share the original of a case only when they have the same case.
"""

import json
from pathlib import Path

from harness.adapter import TARGETS
from harness.cases import Case, loads
from harness.errors import HarnessError

DEFAULT = "default"


def cases_folder(target: str, workload: str = DEFAULT) -> Path:
    """The folder in git of the cases of a workload."""
    folder = TARGETS / target / "cases"
    return folder if workload == DEFAULT else folder / workload


def hidden_key(target: str, workload: str = DEFAULT) -> str:
    """The store key of the hidden cases of a workload."""
    return f"targets/{target}/kinds/" + ("" if workload == DEFAULT else f"{workload}/") + "hidden.json"


def practice_cases(target: str, workload: str = DEFAULT) -> list[Case]:
    return loads((cases_folder(target, workload) / "practice.json").read_text())


def names(target: str) -> list[str]:
    """The workloads of a target: the default and one for each file in ``workloads/``."""
    files = (TARGETS / target / "workloads").glob("*.json")
    return [DEFAULT] + sorted(path.stem for path in files if path.stem != DEFAULT)


def definition(target: str, workload: str = DEFAULT) -> dict:
    """The workload file, or for a default workload with none, the kinds of the practice cases with one share each."""
    path = TARGETS / target / "workloads" / f"{workload}.json"
    if path.is_file():
        return json.loads(path.read_text())
    if workload != DEFAULT:
        raise HarnessError(f"{target} has no workload {workload!r}. Its workloads: {', '.join(names(target))}.")
    return {"kinds": [{"kind": case.kind, "share": 1} for case in practice_cases(target)]}


def shares(target: str, workload: str = DEFAULT) -> dict[str, float]:
    """The share of each kind of a workload, so that they add up to 1."""
    kinds = definition(target, workload)["kinds"]
    if len({str(kind["kind"]) for kind in kinds}) != len(kinds) or not all(kind["share"] > 0 for kind in kinds):
        raise HarnessError(f"The kinds of workload {workload!r} of {target} must differ, each with a share above 0.")
    total = sum(kind["share"] for kind in kinds)
    return {str(kind["kind"]): kind["share"] / total for kind in kinds}


def check(target: str, workload: str = DEFAULT) -> None:
    """Stops unless the practice cases of a workload are one case of each of its kinds."""
    kinds = sorted(shares(target, workload))
    path = cases_folder(target, workload) / "practice.json"
    if not path.is_file() or sorted(case.kind for case in practice_cases(target, workload)) != kinds:
        raise HarnessError(f"The practice cases of workload {workload!r} of {target} are not one case of each of its "
                           "kinds. Its make_cases.py draws them.")
