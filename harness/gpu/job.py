"""A job of ``harness.gpu.evaluate``: its fields and their defaults, its cases, the files of its outputs, the wall
time of its parts, and what the parts of an evaluation share while it runs (``Evaluation``).

A job is a JSON object:

  mode             "originals", "evaluate", "profile" or "load"
  target           the name of the adapter
  gpu              the GPUs that the job asked for, in Modal's form ("B200", "B200:8"), or "cpu", the default. A job on
                   GPUs of another type or count stops at once. A job on GPUs records their host in "host" of the result
                   (``harness.machine.host``), or None when it cannot be read
  option           the options of the target (``harness.adapter.option_text``); none for the default run
  workload         the workload whose cases run (``harness.workload``); none for the default workload
  shares           {kind: share}, the share of each kind in the workload (``harness.verdict.with_shares``); none
                   when each kind counts the same
  store            the store of the job (``harness.store.open_store``); none for the one that ``$HARNESS_STORE`` names
  arms             {name: folder of that arm's inference code}; "originals", "profile" and "load" use one arm. An
                   "evaluate" job may have one arm too: it times that arm alone
  groups           the case groups to run: "practice", "hidden" or both
  kinds            the kinds of input to run; the default is every kind
  practice_repeats how many times in a row each practice case runs (evaluate); the first run warms its shape
  hidden_cases     the store key of the hidden cases
  originals        the store prefix of the original outputs
  out              the store prefix of this job's outputs
  save_images      the arms whose outputs are kept as files for a person, as the adapter makes them (evaluate)
  short_warmup     the arms that warm a kind with the adapter's ``warm`` in place of its practice output (evaluate);
                   such an arm has no practice run, so its practice outputs are not compared
  stop             {"limits": ..., "rule": ...}, the allowed difference and the verdict rule (evaluate). With it the
                   cases run kind by kind, the smallest case first: a short warm-up, then the hidden case. The job
                   ends after the kind at which the arm "candidate" can no longer be kept against the arm "best", or
                   in one arm against ``best_times``.
                   After the last kind it looks at the gain (``harness.verdict.judge``), and while the gain is
                   undecided, a fresh pair of processes times the kinds again before the next look. The looks go to
                   "looks" of the arm "candidate", and the runs of the second pair of processes have "process": 2.
  quick            the kinds of the quick stage of a job with ``stop``. Their practice cases run first, each
                   ``practice_repeats`` times, as whole outputs that are compared. The job ends there if an output
                   differs. Then every kind runs, these kinds first and with no further warm-up.
  profile          a kind (evaluate). After the last whole practice output and before any hidden case, each arm
                   makes one more output of the practice case of this kind, under the profiler. That output is not
                   timed and not compared. The profiles go to the store as ``profiles/<arm>.json``.
  repeats          how many times each case runs (originals). For a target with single steps, an originals run
                   also chains the single steps of each case once, stores the state before each step and the final
                   state, and compares the decode of the final state with the original output.
  passes           how many times each hidden case runs (evaluate). Its runs follow each other. The arm that goes
                   first alternates from one run to the next, and between the first runs of the cases, so that a drift
                   over time moves both arms alike: the first output after a warm-up can be faster than the next.
  load_timeout_s, generate_timeout_s
  release_memory   true to return cached GPU memory after each output, for a GPU that is too small for two arms
  caches           {arm name: {"read": [store keys], "write": store key}}: the compile caches of the arms
  campaign         the id of the campaign that started the job, if any; it is only kept in the result
  pooled           the earlier tests of the same files against the same best, whose runs the looks of a job with
                   ``stop`` pool with its own (``harness.verdict.pool``): [{"test": id, "kinds": rows}]
  first_look       the number of the first look of the job: one more than the last look of the pooled tests
  best_times       the stored times of the best (``harness.verdict.times_of``), for a job with ``stop`` and the one
                   arm "candidate": its stop rule and its looks compare the candidate's runs with these
  checks           {"arms": [...], "steps": "all", "loop_cases": 3, "limits": ...}: measures the single steps of these
                   arms (evaluate), against the states that the originals run stored. "all" checks every step or
                   every case, and a number checks that many, chosen at random. With "limits", the limits of
                   ``harness.compare``, only a case with an output outside the tight limits is checked; without,
                   every case is. A checked case gets:
                   - the step check: ``steps`` steps of the case, each from the original's stored state, each
                     compared with the original's next state (see ``harness.gpu.steps.step_error``);
                   - the decode check: the decode of the original's final state, compared with the original output;
                   - the loop check, on ``loop_cases`` cases drawn after the last output among the checked cases that
                     rule B can still pass: the arm's own output compared with the decode of the chain of its own single
                     steps from the original's first state.
                   The step and decode checks of a case run after the last timed outputs of both arms when the stop rule
                   needs them, which is when the output is outside the limits of ``stop``, and after the last output
                   otherwise. A random seed, new in each job, picks the steps and the cases, so the code under test
                   cannot know them.
                   The numbers go to ``checks`` of the arm in the result; a check that ran after the first hidden case
                   is marked "late". A step that raises an error leaves the arm running. A crash or a timeout in a
                   check ends the worker but fails no output: the check records the error, a job with ``stop`` stops,
                   and the arm's later checks do not run.
"""

import io
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from harness.adapter import Target, load_target
from harness.cases import Case, loads
from harness.workload import DEFAULT, cases_folder, practice_cases

if TYPE_CHECKING:
    from harness.gpu.steps import Stored

DEFAULTS = {"groups": ["practice", "hidden"], "kinds": None, "practice_repeats": 1, "save_images": ["candidate"],
            "short_warmup": [], "stop": None, "quick": [], "profile": None, "repeats": 2, "passes": 1,
            "load_timeout_s": 600,
            "generate_timeout_s": 300, "release_memory": False, "caches": {}, "checks": None, "pooled": [],
            "first_look": 1, "best_times": None}
# Every step is checked: the steps differ in how far a change of rounding moves them, and a test must not
# depend on which steps it draws.
CHECKS = {"arms": ["candidate"], "steps": "all", "loop_cases": 3}

SPENT = defaultdict(float)  # the wall time of each part of the job that runs now; result.json holds it
THREADS = 8  # for reads and writes of the store


@contextmanager
def spent(part: str):
    start = time.time()
    try:
        yield
    finally:
        SPENT[part] += time.time() - start


def to_npy(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array)
    return buffer.getvalue()


@cache
def adapter(name: str, option: str = "") -> Target:
    """The adapter of a target with ``option``, not loaded: it compares the outputs and makes their files."""
    return load_target(name, option)


def difference(job: dict, made: np.ndarray, original: np.ndarray) -> dict[str, float]:
    return adapter(job["target"], job.get("option", "")).difference(made, original)


def output_key(job: dict, arm: str, case: Case, output: np.ndarray) -> tuple[str, bytes]:
    """The store key and the bytes of the file of an output that a person can look at."""
    suffix, data = adapter(job["target"], job.get("option", "")).output_file(output)
    return f"{job['out']}/images/{arm}/{case.id}.{suffix}", data


def hidden_cases(job: dict, store) -> list[Case]:
    """The hidden cases come from the store. A target whose hidden cases are no secret, such as a fake one, keeps
    them in git next to the practice cases of the workload, which serves when the store has none."""
    public = cases_folder(job["target"], workload(job)) / "hidden.json"
    if not store.exists(job["hidden_cases"]) and public.is_file():
        return loads(public.read_text())
    return loads(store.get(job["hidden_cases"]).decode())


def workload(job: dict) -> str:
    return job.get("workload", DEFAULT)


def load_cases(job: dict, store) -> list[Case]:
    cases = practice_cases(job["target"], workload(job)) if "practice" in job["groups"] else []
    if "hidden" in job["groups"]:
        cases += hidden_cases(job, store)
    if job["kinds"] is not None:
        cases = [case for case in cases if case.kind in job["kinds"]]
    # The practice case of a kind runs before its hidden case, so the hidden case does not pay for the first use
    # of the shape.
    return sorted(cases, key=lambda case: case.group != "practice")


@dataclass
class Evaluation:
    """What the parts of an "evaluate" job share while it runs: the job, its cases, and the runs, outputs and checks of
    its arms so far."""

    job: dict
    store: object
    workdir: Path
    cases: list[Case]
    seed: int  # draws the steps and the cases of the checks
    runs: dict[str, list[dict]]  # the timed runs of each arm, by its name
    warmups: dict[str, float]  # the seconds of the short warm-ups of each arm
    checked: dict[str, dict[str, dict]]  # the records of the checks of each arm with checks, by case id
    states: "Stored | None" = None  # the states of the originals that the checks compare with
    originals: dict[str, np.ndarray] = field(default_factory=dict)  # the original output of each case, by its id
    failed_in: dict[str, str | None] = field(default_factory=dict)  # where each arm failed, or None
    kept: dict = field(default_factory=dict)  # the outputs to save, by (arm name, case), after the last run
    held: dict = field(default_factory=dict)  # the outputs for the loop checks, by (arm name, case id)
    begun: dict[str, int] = field(default_factory=dict)  # the order of the first runs of the hidden cases
    # The wall time of the warm-ups and of the timed outputs of each kind, in both arms: [kind, "warm_s" or "time_s"]
    costs: defaultdict = field(default_factory=lambda: defaultdict(float))
    packed: dict[str, bytes] | None = None  # the compile caches, packed before the first hidden case

    def candidate_checks(self) -> list[dict]:
        """The records of the checks of the arm "candidate" so far."""
        return list(self.checked.get("candidate", {}).values())
