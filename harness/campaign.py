"""One campaign: the loop in which the agent proposes changes and the harness keeps or reverts them.

A campaign is a folder. ``workspace/`` in it is the agent's folder, and ``state.json`` is the harness's own state.
After every session the campaign is also saved to the store, so that another machine can continue it:

  campaigns/<id>/state.json         the state
  campaigns/<id>/workspace.bundle   the commits of the workspace, as a git bundle
  campaigns/<id>/sessions/          the briefing, the settings and the log of each session
"""

import base64
import json
import shutil
import statistics
import subprocess
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict
from itertools import takewhile
from pathlib import Path

from harness import agent, backends, kb, strategy, workspace
from harness.adapter import load_target
from harness.workload import DEFAULT, check, practice_cases
from harness.briefing import FILE as BRIEFING, briefing, strategy_briefing
from harness.errors import HarnessError
from harness.config import (AGENT_EFFORT, AGENT_MODEL, GRACE_S, SESSION_S, PROJECT_MISSES, QUICK_REPEATS, ROUNDS,
                            SCRATCH_SECONDS, STEPS_PER_PROJECT, STRATEGY_EVERY, TIMED_PASSES, gpu_type)
from harness.machine import Turn
from harness.evaluation import alternated, base_job, evaluation_job, limits, read_result, times_key
from harness.profiler import comparison, kinds_table, profile_job, read_profiles, read_test_profiles, summary
from harness.records import attempts, load_state, new_id, record_spend, write_attempt
from harness.store import open_store
from harness.verdict import (Rule, decide, hidden_report, kind_table, measured, memory, practice_report,
                             stored_times, times_of)

RETRY_S = 600  # the wait after a session that failed before it ran a test, for example at a usage limit
ENDING = ("{why}, so the campaign is ending and this command runs nothing. Write your handoff with "
          ".harness/bin/handoff now, then stop.")
NUDGE = ("Nobody reads this session, and nobody will answer it. The session is not over, and the next session is "
         "a new one that will not remember this one. Do the step that you proposed now, yourself: open the "
         "project with .harness/bin/project and do its first step, ending it with .harness/bin/checkpoint, or make "
         "the change and test it with .harness/bin/test. Before you stop, write a handoff for the next session with "
         ".harness/bin/handoff. Do not end with a question or a proposal.")
STRATEGY_NUDGE = ("Nobody reads this session, and nobody will answer it. The session has stored no list of directions. "
                  f"Write the list to {strategy.FILE} now and run .harness/bin/directions.")
NUDGE_MIN_S = 600  # the least time left in the session for a nudge
STOP_POLL_S = 30  # how often a running campaign looks in the store for a stop request
STOPPING = "a stop is requested"


def stop_key(campaign_id: str) -> str:
    """Where ``sinter stop --finish`` leaves its request for the campaign loop: its id and the time it was made."""
    return f"campaigns/{campaign_id}/stop.json"


def pending_stop(store, state: dict) -> str | None:
    """The id of the stop request in the store that the campaign has not acted on, or None."""
    key = stop_key(state["id"])
    if not store.exists(key):
        return None
    request = json.loads(store.get(key))["id"]
    return None if request in state.get("stops_handled", []) else request


@contextmanager
def scratch():
    """A temporary folder for the code of an evaluation. An arm that runs as another user can read it."""
    with tempfile.TemporaryDirectory() as work:
        Path(work).chmod(0o755)
        yield work


def span(seconds: float) -> str:
    return f"{seconds:.0f} s" if seconds < 100 else f"{seconds / 60:.1f} min"


def wait_text(busy: dict, gpu: str, now: float) -> str:
    """What a command whose GPU run waits says at once: the run in progress (``machine.holder``), how long it has
    run and is expected to run, and how many other runs wait too."""
    the = "The GPU is" if gpu_type(gpu)[1] == 1 else "The GPUs are"
    text = f"{the} busy with {busy.get('what') or 'another GPU run'}"
    expected, ran = busy.get("expected_s"), now - busy["started"] if "started" in busy else None
    if ran is not None:
        text += f", which has run for {span(ran)}"
    if expected and ran is not None and expected > ran:
        text += (f". About {span(expected - ran)} is left: such runs of this campaign took {span(expected)} at the "
                 "median")
    else:
        text += ". The time left is unknown"
    if queued := busy.get("queued"):
        text += (f". {queued} other GPU command{'s wait' if queued > 1 else ' waits'} too, and the GPU goes to any one "
                 "of them first")
    return text + ". This command starts when the GPU is free; the run in progress is not disturbed."


def single_steps(row: dict, limits) -> str:
    """The single-step checks of one practice row, for the agent."""
    found, steps, parts = row["checks"], limits.steps, []
    if "step_error" in found:
        parts += [f"step error {found['step_error']:.2e} at step {found['step']} ({steps.error:.2e})",
                  f"bias {found['bias']:.2f} ({steps.bias:.2f})"]
    pair = lambda diff: f"{diff['mean']:.4g} / {diff['worst']:.4g}"
    if "decode" in found:
        parts.append(f"decode of the original's last state {pair(found['decode'])}")
    if "loop" in found:
        parts.append(f"loop {pair(found['loop'])}")
    elif "step_error" in found:
        parts.append("loop not drawn")
    parts.append(f"backstop {pair(row)} ({steps.backstop_mean:.4g} / {steps.backstop_worst:.4g})")
    line = "      single steps: " + ", ".join(parts)
    if found["failed"]:
        line += f". Fails: {', '.join(found['failed'])}"
    return line + (f"\n      the checks failed: {found['error'][-1500:]}" if "error" in found else "")


def timings_text(speed: dict, looks: list[dict], rule: Rule, passes: int, one_arm: bool = False) -> str:
    """How many times the test timed each hidden prompt, and what each look at the gain found. A test looks first
    after ``passes`` timings. ``one_arm``: the test timed your commit alone, against stored times of the best."""
    low, high = speed["timings"]
    arms, fresh = (" of your commit", "your commit again in a fresh process") if one_arm else (
        " in each arm", "both arms again in a fresh pair of processes")
    text = f"Each hidden prompt ran {low if low == high else f'{low} to {high}'} times{arms}."
    if looks:
        text += " The looks at the gain: " + "; ".join(
            f"look {look['look']} after {look['timings']} timings{arms}"
            + (f" and a fresh process, {look['extra_seconds']:.0f} s more" if look["extra_seconds"] else "")
            + f": {look['improvement']:.2%} ± {look['uncertainty']:.2%}, needed {look['needed']:.2%}, "
            + look["outcome"]
            for look in looks) + "."
    return text + (f" A test looks at the gain after {passes} timings of every kind. While the gain is neither "
                   f"kept nor out of reach, it loads {fresh}, times the kinds there, most those whose timings spread "
                   f"most for the time of one run, for at most {rule.extra_seconds:.0f} s with the load, and looks "
                   f"again: {rule.looks} looks at most.")


def run_failures() -> tuple[type[Exception], ...]:
    """The failures of a GPU run or of the store that another try can cure: of a process, the file system, git, Modal
    and S3, and a run that failed or wrote a broken result. A HarnessError, which needs the user, and a bug, such as a
    KeyError, are not among them."""
    import modal
    from boto3.exceptions import Boto3Error
    from botocore.exceptions import BotoCoreError, ClientError

    return (OSError, RuntimeError, subprocess.SubprocessError, json.JSONDecodeError, modal.exception.Error,
            Boto3Error, BotoCoreError, ClientError)


def harness_failed(result: dict) -> bool:
    """Whether the harness failed in a test, which is no fault of the change."""
    return "harness_error" in result or result["arms"].get("best", {"status": "ok"})["status"] != "ok"


def load_text(result: dict) -> str:
    """How long the arms of a test took to load, or "" when the candidate did not load."""
    arms = result["arms"]
    mine = arms["candidate"].get("load_seconds")
    best = arms["best"].get("load_seconds") if "best" in arms else (stored_times(result) or {}).get("load_seconds")
    if mine is None:
        return ""
    return (f"Your commit loaded in {mine:.1f} s" + (f", the current best in {best:.1f} s" if best is not None else "")
            + ". A load includes the kernels that the code compiles then, unless an earlier load of the campaign "
            "compiled them from the same files.")


def mode_text(one_arm: bool, rule: Rule) -> str:
    """Which arms a test loads, for the agent."""
    if not one_arm:
        return ("This test loaded your commit and the current best side by side and timed them in turns (two arms, "
                "the campaign's --two-arms option).")
    return ("This test loaded your commit alone and compared its times with stored times of the current best on this "
            "GPU (one arm, the default). The times of the best were measured earlier, so the uncertainty of the gain "
            f"includes an allowance of {rule.drift:.1%} for a drift of the machine.")


def handoff_text(entry: dict) -> str:
    by = " (its closing message: it wrote no handoff)" if entry["by"] != "agent" else ""
    return f"## Session {entry['session']}{by}\n\n{entry['text']}"


class Campaign:
    def __init__(self, folder: Path, runner):
        self.folder, self.runner = folder, runner
        self.workspace = folder / "workspace"
        self.state = load_state((folder / "state.json").read_text())
        self.store = open_store(runner.store)
        self.option = self.state.get("option", "")  # the options of the target, kept for the whole campaign
        self.workload = self.state.get("workload", DEFAULT)  # and its workload
        self.limits = limits(self.state["target"], runner.gpu, self.option, self.workload)
        self.output = load_target(self.state["target"]).output  # the word for one output
        self.rule = Rule()
        self.records = []  # the attempts that this session stored, oldest first
        self.kept = False  # whether a test of this session was kept
        self.tests = 0  # the tests of this session
        self.chain = {}  # project and step, when this session is a step of a project
        self.stepped = False  # whether this session was a step of a project, which counts by the project's rules
        self.strategy = False  # whether this session is a strategy session
        self.direction = None  # the direction that this session named with `direction`, as "<list>.<direction>"
        self.handoff = None  # the note that the agent left for the next session
        self.last_diff = None  # the change of the last attempt stored, or the change that a step started from
        self.scripts = 0  # the scratch runs of this session
        self.step_runs = 0  # the scratch runs of the step of a project that this session is
        self.step_paid = 0.0  # what scratch runs had cost when that step started
        self.earlier = []  # the attempts of this campaign before this session
        # Each command of the agent runs in a thread of its own. It holds the lock while it reads or changes the
        # state and the workspace, and lets it go while it waits for a GPU run, so that other commands run then.
        self.lock, self.local = threading.Lock(), threading.local()
        self.answering = {}  # the thread that answers each request of the session, by the name of its file
        self.running = 0  # the GPU runs in progress
        self.testing = set()  # the series of the tests in progress: their best and their tree
        self.started = None  # when the session in progress started
        self.worked = False  # whether a session of the agent has cost anything since this process started
        self.stop_seen = None  # when this process found a stop request in the store
        self.stop_id = None  # and the id of that request
        self.stop_looked = 0.0  # when it last looked
        # In one arm: the stored times of the best that tests compare with, measured in this process, with "key", their
        # store key, and "commit", the best they time. A campaign that continues in a new process measures them again.
        self.times = None

    @classmethod
    def create(cls, folder: Path, target: str, runner, caps: dict, message: str = "",
               host: str = "laptop", start: str = "", option: str = "", workload: str = DEFAULT,
               release_memory: bool = False, two_arms: bool = False, model: str | None = None,
               effort: str | None = None) -> "Campaign":
        """``model`` and ``effort`` are those of the agent, by default the backend's. ``start`` holds patches to the
        starting code. With them, the first best is the code that they give. With
        ``release_memory``, every GPU run of the campaign returns cached GPU memory after each output. With
        ``two_arms``, a test loads the best and the candidate side by side and times them in turns; else it loads the
        candidate alone and compares its times with stored times of the best."""
        check(target, workload)
        folder.mkdir(parents=True)
        base = workspace.create(folder / "workspace", target)
        best = workspace.apply(folder / "workspace", start) if start else base
        agent.install_commands(folder / "workspace")
        state = {"id": folder.name, "target": target, "gpu": runner.gpu, "base": base, "best": best, "caps": caps,
                 "created": time.time(), "gpu_dollars": 0.0, "agent_dollars": 0.0, "run_dollars": None, "streak": 0,
                 "sessions": 0, "kept": 0, "baseline_s": None, "best_s": None, "profile": None, "final": None,
                 "message": message, "seconds": 0.0, "stopped": None, "saved": None, "host": host,
                 "strategy_due": bool(start), "strategy_sessions": [], "strategies": [], "projects": [],
                 "quick_repeats": QUICK_REPEATS, "timed_passes": TIMED_PASSES,
                 "model": model or AGENT_MODEL[backends.DEFAULT], "effort": effort or AGENT_EFFORT[backends.DEFAULT]} \
            | ({"option": option} if option else {}) | ({"workload": workload} if workload != DEFAULT else {}) \
            | ({"release_memory": True} if release_memory else {}) | ({"two_arms": True} if two_arms else {})
        (folder / "state.json").write_text(json.dumps(state, indent=1))
        return cls(folder, runner)

    @classmethod
    def restore(cls, folder: Path, runner) -> "Campaign":
        """Makes the folder of a campaign from what the store holds. The name of the folder is the id."""
        store, prefix = open_store(runner.store), f"campaigns/{folder.name}"
        state = store.get(f"{prefix}/state.json")
        workspace.restore(folder / "workspace", store.get(f"{prefix}/workspace.bundle"))
        agent.install_commands(folder / "workspace")
        (folder / "state.json").write_bytes(state)
        return cls(folder, runner)

    def save(self) -> None:
        (self.folder / "state.json").write_text(json.dumps(self.state, indent=1))

    def backup(self) -> None:
        """Saves the campaign to the store. A failure is printed and does not stop the campaign."""
        prefix = f"campaigns/{self.state['id']}"
        self.state["saved"], self.state["saved_at"] = time.strftime("%Y-%m-%d %H:%M:%S"), time.time()
        self.save()
        try:
            self.store.put(f"{prefix}/workspace.bundle", workspace.bundle(self.workspace))
            for path in (self.folder / "sessions").glob(f"{self.state['sessions']:03d}.*"):  # the last session
                self.store.put(f"{prefix}/sessions/{path.name}", path.read_bytes())
            # The state goes last, so that it never names a commit that the stored bundle does not have.
            self.store.put(f"{prefix}/state.json", json.dumps(self.state, indent=1).encode())
        except Exception as error:
            print(f"could not save the campaign to the store: {error!r}", flush=True)

    SPEND = ("gpu_dollars", "run_dollars", "final_dollars", "scratch_runs", "scratch_seconds", "scratch_dollars")

    def store_spend(self) -> None:
        """Brings the GPU spend and the time in the stored state up to date during a session, so that the status
        of a running campaign shows them. The rest of the stored state stays as the last backup left it."""
        key = f"campaigns/{self.state['id']}/state.json"
        try:
            if not self.store.exists(key):
                return
            stored = json.loads(self.store.get(key))
            stored |= {name: self.state[name] for name in self.SPEND if name in self.state}
            self.store.put(key, json.dumps(stored | {"seconds": self.seconds()}, indent=1).encode())
        except Exception as error:
            print(f"could not save the spend to the store: {error!r}", flush=True)

    @property
    def notes(self) -> list[str]:
        """The lines that the answer to the command of this thread starts with."""
        return self.local.__dict__.setdefault("notes", [])

    @property
    def evaluated(self) -> str | None:
        """The store prefix of the test that the command of this thread ran."""
        return getattr(self.local, "evaluated", None)

    @evaluated.setter
    def evaluated(self, out: str | None) -> None:
        self.local.evaluated = out

    @contextmanager
    def on_gpu(self):
        """Around a GPU run: the command of this thread lets the lock go until the run ends."""
        held = getattr(self.local, "held", False)
        self.running += 1
        if held:
            self.lock.release()
        try:
            yield
        finally:
            if held:
                self.lock.acquire()
            self.running -= 1

    @property
    def one_arm(self) -> bool:
        return not self.state.get("two_arms")

    def turn(self, what: str, verdicts: tuple[str, ...] = ()) -> Turn:
        """The turn on the GPUs of a run, ``what``, whose expected time is the median time of the attempts of this
        campaign with one of ``verdicts``."""
        times = [record["seconds"] for record in self.earlier + self.records
                 if record.get("verdict") in verdicts and record.get("seconds")]
        return Turn(what, statistics.median(times) if times else None, self.waiting)

    def waiting(self, busy: dict) -> None:
        """Tells the command of this thread at once that its GPU run waits, and for what: the client prints the
        notice of its request when it appears."""
        text = wait_text(busy, self.runner.gpu, time.time())
        if (request := getattr(self.local, "request", None)) is None:  # a run of the harness, between sessions
            return print(text, flush=True)
        notice = self.workspace / workspace.PRIVATE / "answers" / f"{request}.notice"
        draft = notice.with_suffix(".notice.tmp")
        draft.write_text((notice.read_text() if notice.exists() else "") + text + "\n")
        draft.rename(notice)

    def paid(self, *jobs: dict, turn: Turn | None = None) -> dict:
        """Runs jobs in one run and adds its cost to the campaign. Each job names the campaign, so its result does
        too."""
        with self.on_gpu():
            run = self.runner.run([job | {"campaign": self.state["id"]}
                                   | ({"release_memory": True} if self.state.get("release_memory") else {})
                                   for job in jobs], turn or self.turn("a run of the harness"))
        self.state["gpu_dollars"] += run.dollars
        self.state["run_dollars"] = run.dollars
        self.save()
        self.store_spend()
        return {"seconds": run.seconds, "dollars": run.dollars, "log": run.log}

    def seconds(self) -> float:
        """The time of the campaign: of its sessions, with the one in progress. A pause does not count."""
        return self.state["seconds"] + (time.time() - self.started if self.started else 0.0)

    def final_dollars(self) -> float:
        """What the final measurement is expected to cost: the most that one test with a full stage has cost, in one
        arm times the 2 ROUNDS loads of the final measurement. Until a test has run its full stage, a tenth of the GPU
        cap."""
        known = self.state.get("final_dollars")
        return 0.1 * self.state["caps"]["gpu_dollars"] if known is None else known

    def left(self) -> float:
        """The GPU budget that is left for sessions: the cap, less the spend so far and the expected cost of the
        final measurement, which runs after the loop and must fit in the cap too."""
        return self.state["caps"]["gpu_dollars"] - self.state["gpu_dollars"] - self.final_dollars()

    def spent(self) -> str | None:
        """Why the agent's GPU commands run nothing more: what is left of the GPU budget for sessions does not pay
        for one more run at the cost of the last one, or the time of the campaign is used. A GPU that costs nothing, as in a local
        campaign, uses no budget, so even a cap of 0 lets it run."""
        state, caps, left = self.state, self.state["caps"], self.left()
        paid = self.runner.price > 0
        # Each run in progress may cost as much as the last one.
        if left < 0 or left < (state.get("run_dollars") or 0.0) * (1 + self.running) or (left == 0 and paid):
            return "the GPU budget is used"
        if self.seconds() >= caps["hours"] * 3600:
            return "the time limit is reached"
        if self.stop_requested():
            return STOPPING
        return None

    def stop_requested(self) -> bool:
        """Whether ``sinter stop --finish`` asked the campaign to end. The store is read at most every STOP_POLL_S."""
        if self.stop_seen is None and time.time() - self.stop_looked >= STOP_POLL_S:
            self.stop_looked = time.time()
            try:
                self.stop_id = pending_stop(self.store, self.state)
                if self.stop_id:
                    self.stop_seen = time.time()
            except Exception as error:
                print(f"could not look for a stop request: {error!r}", flush=True)
        return self.stop_seen is not None

    def ending(self) -> tuple[str, int] | None:
        """The answer of a GPU command once the campaign is ending."""
        why = self.spent()
        return (ENDING.format(why=why[0].upper() + why[1:]), 1) if why else None

    def stop_reason(self) -> str | None:
        state, caps = self.state, self.state["caps"]
        if why := self.spent():
            return why
        # The budget is also used when what is left does not pay for one more session at the mean cost so far.
        # With less than that, the agent can start work and cannot test it.
        if self.left() < state["gpu_dollars"] / max(1, state["sessions"]):
            return "the GPU budget is used"
        if state["agent_dollars"] >= caps["agent_dollars"]:
            return "the agent budget is used"
        if state["streak"] >= caps["max_failures_in_a_row"]:
            return f"{caps['max_failures_in_a_row']} evaluations in a row kept no change"
        return None

    def caches(self) -> dict:
        """The compile caches of the two arms, so that a load does not compile every kernel again.

        The best has one cache for its commit. The candidate has one for this session, and it starts from the
        cache of the best. A job writes a cache from before its first hidden case.
        """
        best = self.cache(self.state["best"])
        candidate = f"caches/{self.state['id']}/session-{self.state['sessions'] + 1}.tar"
        return {"best": {"read": [best], "write": best}, "candidate": {"read": [best, candidate], "write": candidate}}

    def cache(self, commit: str) -> str:
        """The store key of the compile cache of a commit that was the best."""
        return f"caches/{self.state['id']}/{commit}.tar"

    # The agent's commands. Each returns the text that the agent sees, and an exit code.

    def evaluate(self, what: str, candidate: Path, work: Path, **fields) -> tuple[str, dict, dict]:
        """Runs one evaluation: of the candidate alone against the stored times of the best in one arm."""
        out = f"{what}/{self.state['target']}/{new_id()}"
        best = None if self.one_arm else workspace.export(self.workspace, self.state["best"], work / "best")
        times = {"best_times": self.times} if self.one_arm else {}
        kind, verdicts = ("test", ("kept", "rejected")) if what == "attempts" else ("checkpoint", ("checkpoint",))
        run = self.paid(evaluation_job(self.state["target"], self.runner.gpu, out, best, candidate, self.option,
                                       self.workload, **fields, **times),
                        turn=self.turn(f"{kind} {out.rsplit('/', 1)[1]}", verdicts))
        test = out.rsplit("/", 1)[1]
        self.evaluated = out
        self.notes.append(f"Test {test}. `.harness/bin/kb test {test}` shows this answer again.")
        return out, read_result(self.runner.store, out), run

    def failure(self, out: str, arm: dict) -> str:
        """What the agent may see of a failed candidate: the error, and the log up to the end of the practice cases."""
        if arm["failed_in"] == "hidden":
            return "The candidate failed on a hidden case. No detail is given for hidden cases."
        log = self.store.get(f"{out}/logs/candidate.log")[:arm["public_log_bytes"]].decode(errors="replace")
        return f"The candidate failed ({arm['status']}) during {arm['failed_in']}:\n{arm['error']}\nLog:\n{log[-3000:]}"

    def checks(self) -> dict:
        """The single-step checks of the candidate in a test, for a target with step limits on this GPU type."""
        if not self.limits.steps:
            return {}
        return {"checks": {"arms": ["candidate"], "limits": asdict(self.limits)}}

    def practice_table(self, result: dict, times: str) -> str:
        steps, rows = self.limits.steps, practice_report(result, self.limits)
        size = max([11] + [len(row["size"]) + 2 for row in rows])
        lines = [f"{'kind':<6}{'size':<{size}}{'mean':>9}{'worst':>9}  {'pass':<6}" + (f"{'rule':<5}" if steps else "")
                 + f"{'best s':>8}{'yours s':>9}"]
        for row in rows:
            rule = f"{row['rule'] or '-':<5}" if steps else ""
            lines.append(f"{row['kind']:<6}{row['size']:<{size}}{row['mean']:>9.4g}{row['worst']:>9.4g}  "
                         f"{str(row['pass']):<6}{rule}{row['best_seconds'] or 0:>8.3f}{row['candidate_seconds']:>9.3f}")
            if "checks" in row:
                lines.append(single_steps(row, self.limits))
        lines.append(f"Allowed: mean {self.limits.mean:.4g}, worst {self.limits.worst:.4g}. {times}")
        if steps:
            lines.append(f"Rule A passes one {self.output} within these limits. Rule B passes one {self.output} "
                         "outside them when its single steps pass the checks, with the limits in brackets.")
        group = {case["id"]: case["group"] for case in result["cases"]}
        practice = lambda arm: [run for run in result["arms"].get(arm, {}).get("runs", [])
                                if group[run["case"]] == "practice"]
        times = stored_times(result)
        used = memory([times] if times else practice("best"), practice("candidate"), self.rule)
        if used["best_bytes"]:
            lines.append(f"Peak GPU memory on these {self.output}s: best {used['best_bytes'] / 2**30:.1f} GiB, yours "
                         f"{used['candidate_bytes'] / 2**30:.1f} GiB. Allowed over all kinds: "
                         f"{1 + self.rule.more_memory:.2f} times the best.")
        return "\n".join(lines)

    def profile_answer(self, out: str) -> str:
        """The profiles of the two arms of a test, side by side, and how to read them again."""
        text = comparison(read_test_profiles(self.store, out))
        return f"{text}\nRead this again with `.harness/bin/kb profile {out.rsplit('/', 1)[1]}`." if text else ""

    def quick_answer(self, out: str, result: dict) -> tuple[str, int]:
        """What the agent sees of the practice cases of a test, with the profiles of the two arms, or in one arm with
        the profile of the best from the start of the session."""
        if harness_failed(result):
            return "The harness failed. This is not a fault of your change. Try again.", 1
        arm = result["arms"]["candidate"]
        if arm["status"] != "ok" and arm["failed_in"] != "hidden":
            return self.failure(out, arm), 1
        self.lend_profile(out, result)
        table = self.practice_table(result, f"Each practice prompt ran {self.state['quick_repeats']} times. The time "
                                            "is the mean of the runs after the first.")
        return "\n\n".join(part for part in (table, load_text(result), self.profile_answer(out)) if part), 0

    def lend_profile(self, out: str, result: dict) -> None:
        """In one arm, the profile of the best's practice output of the profiled kind, from the start of the session,
        goes with the test, so that its answer and `kb profile` set the candidate's profile next to it."""
        profiled = f"{out}/profiles/candidate.json"
        times = stored_times(result)
        if times is None or not self.store.exists(profiled) or self.state.get("profile_commit") != times["commit"]:
            return
        kind = json.loads(self.store.get(profiled)).get("kind")
        if profile := self.profiles().get(str(kind)):
            self.store.put(f"{out}/profiles/best.json", json.dumps(profile | {"stored": self.state["profile"]},
                                                                   indent=1).encode())

    def timed_best(self) -> str | None:
        """In one arm, makes sure that the stored times of the current best were measured in this process. Returns
        the answer of a test that cannot run without them."""
        if not self.one_arm or (self.times or {}).get("commit") == self.state["best"]:
            return None
        try:
            self.measure_best()
            return None
        except run_failures() as error:
            print(f"could not time the best: {error!r}", flush=True)
            return (f"The harness could not time the current best, which a test compares with: {error}. This is not a "
                    "fault of your change. Try again.")

    def measure_best(self) -> None:
        """In one arm: times the best alone, as a test times a candidate, and stores its times for the tests to
        compare with."""
        out, commit = f"baselines/{self.state['target']}/{new_id()}", self.state["best"]
        with scratch() as work:
            best = workspace.export(self.workspace, commit, Path(work) / "best")
            job = evaluation_job(self.state["target"], self.runner.gpu, out, None, best, self.option, self.workload,
                                 practice_repeats=self.state["quick_repeats"], passes=self.state["timed_passes"],
                                 save_images=[], caches={"best": self.caches()["best"]})
            job["arms"] = {"best": job["arms"]["candidate"]}
            self.paid(job, turn=self.turn("a timing of the current best"))
            result = read_result(self.runner.store, out)
            if "harness_error" in result or result["arms"]["best"]["status"] != "ok":
                why = result.get("harness_error") or result["arms"]["best"]["error"]
                raise RuntimeError(f"its run {out} failed: {str(why)[-2000:]}")
            self.keep_times(times_of(result, self.limits, "best"), job, best, out, commit)

    def keep_times(self, times: dict, job: dict, code: Path, source: str, commit: str) -> None:
        """Stores ``times`` as those of the best, ``commit``, whose code is in ``code``."""
        key = times_key(job, code, source.rsplit("/", 1)[1])
        made = times | {"commit": commit, "campaign": self.state["id"], "source": source, "created": time.time()}
        self.store.put(key, json.dumps(made, indent=1).encode())
        self.times = made | {"key": key}

    def record(self, attempt: str, commit: str, verdict: str, reasons: list[str], decision: dict, run: dict,
               hypothesis: str | None = None, parent: str | None = None, **fields) -> dict:
        """Stores one attempt of this session, with its change against ``parent``, by default the current best, and
        ``fields``."""
        parent = parent or self.state["best"]
        # A step of a project works on the direction of the project, unless this session named another.
        direction = self.direction or (self.chain and self.open_project() or {}).get("direction")
        record = {"id": attempt, "target": self.state["target"], "gpu": self.runner.gpu,
                  "campaign": self.state["id"], "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                  "created_at": time.time(), "parent": parent, "commit": commit,
                  "hypothesis": hypothesis or workspace.subject(self.workspace, commit),
                  "verdict": verdict, "reasons": reasons, "decision": decision,
                  "seconds": run["seconds"], "dollars": run["dollars"], "special_note": None,
                  "direction": direction, "workload": self.workload} | self.chain | fields
        self.last_diff = workspace.diff(self.workspace, parent, commit)
        write_attempt(self.store, record, self.last_diff)
        self.records.append(record)
        return record

    def failed(self) -> None:
        """Counts a session that kept nothing. A step of a project counts when the project ends."""
        if not self.stepped:
            self.add_failure()

    def add_failure(self) -> None:
        """One more evaluation in a row with no kept change. Every ``STRATEGY_EVERY`` of them, the next session is a
        strategy session."""
        self.state["streak"] += 1
        if self.state["streak"] % STRATEGY_EVERY == 0:
            self.state["strategy_due"] = True

    def directions(self, final: bool = False) -> tuple[str, int]:
        """Checks the list of directions that the agent wrote, and stores it. ``final``, at the end of the session,
        stores a list with problems too, as long as it has a direction and this session stored no list."""
        path = self.workspace / strategy.FILE
        text = path.read_text(errors="replace") if path.is_file() else ""
        found = strategy.problems(text) if text else [f"There is no file {strategy.FILE} in this folder."]
        lists, session = self.state.setdefault("strategies", []), self.state["sessions"] + 1
        if found and not (final and strategy.parse(text) and not self.listed(lists)):
            return "The list is not stored.\n" + "\n".join(f"- {problem}" for problem in found), 1
        if self.listed(lists):  # a second run in the same session replaces the list of the first
            lists.pop()
        lists.append(strategy.entry(len(lists) + 1, session, text))
        self.store.put(strategy.key(self.state["id"], len(lists)), text.encode())
        self.save()
        return f"List {len(lists)} is stored, with {len(lists[-1]['directions'])} directions.", 0

    def listed(self, lists: list[dict]) -> bool:
        """Whether this session has stored a list."""
        return bool(lists) and lists[-1]["session"] == self.state["sessions"] + 1

    def choose_direction(self, arguments: list[str]) -> tuple[str, int]:
        """Names the direction of the current list that this session works on."""
        lists = self.state.get("strategies", [])
        if not lists:
            return "There is no list of directions yet.", 1
        numbers = [direction["n"] for direction in lists[-1]["directions"]]
        if len(arguments) != 1 or not arguments[0].isdigit() or int(arguments[0]) not in numbers:
            return f"Name one direction of list {lists[-1]['n']}: a number from 1 to {max(numbers)}.", 1
        self.direction = f"{lists[-1]['n']}.{arguments[0]}"
        return f"This session works on direction {self.direction}. Its attempts are listed under it.", 0

    def write_handoff(self, arguments: list[str]) -> tuple[str, int]:
        """Keeps the agent's note for the next session. A second note replaces the first."""
        text = " ".join(arguments).strip()
        if not text:
            return 'Give the note: .harness/bin/handoff "<text>".', 1
        self.handoff = text
        return "The handoff is saved. The next session reads it first.", 0

    def keep_handoff(self, report: dict) -> None:
        """Stores the note of this session for the next ones: the agent's, or else the session's closing message.
        A session that failed before it did anything, for example at a usage limit, leaves none."""
        if not self.handoff and report.get("is_error") and not self.tests and not self.strategy:
            return
        closing = " ".join(str(report.get("result") or "").split())
        entry = {"session": self.state["sessions"] + 1, "by": "agent" if self.handoff else "closing message",
                 "text": self.handoff or closing or "The session ended with no message."}
        self.state["handoffs"] = self.state.get("handoffs", []) + [entry]

    def handoffs(self) -> str:
        """The section of the briefing with the newest handoff. ``kb handoffs`` shows all of them."""
        kept = self.state.get("handoffs", [])
        if not kept:
            return ""
        earlier = ", ".join(str(entry["session"]) for entry in kept[:-1])
        older = (f" The handoffs of earlier sessions ({earlier}) are in `.harness/bin/kb handoffs`, newest first, "
                 "and `.harness/bin/kb handoffs <session>` shows one." if earlier else "")
        return ("# The last handoff\n\nThe note that the last session left for you. Read it before you choose what to "
                f"do, and do not check again what it says did not work.{older}\n\n" + handoff_text(kept[-1]))

    def handoff_answer(self, arguments: list[str]) -> str:
        """``kb handoffs [<session>]``: every handoff, newest first, or the one of a session."""
        kept = self.state.get("handoffs", [])
        if arguments:
            found = [entry for entry in kept if [str(entry["session"])] == arguments]
            return handoff_text(found[0]) if found else f"No handoff of session {' '.join(arguments)}."
        return "\n\n".join(map(handoff_text, reversed(kept))) or "No handoff yet."

    def plan(self) -> str:
        """The section of the briefing on the current list of directions, with what happened to each since."""
        lists = self.state.get("strategies", [])
        if not lists:
            return ""
        listed = lists[-1]
        text = self.store.get(strategy.key(self.state["id"], listed["n"])).decode().strip()
        mine = [record for record in attempts(self.store, self.state["target"])
                if record.get("campaign") == self.state["id"]]
        return (f"# Directions\n\nSession {listed['session']} wrote this ranked list of directions (list "
                f"{listed['n']}). Choose a direction from it, or one of your own. When you work on one, run "
                "`.harness/bin/direction <number>` before your test, so that the list shows how it ended. Any session "
                f"can store a new list: write it to `{strategy.FILE}` and run `.harness/bin/directions`. "
                f"`.harness/bin/kb strategy` shows the earlier lists.\n\n{text}\n\nThe attempts since, by "
                f"direction:\n{strategy.progress(listed, mine, self.state.get('projects', []))}")

    def earlier_lists(self) -> str:
        """The lists of earlier strategy sessions for a strategy session: what happened to each direction, and the
        whole of the latest list."""
        lists = self.state.get("strategies", [])
        if not lists:
            return ""
        mine = [record for record in attempts(self.store, self.state["target"])
                if record.get("campaign") == self.state["id"]]
        parts = ["# Earlier lists\n\nThe strategy sessions of this campaign wrote these lists before. Revise them: "
                 "use what the attempts since have shown, drop or change the directions that failed, and add new "
                 "ones. Do not write the same list again. `.harness/bin/kb strategy <list>` shows a whole list."]
        projects = self.state.get("projects", [])
        parts += [f"List {listed['n']}, from session {listed['session']}:\n"
                  f"{strategy.progress(listed, mine, projects)}" for listed in lists]
        latest = self.store.get(strategy.key(self.state["id"], lists[-1]["n"])).decode().strip()
        return "\n\n".join(parts + [f"The whole of list {lists[-1]['n']}:\n\n{latest}"])

    # Projects: one large change that runs for many sessions.

    def open_project(self) -> dict | None:
        return next((project for project in self.state.get("projects", []) if project["status"] == "open"), None)

    def start_project(self, arguments: list[str]) -> tuple[str, int]:
        """Opens a project from the files of this session. This session is its first step. An open project is
        closed, and counts as one failure unless a test of it was kept."""
        if (old := self.open_project()) and old["session"] == self.state["sessions"] + 1:
            return f"This session opened project {old['name']!r}. Do its first step.", 1
        if len(arguments) != 2 or not all(argument.strip() for argument in arguments):
            return 'Give a name and a plan: .harness/bin/project "<name>" "<plan>".', 1
        name, plan = (argument.strip() for argument in arguments)
        if len(name) > 100 or len(plan) > 4000:
            return "The name may have at most 100 characters, and the plan at most 4000.", 1
        replaced = ""
        if old:
            replaced = (f" {self.leave(old, f'project {name!r} replaced it')} The files of its last step are still "
                        "in this folder: to start from the current best, run `.harness/bin/git reset --hard` and "
                        "`.harness/bin/git clean -fd`.")
            self.last_diff = None  # the files of the open project are the new project's
        project = {"id": new_id(), "name": name, "plan": plan, "direction": self.direction,
                   "session": self.state["sessions"] + 1, "step": 0, "misses": 0, "last": None,
                   "status": "open", "reason": None, "steps": []}
        self.state.setdefault("projects", []).append(project)
        self.chain, self.stepped = {"project": project["id"], "step": 1}, True
        self.save()
        return (f"Project {name!r} is open. This session is step 1 of {STEPS_PER_PROJECT}. Store its files with "
                '.harness/bin/checkpoint <kinds> "<what this step did>", or test them with a full test.' + replaced), 0

    def begin_step(self) -> str:
        """Makes this session the next step of the open project, with the files of its last step. Returns what
        the briefing says about those files."""
        project = self.open_project()
        if not project:
            return ""
        self.chain, self.stepped = {"project": project["id"], "step": project["step"] + 1}, True
        if not project["last"]:
            return "No step of this project stored files. This step starts from the current best."
        last = json.loads(self.store.get(f"attempts/{self.state['target']}/{project['last']}/record.json"))
        if last["verdict"] == "kept":
            return f"The last step ended with a kept test, attempt {project['last']}: its files are the current best."
        change = self.store.get(f"attempts/{self.state['target']}/{project['last']}/change.diff").decode()
        if not change:
            return f"The last step, attempt {project['last']}, changed no file. This step starts from the current best."
        if not workspace.apply_diff(self.workspace, change):
            return (f"The files of attempt {project['last']}, the last step, do not apply to the current best. Read "
                    f"them with `.harness/bin/kb diff {project['last']}` and make the edits by hand.")
        self.last_diff = change
        return f"The files of attempt {project['last']}, the last step, are in this folder, not committed."

    def checkpoint(self, arguments: list[str]) -> tuple[str, int]:
        """The quick stage on the files of a step of a project. It stores them when every image is correct."""
        project = self.open_project()
        if not project or self.chain.get("project") != project["id"]:
            return 'A checkpoint is for a step of a project. Open one with .harness/bin/project "<name>" "<plan>".', 1
        if ended := self.ending():
            return ended
        kinds, what, wrong = self.named_kinds(arguments)
        if wrong:
            return wrong, 1
        if not what:
            return 'Say what this step did: .harness/bin/checkpoint <kinds> "<one sentence>".', 1
        commit = self.commit_files(what)
        if commit == self.state["best"]:
            if not self.step_runs:
                return ("Nothing to store. The files are the same as the current best. A step with no change of the "
                        "code needs a scratch run."), 1
            # A step of scratch runs only: there is nothing to test, and the sentence holds what the step found.
            self.record(new_id(), commit, "checkpoint", [f"no change of the code; {self.step_runs} scratch runs"],
                        {}, {"seconds": 0.0, "dollars": 0.0}, what)
            return (f"The checkpoint is stored, with no change of the code and no test: step {self.chain['step']} of "
                    f"{STEPS_PER_PROJECT} of project {project['name']!r}."), 0
        if why := self.timed_best():
            return why, 1
        self.tests += 1
        with scratch() as work:
            candidate = workspace.export(self.workspace, commit, Path(work) / "candidate")
            out, result, run = self.evaluate("checks", candidate, Path(work), groups=["practice"], kinds=kinds,
                                             practice_repeats=self.state["quick_repeats"], profile=kinds[0],
                                             caches=self.caches(), **self.checks())
        quick, code = self.quick_answer(out, result)
        if harness_failed(result):
            return quick, code
        rows = practice_report(result, self.limits) if not code else []
        if code or not all(row["pass"] for row in rows):
            return (f"{quick}\nThe checkpoint failed: the {self.output}s must all be correct. Nothing is stored. "
                    "Fix the files and run checkpoint again."), 1
        self.record(out.rsplit("/", 1)[1], commit, "checkpoint", [f"the {self.output}s of the quick stage are correct"],
                    {"practice": rows}, run, what)
        return (f"{quick}\nThe checkpoint is stored: step {self.chain['step']} of {STEPS_PER_PROJECT} of project "
                f"{project['name']!r}. The files stay in this folder, committed. The next step starts from the files "
                "that this step ends with."), 0

    def close_step(self, project: dict, records: list[dict]) -> None:
        """Adds the step of this session to the open project, with the attempts that it stored, and closes the
        project when it is done. The next step starts from the files of the last attempt."""
        verdicts = [record["verdict"] for record in records]
        project["step"] = self.chain["step"]
        dollars = self.state.get("scratch_dollars", 0.0) - self.step_paid
        last = records[-1] if records else None
        project["steps"].append({"step": self.chain["step"], "attempt": last and last["id"],
                                 "outcome": ", ".join(verdicts) or "nothing stored",
                                 "what": last["hypothesis"] if last else "", "scratch_runs": self.step_runs,
                                 "scratch_dollars": dollars})
        self.start_step()
        if last:
            project["last"] = last["id"]
        correct = lambda record: all((record.get("decision", {}).get("correct") or {"none": False}).values())
        if any(verdict in ("checkpoint", "kept") or (verdict == "rejected" and correct(record))
               for verdict, record in zip(verdicts, records)):
            project["misses"] = 0
        elif not verdicts or any(verdict != "error" for verdict in verdicts):  # a harness failure is no fault
            project["misses"] += 1
        if project["misses"] >= PROJECT_MISSES:
            self.end_project(project, f"{PROJECT_MISSES} steps in a row ended with no correct checkpoint")
        elif project["step"] >= STEPS_PER_PROJECT:
            self.end_project(project, f"it used its {STEPS_PER_PROJECT} steps")

    def start_step(self) -> None:
        """Counts the scratch runs of a step of a project from here."""
        self.step_runs, self.step_paid = 0, self.state.get("scratch_dollars", 0.0)

    def end_project(self, project: dict, reason: str) -> str:
        """Closes a project. It counts as one failure unless a test of it was kept. Returns what the agent sees."""
        project["status"], project["reason"] = ("kept" if project.get("kept") else "closed"), reason
        if project["status"] == "kept":
            return f"Project {project['name']!r} is closed. A test of it was kept."
        self.add_failure()
        return f"Project {project['name']!r} is closed, and counts as one evaluation with no kept change."

    def step_records(self, project: dict) -> list[dict]:
        return [record for record in self.records if record.get("project") == project["id"]]

    def leave(self, project: dict, reason: str) -> str:
        """Ends the open project during this session. A step of it that this session was, and that stored an
        attempt, counts first."""
        if self.chain.get("project") == project["id"] and (records := self.step_records(project)):
            self.close_step(project, records)
        self.chain = {}
        self.start_step()
        return self.end_project(project, reason) if project["status"] == "open" else (
            f"Project {project['name']!r} is closed: {project['reason']}.")

    def close_project(self, arguments: list[str]) -> tuple[str, int]:
        """The agent ends the project of this session. The rest of the session is no step of a project."""
        project = self.open_project()
        if not project or self.chain.get("project") != project["id"]:
            return "No project is open in this session.", 1
        reason = " ".join(arguments).strip()
        if not reason:
            return 'Say why the project ends: .harness/bin/end-project "<why>".', 1
        text = self.leave(project, reason)
        self.save()
        return f"{text} This session is no step of a project from now on.", 0

    def end_step(self, lost: bool) -> None:
        """Counts the step of a project that this session was. A session that failed and stored nothing, for
        example at a usage limit, is no step."""
        project = self.open_project()
        if not project or self.chain.get("project") != project["id"]:
            return
        records = self.step_records(project)
        if not (lost and not records):
            self.close_step(project, records)

    def project_plan(self, files: str) -> str:
        """The section of the briefing on the open project. ``files`` says what this step starts from."""
        project = self.open_project()
        if not project:
            return ""
        direction = f", direction {project['direction']}" if project.get("direction") else ""
        steps = "\n".join(f"- step {step['step']}, {step['outcome']}"
                          + (f", attempt {step['attempt']}" if step["attempt"] else "")
                          + (f", {step['scratch_runs']} scratch runs" if step.get("scratch_runs") else "")
                          + (f": {step['what']}" if step["what"] else "") for step in project["steps"])
        return (f"# The open project\n\nProject {project['name']!r}, opened in session {project['session']}"
                f"{direction}. Its plan:\n\n{project['plan']}\n\nThis session is step {project['step'] + 1} of "
                f"{STEPS_PER_PROJECT}. {files} Go on with the plan. Steps in a row with no correct checkpoint: "
                f"{project['misses']} of {PROJECT_MISSES}.{' A test of it was kept.' if project.get('kept') else ''}"
                f"\n\nThe steps so far:\n{steps or 'none'}")

    def named_kinds(self, arguments: list[str]) -> tuple[list[str], str, str]:
        """The kinds that the first words name (the first kind when none), the other words on one line, and what is
        wrong. One line, because the record of a commit keeps only its subject, which ends at the first blank line."""
        known = [case.kind for case in practice_cases(self.state["target"], self.workload)]
        named = list(takewhile(lambda word: word == "all" or word in known or word.isdigit(), arguments))
        kinds = known if "all" in named else named or known[:1]
        unknown = ", ".join(kind for kind in kinds if kind not in known)
        return kinds, " ".join(" ".join(arguments[len(named):]).split()), unknown and (
            f"No kind {unknown}. Name kinds from {known[0]} to {known[-1]}, or `all`.")

    def commit_files(self, message: str) -> str | None:
        """Commits the changes but the placeholders with ``message``. The head, or None for changes with no message."""
        workspace.drop_placeholders(self.workspace)
        if not (clean := workspace.is_clean(self.workspace)) and message:
            workspace.git(self.workspace, "add", "-A")
            workspace.git(self.workspace, "-c", "user.name=agent", "commit", "-q", "-m", message)
        return workspace.head(self.workspace) if clean or message else None

    def keep_unfinished(self) -> None:
        """Stores the files that a session ends with as an attempt, when no attempt of it holds them. The next
        step of a project starts from them."""
        tested = workspace.head(self.workspace)  # the commit of a test that gave no verdict has the hypothesis
        commit = self.commit_files("unfinished work")
        # Files that the last attempt, or the attempt that a step started from, holds make no new attempt.
        if commit != self.state["best"] and workspace.diff(self.workspace, self.state["best"], commit) != self.last_diff:
            named = workspace.subject(self.workspace, tested) if tested != self.state["best"] else None
            self.record(new_id(), commit, "unfinished", ["the session ended with these files untested"], {},
                        {"seconds": 0.0, "dollars": 0.0}, named)

    def test(self, arguments: list[str]) -> tuple[str, int]:
        """The quick stage on the kinds that the agent names, then every kind."""
        if ended := self.ending():
            return ended
        kinds, hypothesis, wrong = self.named_kinds(arguments)
        if wrong:
            return wrong, 1
        if not (commit := self.commit_files(hypothesis)):
            return 'Give your hypothesis: .harness/bin/test <kinds> "<hypothesis>".', 1
        if commit == self.state["best"]:
            return "Nothing to test. The files are the same as the current best.", 1
        # The earlier tests of the same files against the same best: their runs pool with this test's, and their
        # looks count, so that a repeat adds runs and is no new draw.
        if why := self.timed_best():
            return why, 1
        parent, tree = self.state["best"], workspace.tree(self.workspace, commit)
        # In one arm, the tests of a series compare with the same stored times of the best.
        key = f"{parent}:{tree}" + (f":{self.times['key']}" if self.one_arm else "")
        if key in self.testing:
            return ("A test of the same files against the same best is running. A test after it pools its runs with "
                    "that test's."), 1
        self.tests += 1
        series = self.state.setdefault("series", {}).setdefault(key, [])
        pooled = [{"test": earlier["test"], "kinds": self.own_runs(earlier["test"])} for earlier in series]
        self.testing.add(key)
        try:
            with scratch() as work:
                candidate = workspace.export(self.workspace, commit, Path(work) / "candidate")
                stop = {"limits": asdict(self.limits), "rule": asdict(self.rule)}
                out, result, run = self.evaluate("attempts", candidate, Path(work), quick=kinds, stop=stop,
                                                 practice_repeats=self.state["quick_repeats"],
                                                 passes=self.state["timed_passes"], profile=kinds[0],
                                                 caches=self.caches(), pooled=pooled,
                                                 first_look=series[-1]["look"] + 1 if series else 1, **self.checks())
                decision = decide(result, self.limits, self.rule)
                if decision["verdict"] == "kept" and self.state["best"] == parent and self.one_arm:
                    # The runs of a kept test in one arm are the stored times of the new best.
                    self.keep_times(times_of(result, self.limits, "candidate"), result["job"], candidate, out, commit)
        finally:
            self.testing.discard(key)
        quick, code = self.quick_answer(out, result)
        stopped = result.get("arms", {}).get("candidate", {}).get("stopped") or {}
        if code or stopped.get("stage") == "quick":  # no verdict: the session goes on
            why = f"\nThe test ended after the quick stage: {stopped['why']}." if stopped else ""
            return f"{quick}{why}\nNo attempt is recorded. The files stay in this folder, committed.", 1
        moved = self.state["best"] != parent  # another test was kept while this one ran
        if decision["verdict"] == "kept" and moved:
            decision |= {"verdict": "rejected", "reasons": [
                f"another test was kept while this test ran: commit {self.state['best'][:12]} is the current best now, "
                f"and this test measured against {parent[:12]}. Test the files again against the current best."]}
        test = out.rsplit("/", 1)[1]
        self.record(test, commit, decision["verdict"], decision["reasons"], decision, run, parent=parent, tree=tree,
                    pooled=[earlier["test"] for earlier in series])
        text = [f"Verdict: {decision['verdict']}."] + [f"- {reason}" for reason in decision["reasons"]]
        speed = decision.get("speed", {})
        if "look" in speed:
            series.append({"test": test, "look": speed["look"]})
        if "improvement" in speed and pooled:
            text.append(f"This test pooled its runs with those of {len(pooled)} earlier "
                        f"test{'s' if len(pooled) > 1 else ''} of the same files against the same best ("
                        + ", ".join(earlier["test"] for earlier in pooled) + "): the gain below is over all of them, "
                        "each pair of processes counting the same, and the looks of the earlier tests count, so this "
                        f"test looked first at look {result['job']['first_look']}.")
        if "improvement" in speed:
            # In one arm the final measurement loads each version alone ROUNDS times: 2 ROUNDS such runs.
            final = run["dollars"] * (2 * ROUNDS if self.one_arm else 1)
            self.state["final_dollars"] = max(final, self.state.get("final_dollars") or 0.0)
            if self.state["baseline_s"] is None:
                self.state["baseline_s"] = self.state["best_s"] = speed["best_s"]
            if decision["verdict"] == "kept" and not moved:  # the gain of one host: two hosts' times do not compare
                self.state["best_s"] *= speed["candidate_s"] / speed["best_s"]
            hidden = decision.get("rules", {}).get("hidden")
            rules = f" ({hidden['A']} by rule A, {hidden['B']} by rule B)" if hidden else ""
            passed = "pass" if decision["correct"]["hidden"] else "fail"
            shared = ", each by its share" if "share" in speed["kinds"][0] else ""
            text.append(f"Hidden prompts: {self.output}s {passed}{rules}. Faster by "
                        f"{measured(speed)} on average over the {len(speed['kinds'])} kinds{shared}. The slowest "
                        f"kind is {speed['slowest_kind']}: {speed['slowest_change']:+.1%}.")
            text.append(timings_text(speed, result["arms"]["candidate"].get("looks", []), self.rule,
                                     self.state["timed_passes"], self.one_arm))
            text.append(mode_text(self.one_arm, self.rule))
            text.append("The hidden prompt of each kind:\n" + kind_table(speed["kinds"]))
        if result["arms"]["candidate"]["status"] != "ok":
            text.append(self.failure(out, result["arms"]["candidate"]))
        text.append("The practice prompts of the quick stage:\n" + quick)
        if decision["verdict"] == "kept":
            cache = self.caches()["candidate"]["write"]  # the key of this session, taken before the best changes
            self.state |= {"best": commit, "streak": 0, "kept": self.state["kept"] + 1}
            if self.store.exists(cache):  # the compile cache of the candidate is the one of the new best
                self.store.put(self.caches()["best"]["write"], self.store.get(cache))
            self.kept = True
            if project := self.chain and self.open_project():
                project["kept"] = True
            files = "This commit is the current best, and the next test measures against it."
        else:
            files = "Your files stay in this folder"
            if workspace.head(self.workspace) == commit:  # else a later command committed files on top of it
                workspace.git(self.workspace, "reset", "-q", self.state["best"])  # the files stay
                files += ", not committed"
            files += (". To start from the current best, run `.harness/bin/git reset --hard` and "
                      "`.harness/bin/git clean -fd`.")
        self.save()
        # The verdict is also the last line, for an agent that reads only the end of a long answer.
        return "\n".join(text + [f"Verdict: {decision['verdict']}. {files}"]), 0

    def own_runs(self, test: str) -> list[dict]:
        """The runs of the hidden prompts of an earlier test, by kind, without the runs that it pooled."""
        result = read_result(self.runner.store, f"attempts/{self.state['target']}/{test}")
        return [{key: row[key] for key in ("kind", "best_runs", "candidate_runs", "processes", "best_processes")
                 if key in row} for row in hidden_report(result, self.limits)]

    def run_script(self, arguments: list[str]) -> tuple[str, int]:
        """Runs one script of the workspace on the GPU: no evaluation, no attempt. Its GPU time is paid."""
        if ended := self.ending():
            return ended
        cold = arguments[:1] == ["--cold"]
        arguments = arguments[cold:]
        warm = self.runner.warm and not cold  # on Modal each script has a sandbox of its own
        if not arguments:
            return "Name a script: .harness/bin/scratch [--cold] <script.py> [arguments].", 1
        with scratch() as work:
            code = workspace.snapshot(self.workspace, Path(work) / "code").resolve()
            scripts = self.workspace / workspace.SCRATCH
            if scripts.is_dir() and not scripts.is_symlink():
                shutil.copytree(scripts, code / workspace.SCRATCH, symlinks=True)
            script = (code / arguments[0]).resolve()
            if script.suffix != ".py" or not script.is_relative_to(code) or not script.is_file():
                return (f"No script {arguments[0]}. Name a .py file in this folder, outside .harness/, by its path "
                        "from the top of the folder."), 1
            self.scripts += 1
            self.step_runs += 1
            number, out = self.scripts, f"scratch/{self.state['target']}/{new_id()}"
            best = workspace.export(self.workspace, self.state["best"], Path(work) / "best")
            # The script reads the practice part of the originals.
            originals = base_job(self.state["target"], self.runner.gpu, self.option)["originals"]
            kind = "warm scratch run" if warm else "scratch run"
            with self.on_gpu():
                result, run = self.runner.scratch({"target": self.state["target"], "option": self.option,
                                                   "workload": self.workload, "campaign": self.state["id"],
                                                   "code": str(code), "best": str(best), "gpu": self.runner.gpu,
                                                   "originals": originals,
                                                   "script": str(script.relative_to(code)),
                                                   "arguments": arguments[1:], "seconds": SCRATCH_SECONDS}
                                                  | ({"warm": True} if warm else {}), self.turn(f"{kind} {number}"))
        self.charge_scratch(run, out, ran=True)
        self.store.put(f"{out}/result.json", json.dumps(
            {"campaign": self.state["id"], "session": self.state["sessions"] + 1, "arguments": arguments,
             "paid_seconds": run.seconds, "dollars": run.dollars}
            | {key: value for key, value in result.items() if key not in ("files", "logs")}, indent=1).encode())
        return self.script_answer(result, run, number)

    def script_answer(self, result: dict, run, number: int) -> tuple[str, int]:
        if "harness_error" in result:
            return f"The harness failed: {result['harness_error']}\nThis is not a fault of your script.", 1
        stopped = f", stopped at the time limit of {SCRATCH_SECONDS} s" if result["timed_out"] else ""
        text = [f"Exit code {result['exit_code']}{stopped}. The script ran {result['seconds']:.1f} s. GPU time paid: "
                f"{run.seconds:.0f} s, ${run.dollars:.3f}."]
        if warm := result.get("warm"):
            if warm.get("restored"):
                text.append("The warm session started again for this script, from its state after its first script: "
                            "what later scripts set up is not there.")
            elif warm["new"]:
                text.append("The warm session started for this script, so nothing of an earlier script was there.")
            if warm.get("dropped"):
                text.append("The script wrote into the arrays or tensors of held values, so the warm session "
                            f"dropped them: {', '.join(warm['dropped'])}. This is expected when code changes in place "
                            "what it loaded or kept, and is not a fault of the script. The next script that asks for "
                            "them reads or makes them again, as a cold script does; everything else stays warm.")
            if warm["ended"]:
                text.append(f"The warm session ended with this script: {warm['ended']}. The next warm script starts "
                            "a new one.")
        runs = self.workspace / workspace.PRIVATE / "scratch"
        runs.mkdir(parents=True, exist_ok=True)
        for stream in ("stdout", "stderr"):
            shown, size = result[stream], result[f"{stream}_bytes"]
            log = runs / f"{number}.{stream}"
            log.write_bytes(base64.b64decode(result["logs"][stream]))
            whole = "all of it" if log.stat().st_size == size else f"its last {log.stat().st_size} bytes"
            cut = f" (the last {len(shown)} characters of {size} bytes)" if len(shown.encode()) < size else ""
            text.append(f"--- {stream}{cut}, {whole} in {log.relative_to(self.workspace)} ---\n{shown}" if size
                        else f"--- {stream}: empty ---")
        if result["files"]:
            folder = runs / str(number)
            for name, data in result["files"].items():
                path = (folder / name).resolve()
                if path.is_relative_to(folder.resolve()):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(base64.b64decode(data))
            text.append(f"Files from $SCRATCH_OUT are in {folder.relative_to(self.workspace)}/: "
                        + ", ".join(result["files"]))
        agent.give(self.workspace)
        if result["skipped_files"]:
            text.append("Files over the limit, not returned: " + ", ".join(result["skipped_files"]))
        return "\n".join(text), 0 if result["exit_code"] == 0 else 1

    def charge_scratch(self, run, out: str, ran: bool = False) -> None:
        """Adds the GPU time of scratch runs to the campaign and to the spend records of the store."""
        state = self.state
        state["gpu_dollars"] += run.dollars
        state["scratch_runs"] = state.get("scratch_runs", 0) + ran
        state["scratch_seconds"] = state.get("scratch_seconds", 0.0) + run.seconds
        state["scratch_dollars"] = state.get("scratch_dollars", 0.0) + run.dollars
        self.save()
        self.store_spend()
        try:
            record_spend(self.store, run.gpu, run.seconds, run.dollars, [out])
        except Exception as error:
            print(f"could not record ${run.dollars:.2f} of scratch spend: {error!r}", flush=True)

    def note(self, arguments: list[str]) -> tuple[str, int]:
        text = " ".join(arguments).strip()
        if not self.records or not text:
            return 'A note needs an attempt from this session and a text: .harness/bin/note "<text>".', 1
        key = f"attempts/{self.state['target']}/{self.records[-1]['id']}/record.json"
        self.store.put(key, json.dumps(json.loads(self.store.get(key)) | {"special_note": text}, indent=1).encode())
        return "The note is saved.", 0

    def profile_best(self) -> None:
        """Profiles the current best on every kind, in a job of its own."""
        out, commit = f"profiles/{self.state['target']}/{new_id()}", self.state["best"]
        with scratch() as work:
            best = workspace.export(self.workspace, commit, Path(work) / "best")
            self.paid(profile_job(self.state["target"], self.runner.gpu, out, best, self.option, self.workload,
                                  caches={"best": self.caches()["best"]}),
                      turn=self.turn("a profile of the current best"))
        self.adopt_profiles(f"{out}/profiles/best", commit)
        self.save()

    def adopt_profiles(self, prefix: str, commit: str) -> bool:
        """Makes the profiles under ``prefix`` those of the best, when a job stored any. They profile ``commit``."""
        if not self.store.keys(f"{prefix}/"):
            return False
        self.state |= {"profile": prefix, "profile_commit": commit}
        self.save()
        self.write_profiles()
        return True

    def profiles(self) -> dict[str, dict]:
        first = practice_cases(self.state["target"], self.workload)[0].kind
        return read_profiles(self.store, self.state["profile"], first) if self.state["profile"] else {}

    def write_profiles(self) -> None:
        """Puts the whole profile of each kind into the workspace, as text and as JSON."""
        folder = self.workspace / workspace.PRIVATE / "profiles"
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        commit = self.state.get("profile_commit") or "an earlier best"
        for kind, profile in self.profiles().items():
            (folder / f"{kind}.json").write_text(json.dumps(profile, indent=1))
            (folder / f"{kind}.txt").write_text(f"Kind {kind}, the practice prompt, commit {commit}.\n"
                                                + summary(profile, top=None) + "\n")
        agent.give(self.workspace)

    def profile_text(self) -> str:
        """The profiles of the best for the briefing: one line for each kind, and the first kind in more detail."""
        profiles = self.profiles()
        if not profiles:
            return ""
        commit = self.state.get("profile_commit")
        if commit == self.state["best"]:
            whose = f"the current best, commit {commit[:12]}"
        else:
            whose = ((f"commit {commit[:12]}, a best before the current one" if commit else "an earlier best")
                     + ". The next session profiles the current best on every kind and replaces them")
        (first, profile), = list(profiles.items())[:1]
        return (f"One {self.output} of the practice prompt of each kind, under the profiler, which slows it. The "
                f"profiles are of {whose}.\n\n{kinds_table(profiles)}\n\nKind {first}:\n{summary(profile)}\n\n"
                "`.harness/profiles/<kind>.txt` holds the whole profile of each kind: every stage, with the time of "
                "each occurrence, and every operation and kernel, with its stage and its whole name. "
                "`.harness/profiles/<kind>.json` holds the same numbers.")

    def answer(self, request: dict) -> tuple[str, int]:
        if self.strategy and request["command"] not in ("directions", "profile", "kb", "handoff"):
            return ("This is a strategy session. It writes no code and runs no test: write the list of "
                    f"directions to {strategy.FILE} and run .harness/bin/directions."), 1
        match request["command"]:
            case "test":
                return self.test(request["arguments"])
            case "note":
                return self.note(request["arguments"])
            case "scratch":
                return self.run_script(request["arguments"])
            case "profile":
                return self.profile_text() or "No profile yet.", 0
            case "kb" if request["arguments"][:1] == ["handoffs"]:
                return self.handoff_answer(request["arguments"][1:]), 0
            case "kb":
                return kb.answer(request["arguments"], self.store, self.state["target"], self.state["id"]), 0
            case "direction":
                return self.choose_direction(request["arguments"])
            case "handoff":
                return self.write_handoff(request["arguments"])
            case "project":
                return self.start_project(request["arguments"])
            case "checkpoint":
                return self.checkpoint(request["arguments"])
            case "end-project":
                return self.close_project(request["arguments"])
            case "directions":
                return self.directions()
        return "Unknown command.", 1

    def serve(self) -> None:
        """Starts to answer each request that the agent's commands have left in the workspace, each in a thread of its
        own, so that a command does not wait for the GPU run of another."""
        for path in sorted((self.workspace / workspace.PRIVATE / "requests").glob("*.json")):
            if path.name not in self.answering:
                self.answering[path.name] = threading.Thread(target=self.reply, args=(path,), daemon=True)
                self.answering[path.name].start()

    def served(self) -> None:
        """Waits until every command that has started has its answer."""
        for thread in list(self.answering.values()):
            thread.join()

    def reply(self, path: Path) -> None:
        """Answers one request."""
        home = self.workspace / workspace.PRIVATE
        with self.lock:
            self.local.held, self.local.notes, self.local.request, self.evaluated = True, [], path.stem, None
            try:
                text, code = self.answer(json.loads(path.read_text()))
            except (HarnessError, SystemExit) as error:  # a failure with a message for the user
                text, code = f"The harness failed: {error}", 1
            except Exception as error:  # the agent gets an answer in every case, so its command never hangs
                text, code = f"The harness failed: {error!r}", 1
            finally:
                self.local.held = False
            text = "\n".join(self.notes + [text])
            if self.evaluated:
                try:
                    self.store.put(f"{self.evaluated}/answer.txt", text.encode())
                except Exception as error:
                    print(f"could not store the answer of {self.evaluated}: {error!r}", flush=True)
            draft = home / "answers" / f"{path.stem}.tmp"
            draft.write_text(json.dumps({"text": text, "code": code}))
            draft.rename(draft.with_suffix(".json"))
            path.unlink()

    # The loop.

    def session(self, model: str | None = None, arguments: list[str] | None = None, effort: str | None = None) -> dict:
        """One session of the agent. Returns what the session reported."""
        workspace.reset(self.workspace, self.state["best"])
        self.records, self.kept, self.tests, self.chain, self.stepped, self.direction = [], False, 0, {}, False, None
        self.last_diff = self.handoff = None
        self.strategy = bool(self.state.get("strategy_due"))
        agent.install_commands(self.workspace)  # a campaign that continues gets the commands as they are now
        self.scripts, self.answering = 0, {}
        self.start_step()
        shutil.rmtree(self.workspace / workspace.PRIVATE / "scratch", ignore_errors=True)
        (self.workspace / strategy.FILE).unlink(missing_ok=True)  # git ignores it, so a reset leaves it
        started = self.started = time.time()  # the time of the session includes the profile of the best
        if self.state.get("profile_commit") != self.state["best"]:
            self.profile_best()
        if not self.strategy:  # before the session, so that its first test does not wait for it
            self.timed_best()
        self.write_profiles()
        records = [record for record in attempts(self.store, self.state["target"])
                   if (record.get("workload") or DEFAULT) == self.workload]  # the attempts of this workload only
        self.earlier = [record for record in records if record.get("campaign") == self.state["id"]]
        # The session ends at the latest after SESSION_S, or GRACE_S after the time of the campaign is used.
        session_s = min(SESSION_S, max(0.0, self.state["caps"]["hours"] * 3600 - self.seconds()) + GRACE_S)
        if self.strategy:
            page = strategy_briefing(self.state, records, self.profile_text(), self.limits, self.rule,
                                     "\n\n".join(filter(None, [self.handoffs(), self.earlier_lists()])), session_s)
        else:
            files = self.begin_step()
            plan = "\n\n".join(filter(None, [self.handoffs(), self.plan(), self.project_plan(files)]))
            page = briefing(self.state, records, self.profile_text(), self.limits, self.rule, plan,
                            warm=self.runner.warm, shared=self.runner.shared, session_s=session_s)
        log = self.folder / "sessions" / f"{self.state['sessions'] + 1:03d}.json"
        log.parent.mkdir(exist_ok=True)
        log.with_suffix(".briefing.md").write_text(page)
        (self.workspace / BRIEFING).write_text(page)
        backend = backends.get()
        left = max(0.5, self.state["caps"]["agent_dollars"] - self.state["agent_dollars"])
        session_id, deadline = str(uuid.uuid4()), time.time() + session_s
        ended = self.watch(backend.start(self.workspace, page, log, model, effort, max_dollars=left,
                                         arguments=arguments, session=session_id), deadline)
        results = backend.finish(log)
        report = results[-1]
        self.state["agent_dollars"] += report["dollars"]
        # A session that the harness ended at its deadline gave no result, but it is not lost.
        failed = report["is_error"] and not ended
        # A failed session that cost nothing, before any session of this process worked, never reached the model:
        # for example the login cannot use the model. Waiting would not help, so ``run`` stops.
        unstarted = failed and not report["dollars"] and not self.tests and not self.worked
        self.worked = self.worked or report["dollars"] > 0
        if message := self.nudge(report, deadline):
            # The session ended with nothing to show. It is resumed once, with the same caps, and its log gets both
            # results.
            left = self.state["caps"]["agent_dollars"] - self.state["agent_dollars"]
            self.watch(backend.start(self.workspace, message, log, model, effort, max_dollars=left, arguments=arguments,
                                     session=session_id, resume=True), deadline)
            again = backend.finish(log)[len(results):]
            first, report = report, (again[-1] if again else
                                     {"is_error": True, "result": "the resumed session gave no result",
                                      "dollars": 0.0})
            self.state["agent_dollars"] += report["dollars"]
            report = first | report | {"nudged": True, "dollars": first["dollars"] + report["dollars"]}
            failed = report["is_error"]
        if self.strategy:
            self.directions(final=True)
            stored = self.listed(self.state.get("strategies", []))
        self.keep_handoff(report)
        self.state["sessions"] += 1
        if self.strategy:
            self.state.setdefault("strategy_sessions", []).append(self.state["sessions"])
            # A strategy session is no evaluation. One that failed with no list, for example at a usage limit, runs
            # again after the wait.
            lost = failed and not stored
            if not lost:
                self.state["strategy_due"] = False
        else:
            self.keep_unfinished()
            lost = failed and not self.tests
            # A session that failed before it ran a test, for example at a usage limit, is no failure of a change.
            if not lost and not self.kept:
                self.failed()  # a session with no kept test counts as one evaluation with no kept change
            self.end_step(lost)
        workspace.reset(self.workspace, self.state["best"])
        self.state["seconds"] += time.time() - started
        self.started = None
        self.backup()
        return report | {"seconds": time.time() - started, "attempts": [record["id"] for record in self.records],
                         "unstarted": unstarted, "lost": lost}

    def watch(self, process, deadline: float) -> bool:
        """Answers the agent's commands until its session ends, or until the deadline. After a stop request the
        session has GRACE_S to write its handoff, as at the time limit. Whether the harness ended the session."""
        while process.poll() is None and time.time() < deadline:
            if self.stop_requested():
                deadline = min(deadline, self.stop_seen + GRACE_S)
            self.serve()
            time.sleep(0.05)
        ended = process.poll() is None
        if ended:
            process.terminate()
            process.wait()
        self.serve()
        self.served()
        return ended

    def nudge(self, report: dict, deadline: float) -> str:
        """The message that resumes a session that ended with nothing: in an ordinary session no verdict, no
        checkpoint and no open project; in a strategy session no list. Empty when there is none to send."""
        if report.get("is_error") or self.stop_reason() or deadline - time.time() < NUDGE_MIN_S:
            return ""
        if self.strategy:
            listed = self.listed(self.state.get("strategies", [])) or (self.workspace / strategy.FILE).exists()
            return "" if listed else STRATEGY_NUDGE
        return "" if self.records or self.open_project() else NUDGE

    def run(self, max_sessions: int | None = None) -> str:
        """Runs sessions until a cap stops the campaign, with the model and the effort of the campaign. A state stored
        before it held them runs at the backend's. Returns the reason."""
        model, effort = self.state.get("model"), self.state.get("effort")
        done, self.state["stopped"], wait = 0, None, False
        while not (reason := self.stop_reason()):
            if max_sessions is not None and done >= max_sessions:
                reason = f"{max_sessions} sessions are done"
                break
            if wait:
                # The last session failed, for example at a usage limit. The wait comes before the next session,
                # so that a campaign that stops does not wait, and it counts toward the time limit.
                print(f"the session failed: {str(report.get('result'))[:200]}; waiting {RETRY_S} s", flush=True)
                waited = 0.0
                while waited < RETRY_S and not self.stop_requested():  # a stop request ends the wait
                    step = min(max(STOP_POLL_S, 1), RETRY_S - waited)
                    time.sleep(step)
                    waited += step
                self.state["seconds"] += waited
                wait = False
                continue
            report = self.session(model, effort=effort)
            done += 1
            if report["unstarted"]:
                error = (str(report["result"]).strip().splitlines() or ["no message"])[0].rstrip(".")
                reason = (f"the agent's first session failed before it reached model "
                          f"{model or AGENT_MODEL[backends.DEFAULT]}: {error}. Check the agent's login, or pass "
                          "--model to choose another model")
                break
            wait = report["lost"]
            print(f"session {self.state['sessions']}: attempts {', '.join(report['attempts']) or 'none'}, "
                  f"best {self.state['best'][:8]}, "
                  f"GPU ${self.state['gpu_dollars']:.2f}, agent ${self.state['agent_dollars']:.2f}", flush=True)
        self.state["stopped"] = reason
        if reason == STOPPING:  # the request is met: a campaign that continues later does not stop at once
            self.state["stops_handled"] = self.state.get("stops_handled", []) + [self.stop_id]
            self.stop_seen = self.stop_id = None
        self.backup()
        return reason

    def finish(self, passes: int | None = None) -> dict | None:
        """Measures the final best against the starting code once more, with the hidden cases run ``passes`` times,
        by default the campaign's ``timed_passes``. In one arm, each is loaded alone, in turns, ``ROUNDS`` times
        (``harness.evaluation.alternated``). Each loads with the compile cache of its commit, which it does not
        write."""
        if self.state["best"] == self.state["base"]:
            return None
        out = f"finals/{self.state['target']}/{new_id()}"
        with scratch() as work:
            base = workspace.export(self.workspace, self.state["base"], Path(work) / "best")
            best = workspace.export(self.workspace, self.state["best"], Path(work) / "candidate")
            caches = {"best": {"read": [self.cache(self.state["base"])]},
                      "candidate": {"read": [self.cache(self.state["best"])]}}
            job = evaluation_job(self.state["target"], self.runner.gpu, out, base, best, self.option, self.workload,
                                 passes=passes or self.state["timed_passes"], caches=caches, **self.checks())
            if self.one_arm:
                final = self.turn("the final measurement")
                result = alternated(lambda jobs: self.paid(*jobs, turn=final), job, base, best, ROUNDS,
                                    self.runner.store)[0]
            else:
                self.paid(job, turn=self.turn("the final measurement"))
                result = read_result(self.runner.store, out)
        self.state["final"] = {"out": out, "decision": decide(result, self.limits, self.rule)}
        self.backup()
        return self.state["final"]
