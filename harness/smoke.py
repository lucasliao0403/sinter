"""One session of a campaign on the fake target with the real agent, to check that Claude Code can run the commands.

The tests use a scripted stand-in for the agent, so a change that stops Claude Code from running a shell command
passes them. This check uses no GPU and needs a Claude login. It passes when the session ended with no error and the
session has a recorded verdict. With ``projects``, the campaign runs a strategy session and then a session that opens a
project, and it passes when the strategy session stored a list of directions and the project step a checkpoint.
"""

import json
import tempfile
import time
from pathlib import Path

from harness import backends, hosts, keys
from harness.campaign import Campaign
from harness.config import store_uri
from harness.errors import LOG_TAIL, HarnessError
from harness.evaluation import originals_job
from harness.records import attempts, new_id
from harness.runners import LocalRunner
from harness.store import open_store

CAPS = {"gpu_dollars": 1.0, "agent_dollars": 8.0, "hours": 1.0, "max_failures_in_a_row": 3}
MESSAGE = ("This is a trial of the harness's commands on a tiny model, not a real campaign. Make one small speedup: "
           "the loop in `blur` in fakemodel.py computes each row four times, and once is enough. Then run one full "
           "test, `.harness/bin/test 1 \"<one sentence>\"`, and stop.")
PROJECT_MESSAGE = ("This is a trial of the harness's commands on a tiny model, not a real campaign. Open a project with "
                   "`.harness/bin/project`, and make its first step one small speedup: the loop in `blur` in "
                   "fakemodel.py computes each row four times, and once is enough. Then end the step with "
                   "`.harness/bin/checkpoint 1 \"<one sentence>\"`, and stop.")
WAIT_S = 1800  # how long the command waits for the sandbox


def store_for(host: str) -> str:
    """A store of its own: the prefix ``harness-smoke`` of the store's bucket when the sandbox must reach it, else a
    fresh folder."""
    if hosts.HOSTS[host].sandbox:
        if not (uri := store_uri()).startswith("s3://"):
            raise HarnessError(f"smoke --host modal-cpu needs a store on S3; the store is {uri}.")
        return f"s3://{uri.removeprefix('s3://').partition('/')[0]}/harness-smoke"
    return tempfile.mkdtemp(prefix="harness-smoke-")


def prepare(store_uri: str) -> None:
    """Puts the original outputs of the fake target in the store. Its hidden cases are in the repository."""
    LocalRunner(store_uri).run([originals_job("fake", "cpu", keys.run("originals-runs", "fake", new_id()))])


def verdict(store, campaign_id: str, projects: bool = False) -> tuple[bool, str, dict]:
    """Whether the sessions worked, why not, and the report of the session that failed or of the last one."""
    def report(number: int) -> dict:
        key = keys.session(campaign_id, f"{number:03d}.json")
        return backends.get().outcome_of(store.get(key).decode(errors="replace")) if store.exists(key) else {}

    sessions = 2 if projects else 1
    if not (session := report(sessions)):
        return False, f"the campaign saved no session {sessions}", report(1)
    if projects and not store.exists(keys.strategy(campaign_id, 1)):
        return False, "the strategy session stored no list of directions", report(1)
    if session.get("is_error"):
        return False, "the session ended with an error", session
    wanted = ("checkpoint",) if projects else ("kept", "rejected")
    found = [record for record in attempts(store, "fake")
             if record.get("campaign") == campaign_id and record["verdict"] in wanted]
    if projects:
        if not found:
            return False, "the project step stored no checkpoint", session
        return True, "the strategy session stored a list of directions, and the project step a checkpoint", session
    if not found:
        return False, "the session has no recorded verdict", session
    return True, f"the session ran a test, verdict {found[0]['verdict']}", session


def wait(campaign_id: str, seconds: float = WAIT_S) -> str:
    """Waits for the sandbox of a campaign to end. Returns the end of what it printed."""
    sandbox, deadline = hosts.find(campaign_id), time.time() + seconds
    if sandbox is None:
        return "the campaign has no sandbox"
    while sandbox.poll() is None:
        if time.time() > deadline:
            hosts.stop(campaign_id)
            return "the sandbox did not end in time and was stopped"
        time.sleep(10)
    return sandbox.stdout.read()[-LOG_TAIL:]


def run(host: str, store_uri: str | None = None, model: str | None = None,
        arguments: list[str] | None = None, projects: bool = False) -> tuple[bool, str]:
    """Runs the check. Returns whether it passed and the text to print. ``arguments`` replaces the agent, for tests.
    ``projects`` runs a strategy session and then a step of a project, instead of one session."""
    sessions = 2 if projects else 1
    store_uri = store_uri or store_for(host)
    prepare(store_uri)
    with tempfile.TemporaryDirectory() as parent:
        Path(parent).chmod(0o755)  # the agent's user reaches the workspace
        current = Campaign.create(Path(parent) / f"fake-smoke-{new_id()}", "fake", LocalRunner(store_uri),
                                  dict(CAPS), message=PROJECT_MESSAGE if projects else MESSAGE, host=host)
        current.state["strategy_due"] = projects
        current.save()
        if not (start := hosts.HOSTS[host].start):
            for _ in range(sessions):
                current.session(model, arguments)
            printed = ""
        else:
            current.backup()
            passed = ["--store", store_uri, "--max-sessions", str(sessions)] + (["--model", model] if model else [])
            start(current.state["id"], passed, CAPS["hours"], "fake")
            printed = wait(current.state["id"])
    ok, reason, session = verdict(open_store(store_uri), current.state["id"], projects)
    lines = [f"{'PASS' if ok else 'FAIL'}: {reason}", f"campaign {current.state['id']} in {store_uri}"]
    if not ok:
        lines += ["The end of the session's report:", json.dumps(session, indent=1)[-LOG_TAIL:]]
        lines += ["The end of the sandbox's output:", printed] if printed else []
    return ok, "\n".join(lines)
