"""Projects: one large change that runs for many sessions, each session one step of it.

The state of a campaign lists its projects under "projects", at most one of them open. A session that is a step of
the open project names the project and the step in ``Session.chain``, and each attempt of the session carries them.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from harness import keys, workspace
from harness.config import PROJECT_MISSES, STEPS_PER_PROJECT
from harness.records import all_correct, new_id

if TYPE_CHECKING:
    from harness.campaign import Session


class Projects:
    def __init__(self, state: dict, store, folder: Path, failed: Callable[[], None]):
        """The projects of the campaign whose state is ``state`` and whose workspace is ``folder``. ``failed`` counts
        one more evaluation in a row with no kept change."""
        self.state, self.store, self.workspace, self.failed = state, store, folder, failed

    def open(self) -> dict | None:
        """The open project, or None."""
        return next((project for project in self.state.get("projects", []) if project["status"] == "open"), None)

    def start(self, session: "Session", arguments: list[str]) -> tuple[str, int]:
        """The command ``project``: opens a project from the files of ``session``, which is its first step. An open
        project is closed, and counts as one failure unless a test of it was kept."""
        if (old := self.open()) and old["session"] == self.state["sessions"] + 1:
            return f"This session opened project {old['name']!r}. Do its first step.", 1
        if len(arguments) != 2 or not all(argument.strip() for argument in arguments):
            return 'Give a name and a plan: .harness/bin/project "<name>" "<plan>".', 1
        name, plan = (argument.strip() for argument in arguments)
        if len(name) > 100 or len(plan) > 4000:
            return "The name may have at most 100 characters, and the plan at most 4000.", 1
        replaced = ""
        if old:
            replaced = (f" {self.leave(session, old, f'project {name!r} replaced it')} The files of its last step are "
                        "still in this folder: to start from the current best, run `.harness/bin/git reset --hard` and "
                        "`.harness/bin/git clean -fd`.")
            session.last_diff = None  # the files of the open project are the new project's
        project = {"id": new_id(), "name": name, "plan": plan, "direction": session.direction,
                   "session": self.state["sessions"] + 1, "step": 0, "misses": 0, "last": None,
                   "status": "open", "reason": None, "steps": []}
        self.state.setdefault("projects", []).append(project)
        session.chain, session.stepped = {"project": project["id"], "step": 1}, True
        return (f"Project {name!r} is open. This session is step 1 of {STEPS_PER_PROJECT}. Store its files with "
                '.harness/bin/checkpoint <kinds> "<what this step did>", or test them with a full test.' + replaced), 0

    def begin_step(self, session: "Session") -> str:
        """Makes this session the next step of the open project, with the files of its last step. Returns what
        the briefing says about those files."""
        project = self.open()
        if not project:
            return ""
        session.chain, session.stepped = {"project": project["id"], "step": project["step"] + 1}, True
        if not project["last"]:
            return "No step of this project stored files. This step starts from the current best."
        stored = keys.attempt(self.state["target"], project["last"])
        last = json.loads(self.store.get(keys.record(stored)))
        if last["verdict"] == "kept":
            return f"The last step ended with a kept test, attempt {project['last']}: its files are the current best."
        change = self.store.get(keys.change(stored)).decode()
        if not change:
            return f"The last step, attempt {project['last']}, changed no file. This step starts from the current best."
        if not workspace.apply_diff(self.workspace, change):
            return (f"The files of attempt {project['last']}, the last step, do not apply to the current best. Read "
                    f"them with `.harness/bin/kb diff {project['last']}` and make the edits by hand.")
        session.last_diff = change
        return f"The files of attempt {project['last']}, the last step, are in this folder, not committed."

    def close_step(self, session: "Session", project: dict, records: list[dict]) -> None:
        """Adds the step of this session to the open project, with the attempts that it stored, and closes the
        project when it is done. The next step starts from the files of the last attempt."""
        verdicts = [record["verdict"] for record in records]
        project["step"] = session.chain["step"]
        dollars = self.state.get("scratch_dollars", 0.0) - session.step_paid
        last = records[-1] if records else None
        project["steps"].append({"step": session.chain["step"], "attempt": last and last["id"],
                                 "outcome": ", ".join(verdicts) or "nothing stored",
                                 "what": last["hypothesis"] if last else "", "scratch_runs": session.step_runs,
                                 "scratch_dollars": dollars})
        self.start_step(session)
        if last:
            project["last"] = last["id"]
        if any(verdict in ("checkpoint", "kept") or (verdict == "rejected" and all_correct(record))
               for verdict, record in zip(verdicts, records)):
            project["misses"] = 0
        elif not verdicts or any(verdict != "error" for verdict in verdicts):  # a harness failure is no fault
            project["misses"] += 1
        if project["misses"] >= PROJECT_MISSES:
            self.end(project, f"{PROJECT_MISSES} steps in a row ended with no correct checkpoint")
        elif project["step"] >= STEPS_PER_PROJECT:
            self.end(project, f"it used its {STEPS_PER_PROJECT} steps")

    def start_step(self, session: "Session") -> None:
        """Counts the scratch runs of a step of a project from here."""
        session.step_runs, session.step_paid = 0, self.state.get("scratch_dollars", 0.0)

    def end(self, project: dict, reason: str) -> str:
        """Closes a project. It counts as one failure unless a test of it was kept. Returns what the agent sees."""
        project["status"], project["reason"] = ("kept" if project.get("kept") else "closed"), reason
        if project["status"] == "kept":
            return f"Project {project['name']!r} is closed. A test of it was kept."
        self.failed()
        return f"Project {project['name']!r} is closed, and counts as one evaluation with no kept change."

    def step_records(self, session: "Session", project: dict) -> list[dict]:
        return [record for record in session.records if record.get("project") == project["id"]]

    def leave(self, session: "Session", project: dict, reason: str) -> str:
        """Ends the open project during this session. A step of it that this session was, and that stored an
        attempt, counts first."""
        if session.chain.get("project") == project["id"] and (records := self.step_records(session, project)):
            self.close_step(session, project, records)
        session.chain = {}
        self.start_step(session)
        return self.end(project, reason) if project["status"] == "open" else (
            f"Project {project['name']!r} is closed: {project['reason']}.")

    def close(self, session: "Session", arguments: list[str]) -> tuple[str, int]:
        """The command ``end-project``: the agent ends the project of ``session``. The rest of the session is no step
        of a project."""
        project = self.open()
        if not project or session.chain.get("project") != project["id"]:
            return "No project is open in this session.", 1
        reason = " ".join(arguments).strip()
        if not reason:
            return 'Say why the project ends: .harness/bin/end-project "<why>".', 1
        text = self.leave(session, project, reason)
        return f"{text} This session is no step of a project from now on.", 0

    def end_step(self, session: "Session", lost: bool) -> None:
        """Counts the step of a project that this session was. A session that failed and stored nothing, for
        example at a usage limit, is no step."""
        project = self.open()
        if not project or session.chain.get("project") != project["id"]:
            return
        records = self.step_records(session, project)
        if not (lost and not records):
            self.close_step(session, project, records)

    def plan(self, files: str) -> str:
        """The section of the briefing on the open project. ``files`` says what this step starts from."""
        project = self.open()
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
