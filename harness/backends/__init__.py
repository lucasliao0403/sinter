"""The backends of the coding agent. Each runs one kind of coding agent in the workspace, and is a module with:

  start(workspace, prompt, log, model=None, effort=None, max_dollars=20.0, session=None, resume=False,
        arguments=None) -> subprocess.Popen
      Starts a session, or with ``resume`` sends ``prompt`` to the session ``session`` again. A model or effort of
      None is the backend's default in AGENT_MODEL and AGENT_EFFORT. ``arguments`` replaces the command line, for
      tests.
  finish(log) -> list[dict]
      Writes the results of the session's transcript to ``log``, and returns them, oldest first: one per run of the
      session that gave one, or one error result when none did.
  outcome_of(text) -> dict
      The last result in the text of a log.

A result is {"is_error": bool, "result": str, "dollars": float}, with whatever else the backend reports.
"""

from types import ModuleType

from harness.backends import claude

BACKENDS = {claude.NAME: claude}
DEFAULT = claude.NAME


def get(name: str = DEFAULT) -> ModuleType:
    return BACKENDS[name]
