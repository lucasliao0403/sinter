"""The Claude Code backend: one headless Claude Code session in the workspace, limited to that folder.

The session has no connectors and none of the user's own Claude settings. It reads the web with the WebSearch and
WebFetch tools. Its shell runs in the Claude Code sandbox, which can read and write only the workspace and can reach
only the hosts in ``SHELL_DOMAINS``.
"""

import json
import subprocess
from pathlib import Path

from harness import agent
from harness.agent import SHELL_DOMAINS
from harness.config import AGENT_EFFORT, AGENT_MODEL, CAMPAIGNS, ROOT
from harness.errors import ERROR_TAIL
from harness.machine import default_store

NAME = "claude"
TOOLS = "Bash,Read,Edit,Write,Grep,Glob,WebSearch,WebFetch"
BASH_TIMEOUT_MS = 45 * 60 * 1000  # a test command waits for a whole evaluation
LOGIN = "CLAUDE_CODE_OAUTH_TOKEN"  # the login of Claude Code, where it is not in the user's own Claude settings
KEPT = ("CLAUDE_CONFIG_DIR", LOGIN)  # the variables of the user's shell that Claude Code needs besides agent.KEPT


def settings(workspace: Path) -> dict:
    return {
        "disableClaudeAiConnectors": True,
        "disableAllHooks": True,
        "autoMemoryEnabled": False,
        "permissions": {
            # --restricted keeps the file tools in the workspace. The setting blockReadsOutsideWorkingDirectories
            # is left out: with the sandbox on, Claude Code 2.1.310 never starts.
            "allow": ["Edit(./**)", "WebSearch", "WebFetch"],
            "deny": [f"Read(/{ROOT}/**)", "Read(~/.aws/**)", "Read(~/.claude/**)", "Read(~/.claude.json)",
                     "Read(~/.ssh/**)", "Read(~/.modal.toml)"],
        },
        "sandbox": {
            "enabled": True,
            "autoAllowBashIfSandboxed": True,  # any shell command may run, but only inside the sandbox
            "allowUnsandboxedCommands": False,
            # The campaign folder around the workspace holds the harness's state and the logs of the sessions.
            # The machine's default store holds the hidden cases.
            "filesystem": {"denyRead": ["~/", str(CAMPAIGNS), str(workspace.resolve().parent),
                                        str(default_store())], "allowRead": ["."]},
            "network": {"allowedDomains": SHELL_DOMAINS},
        },
    }


def command(prompt: str, settings_file: Path, model: str | None, max_dollars: float, session: str | None = None,
            resume: bool = False, effort: str | None = None) -> list[str]:
    """``session`` names the session, a UUID. With ``resume``, the prompt is a new message in that session. The session
    has no limit on its turns: ``max_dollars`` and the campaign's deadline for the session bound it."""
    named = (["--resume", session] if resume else ["--session-id", session]) if session else []
    arguments = ["claude", "-p", prompt, *named, "--restricted", "--tools", TOOLS,
                 # With the environment scrub on, Claude Code ignores the permission mode and runs only the tools
                 # that are allowed by name.
                 "--allowedTools", *TOOLS.split(","),
                 "--disallowedTools", "mcp__*", "Agent", "NotebookEdit",
                 "--disable-slash-commands", "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
                 "--settings", str(settings_file), "--permission-mode", "dontAsk", "--permission-prompts", "none",
                 # The whole stream of the session: what the agent wrote, its tool calls and their results.
                 "--output-format", "stream-json", "--verbose", "--max-budget-usd", str(max_dollars)]
    return arguments + ["--model", model or AGENT_MODEL[NAME], "--effort", effort or AGENT_EFFORT[NAME]]


def environment() -> dict:
    # The scrub keeps Claude Code's own login out of the shell commands.
    return agent.environment(KEPT) | {"CLAUDE_CODE_SUBPROCESS_ENV_SCRUB": "1", "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
                  "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1", "BASH_DEFAULT_TIMEOUT_MS": str(BASH_TIMEOUT_MS),
                  "BASH_MAX_TIMEOUT_MS": str(BASH_TIMEOUT_MS)}


def start(workspace: Path, prompt: str, log: Path, model: str | None = None, effort: str | None = None,
          max_dollars: float = 20.0, session: str | None = None, resume: bool = False,
          arguments: list[str] | None = None) -> subprocess.Popen:
    """Starts the session, or with ``resume`` sends ``prompt`` to the session ``session`` again. The session writes
    its stream to the transcript of ``log``, and a resumed session adds to it. ``finish`` then writes the results to
    ``log``. ``arguments`` replaces the Claude Code command line, for tests: a resumed one gets
    ``--resume <session> <prompt>`` after it."""
    settings_file = log.with_suffix(".settings.json")
    settings_file.write_text(json.dumps(settings(workspace), indent=2))
    if arguments:
        line = arguments + (["--resume", session, prompt] if resume else [])
    else:
        line = command(prompt, settings_file, model, max_dollars, session, resume, effort)
    return agent.launch(line, workspace, environment(), log, resume)


def results_of(text: str) -> list[dict]:
    """The result objects of a stream: one per run of the session that gave one."""
    found = []
    for line in text.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("type") == "result":
            found.append(event)
    return found


def finish(log: Path) -> list[dict]:
    """Writes the results of the transcript to ``log``, and returns them, oldest first. A transcript with none, of a
    session that was ended before its result or of a Claude Code that failed, gives one error result with the end of
    the text in it that is no stream event."""
    text = agent.transcript(log).read_text(errors="replace")
    rest = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("{")).strip()
    found = results_of(text) or [{"type": "result", "is_error": True,
                                  "result": rest[-ERROR_TAIL:] or "The session ended before it gave a result."}]
    log.write_text("".join(json.dumps(event) + "\n" for event in found))
    return [result(event) for event in found]


def outcome_of(text: str) -> dict:
    """The last result object that Claude Code printed in the text of a log: its last line that is a JSON object."""
    for line in reversed(text.splitlines()):
        try:
            found = json.loads(line)
        except ValueError:
            continue
        if isinstance(found, dict):
            return result(found)
    return {"is_error": True, "result": text[-ERROR_TAIL:], "dollars": 0.0}


def result(event: dict) -> dict:
    """A result object of Claude Code as a result of any backend."""
    return {key: value for key, value in event.items() if key != "total_cost_usd"} | {
        "is_error": bool(event.get("is_error")), "result": str(event.get("result") or ""),
        "dollars": float(event.get("total_cost_usd") or 0.0)}
