import pwd

from harness import agent, backends, machine
from harness.backends import claude
from harness.config import AGENT_EFFORT, AGENT_MODEL


def test_the_result_is_the_last_json_line_of_the_log(tmp_path):
    log = tmp_path / "session.json"
    log.write_text('[claude-code:warning] {"model": "x"}\n{"total_cost_usd": 0.5, "result": "done", "num_turns": 3}\n')
    assert claude.outcome_of(log.read_text()) == {"is_error": False, "result": "done", "dollars": 0.5, "num_turns": 3}
    log.write_text("no login\n")
    found = claude.outcome_of(log.read_text())
    assert found["is_error"] and "no login" in found["result"] and found["dollars"] == 0.0


def test_the_session_gets_no_keys_and_no_user_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret")
    monkeypatch.setenv("SOME_OTHER_TOKEN", "secret")
    monkeypatch.setenv("LC_ALL", "C")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "login")
    monkeypatch.setenv("HARNESS_AGENT_USER", "agent")  # it counts only when the harness is root
    monkeypatch.setattr("os.geteuid", lambda: 1000)
    env = claude.environment()
    assert "secret" not in env.values() and env["CLAUDE_CODE_OAUTH_TOKEN"] == "login" and agent.other_user() is None
    assert env["PATH"] and env["LC_ALL"] == "C" and "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS" not in env
    made = claude.settings(tmp_path)
    assert made["sandbox"]["enabled"] and made["sandbox"]["network"]["allowedDomains"] == agent.SHELL_DOMAINS
    assert "*" not in agent.SHELL_DOMAINS and not made["sandbox"]["allowUnsandboxedCommands"]
    files = claude.settings(tmp_path / "campaign" / "workspace")["sandbox"]["filesystem"]
    assert str(tmp_path / "campaign") in files["denyRead"] and files["allowRead"] == ["."]  # the shell reads the workspace
    assert str(machine.default_store()) in files["denyRead"]
    line = claude.command("prompt", tmp_path / "s.json", None, 1.0)
    assert "--restricted" in line and "dontAsk" in line and "--max-turns" not in line
    assert "WebFetch" in line[line.index("--tools") + 1] and "WebFetch" not in line[line.index("--disallowedTools"):]


def test_as_root_the_session_runs_as_the_named_user(monkeypatch):
    user = pwd.struct_passwd(("agent", "x", 1001, 1001, "", "/home/agent", "/bin/sh"))
    monkeypatch.setenv("HARNESS_AGENT_USER", "agent")
    monkeypatch.setattr("os.geteuid", lambda: 0)
    monkeypatch.setattr("pwd.getpwnam", lambda name: {"agent": user}[name])
    env = claude.environment()
    assert agent.other_user() == user and (env["HOME"], env["USER"], env["LOGNAME"]) == ("/home/agent", "agent", "agent")
    assert env["PATH"].startswith("/home/agent/.local/bin:")


def test_as_root_under_sudo_the_session_runs_as_the_user_that_ran_sudo(monkeypatch):
    users = {name: pwd.struct_passwd((name, "x", 1000, 1000, "", f"/home/{name}", "/bin/sh"))
             for name in ("ubuntu", "agent")}
    monkeypatch.delenv("HARNESS_AGENT_USER", raising=False)
    monkeypatch.setenv("SUDO_USER", "ubuntu")
    monkeypatch.setattr("os.geteuid", lambda: 0)
    monkeypatch.setattr("pwd.getpwnam", lambda name: users[name])
    assert agent.other_user().pw_name == "ubuntu"
    monkeypatch.setenv("HARNESS_AGENT_USER", "agent")  # a named user wins
    assert agent.other_user().pw_name == "agent"
    monkeypatch.delenv("HARNESS_AGENT_USER")
    monkeypatch.setenv("SUDO_USER", "root")
    assert agent.other_user() is None


def test_a_session_has_an_id_and_a_resume_sends_a_new_message_to_it(tmp_path):
    first = claude.command("briefing", tmp_path / "s.json", None, 1.0, "1b4e28ba-2fa1-11d2-883f-0016d3cca427")
    again = claude.command("go on", tmp_path / "s.json", None, 1.0, "1b4e28ba-2fa1-11d2-883f-0016d3cca427", True)
    assert first[first.index("--session-id") + 1] == "1b4e28ba-2fa1-11d2-883f-0016d3cca427" and "--resume" not in first
    assert again[again.index("--resume") + 1] == "1b4e28ba-2fa1-11d2-883f-0016d3cca427" and "--session-id" not in again
    assert again[:3] == ["claude", "-p", "go on"] and again[5:] == first[5:]  # the same settings


def test_the_log_of_a_session_holds_its_results_and_the_transcript_holds_its_stream(tmp_path):
    log = tmp_path / "001.json"
    stream = ['{"type": "system", "subtype": "init"}', '{"type": "assistant", "message": {"content": "hi"}}',
              '{"type": "result", "total_cost_usd": 0.5, "num_turns": 3, "result": "first"}',
              '{"type": "user", "message": {"content": "go on"}}',
              '{"type": "result", "total_cost_usd": 0.25, "result": "second"}']
    agent.transcript(log).write_text("\n".join(stream) + "\n")
    assert [(found["result"], found["dollars"]) for found in claude.finish(log)] == [("first", 0.5), ("second", 0.25)]
    assert claude.outcome_of(log.read_text())["result"] == "second" and len(log.read_text().splitlines()) == 2
    assert "assistant" in agent.transcript(log).read_text()
    agent.transcript(log).write_text("Claude Code could not start\n")
    assert claude.finish(log)[0]["is_error"] and "could not start" in log.read_text()


def test_a_session_ended_before_its_result_gives_one_error_result_and_no_stream_events(tmp_path):
    log = tmp_path / "001.json"
    stream = ['{"type": "system", "subtype": "init"}', '{"type": "user", "message": {"content": "ran a test"}}']
    agent.transcript(log).write_text("\n".join(stream) + "\n")
    (found,) = claude.finish(log)
    assert found["is_error"] and found["dollars"] == 0.0 and "before it gave a result" in found["result"]
    assert claude.outcome_of(log.read_text()) == found and "ran a test" not in log.read_text()
    agent.transcript(log).write_text("\n".join(stream) + "\nError: the process crashed\n")
    assert claude.finish(log)[0]["result"] == "Error: the process crashed"
    line = claude.command("prompt", tmp_path / "s.json", None, 1.0)
    assert line[line.index("--output-format") + 1] == "stream-json" and "--verbose" in line


def test_the_agent_runs_on_the_default_model_at_the_default_effort_unless_a_model_is_named(tmp_path):
    model, effort = AGENT_MODEL["claude"], AGENT_EFFORT["claude"]
    line = claude.command("prompt", tmp_path / "s.json", None, 1.0)
    assert line[line.index("--model") + 1] == model and line[line.index("--effort") + 1] == effort
    named = claude.command("prompt", tmp_path / "s.json", "another-model", 1.0)
    assert named[named.index("--model") + 1] == "another-model" and named[named.index("--effort") + 1] == effort


def test_the_backend_has_its_own_default_effort_unless_one_is_named(tmp_path):
    line = claude.command("prompt", tmp_path / "s.json", None, 1.0, effort="max")
    assert line[line.index("--effort") + 1] == "max" and backends.get() is backends.get("claude") is claude


def test_a_command_prints_a_notice_of_the_harness_at_once_and_then_the_answer(tmp_path):
    import json
    import subprocess
    import sys
    import time

    agent.install_commands(tmp_path, ["scratch"])
    home = tmp_path / ".harness"
    command = subprocess.Popen([sys.executable, str(home / "bin" / "scratch"), "x.py"], stdout=subprocess.PIPE,
                               text=True)
    while not (requests := list((home / "requests").glob("*.json"))):
        time.sleep(0.05)
    (request,) = requests
    assert json.loads(request.read_text()) == {"command": "scratch", "arguments": ["x.py"]}
    (home / "answers" / f"{request.stem}.notice").write_text("The GPU is busy.\n")
    assert command.stdout.readline() == "The GPU is busy.\n"  # before the answer
    (home / "answers" / f"{request.stem}.notice").write_text("The GPU is busy.\nStill busy.\n")
    (home / "answers" / f"{request.stem}.json").write_text(json.dumps({"text": "Exit code 0.", "code": 0}))
    assert command.communicate()[0] == "Still busy.\nExit code 0.\n" and command.returncode == 0
