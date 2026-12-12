import io
import json
import os
import re
import runpy
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import FAST, HIDDEN, edited

from harness import cli, hosts, keys, machine
from harness.adapter import TARGETS
from harness.cases import dumps
from harness.cli import main
from harness.runners import ModalRunner
from harness.store import LocalStore


def starts(monkeypatch) -> list[tuple]:
    """The arguments of each start of the Modal CPU host, which starts no sandbox."""
    started = []
    monkeypatch.setitem(hosts.HOSTS, "modal-cpu", replace(hosts.HOSTS["modal-cpu"],
                                                          start=lambda *arguments: started.append(arguments) or "sb-1"))
    return started


class Terminal(io.StringIO):
    def isatty(self):
        return True


def at_a_terminal(monkeypatch, answer: str | None) -> list[str]:
    """A terminal on stdin. With no ``answer``, a question fails the test. Returns the questions asked."""
    asked = []
    monkeypatch.setattr("sys.stdin", Terminal())

    def ask(question):
        assert answer is not None, f"asked {question!r}"
        return asked.append(question) or answer

    monkeypatch.setattr("builtins.input", ask)
    return asked


class Started(Exception):
    pass


def no_modal(monkeypatch) -> None:
    """A Modal run raises Started, so a test sees that the command went past the question and Modal is never called."""
    def run(self, jobs):
        raise Started(self.gpu)

    monkeypatch.setattr(ModalRunner, "run", run)


def test_originals_then_submit_on_this_machine_with_relative_paths(tmp_path, capsys, monkeypatch):
    edited(tmp_path, "fast", *FAST)
    monkeypatch.chdir(tmp_path)
    at_a_terminal(monkeypatch, None)  # a run on this machine never asks
    # The store holds no hidden cases: those of the fake target are in the repository.
    common = ["--target", "fake", "--store", "store"]
    main(["originals", *common])
    assert "6 originals" in capsys.readouterr().out
    main(["submit", *common, "--candidate", "fast"])
    out = capsys.readouterr().out
    assert '"correct": {' in out and '"hidden": true' in out
    assert "worst" in out and "128x64" in out  # the table of the kinds, for a person


def test_originals_and_submit_of_a_workload_run_its_cases_and_weigh_its_kinds(tmp_path, capsys, monkeypatch):
    edited(tmp_path, "fast", *FAST)
    monkeypatch.chdir(tmp_path)
    common = ["--target", "fake", "--store", "store", "--workload", "batched"]
    main(["originals", *common])
    assert "6 originals" in capsys.readouterr().out
    main(["submit", *common, "--candidate", "fast"])
    out = capsys.readouterr().out
    assert '"share": 0.6' in out and '"hidden": true' in out and "64x64x4" in out
    with pytest.raises(SystemExit, match="no workload"):
        main(["originals", "--target", "fake", "--store", "store", "--workload", "rush"])


def test_a_campaign_on_another_host_is_put_in_the_store_and_continued_from_it(tmp_path, capsys, monkeypatch):
    started = starts(monkeypatch)
    monkeypatch.setattr("harness.cli.CAMPAIGNS", tmp_path / "campaigns")
    monkeypatch.setattr(hosts, "find", lambda campaign_id: None)
    asked = at_a_terminal(monkeypatch, "y")  # the CPU sandbox is paid: the command asks once, the sandbox never
    common = ["--store", str(tmp_path / "store")]
    main(["campaign", "--host", "modal-cpu", "--target", "fake", *common, "--gpu-dollars", "1", "--agent-dollars", "2",
          "--hours", "3", "--max-failures-in-a-row", "4", "--max-sessions", "0", "--message", "Try it."])
    (campaign_id, passed, hours, target), = started
    out = capsys.readouterr().out
    assert campaign_id.startswith("fake-") and hours == 3 and target == "fake"
    assert f"campaign {campaign_id} runs in the sandbox sb-1" in out and f"sinter stop --campaign {campaign_id}" in out
    assert passed == ["--yes", *common, "--max-sessions", "0"] and not (tmp_path / "campaigns").exists()
    ended = type("Ended", (), {"poll": lambda self: 137})()
    monkeypatch.setattr(hosts, "find", lambda campaign_id: ended)  # the sandbox ended before the campaign stopped
    main(["status", "--campaign", campaign_id, "--store", str(tmp_path / "store")])
    assert ("sandbox: ended with code 137\nThe campaign is not running and has no stop reason. Continue it with: "
            f"sinter campaign --host modal-cpu --resume {campaign_id}\n") in capsys.readouterr().out
    monkeypatch.setattr(hosts, "find", lambda campaign_id: None)

    main(["campaign", "--resume", campaign_id, *passed])  # what the host runs
    assert asked == ["Continue? [y/N] "]
    main(["status", "--campaign", campaign_id, "--store", str(tmp_path / "store")])
    out = capsys.readouterr().out
    assert "stopped: 0 sessions are done" in out and "caps: GPU $1.00, agent $2.00, 3 hours" in out
    state = json.loads(LocalStore(tmp_path / "store").get(keys.state(campaign_id)))
    assert state["host"] == "modal-cpu" and state["message"] == "Try it."

    # A cap or a setting that a continued campaign is given replaces its own, also on the host.
    for refused in (["--option", "a=b"], ["--workload", "rush"], ["--start-from", "campaign/x"]):
        with pytest.raises(SystemExit, match="go only with a new campaign"):
            main(["campaign", "--host", "modal-cpu", "--resume", campaign_id, *common, *refused])
    main(["campaign", "--host", "modal-cpu", "--resume", campaign_id, *common, "--gpu-dollars", "5", "--hours", "6",
          "--max-sessions", "0", "--two-arms", "--release-memory", "--effort", "low"])
    (_, passed, hours, _) = started[-1]
    assert hours == 6 and passed == ["--yes", *common, "--max-sessions", "0"]
    monkeypatch.setattr("harness.cli.CAMPAIGNS", tmp_path / "host")
    main(["campaign", "--resume", campaign_id, *passed])  # what the host runs
    main(["status", "--campaign", campaign_id, "--store", str(tmp_path / "store")])
    assert "caps: GPU $5.00, agent $2.00, 6 hours" in capsys.readouterr().out
    state = json.loads(LocalStore(tmp_path / "store").get(keys.state(campaign_id)))
    assert state["two_arms"] and state["release_memory"] and state["effort"] == "low"
    assert asked == ["Continue? [y/N] "] * 2  # the CPU sandbox of each start


def test_stop_finish_ends_a_campaign_with_its_final_measurement_on_this_machine_and_on_a_host(tmp_path, capsys,
                                                                                               monkeypatch):
    started, finished = starts(monkeypatch), []
    monkeypatch.setattr("harness.cli.CAMPAIGNS", tmp_path / "campaigns")
    monkeypatch.setattr("harness.cli.Campaign.finish", lambda self: finished.append(self.state["id"]))
    monkeypatch.setattr(hosts, "stop", lambda campaign_id: pytest.fail("the sandbox was ended"))
    store = ["--store", str(tmp_path / "store")]
    caps = ["--gpu-dollars", "0", "--agent-dollars", "1", "--hours", "1", "--max-failures-in-a-row", "1"]
    main(["campaign", "--target", "fake", *store, *caps, "--max-sessions", "0"])
    (here,) = [path.name for path in (tmp_path / "campaigns").iterdir()]
    main(["stop", "--finish", "--campaign", here, *store])
    main(["status", "--campaign", here, *store])
    assert "A stop is requested" in capsys.readouterr().out
    main(["campaign", "--folder", str(tmp_path / "campaigns" / here), *store, "--yes"])
    assert "stopped: a stop is requested" in capsys.readouterr().out and finished == [here]
    main(["status", "--campaign", here, *store])
    assert "A stop is requested" not in capsys.readouterr().out  # the loop acted on the request
    main(["campaign", "--folder", str(tmp_path / "campaigns" / here), *store, "--yes",
          "--max-sessions", "0"])
    assert "stopped: 0 sessions are done" in capsys.readouterr().out  # the request it acted on does not stop it

    main(["campaign", "--host", "modal-cpu", "--target", "fake", *store, *caps, "--max-sessions", "0",
          "--yes"])
    (there, passed, _, _), = started
    monkeypatch.setattr(hosts, "find", lambda campaign_id: None)
    with pytest.raises(SystemExit, match="No sandbox of this campaign is running"):
        main(["stop", "--finish", "--campaign", there, *store])
    running = type("Running", (), {"poll": lambda self: None})()
    monkeypatch.setattr(hosts, "find", lambda campaign_id: running)
    main(["stop", "--finish", "--campaign", there, *store])
    assert passed[-2:] == ["--max-sessions", "0"]
    main(["campaign", "--resume", there, *passed[:-2]])  # what the host runs, with no session cap
    assert "stopped: a stop is requested" in capsys.readouterr().out and finished == [here, there]


def test_calibrate_writes_the_step_limits_of_a_stored_run_and_keeps_the_pixel_limits(tmp_path, capsys, monkeypatch):
    store = LocalStore(tmp_path / "store")
    store.put("targets/fake/kinds/hidden.json", dumps(HIDDEN).encode())
    limits = tmp_path / "targets" / "fake" / "limits.json"
    limits.parent.mkdir(parents=True)
    limits.write_text(json.dumps({"cpu": {"mean": 0.01, "worst": 0.5}, "B200": {"mean": 1.0, "worst": 2.0}}))
    monkeypatch.setattr("harness.evaluation.TARGETS", tmp_path / "targets")
    common = ["--target", "fake", "--store", str(store.root)]
    main(["originals", *common])
    main(["calibrate", *common, "--arms-per-job", "9"])
    run_id = re.search(r"run id (\S+)", capsys.readouterr().out).group(1)
    main(["calibrate", *common, "--reuse", run_id, "--write-steps"])
    assert "rule B separable: True" in capsys.readouterr().out
    written = json.loads(limits.read_text())
    assert written["B200"] == {"mean": 1.0, "worst": 2.0} and written["cpu"]["mean"] == 0.01
    assert set(written["cpu"]["steps"]) == {"error", "bias", "backstop_mean", "backstop_worst"}
    main(["calibrate", *common, "--reuse", run_id, "--write"])
    assert json.loads(limits.read_text())["cpu"]["mean"] > 0.01  # the pixel limits of this run


def test_a_campaign_that_ends_removes_its_scratch_home(tmp_path, monkeypatch, capsys):
    dropped = []
    monkeypatch.setattr("harness.cli.CAMPAIGNS", tmp_path / "campaigns")
    monkeypatch.setattr("harness.runners.LocalRunner.drop_scratch", lambda self, campaign: dropped.append(campaign))
    main(["campaign", "--target", "fake", "--store", str(tmp_path / "store"), "--gpu-dollars", "0",
          "--agent-dollars", "0", "--hours", "1", "--max-failures-in-a-row", "1"])
    (campaign,) = dropped
    assert campaign.startswith("fake-") and (tmp_path / "campaigns" / campaign).is_dir()
    assert "stopped: the agent budget is used" in capsys.readouterr().out


def test_a_missing_store_and_an_unknown_target_are_named_in_one_line(monkeypatch, capsys):
    monkeypatch.setattr("harness.cli.load_env", lambda: None)
    for name in ("HARNESS_STORE", "BENCH_S3_BUCKET"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(SystemExit, match="needs one on S3.*HARNESS_STORE"):
        main(["originals", "--target", "flux3_klein", "--modal"])
    with pytest.raises(SystemExit):
        main(["originals", "--target", "nope"])
    assert "invalid choice: 'nope'" in capsys.readouterr().err


def test_a_paid_campaign_says_its_price_and_caps_and_starts_nothing_without_a_yes(tmp_path, capsys, monkeypatch):
    asked = at_a_terminal(monkeypatch, "")
    monkeypatch.setattr("harness.cli.CAMPAIGNS", tmp_path / "campaigns")
    with pytest.raises(SystemExit, match="Nothing was started."):
        main(["campaign", "--target", "flux3_klein", "--modal", "--gpu", "B200:8", "--store", str(tmp_path / "store"),
              "--gpu-dollars", "50", "--agent-dollars", "20", "--hours", "10", "--max-failures-in-a-row", "3"])
    assert capsys.readouterr().out == ("Paid Modal run on 8x B200 at $50.00 per hour; caps: GPU $50.00, agent $20.00, "
                                       "10 hours; the final measurement is kept within the GPU cap.\n")
    assert asked == ["Continue? [y/N] "] and not (tmp_path / "campaigns").exists()


def test_a_paid_run_starts_on_yes_or_with_yes_and_stops_with_no_terminal(tmp_path, capsys, monkeypatch):
    no_modal(monkeypatch)
    command = ["originals", "--target", "flux3_klein", "--modal", "--gpu", "H100", "--store", str(tmp_path / "store")]
    at_a_terminal(monkeypatch, "y")
    with pytest.raises(Started):
        main(command)
    monkeypatch.setattr("sys.stdin", io.StringIO())  # no terminal, as in a script
    with pytest.raises(SystemExit, match=r"Paid Modal run on 1x H100 at \$3.95 per hour. No terminal to ask on: "
                                         r"pass --yes to start it."):
        main(command)
    with pytest.raises(Started):
        main([*command, "-y"])
    assert capsys.readouterr().out.endswith("Paid Modal run on 1x H100 at $3.95 per hour.\n")


@pytest.mark.parametrize("script, arguments", [
    ("qwen/gpu_check.py", []), ("qwen/diagnose_layer.py", []), ("ergo/gpu_check.py", []),
    ("ergo/full_check.py", ["--candidate", str(TARGETS / "ergo" / "code")])])
def test_a_target_script_asks_before_its_paid_modal_run(script, arguments, capsys, monkeypatch):
    def python(self, *args, **kwargs):
        raise Started(self.gpu)

    monkeypatch.setattr(ModalRunner, "python", python)
    monkeypatch.setattr("sys.stdin", io.StringIO())
    command = [script, "--modal", "--gpu", "L40S", *arguments]
    monkeypatch.setattr("sys.argv", command)
    with pytest.raises(SystemExit, match=r"1x L40S at \$1.95 per hour. No terminal to ask on: pass --yes"):
        runpy.run_path(str(TARGETS / script), run_name="__main__")
    monkeypatch.setattr("sys.argv", [*command, "--yes"])
    with pytest.raises(Started):
        runpy.run_path(str(TARGETS / script), run_name="__main__")


def test_each_command_shows_only_the_flags_it_reads(capsys):
    with pytest.raises(SystemExit):
        main(["-h"])
    assert "end the sandbox of a campaign" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["status", "-h"])
    out = capsys.readouterr().out
    assert "--store" in out and "--gpu" not in out and "--modal" not in out


def test_smoke_in_a_modal_sandbox_asks_first(monkeypatch):
    monkeypatch.setattr("harness.smoke.run", lambda *arguments: pytest.fail("the smoke check started"))
    monkeypatch.setattr("sys.stdin", io.StringIO())
    with pytest.raises(SystemExit, match="Paid Modal run on a CPU; the loop and the agent run in it. No terminal"):
        main(["smoke", "--host", "modal-cpu"])


def test_smoke_with_projects_asks_for_a_strategy_session_and_a_project_step(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr("harness.smoke.run", lambda *arguments, **named: calls.append(named) or (True, "PASS"))
    with pytest.raises(SystemExit, match="0"):
        main(["smoke", "--projects"])
    assert calls == [{"projects": True}] and capsys.readouterr().out == "PASS\n"


def test_a_local_run_says_at_its_start_when_the_code_under_test_is_less_isolated(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("harness.cli.isolation_warning", lambda python: "WARNING: weaker")
    main(["originals", "--target", "fake", "--store", str(tmp_path / "store")])
    assert capsys.readouterr().out.startswith("WARNING: weaker\n")


@pytest.mark.skipif(os.geteuid() != 0, reason="only root runs the code under test as another user")
def test_a_local_run_whose_python_the_code_under_test_cannot_run_says_so_and_not_that_namespaces_fail(
        tmp_path, capsys, monkeypatch):
    closed = tmp_path / "home"  # a home folder of Ubuntu, which other users cannot enter
    closed.mkdir()
    closed.chmod(0o750)
    (closed / "python").symlink_to(Path(sys.executable).resolve())
    monkeypatch.setattr("sys.executable", str(closed / "python"))
    monkeypatch.setattr("harness.cli.isolation_warning", lambda python: "WARNING: no namespaces")  # they fail with it
    with pytest.raises(SystemExit, match=f"cannot read {closed / 'python'}.*chmod o\\+x .*{closed}"):
        main(["originals", "--target", "fake", "--store", str(tmp_path / "store")])
    assert "WARNING" not in capsys.readouterr().out


@pytest.mark.skipif(os.geteuid() != 0, reason="only root runs the code under test as another user")
def test_the_setup_warns_first_when_the_code_under_test_cannot_run_the_harnesss_python(tmp_path, capsys,
                                                                                         monkeypatch):
    closed = tmp_path / "home"
    closed.mkdir()
    closed.chmod(0o750)
    (closed / "python").symlink_to(Path(sys.executable).resolve())
    monkeypatch.setattr("sys.executable", str(closed / "python"))
    monkeypatch.setattr("harness.install.install", lambda target: print("installed"))
    monkeypatch.setattr("harness.install.weights", lambda target, option: tmp_path / "weights")
    main(["setup", "--target", "flux3_klein"])
    printed = capsys.readouterr().out
    assert printed.startswith("WARNING: a target without a GPU Python") and "installed" in printed
    assert "chmod o+x" in printed and str(closed) in printed


def test_on_this_machine_a_gpu_target_needs_its_setup_and_its_gpus(tmp_path, monkeypatch):
    monkeypatch.setattr("harness.install.gpu_python", lambda target: None)
    with pytest.raises(SystemExit, match="Run: sinter setup --target flux3_klein"):
        main(["originals", "--target", "flux3_klein", "--store", str(tmp_path / "store")])
    monkeypatch.setattr("harness.install.gpu_python", lambda target: tmp_path / "python")
    monkeypatch.setattr("harness.machine.gpu_name", lambda: "L40S")
    with pytest.raises(SystemExit, match="for B200, and this machine has L40S"):
        main(["originals", "--target", "flux3_klein", "--gpu", "B200", "--store", str(tmp_path / "store")])


def test_the_modal_cpu_host_runs_a_gpu_target_on_modal_and_a_fake_target_in_itself(tmp_path, monkeypatch):
    started = starts(monkeypatch)
    caps = ["--gpu-dollars", "1", "--agent-dollars", "1", "--hours", "1", "--max-failures-in-a-row", "1"]
    store = ["--store", str(tmp_path / "store"), "--yes"]
    main(["campaign", "--host", "modal-cpu", "--target", "fake", *store, *caps, "--max-sessions", "0"])
    assert "--modal" not in started[-1][1]
    monkeypatch.setattr("harness.cli.new_campaign", lambda args, parent: pytest.fail("on_modal") if not
                        cli.on_modal(args) else SimpleNamespace(backup=lambda: None, state={
                            "id": "x", "caps": {"hours": 1}, "target": "flux3_klein"}))
    main(["campaign", "--host", "modal-cpu", "--target", "flux3_klein", *store, *caps])
    assert "--modal" in started[-1][1]
    # A campaign that continues on the host is asked about once, for its GPU runs.
    LocalStore(tmp_path / "store").put(keys.state("flux3_klein-1"), json.dumps(
        {"id": "flux3_klein-1", "target": "flux3_klein", "gpu": "B200", "caps": {
            "gpu_dollars": 1.0, "agent_dollars": 1.0, "hours": 1.0, "max_failures_in_a_row": 1}}).encode())
    asked = at_a_terminal(monkeypatch, "y")
    main(["campaign", "--host", "modal-cpu", "--resume", "flux3_klein-1", "--store", str(tmp_path / "store")])
    assert asked == ["Continue? [y/N] "] and "--modal" in started[-1][1]


def test_on_this_machine_the_store_is_the_machines_folder_and_a_campaign_needs_no_gpu_cap(tmp_path, monkeypatch,
                                                                                         capsys):
    monkeypatch.setattr("harness.cli.load_env", lambda: None)
    for name in ("HARNESS_STORE", "BENCH_S3_BUCKET"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("harness.cli.CAMPAIGNS", tmp_path / "campaigns")
    main(["originals", "--target", "fake"])
    assert machine.default_store().is_dir() and "6 originals" in capsys.readouterr().out
    caps = ["--agent-dollars", "1", "--hours", "1", "--max-failures-in-a-row", "1"]
    main(["campaign", "--target", "fake", *caps, "--max-sessions", "0"])
    (campaign_id,) = [path.name for path in (tmp_path / "campaigns").iterdir()]
    main(["status", "--campaign", campaign_id])
    assert "caps: GPU $0.00, agent $1.00, 1 hours" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="on Modal --gpu-dollars"):
        main(["campaign", "--target", "flux3_klein", "--modal", "--store", "s3://b/p", *caps])
