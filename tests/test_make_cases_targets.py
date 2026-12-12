"""The make_cases.py of each real target, with a store in a folder and the tokens counted here, never on Modal."""

import secrets
import shutil

import pytest

from harness.adapter import TARGETS
from harness.cases import GROUPS, loads
from harness.runners import ModalRunner
from harness.store import LocalStore
from targets.ergo import make_cases as ergo
from targets.flux3_klein import make_cases as flux
from targets.ming_image_02_design import make_cases as ming
from targets.qwen import make_cases as qwen
from targets.shared import command


def words(prompts: list[str], modal: bool = False) -> list[int]:
    """Stands in for the tokenizers: one token for each word, and 12 for the chat template."""
    return [len(prompt.split()) + 12 for prompt in prompts]


@pytest.fixture
def store(tmp_path, monkeypatch) -> LocalStore:
    """A store in a folder, a copy of each target's practice cases, and no Modal."""
    monkeypatch.setattr(command, "TARGETS", tmp_path / "targets")
    monkeypatch.setattr(command, "load_env", lambda: None)
    local = LocalStore(tmp_path / "store")
    monkeypatch.setattr(command, "open_store", lambda uri: local)
    monkeypatch.setattr(command, "store_uri", lambda default=None: "store")
    monkeypatch.setattr(ModalRunner, "__init__", lambda *args, **kwargs: pytest.fail("make_cases started Modal"))
    for module in (flux, ming):
        monkeypatch.setattr(module, "count_tokens", words)
    for name in ("flux3_klein", "ming_image_02_design", "qwen", "ergo"):
        shutil.copytree(TARGETS / name / "cases", tmp_path / "targets" / name / "cases")
    return local


@pytest.mark.parametrize("name, run, argv", [
    ("flux3_klein", flux.main, []), ("ming_image_02_design", ming.main, []),
    ("qwen", lambda argv: qwen.make_cases.main("qwen", qwen.KINDS, argv), []),
    ("ergo", lambda argv: ergo.make_cases.main("ergo", ergo.KINDS, argv), [])])
def test_the_practice_cases_stay_and_each_hidden_case_is_of_the_kind_of_one(store, tmp_path, name, run, argv, capsys):
    path = tmp_path / "targets" / name / "cases" / "practice.json"
    committed = path.read_bytes()
    run(argv)
    assert path.read_bytes() == committed
    practice, hidden = loads(committed.decode()), loads(store.get(f"targets/{name}/kinds/hidden.json").decode())
    assert sorted((case.kind, case.params) for case in hidden) == sorted((case.kind, case.params) for case in practice)
    assert len({case.kind for case in hidden}) == len(hidden) and {case.group for case in hidden} == {"hidden"}
    assert not {case.prompt for case in practice if case.prompt} & {case.prompt for case in hidden}
    assert all(case.prompt not in capsys.readouterr().out for case in hidden if case.prompt)


@pytest.mark.parametrize("main", [flux.main, ming.main])
def test_an_image_model_asks_before_it_starts_the_paid_sandbox(store, main, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    with pytest.raises(SystemExit, match="pass --yes"):
        main(["--modal"])
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda question: "n")
    with pytest.raises(SystemExit, match="Nothing was started"):
        main(["--modal"])
    assert not store.keys("targets")
    monkeypatch.setattr("builtins.input", lambda question: "y")
    main(["--modal"])
    assert "Paid Modal run on a CPU" in capsys.readouterr().out and store.keys("targets")


@pytest.mark.parametrize("module, query", [(flux, 0), (ming, ming.QUERY)])
def test_an_image_model_draws_no_hidden_prompt_that_is_a_practice_prompt(monkeypatch, module, query):
    """Each kind has two prompts that fit, the same for both groups, and the draw picks the first it may."""
    monkeypatch.setattr(module, "versions", lambda *args: [f"{args[-1]} a", f"{args[-1]} b"])
    monkeypatch.setattr(secrets, "choice", lambda options: options[0])
    count = lambda prompts: [int(prompt.split()[0]) - query for prompt in prompts]
    cases = module.draw(count, GROUPS)
    command.check(cases)
    assert {case.prompt[-1] for case in cases if case.group == "practice"} == {"a"}
    assert {case.prompt[-1] for case in cases if case.group == "hidden"} == {"b"}
    practice = frozenset(case.prompt for case in cases if case.group == "practice")
    assert {case.prompt[-1] for case in module.draw(count, ("hidden",), avoid=practice)} == {"b"}
    with pytest.raises(SystemExit, match="No new prompt"):
        module.draw(count, ("hidden",), avoid=practice | {prompt[:-1] + "b" for prompt in practice})


def test_on_this_machine_the_tokens_are_counted_in_the_targets_gpu_python_with_its_weights(monkeypatch, tmp_path):
    ran = []
    monkeypatch.setattr("harness.install.gpu_python", lambda target: tmp_path / "python")
    monkeypatch.setattr("harness.machine.gpu_name", lambda: "L40S")
    monkeypatch.setattr(ModalRunner, "__init__", lambda *args, **kwargs: pytest.fail("make_cases started Modal"))
    monkeypatch.setattr("harness.runners.LocalRunner.python",
                        lambda self, script, files, *arguments: ran.append((self, arguments)) or "[1, 2]\n")
    assert flux.count_tokens(["a", "b"], modal=False) == [1, 2]
    runner, arguments = ran[0]
    assert runner.interpreter == tmp_path / "python" and arguments[0] == "{weights}/flux-3-image-klein/text_encoder"


def test_flux_draws_the_cases_of_a_workload_apart_with_their_batches(store, tmp_path, monkeypatch):
    kinds = [{"kind": "1", "share": 3, "width": 512, "height": 512, "text_tokens": 80, "why": "one"},
             {"kind": "2", "share": 1, "width": 512, "height": 512, "text_tokens": 80, "batch": 4, "why": "four"}]
    monkeypatch.setattr(flux, "definition", lambda target, workload: {"kinds": kinds})
    flux.main(["--workload", "busy"])
    practice = loads((tmp_path / "targets" / "flux3_klein" / "cases" / "busy" / "practice.json").read_text())
    hidden = loads(store.get("targets/flux3_klein/kinds/busy/hidden.json").decode())
    assert [case.params for case in practice] == [case.params for case in hidden] == [
        {"width": 512, "height": 512}, {"width": 512, "height": 512, "batch": 4}]
    assert not store.exists("targets/flux3_klein/kinds/hidden.json")


def test_flux_prints_the_table_of_the_workload_it_is_given(capsys):
    flux.main(["table", "--workload", "batched"])
    assert capsys.readouterr().out == flux.table("batched") + "\n" != flux.table() + "\n"


def test_a_target_that_draws_one_set_of_kinds_takes_no_workload(store):
    with pytest.raises(SystemExit):
        ming.main(["--workload", "busy", "--yes"])
