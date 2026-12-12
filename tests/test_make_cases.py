import itertools

import pytest

from harness.cases import Case, loads
from harness.store import LocalStore
from targets.shared import command

KEY = "targets/model/kinds/hidden.json"


def table():
    return "the table"


def draw(groups, *, workload, modal, avoid):
    return [Case(f"{group[0]}01", "", 7, group, "1", {"batch": 2}) for group in groups]


@pytest.fixture
def store(tmp_path, monkeypatch) -> LocalStore:
    """A store in a folder, and a folder of targets with one target, named model, that has no cases yet."""
    monkeypatch.setattr(command, "TARGETS", tmp_path / "targets")
    monkeypatch.setattr(command, "load_env", lambda: None)
    local = LocalStore(tmp_path / "store")
    monkeypatch.setattr(command, "open_store", lambda uri: local)
    (tmp_path / "targets" / "model").mkdir(parents=True)
    return local


def test_it_writes_the_practice_cases_and_puts_the_hidden_ones_in_the_store(store, tmp_path):
    command.main("model", draw, table, [])
    practice = loads((tmp_path / "targets" / "model" / "cases" / "practice.json").read_text())
    assert [case.group for case in practice] == ["practice"]
    assert [case.group for case in loads(store.get(KEY).decode())] == ["hidden"]


def test_it_makes_the_hidden_cases_once_unless_asked_again(store):
    store.put(KEY, b"[]")
    with pytest.raises(SystemExit, match="made once"):
        command.main("model", draw, table, [], again=True)
    command.main("model", draw, table, ["again"], again=True)
    assert len(loads(store.get(KEY).decode())) == 1
    with pytest.raises(SystemExit):  # a target without 'again' does not take it
        command.main("model", draw, table, ["again"])


def test_table_prints_the_table(store, capsys):
    command.main("model", draw, table, ["table"])
    assert capsys.readouterr().out == "the table\n" and not store.exists(KEY)


def test_it_keeps_the_practice_cases_and_draws_hidden_ones_of_their_kinds(store, tmp_path):
    path = tmp_path / "targets" / "model" / "cases" / "practice.json"
    command.main("model", draw, table, [])
    kept = path.read_bytes()
    seeds = itertools.count(11)
    redraw = lambda groups, **rest: [Case(f"{group[0]}01", "", next(seeds), group, "1", {"batch": 2})
                                     for group in groups]
    command.main("model", redraw, table, ["again"], again=True)
    assert path.read_bytes() == kept and [case.seed for case in loads(store.get(KEY).decode())] == [11]
    command.main("model", redraw, table, ["again", "--new-practice"], again=True)
    assert [case.seed for case in loads(path.read_text())] == [12]


def test_it_stops_when_the_practice_cases_are_not_of_the_kinds_it_draws(store, tmp_path):
    path = tmp_path / "targets" / "model" / "cases" / "practice.json"
    command.main("model", draw, table, [])
    kept = path.read_bytes()
    other = lambda groups, **rest: [Case(f"{group[0]}01", "", 7, group, "1", {"batch": 3}) for group in groups]
    with pytest.raises(SystemExit, match="--new-practice"):
        command.main("model", other, table, ["again"], again=True)
    assert path.read_bytes() == kept
    command.main("model", other, table, ["again", "--new-practice"], again=True)
    assert loads(path.read_text())[0].params == {"batch": 3}


def test_it_stops_when_a_hidden_prompt_is_the_practice_prompt(store, tmp_path):
    cat = lambda groups, **rest: [Case(f"{group[0]}01", "a cat" if group == "practice" else "a dog", 7, group, "1",
                                {"batch": 2}) for group in groups]
    command.main("model", cat, table, [])
    with pytest.raises(SystemExit, match="is a practice prompt"):
        command.main("model", lambda groups, **rest: [Case("h01", "a cat", 8, "hidden", "1", {"batch": 2})], table,
                     ["again"], again=True)


def test_it_gives_the_draw_the_practice_prompts_it_keeps(store, tmp_path):
    cat = lambda groups, **rest: [Case(f"{group[0]}01", f"a {group} cat", 7, group, "1", {"batch": 2})
                                  for group in groups]
    command.main("model", cat, table, [])
    given = []
    dog = lambda groups, avoid, **rest: given.append(avoid) or [Case("h01", "a dog", 8, "hidden", "1", {"batch": 2})]
    command.main("model", dog, table, ["again"], again=True)
    assert given == [{"a practice cat"}]
    command.main("model", lambda groups, avoid, **rest: given.append(avoid) or cat(groups, avoid=avoid), table,
                 ["again", "--new-practice"], again=True)
    assert given[1] == set()


def test_choose_never_gives_a_hidden_prompt_that_is_a_practice_prompt():
    for _ in range(50):
        drawn = [("practice", ["a", "b"]), ("hidden", ["a", "b"]), ("practice", ["c"]), ("hidden", ["c", "d", "e"])]
        practice_a, hidden_a, practice_c, hidden_c = command.choose(drawn, frozenset({"e"}))
        assert {hidden_a} == {"a", "b"} - {practice_a} and practice_c == "c" and hidden_c == "d"
    assert command.choose([("hidden", ["a"]), ("hidden", [])], frozenset({"a"})) == [None, None]
