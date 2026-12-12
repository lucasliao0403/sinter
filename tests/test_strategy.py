from test_campaign import DIRECTIONS

from harness import kb, keys, strategy
from harness.store import LocalStore


def test_a_list_of_directions_is_checked_for_its_form():
    assert strategy.problems(DIRECTIONS) == []
    assert [d["title"] for d in strategy.parse(DIRECTIONS)] == ["one blur for all rows", "a vectorized step"]
    assert "has 1 directions" in strategy.problems(DIRECTIONS.split("\n\n## 2.")[0])[0]
    assert strategy.problems(DIRECTIONS.replace("\nRisk: something", "", 1)) == ["Direction 1 has no line for: Risk."]
    assert strategy.problems(DIRECTIONS.replace("## 2.", "## 3.")) == ["Number the directions 1, 2, 3 and so on, in order."]


def record(verdict: str, gain: float | None = None, reasons=(), direction: str | None = None, n: int = 0,
           correct: dict | None = None) -> dict:
    decision = ({} if gain is None else {"speed": {"improvement": gain}}) | ({"correct": correct} if correct else {})
    return {"id": f"a{n}", "created": f"2026-01-01 00:00:{n:02d}", "verdict": verdict, "reasons": list(reasons),
            "decision": decision, "direction": direction}


def test_the_pattern_counts_how_recent_attempts_ended():
    records = [record("rejected", 0.004, n=1), record("rejected", -0.006, n=2), record("unfinished", n=3),
               record("rejected", 0.02, ["an output of a hidden case differs from its original"], n=4,
                      correct={"practice": True, "hidden": False}),
               record("rejected", -0.05, n=5)]
    records[0]["decision"]["speed"]["needed"] = 0.005  # the bar of its own test; the others have none
    text = strategy.pattern(records, 0.01)
    assert text.startswith("Of the last 5 attempts: 2 rejected within the noise bar of its test")
    assert "1 rejected with a wrong output" in text and "1 rejected, slower by more than the noise bar" in text
    assert "moved the time by -0.60% to +0.40%" in text and strategy.pattern([], 0.01) == "No attempts yet."


def test_the_progress_of_a_list_names_the_attempts_of_each_direction():
    listed = strategy.entry(2, 7, DIRECTIONS)
    text = strategy.progress(listed, [record("rejected", 0.004, direction="2.1", n=1),
                                      record("unfinished", direction="2.1", n=2), record("kept", 0.03, n=3)],
                             [{"name": "rows", "status": "closed", "step": 2, "direction": "2.1"}])
    assert text.splitlines() == ["- 2.1 one blur for all rows: 2 attempts: rejected (+0.4%), unfinished; project "
                                 "'rows' closed after 2 steps",
                                 "- 2.2 a vectorized step: not tried yet"]


def test_kb_shows_the_lists_of_a_campaign(tmp_path):
    store = LocalStore(tmp_path)
    assert "No strategy session" in kb.answer(["strategy"], store, "fake", "c1")
    for number in (1, 2, 10):
        store.put(keys.strategy("c1", number), f"list {number}".encode())
    assert kb.answer(["strategy", "2"], store, "fake", "c1") == "list 2"
    assert "No list 3" in kb.answer(["strategy", "3"], store, "fake", "c1")
    assert kb.answer(["strategy"], store, "fake", "c1").index("# List 2") < kb.answer(["strategy"], store, "fake",
                                                                                         "c1").index("# List 10")
