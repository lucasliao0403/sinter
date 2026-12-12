import re

from harness import kb, keys
from harness.records import write_attempt
from harness.store import LocalStore


def pages(tmp_path):
    (tmp_path / "hardware").mkdir(exist_ok=True)
    (tmp_path / "hardware" / "b200.md").write_text("# NVIDIA B200\n\n## Fact card\n\n- Memory: 180 GB.\n")
    (tmp_path / "methods.md").write_text(
        "# Methods\n\n## Compilation\n\ntorch.compile gives 1.5x.\n\n## Attention\n\nFlashAttention on sm_100.\n")
    (tmp_path / "README.md").write_text("# Knowledge base\n\n## Rules\n\nGive the source of each fact.\n")
    return tmp_path


def test_index_and_show(tmp_path):
    root = pages(tmp_path)
    assert kb.index(root) == "hardware/b200.md: NVIDIA B200\nmethods.md: Methods"
    assert "180 GB" in kb.show("hardware/b200.md", root)
    assert "No page" in kb.show("../secret.md", root)
    assert "Give the source" not in kb.search(["source"], root)


def test_search_returns_the_matching_section_only(tmp_path):
    root = pages(tmp_path)
    found = kb.search(["compile"], root)
    assert "methods.md: Compilation" in found and "FlashAttention" not in found
    assert "No section" in kb.search(["zebra"], root)


def test_attempts_can_be_listed_and_queried(tmp_path):
    store = LocalStore(tmp_path)
    decision = {"speed": {"improvement": 0.12, "slowest_change": -0.02},
                "rules": {"practice": {"A": 1, "B": 1, "failed": 0}, "hidden": {"A": 1, "B": 2, "failed": 0}}}
    write_attempt(store, {"id": "a1", "target": "fake", "created": "1", "verdict": "kept", "reasons": [],
                          "hypothesis": "compile the transformer", "decision": decision}, "+compile\n")
    write_attempt(store, {"id": "a2", "target": "fake", "created": "2", "verdict": "rejected",
                          "reasons": ["not faster by the minimum effect"], "hypothesis": "channels last",
                          "decision": {}}, "")
    listing = kb.attempts(store, "fake")
    assert "compile the transformer" in listing and "12.0" in listing and "not faster" in listing
    assert kb.attempts(store, "fake", "select count(*) as n from attempts where verdict = 'kept'") == "n\n1"
    assert kb.attempts(store, "fake", "select id, rule_b_cases from attempts") == "id\trule_b_cases\na1\t3\na2\tNone"
    assert "The query failed" in kb.attempts(store, "fake", "select nothing from attempts")
    for query in ("select * from read_text('/proc/self/environ')", f"copy attempts to '{tmp_path / 'out.csv'}'",
                  "set enable_external_access = true"):
        assert kb.attempts(store, "fake", query).startswith("The query failed")
    assert not (tmp_path / "out.csv").exists()
    assert kb.diff(store, "fake", "a1") == "+compile\n" and "No attempt" in kb.diff(store, "fake", "../x")


def test_the_kernel_tool_pages_are_found_and_their_examples_are_python():
    listing = kb.index()
    for page in ("kernels/tools.md", "kernels/cuda.md", "kernels/cute-dsl.md", "kernels/flash-attention-4.md"):
        assert page in listing
        for block in re.findall(r"```python\n(.*?)```", kb.show(page), re.S):
            compile(block, page, "exec")
    assert "kernels/cute-dsl.md" in kb.search(["tcgen05"])


def test_an_old_record_with_fields_that_no_attempt_has_now_is_listed(tmp_path):
    from harness.briefing import attempt_log

    store = LocalStore(tmp_path)
    old = {"id": "o1", "target": "fake", "created": "1", "verdict": "unfinished", "reasons": [], "decision": {},
           "hypothesis": "unfinished work", "continues": "o0", "change": "o0", "step": 2}
    write_attempt(store, old, "")
    assert kb.attempts(store, "fake", "select id, verdict from attempts") == "id\tverdict\no1\tunfinished"
    assert attempt_log([old]) == "- o1 unfinished: unfinished work []"


def test_the_answer_of_a_past_test_is_shown_again_and_an_older_test_shows_its_record(tmp_path):
    store = LocalStore(tmp_path)
    store.put(keys.answer(keys.run("checks", "fake", "q1")), b"Test q1.\nkind 1 ...")
    write_attempt(store, {"id": "old1", "target": "fake", "verdict": "rejected", "reasons": ["slower"],
                          "decision": {"speed": {"kinds": [{"kind": "2", "change": 0.03}]}}}, "")
    assert kb.answer(["test", "q1"], store, "fake") == "Test q1.\nkind 1 ..."
    old = kb.answer(["test", "old1"], store, "fake")
    assert old.startswith("No answer is stored for old1. Its record:") and '"change": 0.03' in old
    assert kb.answer(["test", "missing"], store, "fake") == "No test missing."
    assert kb.answer(["test", "../x"], store, "fake") == "No test ../x."
