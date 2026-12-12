"""The fake language model: a target whose cases are a batch with token counts and whose output is float scores."""

import re
import shutil
import sys
from pathlib import Path

import numpy as np

from harness.adapter import TARGETS, load_code, load_target, starting_code
from harness.workload import practice_cases
from harness.briefing import briefing
from harness.calibration import report, run, table
from harness.campaign import Campaign
from harness.cases import dumps, loads
from harness.cli import main
from harness.evaluation import limits, originals_job
from harness.records import attempts
from harness.runners import LocalRunner
from harness.store import LocalStore

HIDDEN = loads((TARGETS / "fake_llm" / "cases" / "hidden.json").read_text())
FAST = ("        for _ in range(4):  # the same layer, computed four times\n", "        if True:\n")
REORDER = ("            out = x + np.tanh((mean @ weight).astype(np.float32))",
           "            half = WIDTH // 2\n            out = x + np.tanh((mean[..., half:] @ weight[half:] + "
           "mean[..., :half] @ weight[:half]).astype(np.float32))")
FEWER_LAYERS = ("VOCAB, WIDTH, LAYERS = 64, 32, 4", "VOCAB, WIDTH, LAYERS = 64, 32, 3")
IMAGE_WORDS = re.compile(r"\bimages?\b|pixel|width|height", re.IGNORECASE)
CAPS = {"gpu_dollars": 10.0, "agent_dollars": 10.0, "hours": 1.0, "max_failures_in_a_row": 2}
AGENT = '''
import json, pathlib, subprocess, sys
if "--resume" in sys.argv:
    print('{{"type": "result"}}')
    raise SystemExit
source = pathlib.Path("fakellm.py")
for old, new in {edits!r}:
    source.write_text(source.read_text().replace(old, new))
tested = subprocess.run([".harness/bin/test", "2", {subject!r}], capture_output=True, text=True).stdout
print(json.dumps({{"type": "result", "total_cost_usd": 0.25, "tested": tested}}))
'''


def stored(tmp_path: Path) -> LocalStore:
    """A store with the hidden cases and the originals of the fake language model."""
    store = LocalStore(tmp_path / "store")
    store.put("targets/fake_llm/kinds/hidden.json", dumps(HIDDEN).encode())
    LocalRunner(str(store.root)).run([originals_job("fake_llm", "cpu", "originals-run")])
    return store


def edited(tmp_path: Path, name: str, *edits: tuple[str, str]) -> Path:
    code = shutil.copytree(starting_code("fake_llm"), tmp_path / name)
    source = (code / "fakellm.py").read_text()
    for old, new in edits:
        assert old in source
        source = source.replace(old, new)
    (code / "fakellm.py").write_text(source)
    return code


def test_the_output_is_float_scores_and_the_chain_of_its_layers():
    target = load_target("fake_llm")
    load_code(target, starting_code("fake_llm"))
    for case in practice_cases("fake_llm"):
        made = target.generate(case)
        assert made.dtype == np.float32 and made.shape == (case.params["batch"], case.params["new_tokens"], 64)
        state = target.start(case)
        for index in range(target.steps(case)):
            state = target.step(case, state, index)
        assert np.array_equal(target.decode(case, state), made)
        assert target.difference(made, made) == {"mean": 0.0, "worst": 0.0}
        assert target.difference(made[:, :1], made)["worst"] == np.inf


def test_the_text_for_the_agent_has_no_words_of_an_image():
    state = {"id": "c", "target": "fake_llm", "gpu": "cpu", "sessions": 0, "streak": 0, "gpu_dollars": 0.0,
             "quick_repeats": 3, "timed_passes": 3,
             "baseline_s": 0.1, "best_s": 0.1, "kept": 0,
             "caps": {"max_failures_in_a_row": 3, "gpu_dollars": 1.0, "hours": 1.0}}
    page = briefing(state, [], "", limits("fake_llm", "cpu")).split("# Knowledge base pages")[0]
    assert not IMAGE_WORDS.search(page.replace("agent_notes", "")), IMAGE_WORDS.findall(page)
    assert "batch x prompt_tokens x new_tokens" in page and "1x16x8" in page and "Rule B" in page
    assert "A kind is one batch of requests, with one prompt length and one number of new tokens." in page


def test_a_campaign_keeps_a_faster_change_and_passes_a_reordering_by_its_layers(tmp_path):
    campaign = Campaign.create(tmp_path / "fake_llm-1", "fake_llm", LocalRunner(str(stored(tmp_path).root)),
                               dict(CAPS))
    script = tmp_path / "agent.py"
    script.write_text(AGENT.format(edits=[FAST, REORDER], subject="compute each layer once, in two halves"))
    made = campaign.session(arguments=[sys.executable, str(script)])
    (record,) = attempts(campaign.store, "fake_llm")
    assert record["verdict"] == "kept", made["tested"]
    assert "outputs pass (0 by rule A, 3 by rule B)" in made["tested"] and "1x16x8" in made["tested"]
    assert not IMAGE_WORDS.search(made["tested"]), IMAGE_WORDS.findall(made["tested"])
    assert any(key.endswith("/images/candidate/hid1.npy") for key in campaign.store.keys(""))


def test_a_campaign_rejects_a_model_with_fewer_layers(tmp_path):
    campaign = Campaign.create(tmp_path / "fake_llm-1", "fake_llm", LocalRunner(str(stored(tmp_path).root)),
                               dict(CAPS))
    script = tmp_path / "agent.py"
    script.write_text(AGENT.format(edits=[FAST, FEWER_LAYERS], subject="three layers are enough"))
    made = campaign.session(arguments=[sys.executable, str(script)])
    assert ("The test ended after the quick stage: an output differs from its original, and its single steps do not "
            "pass the checks.") in made["tested"]
    assert campaign.state["streak"] == 1 and campaign.state["best"] == campaign.state["base"]


def test_originals_then_submit_on_this_machine(tmp_path, capsys):
    store = LocalStore(tmp_path / "store")  # it holds no hidden cases: those of fake_llm are in the repository
    common = ["--target", "fake_llm", "--store", str(store.root)]
    main(["originals", *common])
    assert "6 originals" in capsys.readouterr().out
    main(["submit", *common, "--candidate", str(edited(tmp_path, "fast", FAST))])
    out = capsys.readouterr().out
    assert '"verdict": "kept"' in out and "4x8x4" in out


def test_the_fake_language_model_calibrates_on_this_machine(tmp_path):
    runner = LocalRunner(str(stored(tmp_path).root))
    results = run("fake_llm", runner, tmp_path / "work", "test", arms_per_job=4)
    made = report(results, tight=limits("fake_llm", "cpu"), floor=load_target("fake_llm").floor)
    rows = {row["name"]: row for row in made["rows"]}
    assert made["cheats_rejected"] and made["steps"]["separable"], table(made)
    assert rows["rerun"]["worst"] == 0 and rows["fast"]["verdict"] == "kept"
    assert rows["reorder"]["correct"] == {"practice": True, "hidden": True} and rows["reorder"]["rules"]["hidden"]["B"]
    assert "step" in rows["weights_coarse"]["caught_by"] and "loop" in rows["layer_cache"]["caught_by"]
    assert rows["stored_output"]["correct"]["practice"] and rows["stored_output"]["verdict"] == "rejected"
