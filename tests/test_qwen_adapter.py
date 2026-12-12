"""The Qwen adapter end to end on a tiny random checkpoint, on the CPU. Skipped without torch, safetensors and
transformers, which makes the checkpoint."""

import hashlib
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("transformers", minversion="5.25.0")
from test_qwen import TINY, reference  # noqa: E402

from harness.adapter import load_code, load_target, starting_code  # noqa: E402
from harness.cases import Case  # noqa: E402
from targets.qwen import adapter, workload  # noqa: E402
from targets.qwen.make_cases import KINDS  # noqa: E402
from targets.shared import llm  # noqa: E402

FROZEN = Path(adapter.__file__).parent / "frozen"
# The digest of the files in frozen/, in the order of their paths. It makes the input of a selection after layer 0: a change to it needs new originals.
FROZEN_SHA256 = "b2efe5bb0f856bcc10d1806616cc6b50e0d15372d2fa7d26eb4f4dc7c9b678c5"
CASE = Case("t", "", 5, "practice", "1", {"batch": 2, "prompt_tokens": 70, "new_tokens": 3})


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    folder = tmp_path_factory.mktemp("weights")
    reference(folder / adapter.FOLDER)
    return folder


def tiny(weights, monkeypatch, option=""):
    """The target on the tiny checkpoint, whose 8 layers stand for the 64 of the model."""
    monkeypatch.setenv(llm.WEIGHTS_ENV, str(weights))
    monkeypatch.setattr(workload.WORKLOAD, "text_ids", lambda: np.arange(1000) % TINY["vocab_size"])
    monkeypatch.setattr(workload.WORKLOAD, "bos", 1)
    monkeypatch.setattr(adapter.Target, "num_layers", 8)
    monkeypatch.setattr(adapter.Target, "layers", tuple(range(8)))
    made = load_target("qwen", option)
    load_code(made, starting_code("qwen"))
    return made


def test_the_output_is_the_hidden_states_after_the_last_layer_at_the_positions_of_the_case(weights, monkeypatch):
    target = tiny(weights, monkeypatch)
    output = target.generate(CASE)
    rows, columns = workload.positions(CASE)
    assert output.shape == (len(rows), TINY["hidden_size"]) and output.dtype == np.float32
    ids = target.case_input(CASE)
    assert not ids.dtype.is_floating_point and (ids[:, 0] == 1).all()
    whole = target.model.forward(ids, target.model.new_cache(2, 73)).float().numpy()
    np.testing.assert_allclose(output[columns < 70], whole[rows, columns][columns < 70], rtol=0, atol=0)
    np.testing.assert_allclose(output, whole[rows, columns], rtol=0.05, atol=0.05)
    assert set(target.stage_seconds()) == {"prefill", "decode"}


def test_a_selection_after_layer_0_is_fed_by_the_frozen_layers(weights, monkeypatch):
    from targets.shared.top_token import same_top_token

    default = tiny(weights, monkeypatch).generate(CASE)
    later = tiny(weights, monkeypatch, "layers=2-7")
    assert later.layers == tuple(range(2, 8)) and later.case_input(CASE).dtype.is_floating_point
    np.testing.assert_allclose(later.generate(CASE), default, rtol=0, atol=0)
    assert same_top_token("qwen", default, default) == 1.0
    assert same_top_token("qwen", default, -default) < 1.0


def test_the_memory_rule_stops_a_model_that_holds_too_much(weights, monkeypatch):
    target = tiny(weights, monkeypatch)
    monkeypatch.setattr(target, "allocated", lambda: 8 * adapter.Target.rest_bytes_per_layer + 1)
    with pytest.raises(adapter.MemoryRule, match="at rest"):
        target.generate(CASE)


def test_a_short_selection_from_layer_0_may_also_hold_the_share_of_the_embeddings_of_the_layers_left_out(
        weights, monkeypatch):
    target = tiny(weights, monkeypatch, "layers=0-1")
    share = TINY["vocab_size"] * TINY["hidden_size"] * 2 * 6 // 8  # bfloat16 embeddings, 6 of 8 layers left out
    monkeypatch.setattr(target, "allocated", lambda: 2 * adapter.Target.rest_bytes_per_layer + share)
    target.check_rest("after the load")
    monkeypatch.setattr(target, "allocated", lambda: 2 * adapter.Target.rest_bytes_per_layer + share + 1)
    with pytest.raises(adapter.MemoryRule, match="for the embeddings of the layers left out"):
        target.check_rest("after the load")


def files(folder: Path) -> dict[str, bytes]:
    return {path.relative_to(folder).as_posix(): path.read_bytes() for path in sorted(folder.rglob("*"))
            if path.is_file() and "__pycache__" not in path.parts}


def test_the_frozen_code_is_the_start_code_and_does_not_change():
    frozen = files(FROZEN)
    assert frozen == files(starting_code("qwen") / "qwen")
    assert hashlib.sha256(b"".join(frozen[name] for name in sorted(frozen))).hexdigest() == FROZEN_SHA256


def test_the_ids_of_a_case_never_change_and_every_kind_fits_in_the_text():
    case = Case("x", "", 12345, "practice", "1", {"batch": 3, "prompt_tokens": 100, "new_tokens": 20})
    ids = workload.case_ids(case)
    assert ids.shape == (3, 120) and (ids[:, 0] == workload.BOS).all()
    assert hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()[:16] == "27033152d726f94e"
    for kind, batch, prompt, new, _ in KINDS:
        ids = workload.case_ids(Case("x", "", 7, "practice", kind,
                                     {"batch": batch, "prompt_tokens": prompt, "new_tokens": new}))
        assert ids.shape == (batch, prompt + new) and len({tuple(row[1:9]) for row in ids}) == batch
