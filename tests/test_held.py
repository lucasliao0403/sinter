import sys

import numpy as np
import pytest

from harness.gpu import bench, held

LOADER = '''import numpy as np
READS = []


def load(path, scale=1):
    READS.append(path)
    return {"w": np.load(path) * scale}


class Model:
    @classmethod
    def from_pretrained(cls, path):
        READS.append(path)
        return [np.load(path)]
'''


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(held, "HELD", {})
    yield
    sys.meta_path[:] = [finder for finder in sys.meta_path if not isinstance(finder, held.Patcher)]


def test_a_kept_value_is_made_once_per_version_of_its_code():
    made = []
    make = lambda: made.append(1) or np.arange(4)
    first = bench.keep("x", make, test_a_kept_value_is_made_once_per_version_of_its_code)
    assert bench.keep("x", make, test_a_kept_value_is_made_once_per_version_of_its_code) is first and len(made) == 1
    bench.keep("x", make, fresh)  # other code made it
    assert len(made) == 2


def test_a_value_that_changed_in_place_is_dropped():
    kept = held.keep("weights", lambda: {"a": np.arange(10, dtype=np.float32), "b": [np.ones(3)]})
    held.keep("other", lambda: np.zeros(2))
    assert held.changed() == []
    kept["b"][0][1] = 2.0
    assert held.changed() == ["weights"] and list(held.HELD) == ["other"]


def test_a_plain_object_whose_arrays_changed_in_place_is_dropped():
    class Loaded:
        def __init__(self):
            self.weights, self.me = {"w": np.arange(4.0)}, self  # with a cycle

    kept = held.keep("best", Loaded)
    assert held.changed() == []
    kept.weights["w"][0] = 9.0
    assert held.changed() == ["best"]


def test_a_fingerprint_sees_a_change_of_one_byte_and_two_values_that_swap():
    array = np.arange(1001, dtype=np.int16)  # 2002 bytes: 250 words and 2 bytes after them
    swapped = array.copy()
    swapped[[3, 7]] = swapped[[7, 3]]
    one, last = array.copy(), array.copy()
    one.view(np.uint8)[11] ^= 1
    last.view(np.uint8)[-1] ^= 1
    prints = {held.fingerprint(value) for value in (array, swapped, one, last, array.astype(np.int32))}
    assert len(prints) == 5 and held.fingerprint(array.copy()) == held.fingerprint(array)


def test_a_tensor_has_the_sums_of_the_array_of_its_bytes(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(held, "CHUNK", 3)  # several parts, and a last one that is shorter
    array = np.random.default_rng(0).integers(-2**15, 2**15, 1003, dtype=np.int16)
    tensor = torch.from_numpy(array)
    assert held.tensor_sums(torch, tensor) == held.array_sums(array)
    assert held.tensor_sums(torch, tensor[1:]) == held.array_sums(array[1:])  # a view that starts in a word


def test_a_loader_reads_the_weights_under_the_weights_folder_once(tmp_path, monkeypatch):
    (tmp_path / "weightsio.py").write_text(LOADER)
    weights = tmp_path / "weights"
    weights.mkdir()
    np.save(weights / "w.npy", np.arange(3.0))
    np.save(tmp_path / "elsewhere.npy", np.arange(3.0))
    monkeypatch.setenv("WEIGHTS_DIR", str(weights))
    monkeypatch.setitem(held.LOADERS, "weightsio", ("load", "Model.from_pretrained"))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "weightsio", raising=False)
    held.install()
    import weightsio

    first, again = weightsio.load(str(weights / "w.npy")), weightsio.load(weights / "w.npy")
    assert first["w"] is not again["w"] and len(weightsio.READS) == 1  # each call has its own copy
    weightsio.load(weights / "w.npy", scale=2)  # other arguments read again
    weightsio.load(tmp_path / "elsewhere.npy")
    weightsio.load(tmp_path / "elsewhere.npy")  # outside the weights folder every call reads
    model = weightsio.Model.from_pretrained(weights / "w.npy")
    model[0][0] = 9.0
    model.append(np.ones(2))
    again = weightsio.Model.from_pretrained(weights / "w.npy")
    assert len(again) == 1 and again[0].tolist() == [0.0, 1.0, 2.0] and len(weightsio.READS) == 5
    first["w"][0] = 9.0
    assert held.changed() == []  # a change to a copy changes nothing that is held
    weightsio.load(weights / "w.npy")
    assert len(weightsio.READS) == 5


def test_a_model_changed_by_the_code_that_loads_it_leaves_the_next_copy_as_read():
    torch = pytest.importorskip("torch")
    loaded = held.keep("model", lambda: (torch.nn.Sequential(*[torch.nn.Linear(4, 4) for _ in range(3)]), {}),
                       copied=True)
    model, _ = held.copy_of(loaded)
    model[0].weight = torch.nn.Parameter(model[0].weight[:2])  # a weight swapped for a view
    del model[2:]  # layers cut
    model.register_forward_hook(lambda *_: None)
    model.to(torch.float64)
    again, _ = held.copy_of(loaded)
    assert len(again) == 3 and not again._forward_hooks and again[0].weight.shape == (4, 4)
    assert again[1].weight.dtype == torch.float32 and again[1].weight.data_ptr() != loaded[0][1].weight.data_ptr()
    assert held.changed() == []


def test_a_tensor_outside_host_memory_is_shared_and_a_write_into_it_drops_the_value(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(held, "on_host", lambda item: False)  # as if on a GPU
    loaded = held.keep("model", lambda: torch.nn.Linear(2, 2), copied=True)
    model = held.copy_of(loaded)
    assert model.weight is not loaded.weight and model.weight.data_ptr() == loaded.weight.data_ptr()
    model.weight = torch.nn.Parameter(torch.zeros(2, 2))
    assert held.changed() == []
    held.copy_of(loaded).weight.data.add_(1.0)
    assert held.changed() == ["model"]


def test_a_value_that_cannot_be_copied_goes_to_its_call_and_is_read_again(tmp_path, monkeypatch, capsys):
    import threading

    monkeypatch.setenv("WEIGHTS_DIR", str(tmp_path))
    reads = []
    read = lambda path: reads.append(path) or {"lock": threading.Lock()}
    first = held.remembered("read", read, (str(tmp_path / "w"),), {})
    assert held.remembered("read", read, (str(tmp_path / "w"),), {}) is not first and len(reads) == 2
    assert "cannot copy read(" in capsys.readouterr().err and held.HELD == {}
