"""Cases of more than one image per call: each image against its own original, and the time of the whole call."""

import io
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from conftest import base_job, edited

from harness.adapter import load_code, load_target, seeds, starting_code
from harness.cases import Case, dumps
from harness.compare import difference, png
from harness.gpu.evaluate import run_job
from harness.store import LocalStore

PAIR = Case("hb", "a kite over the sea", 12, "hidden", "b", {"width": 64, "height": 32, "batch": 2})
ONE = Case("h1", "a kite over the sea", 12, "hidden", "1", {"width": 64, "height": 32})
ODD_SEEDS_BLACK = ("        return self.decode(x)\n", "        return self.decode(x) * (seed % 2 == 0)\n")
BATCHED = ("class Pipeline:\n", "CALLS = []\n\n\nclass Pipeline:\n    def generate_batch(self, prompt, seeds, width, "
           "height, steps=STEPS):\n        CALLS.append(len(seeds))\n        return [self.generate(prompt, seed, width, "
           "height, steps) for seed in seeds]\n\n")


def test_a_batch_is_compared_image_by_image_and_saved_side_by_side():
    images = np.zeros((2, 32, 32, 3), np.uint8)
    other = images.copy()
    other[1, :16, :16] = 40
    assert difference(images, images) == {"mean": 0.0, "worst": 0.0}
    assert difference(other, images) == {"mean": 10.0, "worst": 40.0}  # the second image alone
    assert difference(images[:1], images)["mean"] == 255.0
    assert Image.open(io.BytesIO(png(images))).size == (64, 32)


def test_a_case_of_two_images_makes_both_in_one_call_and_its_single_steps_chain_to_them(tmp_path, monkeypatch):
    target = load_target("fake")
    load_code(target, starting_code("fake"))
    made = target.generate(PAIR)
    assert seeds(PAIR) == [12, 13] and made.shape == (2, 32, 64, 3)
    alone = [target.generate(Case("x", PAIR.prompt, seed, "hidden", "1", {"width": 64, "height": 32}))
             for seed in (12, 13)]
    assert np.array_equal(made, np.stack(alone)) and target.generate(ONE).shape == (32, 64, 3)
    state = target.start(PAIR)
    for index in range(target.steps(PAIR)):
        state = target.step(PAIR, state, index)
    assert np.array_equal(target.decode(PAIR, state), made)
    monkeypatch.delitem(sys.modules, "fakemodel")  # the second version of the code is a module of its own
    batched = load_target("fake")
    load_code(batched, edited(tmp_path, "batched", *BATCHED))
    assert np.array_equal(batched.generate(PAIR), made) and batched.model.CALLS == [2]


def test_an_evaluation_times_the_call_and_fails_a_batch_when_one_image_differs(tmp_path):
    store = LocalStore(tmp_path / "store")
    store.put("hidden.json", dumps([ONE, PAIR]).encode())
    job = base_job(store, groups=["hidden"])
    run_job(job | {"mode": "originals", "arms": {"original": str(starting_code("fake"))}, "out": "o"}, tmp_path)
    arms = {"best": str(starting_code("fake")), "candidate": str(edited(tmp_path, "odd", *ODD_SEEDS_BLACK))}
    run_job(job | {"mode": "evaluate", "arms": arms, "out": "e"}, tmp_path)
    made = json.loads(store.get("e/result.json"))
    best = {run["case"]: run for run in made["arms"]["best"]["runs"]}
    assert best["hb"]["seconds"] > 1.9 * best["h1"]["seconds"]  # two images in one call
    diff = {run["case"]: run["diff"] for run in made["arms"]["candidate"]["runs"]}
    assert diff["h1"]["worst"] == 0 and diff["hb"]["worst"] > 100  # the second image of the batch is black


class Tensor:
    """A stand-in for a torch tensor of an array."""

    def __init__(self, array):
        self.array = np.asarray(array, np.float32)

    def float(self):
        return self

    def cpu(self):
        return self

    def to(self, device):
        return self

    def numpy(self):
        return self.array


TORCH = SimpleNamespace(cuda=SimpleNamespace(reset_peak_memory_stats=lambda: None, synchronize=lambda: None),
                        from_numpy=Tensor)


def picture(seed: int, mode: str = "RGB") -> Image.Image:
    return Image.new(mode, (16, 8), (seed % 256,) * len(mode))


class Flux:
    """A stand-in for the pipeline of FLUX 3 Image Klein: the image of a seed is one gray of that seed."""

    def __init__(self, batched: bool):
        self.calls, self.batches = [], []
        if batched:
            self.generate_batch = lambda model, prompt, w, h, steps, guidance, seeds: self.batches.append(seeds) or [
                self.generate(model, prompt, [], w, h, steps, guidance, seed) for seed in seeds]

    def generate(self, model, prompt, references, width, height, steps, guidance, seed):
        self.calls.append(seed)
        return picture(seed)

    def start(self, width, height, seed):
        return Tensor([seed - 1])

    def step(self, model, prompt, width, height, steps, state, index):
        return Tensor(state.array + 1 / steps)

    def decode(self, state, width, height):
        return picture(int(round(state.array[0])))


class Ming:
    """A stand-in for TextToImage of Ming-Image-0.2-Design, as ``Flux``."""
    steps = 4

    def __init__(self, batched: bool):
        self.calls, self.batches = [], []
        if batched:
            self.generate_batch = lambda prompt, w, h, seeds, steps=None: self.batches.append(seeds) or [
                self.generate(prompt, w, h, seed) for seed in seeds]

    def generate(self, prompt, width, height, seed, steps=None):
        self.calls.append(seed)
        return picture(seed, "RGBA")

    def start(self, prompt, width, height, seed):
        return Tensor([seed - 1])

    def step(self, prompt, width, height, seed, state, index):
        return Tensor(state.array + 1 / self.steps)

    def decode(self, prompt, width, height, seed, state):
        return picture(int(round(state.array[0])), "RGBA")


@pytest.mark.parametrize("name, made, field", [("flux3_klein", Flux, "pipeline"), ("ming_image_02_design", Ming, "ming")])
def test_the_image_targets_make_a_batch_in_one_call_when_the_code_can(name, made, field):
    case = Case("p", "a fox", 40, "practice", "1", {"width": 16, "height": 8, "batch": 3})
    for batched in (False, True):
        target = load_target(name)
        code = made(batched)
        target.__dict__.update({"torch": TORCH, field: code, "spans": {}})
        images = target.generate(case)
        assert images.shape[0] == 3 and [int(image[0, 0, 0]) for image in images] == [40, 41, 42]
        assert code.calls == [40, 41, 42] and code.batches == ([[40, 41, 42]] if batched else [])
        state = target.start(case)
        for index in range(target.steps(case) if name == "ming_image_02_design" else 16):
            state = target.step(case, state, index)
        assert np.array_equal(target.decode(case, state), images)
