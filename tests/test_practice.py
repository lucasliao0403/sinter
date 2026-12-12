import json
import shutil
import sys
import time
from types import SimpleNamespace

from conftest import base_job
from test_runners import fake_modal

from harness import practice
from harness.adapter import starting_code
from harness.gpu.evaluate import run_job
from harness.runners import PRACTICE_KEYS, LocalRunner, ModalRunner, practice_volume


def test_only_the_practice_cases_are_copied(store, tmp_path):
    keys = practice.keys(store, "fake", "originals")
    assert keys and all("/hid" not in key for key in keys) and any("/states/" in key for key in keys)
    assert len([key for key in keys if "/states/" not in key]) == 3  # the image of each practice case
    assert any("/hid" in key for key in store.keys("originals/"))  # the store has hidden originals
    copied = tmp_path / "copy"
    assert practice.copy(store, "fake", "originals", copied) == keys
    assert sorted(str(path.relative_to(copied)) for path in copied.rglob("*") if path.is_file()) == keys


def test_a_local_script_gets_the_practice_originals_and_nothing_hidden(store, tmp_path):
    code = shutil.copytree(starting_code("fake"), tmp_path / "code")
    (code / "list.py").write_text("import os, pathlib\nroot = pathlib.Path(os.environ['PRACTICE_STORE'])\n"
                                  "print(os.environ['PRACTICE_ORIGINALS'], os.environ['SCRATCH_GPU'], "
                                  "sorted(str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()))\n")
    runner = LocalRunner(str(store.root), homes=tmp_path / "homes")
    result, _ = runner.scratch({"target": "fake", "campaign": "c1", "code": str(code), "script": "list.py",
                                "arguments": [], "seconds": 30, "gpu": "cpu", "originals": "originals"})
    printed = result["stdout"]
    assert printed.startswith("originals cpu [") and "hidden" not in printed and "/hid" not in printed
    assert str(practice.keys(store, "fake", "originals")) in printed


class FakeVolume:
    """The practice volume: empty at the first look, then complete."""

    def __init__(self, keys: list[str]):
        self.keys, self.reads = keys, 0

    def read_file(self, path: str):
        self.reads += 1
        if self.reads == 1:
            raise FileNotFoundError(path)
        return [json.dumps(self.keys).encode()]

    def read_only(self):
        return "practice, read-only"


def test_the_practice_volume_is_filled_once_without_the_stores_keys_in_the_scratch_box(store, tmp_path, monkeypatch):
    made, volume = [], FakeVolume(practice.keys(store, "fake", "originals"))
    modal = fake_modal(made)
    other = modal.Volume.from_name
    modal.Volume.from_name = lambda name, **options: volume if name == "practice-originals" else other(name, **options)
    modal.Secret = SimpleNamespace(from_dict=lambda keys: sorted(keys))
    monkeypatch.setitem(sys.modules, "modal", modal)
    for key in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_DEFAULT_REGION"):
        monkeypatch.setenv(key, "x")
    runner = ModalRunner("fake", str(store.root), gpu="L40S")
    monkeypatch.setattr(runner, "image", lambda: "image")
    monkeypatch.setattr("harness.runtime.read", lambda target: {})
    request = {"target": "fake", "campaign": "fake-1", "code": str(tmp_path), "script": "try.py", "arguments": [],
               "seconds": 30, "originals": "originals"}
    runner.scratch(request)
    filler, box = made
    assert filler.settings["secrets"] and f"/job/{PRACTICE_KEYS}" in filler.files
    assert "harness.practice" in filler.commands[0][-1] and filler.ended
    assert "secrets" not in box.settings and box.settings["volumes"]["/practice"] == "practice, read-only"
    assert json.loads(box.files["/scratch/run/request.json"])["practice"] == "/practice"
    runner.scratch(request)  # the runner knows the volume is complete now
    assert len(made) == 3 and volume.reads == 1
    ModalRunner("fake", str(store.root), gpu="L40S").practice("originals")  # a new runner looks and finds it complete
    assert len(made) == 3 and volume.reads == 2


def test_the_practice_volume_is_named_after_the_originals():
    assert practice_volume("originals/flux3_klein/B200/eea46f3983b5") == "practice-flux3_klein-B200-eea46f3983b5"
    assert practice_volume("originals/flux3_klein/B200:8/eea46f3983b5") == "practice-flux3_klein-B200-8-eea46f3983b5"


def test_filling_the_practice_volume_is_not_paid_as_gpu_time(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "modal", fake_modal([]))
    runner = ModalRunner("fake", "store", gpu="L40S")
    monkeypatch.setattr(runner, "image", lambda: "image")
    monkeypatch.setattr("harness.runtime.read", lambda target: {})
    monkeypatch.setattr(runner, "practice", lambda originals: time.sleep(2))
    _, paid = runner.scratch({"target": "fake", "campaign": "fake-1", "code": str(tmp_path), "script": "try.py",
                              "arguments": [], "seconds": 30, "originals": "originals"})
    assert paid.seconds < 2


def test_the_practice_cases_of_every_workload_are_copied_and_a_shared_case_once(store, tmp_path):
    (tmp_path / "again").mkdir()
    run_job(base_job(store, mode="originals", arms={"original": str(starting_code("fake"))}, out="o2",
                     workload="batched", hidden_cases="targets/fake/kinds/batched/hidden.json"), tmp_path / "again")
    keys = [key for key in practice.keys(store, "fake", "originals") if "/states/" not in key]
    assert len(keys) == 5 and any("/p2b-" in key for key in keys)  # p1 is in both workloads
    assert all("/hid" not in key for key in practice.keys(store, "fake", "originals"))
