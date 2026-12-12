import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

from harness.adapter import TARGETS, starting_code
from harness.cases import dumps, loads
from harness.gpu.evaluate import run_job
from harness.store import LocalStore

HIDDEN = loads((TARGETS / "fake" / "cases" / "hidden.json").read_text())

@pytest.hookimpl(tryfirst=True)
def pytest_configure(config):
    """Each worktree keeps the temporary folders of its tests in a folder of its own, where each session has a
    numbered folder that no other session removes while it runs. In pytest's shared default folder, a session removes
    old folders, also those of a session that runs in another worktree."""
    worktree = hashlib.sha256(str(config.rootpath).encode()).hexdigest()[:8]
    root = Path(tempfile.gettempdir()) / f"sinter-tests-{worktree}"
    root.mkdir(exist_ok=True)
    if os.geteuid() == 0:
        root.chmod(0o755)  # see reachable_tmp_path
    os.environ.setdefault("PYTEST_DEBUG_TEMPROOT", str(root))


FAST = ("        for _ in range(4):  # the same row, computed four times\n    ", "        if True:\n    ")
# Faster on two kinds, and three times slower on the kind that is 128 pixels wide.
FAST_BUT_ONE_KIND_SLOW = (FAST[0], "        for _ in range(12 if x.shape[1] == 128 else 1):\n    ")
FEWER_STEPS = ("STEPS = 8", "STEPS = 7")


def ends(**fields) -> list[str]:
    """A scripted session that prints only its result, as Claude Code does at the end of a session."""
    return [sys.executable, "-c", f"print({json.dumps(json.dumps({'type': 'result'} | fields))})"]


def edited(tmp_path: Path, name: str, old: str, new: str) -> Path:
    """A copy of the fake model's code with one edit."""
    code = tmp_path / name
    shutil.copytree(starting_code("fake"), code)
    source = (code / "fakemodel.py").read_text()
    assert old in source
    (code / "fakemodel.py").write_text(source.replace(old, new))
    return code


@pytest.fixture(autouse=True)
def reachable_tmp_path(tmp_path):
    """As root, an arm runs the code under test as another user, which must reach the folders of the test."""
    if os.geteuid() == 0:
        for folder in (tmp_path, *tmp_path.parents[:2]):  # pytest makes these three for the owner only
            folder.chmod(0o755)


@pytest.fixture(autouse=True)
def machine_folder(tmp_path_factory, monkeypatch):
    """The machine's folder of local mode, with its scratch homes and its store, is one of the test session's. The
    agent runs as the user of the tests, also when they run under sudo."""
    monkeypatch.setenv("HARNESS_DATA", str(tmp_path_factory.getbasetemp() / "machine"))
    monkeypatch.delenv("SUDO_USER", raising=False)


@pytest.fixture
def nvidia_smi(tmp_path, monkeypatch):
    """Puts a stand-in nvidia-smi first on the path, which prints a machine of ``count`` GPUs named ``name``."""
    def install(name: str = "NVIDIA H200", count: int = 1) -> None:
        folder = tmp_path / "smi"
        folder.mkdir(exist_ok=True)
        row = f"595.45.04, {name}, 143771 MiB, 700.00 W"
        script = folder / "nvidia-smi"
        script.write_text(f"""#!/bin/sh
case "$1" in
  --query-gpu=name) for i in $(seq {count}); do echo '{name}'; done ;;
  --query-gpu=driver_version,name,memory.total,power.limit) for i in $(seq {count}); do echo '{row}'; done ;;
  "") echo '| NVIDIA-SMI 595.45.04      Driver Version: 595.45.04      CUDA Version: 13.2     |' ;;
  *) exit 6 ;;
esac
""")
        script.chmod(0o755)
        monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    return install


@pytest.fixture
def store(tmp_path) -> LocalStore:
    """A store that holds the hidden cases and the original images of the fake model."""
    store = LocalStore(tmp_path / "store")
    store.put("hidden.json", dumps(HIDDEN).encode())
    run_job(base_job(store, mode="originals", arms={"original": str(starting_code("fake"))}, out="originals-run"),
            tmp_path)
    return store


def base_job(store: LocalStore, **fields) -> dict:
    return {"target": "fake", "store": str(store.root), "hidden_cases": "hidden.json", "originals": "originals",
            **fields}
