import io
import json

import pytest

from harness import cleanup, hosts, keys
from harness.adapter import starting_code
from harness.cli import main
from harness.config import SESSION_S
from harness.evaluation import code_hash
from harness.store import LocalStore

NOW = 1_000_000_000.0


class Sandbox:
    def __init__(self, code):
        self.code = code

    def poll(self):
        return self.code


def campaign(store, campaign_id: str, host: str = "laptop", stopped: str | None = None, age: float = 0.0) -> None:
    state = {"id": campaign_id, "host": host, "stopped": stopped, "saved_at": NOW - age}
    store.put(keys.state(campaign_id), json.dumps(state).encode())


@pytest.fixture
def sandboxes(monkeypatch):
    """The sandboxes that Modal would find, by campaign id; Modal itself is never called."""
    found = {}
    monkeypatch.setattr(hosts, "find", lambda campaign_id: found.get(campaign_id))
    return found


def test_only_volumes_that_the_harness_named_and_no_longer_needs_are_listed(tmp_path, sandboxes):
    store = LocalStore(tmp_path / "store")
    campaign(store, "ended", stopped="the caps are used")
    campaign(store, "busy")
    campaign(store, "crashed", age=SESSION_S * 2)
    campaign(store, "box-on", host="modal-cpu")
    campaign(store, "box-off", host="modal-cpu")
    sandboxes.update({"box-on": Sandbox(None), "box-off": Sandbox(0)})
    now = code_hash(starting_code("fake"))
    volumes = ["hf-cache", "scratch-ended", "scratch-busy", "scratch-crashed", "scratch-box-on", "scratch-box-off",
               "scratch-unknown", f"practice-fake-cpu-{now}", "practice-fake-B200-8-0123456789ab",
               "practice-fake_llm-cpu-0123456789ab-layers-0-7", "practice-gone-cpu-0123456789ab", "practice-other"]
    found = cleanup.unneeded(volumes, store, NOW)
    assert list(found) == ["scratch-ended", "scratch-crashed", "scratch-box-off", "practice-fake-B200-8-0123456789ab",
                           "practice-fake_llm-cpu-0123456789ab-layers-0-7"]


def test_the_modal_prefix_starts_every_name(tmp_path, monkeypatch, sandboxes):
    store = LocalStore(tmp_path / "store")
    campaign(store, "ended", stopped="done")
    monkeypatch.setenv("HARNESS_MODAL_PREFIX", "me-")
    volumes = ["scratch-ended", "practice-fake-cpu-0123456789ab", "me-scratch-ended",
               "me-practice-fake-cpu-0123456789ab"]
    assert list(cleanup.unneeded(volumes, store, NOW)) == ["me-scratch-ended", "me-practice-fake-cpu-0123456789ab"]


def test_cleanup_deletes_only_after_a_yes(tmp_path, monkeypatch, capsys, sandboxes):
    store = LocalStore(tmp_path / "store")
    campaign(store, "ended", stopped="done")
    deleted = []
    monkeypatch.setattr(cleanup, "modal_volumes", lambda: ["hf-cache", "scratch-ended"])
    monkeypatch.setattr(cleanup, "remove", deleted.extend)
    monkeypatch.setattr("sys.stdin", io.StringIO())  # no terminal, as in a script
    command = ["cleanup", "--store", str(store.root)]
    with pytest.raises(SystemExit, match="Delete the volumes above\\? No terminal to ask on: pass --yes."):
        main(command)
    assert not deleted
    assert "scratch-ended: the scratch home of a campaign that is not running" in capsys.readouterr().out
    main([*command, "--yes"])
    assert deleted == ["scratch-ended"] and "The volumes are deleted." in capsys.readouterr().out
