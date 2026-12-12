import pytest

from harness import box
from harness.errors import HarnessError


def test_the_box_writes_the_keys_the_data_folder_and_the_agent_user_for_the_clone():
    assert "/root/sinter.env" in box.START and "HARNESS_DATA=/data" in box.START
    assert f"HARNESS_AGENT_USER={box.USER}" in box.START and "CLAUDE_CODE_OAUTH_TOKEN" in box.START
    assert all(name in box.START for name in box.PASSED)


def test_a_box_needs_a_public_key(tmp_path, monkeypatch):
    monkeypatch.setattr(box.Path, "home", lambda: tmp_path)
    with pytest.raises(SystemExit, match="public key"):
        box.main([])


def test_the_default_gpu_of_a_box_has_a_price(tmp_path, monkeypatch):
    from harness.config import dollars_per_second

    started = []
    (tmp_path / "id.pub").write_text("ssh-ed25519 AAAA me")
    monkeypatch.setattr(box, "start", lambda gpu, hours, key: started.append(gpu))
    box.main(["--key", str(tmp_path / "id.pub")])
    assert dollars_per_second(started[0]) > 0
    with pytest.raises(HarnessError, match="no price for the GPU type A100-80GB"):
        dollars_per_second("A100-80GB")
