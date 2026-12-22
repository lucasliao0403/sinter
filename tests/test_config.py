import hashlib
import importlib
import re
from pathlib import Path

import pytest

from harness.config import AWS_KEYS, ROOT, default_campaigns, store_uri
from harness.hosts import PASSED


@pytest.fixture(autouse=True)
def restored_config_module():
    """A reload binds new dicts in ``harness.config``, and a module that imported one of them keeps the old one:
    ``tests/test_scratch.py`` patches ``GPU_DOLLARS_PER_SECOND`` that way, while ``dollars_per_second`` reads the dict
    of the reloaded module, so the test passes alone and fails in a whole run. The names go back as this file found
    them."""
    from harness import config

    found = dict(vars(config))
    yield
    for name, value in found.items():
        if vars(config).get(name) is not value:
            setattr(config, name, value)


def test_the_default_campaign_folder_is_outside_the_home_folder_on_macos_and_on_linux():
    assert default_campaigns("darwin") == Path("/Users/Shared/inference-campaigns")
    linux = default_campaigns("linux")
    assert Path.home() not in linux.parents and linux.parent.is_dir()  # the harness can make the folder


def test_env_example_names_every_variable_that_the_harness_reads():
    sources = [*(ROOT / "harness").rglob("*.py"), *(ROOT / "targets" / "shared").glob("*.py"),
               *(ROOT / "targets").glob("*/adapter.py")]
    # os.environ["X"], os.environ.get("X"), X_ENV = "X", LOGIN = "X", and the names that scratch.py sets for a script
    read = re.compile(r"""environ(?:\[|\.get\()["'](\w+)|(?:_ENV|LOGIN) = "(\w+)"|"([A-Z_]+)": "[a-z]+",""")
    names = {name for path in sources for match in read.findall(path.read_text()) for name in match if name}
    # BENCH_S3_BUCKET is a fallback of HARNESS_STORE that .env.example leaves out, so that it names one setting.
    names = (names | {*AWS_KEYS, *PASSED}) - {"PATH", "HOME", "BENCH_S3_BUCKET"}
    listed = set(re.findall(r"\b[A-Z][A-Z0-9_]{2,}\b", (ROOT / ".env.example").read_text()))
    assert {"PRACTICE_STORE", "CLAUDE_CODE_OAUTH_TOKEN"} <= names and not names - listed


def test_the_store_is_harness_store_with_a_folder_made_absolute_or_else_the_bucket(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BENCH_S3_BUCKET", "b")
    monkeypatch.setenv("HARNESS_STORE", "store")
    assert store_uri() == str(tmp_path / "store")
    monkeypatch.setenv("HARNESS_STORE", "s3://other/runs")
    assert store_uri() == "s3://other/runs"
    monkeypatch.delenv("HARNESS_STORE")
    assert store_uri() == "s3://b/harness"


def test_the_temporary_folders_of_the_tests_are_in_a_folder_of_this_worktree_and_session(tmp_path, pytestconfig):
    """pytest removes old folders in its shared default folder, also those of a session in another worktree. A given
    --basetemp is emptied when a session starts, also while another session uses it."""
    given = any(arg.startswith("--basetemp") for arg in pytestconfig.invocation_params.args)
    worktree = hashlib.sha256(str(pytestconfig.rootpath).encode()).hexdigest()[:8]
    session = tmp_path.parent  # a numbered folder of this session, locked while it runs
    assert given or (session.parent.parent.name == f"sinter-tests-{worktree}" and session.name.startswith("pytest-"))


def test_the_runs_per_case_of_a_test_come_from_the_environment(monkeypatch):
    from harness import config
    monkeypatch.setenv("HARNESS_QUICK_REPEATS", "1")
    monkeypatch.setenv("HARNESS_TIMED_PASSES", "2")
    assert (importlib.reload(config).QUICK_REPEATS, config.TIMED_PASSES) == (1, 2)
    monkeypatch.delenv("HARNESS_QUICK_REPEATS")
    monkeypatch.delenv("HARNESS_TIMED_PASSES")
    assert (importlib.reload(config).QUICK_REPEATS, config.TIMED_PASSES) == (3, 3)
