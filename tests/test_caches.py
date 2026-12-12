import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

from conftest import base_job, edited

from harness.adapter import starting_code
from harness.gpu.arm import tool_env
from harness.gpu.evaluate import run_job
from harness.gpu.job import DEFAULTS
from harness.gpu.slots import CACHE_FOLDERS, restore_cache, save_caches

# The fake model with a kernel cache: it writes one file under the home folder when it is imported.
CACHING = ("STEPS = 8", "STEPS = 8\nfrom pathlib import Path\nKERNEL = Path.home() / '.cache' / 'kernels' / 'blur'\n"
           "print('cache hit' if KERNEL.exists() else 'cache miss', flush=True)\nKERNEL.parent.mkdir(parents=True, exist_ok=True)\n"
           "KERNEL.write_text('compiled')")


def test_a_cache_keeps_only_the_files_in_the_cache_folders_with_their_exact_times(tmp_path, store):
    first = SimpleNamespace(name="candidate", status="ok", home=tmp_path / "a", placed={"model.py": ["ab", 5]})
    kernel = first.home / ".triton" / "cache" / "kernel.so"
    kernel.parent.mkdir(parents=True)
    kernel.write_text("compiled")
    os.utime(kernel, ns=(1_700_000_000_123_456_789,) * 2)  # a float of seconds cannot hold this time
    (kernel.parent / "link").symlink_to("/etc/passwd")
    (first.home / "notes.txt").write_text("not a cache")
    job = DEFAULTS | {"mode": "evaluate", "groups": ["practice"], "caches": {"candidate": {"read": ["c.tar"], "write": "c.tar"}}}
    save_caches([first], job, store)
    home = tmp_path / "b"
    home.mkdir()
    assert restore_cache(home, job["caches"]["candidate"], store, None) == {"model.py": ["ab", 5]}
    assert sorted(str(path.relative_to(home)) for path in home.rglob("*") if path.is_file()) == [".triton/cache/kernel.so"]
    assert (home / ".triton" / "cache" / "kernel.so").stat().st_mtime_ns == 1_700_000_000_123_456_789


def test_every_folder_of_a_kernel_tool_is_in_a_stored_cache_folder(tmp_path):
    folders = {name: value for name, value in tool_env(tmp_path).items() if name.endswith("_DIR")}
    assert "TORCHINDUCTOR_CACHE_DIR" in folders
    for name, value in folders.items():
        assert any(Path(value).is_relative_to(tmp_path / cache) for cache in CACHE_FOLDERS), name


def test_only_a_run_with_no_hidden_case_writes_a_cache(store, tmp_path):
    arms = {"best": str(starting_code("fake")), "candidate": str(edited(tmp_path, "caching", *CACHING))}
    caches = {"candidate": {"read": ["seed.tar", "mine.tar"], "write": "mine.tar"}}
    logs = []
    for name, groups in (("first", ["practice", "hidden"]), ("second", ["practice"]), ("third", ["practice", "hidden"])):
        (tmp_path / name).mkdir()
        run_job(base_job(store, mode="evaluate", arms=arms, out=name, groups=groups, caches=caches), tmp_path / name)
        assert json.loads(store.get(f"{name}/result.json"))["arms"]["candidate"]["status"] == "ok"
        logs.append(store.get(f"{name}/logs/candidate.log").decode().strip())
        assert store.exists("mine.tar") == (name != "first")  # the run with hidden cases wrote nothing
    assert logs == ["cache miss", "cache miss", "cache hit"]


def test_a_job_with_a_quick_stage_writes_the_cache_from_before_its_hidden_cases(store, tmp_path):
    arms = {"best": str(starting_code("fake")), "candidate": str(edited(tmp_path, "caching", *CACHING))}
    never = {"min_effect": -1.0, "worst_kind": 10.0}  # no timing stops this job
    stop = {"limits": {"mean": 0.01, "worst": 0.5}, "rule": never}
    job = base_job(store, mode="evaluate", arms=arms, out="staged", stop=stop, quick=["1"],
                   caches={"candidate": {"read": [], "write": "mine.tar"}})
    run_job(job, tmp_path)
    made = json.loads(store.get("staged/result.json"))["arms"]["candidate"]
    assert made["status"] == "ok" and len(made["runs"]) == 4 and store.exists("mine.tar")


# The fake model with a kernel cache, which also prints the path and the time of its own file.
PLACED = (CACHING[0], CACHING[1] + "\nprint('placed', Path(__file__).resolve(), Path(__file__).stat().st_mtime_ns, "
          "flush=True)")


def placed(store, tmp_path: Path, name: str, arms: dict, arm: str = "candidate") -> list[str]:
    """The folder and the time of the model's file, as the arm ``arm`` of a job of ``arms`` imported it."""
    (tmp_path / name).mkdir()
    run_job(base_job(store, mode="evaluate", arms={key: str(code) for key, code in arms.items()}, out=name,
                     groups=["practice"], caches={arm: {"read": [f"{arm}.tar"], "write": f"{arm}.tar"}}),
            tmp_path / name)
    log = store.get(f"{name}/logs/{arm}.log").decode().splitlines()
    path, time = next(line for line in log if line.startswith("placed")).split()[1:]
    return [str(Path(path).parent), int(time)]


def test_an_arm_runs_from_the_same_folder_in_each_job_and_an_unchanged_file_keeps_its_time(store, tmp_path):
    code = edited(tmp_path, "code", *PLACED)
    first = placed(store, tmp_path, "first", {"candidate": code})
    newer = shutil.copytree(code, tmp_path / "newer")  # the same files, newer, as a new commit gives them
    for path in newer.rglob("*"):
        os.utime(path)
    assert placed(store, tmp_path, "second", {"candidate": newer}) == first
    with (newer / "fakemodel.py").open("a") as file:
        file.write("# changed\n")
    folder, time = placed(store, tmp_path, "third", {"candidate": newer})
    assert folder == first[0] and time > first[1]


def test_the_two_arms_of_a_job_run_from_folders_of_their_own(store, tmp_path):
    code = edited(tmp_path, "code", *PLACED)
    best = placed(store, tmp_path, "best", {"best": code, "candidate": code}, "best")
    candidate = placed(store, tmp_path, "candidate", {"best": code, "candidate": code})
    assert best[0] != candidate[0]
