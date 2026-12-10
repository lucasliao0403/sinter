import os
import shutil
import subprocess
from pathlib import Path

import pytest

from harness.gpu.place import code_times, place


def sync(source: Path, destination: Path) -> Path:
    """Places ``source`` at ``destination`` with the times of the files that are there."""
    place(source, destination, code_times(destination) if destination.exists() else {})
    return destination


def builds(code: Path, build: Path) -> bool:
    """Whether ninja builds the kernel of ``code`` again, from a build file that names the source by its absolute
    path, as ``torch.utils.cpp_extension`` writes it."""
    build.mkdir(exist_ok=True)
    (build / "build.ninja").write_text(f"rule copy\n  command = cp $in $out\nbuild kernel.o: copy {code}/kernel.cu\n")
    done = subprocess.run(["ninja", "-C", str(build)], capture_output=True, text=True, check=True)
    return "no work to do" not in done.stdout


@pytest.mark.skipif(not shutil.which("ninja"), reason="needs ninja")
def test_ninja_builds_again_only_a_changed_kernel_of_code_placed_in_a_fixed_folder(tmp_path):
    source, build, fixed = tmp_path / "source", tmp_path / "build", tmp_path / "fixed"
    source.mkdir()
    (source / "kernel.cu").write_text("one")
    copy = shutil.copytree(source, tmp_path / "copy")
    assert builds(source, build) and not builds(source, build)
    assert builds(copy, build)  # the same bytes in another folder
    assert builds(sync(source, fixed), build) and not builds(sync(source, fixed), build)
    os.utime(source / "kernel.cu")  # the same bytes, newer, as a new commit gives them
    assert not builds(sync(source, fixed), build)
    (source / "kernel.cu").write_text("two")
    assert builds(sync(source, fixed), build) and not builds(sync(source, fixed), build)


def test_a_changed_file_is_newer_than_every_file_of_the_caches(tmp_path):
    source = tmp_path / "source"
    (source / "csrc").mkdir(parents=True)
    (source / "csrc" / "kernel.cu").write_text("one")
    (source / "model.py").write_text("import torch")
    (source / "link.py").symlink_to("model.py")
    known = code_times(source)
    (source / "csrc" / "kernel.cu").write_text("two")
    later = known["model.py"][1] + 10**12
    placed = place(source, tmp_path / "fixed", known, later)
    assert placed["model.py"] == known["model.py"] and placed["csrc/kernel.cu"][1] == later + 1
    assert (tmp_path / "fixed" / "link.py").is_symlink() and "link.py" not in placed
