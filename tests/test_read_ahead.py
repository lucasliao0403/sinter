from concurrent.futures import ThreadPoolExecutor

from harness.gpu import job as gpu_job
from harness.gpu import weights
from harness.gpu.weights import read_ahead, read_part, read_weights, weight_files


def test_the_weight_files_are_those_that_the_runtime_names(tmp_path, monkeypatch):
    folder = tmp_path / "flux-3-image-klein"
    for name in ("ae.safetensors", "text_encoder/model.safetensors", "variants/fp8r/dit.safetensors",
                 "variants/nvfp4/dit.safetensors"):
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(b"w" * 10)
    monkeypatch.setenv("WEIGHTS_DIR", str(tmp_path))
    found = weight_files({"target": "flux3_klein"})
    assert [str(path.relative_to(folder)) for path in found] == \
        ["ae.safetensors", "text_encoder/model.safetensors", "variants/fp8r/dit.safetensors"]
    monkeypatch.delenv("WEIGHTS_DIR")
    assert weight_files({"target": "flux3_klein"}) == []


def test_a_target_with_no_runtime_has_no_weight_files(monkeypatch, tmp_path):
    monkeypatch.setenv("WEIGHTS_DIR", str(tmp_path))
    assert weight_files({"target": "fake"}) == []


def test_the_parts_of_a_file_read_it_whole_and_the_job_waits_for_them(tmp_path, monkeypatch):
    path = tmp_path / "w.bin"
    path.write_bytes(bytes(range(256)) * 40)
    assert [read_part(path, offset, 3000) for offset in (0, 3000, 6000, 9000)] == [3000, 3000, 3000, 1240]
    monkeypatch.setattr(weights, "weight_files", lambda job: [path])
    monkeypatch.setattr(weights, "PART", 3000)
    weights.AHEAD.append(read_ahead({}))
    read_weights()
    assert weights.AHEAD == [] and "read_ahead" in gpu_job.SPENT


def test_the_first_load_of_a_script_reads_the_weights_ahead(monkeypatch, tmp_path):
    from harness.gpu import bench

    started = []
    monkeypatch.setattr(bench, "READ", [])
    monkeypatch.setattr(bench, "LOADED", [])
    monkeypatch.setattr(bench, "read_ahead", lambda job: started.append(job) or ThreadPoolExecutor(1))
    monkeypatch.setattr(bench, "InProcess", lambda name, code: type("Loaded", (), {"request": lambda *a: {}})())
    monkeypatch.setenv("SCRATCH_TARGET", "fake")
    bench.load(tmp_path)
    bench.load(tmp_path)
    assert started == [{"target": "fake", "option": ""}]
