"""Checks a campaign's Ergo code against the starting code on the full model, all 64 layers on 8 GPUs, and times it.
A paid GPU run: start it from this machine with

    .venv/bin/python targets/ergo/full_check.py --modal --candidate <folder that holds ergo/> [--gpu B200:8] [--yes]
        [--layers all] [--kinds 1,2,4] [--time-kinds 1,2,3,4,5,6,7] [--timeout 3600]

It runs in the target's image (`ModalRunner.python`) with the weights volume, and prints what it found. Nothing is
saved outside the sandbox.

Each version of the code runs in its own process, one after the other, so that only one is loaded at a time:
`Model.load(folder, layers, devices=[every GPU])` with the embeddings and the head. It runs the practice case of each
kind as the adapter runs a case (`targets/shared/llm.py`): the token ids of `workload.py`, a prefill, then
teacher-forced decode steps with the cache, after a warm-up of the same shape (the prefill and 2 decode steps). It
keeps the hidden states that leave the last layer at the adapter's positions, and the top token of their scores.

Then, for each case of `--kinds`: the relative error |candidate - start| / |start| of each position (mean, median,
worst), the share of positions with the same top token, and the speedup of the prefill, the decode and the whole
case. For each kind of `--time-kinds`, which only the candidate runs: the seconds of the prefill and of a decode step,
decoded tokens per second, and the peak memory of each GPU. Errors are printed where they happen, and the script
goes on.

`--small` runs it on a tiny checkpoint on a CPU, with tiny cases, as a test of the script.
"""

import argparse
import json
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
VERSIONS = ("start", "candidate")
WARM_DECODE = 2  # decode steps of a warm-up, as targets/shared/llm.py
SMALL_KINDS = {"1": (1, 12, 4), "2": (2, 10, 3), "3": (1, 20, 2)}  # batch, prompt tokens, new tokens


def say(*parts) -> None:
    print(*parts, flush=True)


def kind_list(text: str) -> list[str]:
    return [kind.strip() for kind in text.split(",") if kind.strip()]


def layer_list(text: str) -> list[int] | None:
    """None for "all"."""
    if text == "all":
        return None
    first, _, last = text.partition("-")
    return list(range(int(first), int(last or first) + 1))


def code_files(folder: Path, name: str) -> dict[str, str]:
    """The files of a code folder (the one that holds ergo/), under `name`/."""
    return {f"{name}/{path.relative_to(folder).as_posix()}": path.read_text() for path in sorted(folder.rglob("*"))
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"}


def make_cases(kinds: list[str], small: bool, vocab: int = 128) -> list[dict]:
    """The practice case of each kind, with its token ids and the adapter's positions (rows and columns)."""
    import numpy as np

    sys.path.insert(0, str(HERE.parents[1]))
    from harness.cases import Case
    from targets.shared.llm import positions

    if small:
        g = np.random.default_rng(0)
        cases = [Case(f"s{kind}", "", 7 + int(kind), "practice", kind,
                      {"batch": b, "prompt_tokens": p, "new_tokens": n})
                 for kind, (b, p, n) in SMALL_KINDS.items() if kind in kinds]
        ids = {case.id: g.integers(0, vocab, (case.params["batch"],
                                              case.params["prompt_tokens"] + case.params["new_tokens"]))
               for case in cases}
    else:
        from targets.ergo.workload import case_ids

        practice = json.loads((HERE / "cases" / "practice.json").read_text())
        cases = [Case(c["id"], c["prompt"], c["seed"], c["group"], c["kind"],
                      {k: c[k] for k in ("batch", "prompt_tokens", "new_tokens")})
                 for c in practice if c["kind"] in kinds]
        ids = {case.id: case_ids(case) for case in cases}
    made = []
    for case in cases:
        rows, columns = positions(case)
        made.append({"id": case.id, "kind": case.kind, **case.params, "ids": ids[case.id].tolist(),
                     "rows": rows.tolist(), "columns": columns.tolist()})
    return made


def launch(args) -> None:
    """Runs this script on Modal GPUs with the weights, and prints what it printed."""
    sys.path.insert(0, str(HERE.parents[1]))
    from harness.config import load_env
    from harness import runtime
    from harness.runners import ModalRunner, confirm

    load_env()
    kinds, time_kinds = kind_list(args.kinds), kind_list(args.time_kinds)
    files = code_files(HERE / "code", "start") | code_files(Path(args.candidate), "candidate")
    files["cases.json"] = json.dumps(make_cases(sorted(set(kinds) | set(time_kinds)), small=False))
    folder = f"/weights/{runtime.read('ergo')['weights']['folder']}"
    runner = ModalRunner("ergo", "", gpu=args.gpu)
    confirm(runner.gpu, args.yes)
    say(f"running on {runner.gpu}; the output comes when the script ends")
    say(runner.python(Path(__file__).read_text(), files, folder, "--layers", args.layers, "--kinds", args.kinds,
                      "--time-kinds", args.time_kinds, timeout_s=args.timeout, gpu=True))


def child(settings_path: Path) -> None:
    """One version of the code: load, then each case, as a separate process. Writes result.json and an .npz for each
    case to compare."""
    import numpy as np
    import torch

    s = json.loads(settings_path.read_text())
    name, out = s["name"], Path(s["out"])
    out.mkdir(parents=True, exist_ok=True)
    result = {"cases": {}}

    def save():
        (out / "result.json").write_text(json.dumps(result))

    sys.path.insert(0, s["code"])
    try:
        from ergo import Model

        cuda = s["device"] == "cuda"
        devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if cuda else ["cpu"]
        start = time.perf_counter()
        model = Model.load(s["folder"], layers=s["layers"], devices=devices, embeddings=True, head=True)
        if cuda:
            for device in devices:
                torch.cuda.synchronize(device)
        result["load_s"] = time.perf_counter() - start
        result["devices"] = len(devices)
        say(f"[{name}] loaded {len(model.layers)} layers on {len(devices)} device(s) in {result['load_s']:.0f} s")
    except Exception:  # noqa: BLE001
        result["error"] = traceback.format_exc()
        say(f"[{name}] load failed:\n{result['error']}")
        save()
        return
    save()
    norm, head = model.norm, model.head

    def sync():
        if cuda:
            for device in devices:
                torch.cuda.synchronize(device)

    def run(x, prompt: int, steps: int):
        """As the adapter runs a case: the hidden states that leave the last layer, at every position."""
        model.norm = model.head = None
        try:
            with torch.no_grad():
                cache = model.new_cache(x.shape[0], prompt + steps)
                sync()
                t0 = time.perf_counter()
                made = [model.prefill(x[:, :prompt], cache)]
                sync()
                t1 = time.perf_counter()
                made += [model.decode(x[:, prompt + t], cache)[:, None] for t in range(steps)]
                sync()
                t2 = time.perf_counter()
            return torch.cat(made, 1), t1 - t0, t2 - t1
        finally:
            model.norm, model.head = norm, head

    for case in s["cases"]:
        try:
            x = torch.tensor(case["ids"], dtype=torch.long, device=devices[0])
            prompt, new, batch = case["prompt_tokens"], case["new_tokens"], case["batch"]
            run(x, prompt, WARM_DECODE)
            if cuda:
                for device in devices:
                    torch.cuda.reset_peak_memory_stats(device)
            hidden, prefill_s, decode_s = run(x, prompt, new)
            peaks = [torch.cuda.max_memory_allocated(d) / 2**30 for d in devices] if cuda else []
            row = {"kind": case["kind"], "batch": batch, "prompt": prompt, "new": new, "prefill_s": prefill_s,
                   "decode_s": decode_s, "peaks_gib": peaks}
            if case["compare"]:
                picked = hidden[torch.tensor(case["rows"]), torch.tensor(case["columns"])]
                with torch.no_grad():
                    top = model.scores(picked).argmax(-1)
                np.savez(out / f"{case['id']}.npz", hidden=picked.float().cpu().numpy(), top=top.cpu().numpy())
            del hidden
            result["cases"][case["id"]] = row
            say(f"[{name}] case {case['id']} (kind {case['kind']}): prefill {prefill_s:.2f} s, decode "
                f"{decode_s / max(new, 1) * 1e3:.1f} ms per step")
        except Exception:  # noqa: BLE001
            result["cases"][case["id"]] = {"kind": case["kind"], "error": traceback.format_exc()}
            say(f"[{name}] case {case['id']} failed:\n{result['cases'][case['id']]['error']}")
        save()


def main(folder: Path, device: str, layers: list[int] | None, kinds: list[str], time_kinds: list[str],
         cases: list[dict], codes: dict[str, Path], work: Path) -> None:
    """Runs each version in its own process, then compares them."""
    import numpy as np

    for name in VERSIONS:
        runs = [c | {"compare": c["kind"] in kinds} for c in cases
                if c["kind"] in kinds or (name == "candidate" and c["kind"] in time_kinds)]
        settings = {"name": name, "code": str(codes[name]), "folder": str(folder), "device": device,
                    "layers": layers, "cases": runs, "out": str(work / name)}
        path = work / f"{name}.json"
        work.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(settings))
        say(f"\n=== {name}: {codes[name]} ===")
        done = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--child", str(path)], check=False)
        if done.returncode:
            say(f"[{name}] the process ended with code {done.returncode}")

    results = {}
    for name in VERSIONS:
        try:
            results[name] = json.loads((work / name / "result.json").read_text())
        except (OSError, ValueError) as error:
            results[name] = {"cases": {}, "error": f"no result: {error}"}
        say(f"{name}: load {results[name].get('load_s', float('nan')):.0f} s"
            + (" (failed)" if "error" in results[name] else ""))

    say(f"\n{'case':<6}{'kind':>5}{'mean err':>11}{'median':>11}{'worst':>11}{'same top':>10}"
        f"{'prefill x':>11}{'decode x':>10}{'case x':>9}")
    for case in cases:
        if case["kind"] not in kinds:
            continue
        try:
            made = {name: np.load(work / name / f"{case['id']}.npz") for name in VERSIONS}
            a, b = made["candidate"]["hidden"].astype(np.float64), made["start"]["hidden"].astype(np.float64)
            per = np.linalg.norm(a - b, axis=-1) / np.maximum(np.linalg.norm(b, axis=-1), 1e-30)
            same = float((made["candidate"]["top"] == made["start"]["top"]).mean())
            t = {name: results[name]["cases"][case["id"]] for name in VERSIONS}
            speed = [t["start"][k] / t["candidate"][k] for k in ("prefill_s", "decode_s")]
            whole = (t["start"]["prefill_s"] + t["start"]["decode_s"]) / (
                t["candidate"]["prefill_s"] + t["candidate"]["decode_s"])
            say(f"{case['id']:<6}{case['kind']:>5}{per.mean():>11.3e}{np.median(per):>11.3e}{per.max():>11.3e}"
                f"{same:>10.2%}{speed[0]:>11.2f}{speed[1]:>10.2f}{whole:>9.2f}")
        except Exception as error:  # noqa: BLE001
            say(f"{case['id']:<6}{case['kind']:>5}  not compared: {type(error).__name__}: {error}")

    say(f"\ncandidate timing\n{'case':<6}{'kind':>5}{'batch':>6}{'prompt':>7}{'new':>5}{'prefill s':>11}"
        f"{'ms/step':>9}{'tok/s':>9}  peak GiB per GPU")
    for case in cases:
        if case["kind"] not in time_kinds:
            continue
        row = results["candidate"]["cases"].get(case["id"], {"error": "did not run"})
        if "error" in row:
            say(f"{case['id']:<6}{case['kind']:>5}  failed")
            continue
        new = max(row["new"], 1)
        say(f"{case['id']:<6}{row['kind']:>5}{row['batch']:>6}{row['prompt']:>7}{row['new']:>5}"
            f"{row['prefill_s']:>11.2f}{row['decode_s'] / new * 1e3:>9.1f}"
            f"{row['batch'] * row['new'] / max(row['decode_s'], 1e-9):>9.2f}  "
            + (" ".join(f"{p:.1f}" for p in row["peaks_gib"]) or "-"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", nargs="?", type=Path, help="the checkpoint folder, where the script runs")
    parser.add_argument("--modal", action="store_true", help="run on Modal GPUs with the weights volume")
    parser.add_argument("--gpu", default="B200:8", help="the Modal GPU type and count")
    parser.add_argument("--candidate", type=Path, help="the folder of the candidate's code, which holds ergo/")
    parser.add_argument("--layers", default="all", help="the layers to load, such as 0-3; all by default")
    parser.add_argument("--kinds", default="1,2,4", help="the kinds that both versions run and that are compared")
    parser.add_argument("--time-kinds", default="1,2,3,4,5,6,7", help="the kinds that the candidate runs, for timing")
    parser.add_argument("--timeout", type=int, default=3600, help="seconds of the sandbox")
    parser.add_argument("--yes", "-y", action="store_true", help="start the paid Modal run without asking")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--small", action="store_true", help="tiny cases on a CPU, on a tiny checkpoint")
    parser.add_argument("--child", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        child(args.child)
    elif args.modal:
        if args.candidate is None or not (args.candidate / "ergo").is_dir():
            sys.exit("--candidate must be a folder that holds ergo/")
        launch(args)
    else:
        try:
            job = Path(__file__).resolve().parent  # /job in the sandbox
            kinds, time_kinds = kind_list(args.kinds), kind_list(args.time_kinds)
            cases = json.loads((job / "cases.json").read_text()) if (job / "cases.json").exists() else \
                make_cases(sorted(set(kinds) | set(time_kinds)), small=args.small)
            codes = {name: job / name for name in VERSIONS}
            if args.small or not codes["start"].is_dir():
                codes = {"start": HERE / "code", "candidate": args.candidate or HERE / "code"}
            device = "cpu" if args.small else args.device
            work = Path(tempfile.mkdtemp()) if args.small else job / "out"
            main(args.folder, device, layer_list(args.layers), kinds, time_kinds, cases, codes, work)
        except Exception:  # noqa: BLE001 - printed to stdout, so that the lines before it come back from the sandbox
            traceback.print_exc(file=sys.stdout)
            say("the check failed")
