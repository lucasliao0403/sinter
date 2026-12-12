"""Checks the start code of Qwen 3.8 27B against transformers 5.25.0 on the real weights, and times each kind of
workload. A paid GPU run: start it from this machine with

    .venv/bin/python targets/qwen/gpu_check.py --modal [--gpu H200] [--yes]

after `sinter weights --target qwen` has put the weight files on the weights volume. It runs in the target's image,
on the runner's GPU (`ModalRunner.python`), and prints what it found. Nothing is saved.

The check:
- 2 random prompts of 2,048 tokens, a prefill and then 32 decode steps with the cache, through all 64 layers and the
  output head: transformers' Qwen3_5ForCausalLM with sdpa attention, then our code, one after the other on one GPU.
  transformers runs twice: as `from_pretrained` loads it by default, with the Hub kernels of the `kernels` package
  (`use_kernels=True`), which our code follows; then with its own PyTorch code (`use_kernels=False`).
- For each layer, the relative error |ours - theirs| / |theirs| of the hidden states that leave it, over the prompt
  positions and over the decoded ones, against each run of transformers. Each side runs its own chain from the
  embeddings, so an error grows with depth. On the CPU both are equal (tests/test_qwen.py).
- The scores: their relative error, and the share of positions with the same top token.

The timing runs each kind of workload once through our code after a warm-up of its shape (where Triton compiles and
tunes its kernels), from random tokens: the seconds of its
prefill and of its decode steps, and its peak GPU memory. The weights alone are printed after the load.

`--small` runs it on a tiny checkpoint on a CPU, as a test of the script.
"""

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent


def launch(gpu: str | None, yes: bool) -> None:
    """Runs this script on a Modal GPU with the weights, and prints what it printed."""
    sys.path.insert(0, str(HERE.parents[1]))
    from harness.config import load_env
    from harness import runtime
    from harness.runners import ModalRunner, confirm
    from targets.qwen.make_cases import KINDS

    load_env()
    code = HERE / "code" / "qwen"
    files = {f"qwen/{path.relative_to(code)}": path.read_text() for path in code.rglob("*")
             if path.is_file() and "__pycache__" not in path.parts}
    files["kinds.json"] = json.dumps(KINDS)
    folder = f"/weights/{runtime.read('qwen')['weights']['folder']}"
    runner = ModalRunner("qwen", "", gpu=gpu)
    confirm(runner.gpu, yes)
    print(f"running on {runner.gpu}; the output comes when the script ends")
    print(runner.python(Path(__file__).read_text(), files, folder, timeout_s=3600, gpu=True))


class Recorder:
    """A layer of our model that keeps the hidden states that leave it."""

    def __init__(self, layer, kept: list):
        self.layer, self.kept = layer, kept

    def __getattr__(self, name):
        return getattr(self.layer, name)

    def __call__(self, h, step, cache):
        out = self.layer(h, step, cache)
        self.kept.append(out)
        return out


def main(folder: Path, device: str, small: bool) -> None:
    import torch

    sys.path.insert(0, str(Path(__file__).parent))  # /job in the sandbox, which holds qwen/ and kinds.json
    sys.path.insert(0, str(HERE / "code"))
    from qwen import Config, Model

    config = Config.load(folder)
    prompt, decode = (40, 4) if small else (2048, 32)
    tokens = torch.randint(0, config.vocab_size, (2, prompt + decode), generator=torch.Generator().manual_seed(0))
    cuda = device.startswith("cuda")

    def sync():
        if cuda:
            torch.cuda.synchronize()

    def gib(n: int) -> str:
        return f"{n / 2**30:.1f} GiB" if cuda else "-"

    theirs = {}
    for kernelized in ((True, False) if cuda else (False,)):
        theirs[kernelized] = reference(folder, device, tokens, prompt, config.num_hidden_layers, kernelized)
        if cuda:
            torch.cuda.empty_cache()

    start = time.perf_counter()
    model = Model.load(folder, devices=[device])
    sync()
    weights = torch.cuda.memory_allocated() if cuda else 0
    print(f"\nour load: {time.perf_counter() - start:.0f} s, {gib(weights)} with the output head")
    kept = {i: [] for i in model.layers}
    model.layers = {i: Recorder(layer, kept[i]) for i, layer in model.layers.items()}
    cache = model.new_cache(2, prompt + decode)
    ours_scores = [model.scores(model.forward(tokens[:, :prompt].to(device), cache))]
    for t in range(prompt, prompt + decode):
        ours_scores.append(model.scores(model.forward(tokens[:, t:t + 1].to(device), cache)))
    ours_scores = torch.cat(ours_scores, 1)
    model.layers = {i: recorder.layer for i, recorder in model.layers.items()}

    for kernelized, (theirs_layers, theirs_scores) in theirs.items():
        print(f"\nagainst transformers with use_kernels={kernelized}")
        print(f"{'layer':>5} {'kind':<17} {'prompt error':>13} {'decode error':>13}")
        for i in model.layers:
            ours = torch.cat(kept[i], 1)
            print(f"{i:>5} {model.layers[i].kind:<17} {error(ours[:, :prompt], theirs_layers[i][:, :prompt]):>13.3e} "
                  f"{error(ours[:, prompt:], theirs_layers[i][:, prompt:]):>13.3e}")
        same = (ours_scores.argmax(-1) == theirs_scores.argmax(-1)).float()
        print(f"scores: relative error {error(ours_scores, theirs_scores):.3e}; the same top token at "
              f"{same[:, :prompt].mean().item():.2%} of prompt positions and {same[:, prompt:].mean().item():.2%} of "
              f"decoded ones")
    del kept, theirs, ours_scores

    model.head = model.norm = None  # the harness runs no head
    if cuda:
        torch.cuda.empty_cache()
    kinds = json.loads((Path(__file__).parent / "kinds.json").read_text()) if not small else \
        [["1", 1, 16, 4, ""], ["2", 2, 70, 3, ""]]
    g = torch.Generator().manual_seed(1)
    print(f"\nour code, all 64 layers from the token ids: weights {gib(torch.cuda.memory_allocated() if cuda else 0)}")
    for kind, batch, length, new, _ in kinds:
        ids = torch.randint(0, config.vocab_size, (batch, length + new), generator=g).to(device)
        warm = model.new_cache(batch, length + 2)  # the shape's prefill and 2 decode steps, as the harness warms
        model.prefill(ids[:, :length], warm)
        for t in range(length, length + 2):
            model.decode(ids[:, t], warm)
        del warm
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        cache = model.new_cache(batch, length + new)
        sync()
        start = time.perf_counter()
        model.prefill(ids[:, :length], cache)
        sync()
        middle = time.perf_counter()
        for t in range(length, length + new):
            model.decode(ids[:, t], cache)
        sync()
        end = time.perf_counter()
        peak = torch.cuda.max_memory_allocated() if cuda else 0
        print(f"kind {kind}: batch {batch}, {length} + {new} tokens: prefill {middle - start:.2f} s, decode "
              f"{end - middle:.2f} s ({(end - middle) / new * 1e3:.1f} ms per step), peak {gib(peak)}")
        del cache, ids


def reference(folder: Path, device: str, tokens, prompt: int, layers: int, kernelized: bool):
    """transformers' hidden states after each layer [2, tokens, hidden] and scores [2, tokens, vocabulary], from a
    prefill of the prompt and decode steps with its cache; with the Hub kernels if `kernelized`."""
    import torch
    from transformers import Qwen3_5ForCausalLM

    start = time.perf_counter()
    model = Qwen3_5ForCausalLM.from_pretrained(folder, dtype=torch.bfloat16, device_map=device,
                                               attn_implementation="sdpa", use_kernels=kernelized).eval()
    print(f"transformers load with use_kernels={kernelized}: {time.perf_counter() - start:.0f} s")
    kept = {i: [] for i in range(layers)}
    hooks = [layer.register_forward_hook(lambda module, args, output, i=i: kept[i].append(output))
             for i, layer in enumerate(model.model.layers)]
    tokens = tokens.to(device)
    with torch.no_grad():
        out = model(tokens[:, :prompt], use_cache=True)
        scores = [out.logits.float()]
        for t in range(prompt, tokens.shape[1]):
            out = model(tokens[:, t:t + 1], cache=out.past_key_values, use_cache=True)
            scores.append(out.logits.float())
    for hook in hooks:
        hook.remove()
    del model
    return {i: torch.cat(parts, 1) for i, parts in kept.items()}, torch.cat(scores, 1)


def error(ours, theirs) -> float:
    a, b = ours.float(), theirs.float()
    return ((a - b).norm() / b.norm()).item()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", nargs="?", type=Path, help="the checkpoint folder, where the script runs")
    parser.add_argument("--modal", action="store_true", help="run on a Modal GPU with the weights volume")
    parser.add_argument("--gpu", help="the Modal GPU type; the default is the runtime's")
    parser.add_argument("--yes", "-y", action="store_true", help="start the paid Modal run without asking")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--small", action="store_true", help="tiny sizes, for a CPU trial on a tiny checkpoint")
    args = parser.parse_args()
    if args.modal:
        launch(args.gpu, args.yes)
    else:
        try:
            main(args.folder, args.device, args.small)
        except Exception:  # printed to stdout, so that the lines before it come back from the sandbox too
            traceback.print_exc(file=sys.stdout)
            print("the check failed")
