"""Checks the start code of Ergo against transformers 5.25.0 on the real weights of layers 0 to 3, one layer at a
time, and times layers 2 and 3. A paid GPU run: start it from this machine with

    .venv/bin/python targets/ergo/gpu_check.py --modal [--gpu H100] [--yes]

after `sinter weights --target ergo` has put weight files 1 to 5 on the weights volume. It runs in the target's
image, on the runner's GPU (`ModalRunner.python`), and prints what it found. Nothing is saved.

The check:
- 2 random prompts of 1,024 and 1,000 tokens, right-padded into one batch for our code, each alone for transformers,
  then 32 decode steps of each.
- For each layer, transformers' `ErgoDecoderLayer` holds the same weights, the experts unpacked to BF16 with its own
  `convert_moe_packed_tensors`. Both sides get the same hidden states ("same input"), and each side also its own
  chain from the embeddings ("chained"). Relative error is |ours - theirs| / |theirs| over the real tokens.
- "each row alone" runs our layer on the same shapes as transformers: with eager experts and the same boolean mask
  it should be equal, or near it (relative error below 1e-6).
- The padded prefill of both rows and the decode steps give matrix products of other shapes, which libraries round
  differently in bfloat16: expect a relative error near 1e-3 per layer. So do transformers' default experts
  ("grouped_mm") and its own masks. The chain grows with the layers; the top scores should stay the same.

The timing loads our layers 2 and 3 alone, fed the hidden states that our layers 0 and 1 make from random tokens:
seconds of a prefill of 1,024 and 4,096 tokens at batch 1 and 8, and tokens per second over 64 decode steps after a
1,024-token prompt at batch 1, 8 and 32, each with its peak GPU memory.

`--small` runs it on a tiny checkpoint on a CPU, as a test of the script.
"""

import argparse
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

    load_env()
    code = {f"ergo/{path.name}": path.read_text() for path in (HERE / "code" / "ergo").glob("*.py")}
    folder = f"/weights/{runtime.read('ergo')['weights']['folder']}"
    runner = ModalRunner("ergo", "", gpu=gpu)
    confirm(runner.gpu, yes)
    print(f"running on {runner.gpu}; the output comes when the script ends")
    print(runner.python(Path(__file__).read_text(), code, folder, timeout_s=3600, gpu=True))


def main(folder: Path, device: str, small: bool) -> None:
    import torch

    sys.path.insert(0, str(Path(__file__).parent))  # /job in the sandbox, which holds ergo/
    sys.path.insert(0, str(HERE / "code"))
    from ergo import Config, Model
    from ergo.weights import Checkpoint, expected

    torch.manual_seed(0)
    config = Config.load(folder)
    lengths = [12, 10] if small else [1024, 1000]
    decode = 4 if small else 32
    g = torch.Generator().manual_seed(0)
    total = max(lengths) + decode
    tokens = torch.randint(0, config.vocab_size, (2, total), generator=g)
    prefill_sizes, batches = ([8, 16], [1, 2]) if small else ([1024, 4096], [1, 8])
    context, steps, decode_batches = (8, 4, [1, 2, 4]) if small else (1024, 64, [1, 8, 32])
    timing_tokens = {"prefill": torch.randint(0, config.vocab_size, (max(batches), max(prefill_sizes)), generator=g),
                     "decode": torch.randint(0, config.vocab_size, (max(decode_batches), context + steps), generator=g)}

    def peak() -> str:
        return f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB" if device.startswith("cuda") else "-"

    def sync():
        if device.startswith("cuda"):
            torch.cuda.synchronize()

    # The embeddings, only for the lookups
    model = Model.load(folder, layers=[], devices=[device], head=False)
    ours = {name: model.embeddings[t.to(device)] for name, t in [("check", tokens), *timing_tokens.items()]}
    theirs = ours["check"].clone()
    del model
    real = torch.zeros(2, total, dtype=torch.bool)
    for row, length in enumerate(lengths):
        real[row, :length + decode] = True

    print(f"{'layer':>5} {'what':<34} {'relative error':>14} {'max difference':>14}")
    checkpoint = Checkpoint(folder)
    for index in range(4):
        layer_model = Model.load(folder, layers=[index], devices=[device], embeddings=False, head=False)
        reference = Reference(folder, config, index, checkpoint.read(expected(config, index), device))
        rows = run_rows(layer_model, index, theirs, lengths, decode)
        same = run_ours(layer_model, theirs, lengths, decode)
        chained = run_ours(layer_model, ours["check"], lengths, decode)
        eager = reference.run(theirs, lengths, decode, "eager", own_masks=False)
        report(index, "each row alone, eager experts", rows, eager, real, lengths, prefill=None)
        report(index, "padded prefill, eager experts", same, eager, real, lengths, prefill=True)
        report(index, "decode, eager experts", same, eager, real, lengths, prefill=False)
        try:
            grouped = reference.run(theirs, lengths, decode, "grouped_mm", own_masks=True)
            report(index, "each row alone, grouped_mm experts", rows, grouped, real, lengths, prefill=None)
        except Exception as error:  # grouped_mm needs a GPU
            print(f"{index:>5} grouped_mm experts: {error!r}"[:200])
        theirs = eager
        ours["check"] = chained
        report(index, "all, chained", chained, theirs, real, lengths, prefill=None)
        del reference
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        if index < 2:  # the hidden states that enter layer 2, for the timing
            for name in timing_tokens:
                ours[name] = layer_model.run_layer(index, ours[name])
        del layer_model

    head = Model.load(folder, layers=[], devices=[device], embeddings=False)
    ours_scores, their_scores = head.scores(ours["check"]), head.scores(theirs)
    same_top = (ours_scores.argmax(-1) == their_scores.argmax(-1))[real].float().mean().item()
    print(f"scores after layer 3, chained: the same top token at {same_top:.2%} of real positions")
    report(3, "scores, chained", ours_scores, their_scores, real, lengths, prefill=None)
    del head

    model = Model.load(folder, layers=[2, 3], devices=[device], embeddings=False, head=False)
    h = ours["prefill"]
    model.forward(h[:1, :min(prefill_sizes)], model.new_cache(1, min(prefill_sizes)))  # warm-up
    print("\nlayers 2 and 3 alone")
    for size in prefill_sizes:
        for batch in batches:
            if device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            sync()
            start = time.perf_counter()
            model.forward(h[:batch, :size], model.new_cache(batch, size))
            sync()
            print(f"prefill {size} tokens at batch {batch}: {time.perf_counter() - start:.3f} s, peak {peak()}")
    h = ours["decode"]
    for batch in decode_batches:
        cache = model.new_cache(batch, context + steps)
        model.forward(h[:batch, :context], cache)
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        sync()
        start = time.perf_counter()
        for t in range(steps):
            model.decode(h[:batch, context + t], cache)
        sync()
        seconds = time.perf_counter() - start
        print(f"decode {steps} steps after {context} tokens at batch {batch}: {batch * steps / seconds:.1f} tokens/s, "
              f"peak {peak()}")


def run_rows(model, index: int, h, lengths: list[int], decode: int):
    """Our layer over each row alone, prompt and decoded tokens in one pass: the shapes that transformers gets."""
    import torch

    out = torch.zeros_like(h)
    for row, length in enumerate(lengths):
        out[row, :length + decode] = model.run_layer(index, h[row:row + 1, :length + decode])[0]
    return out


def run_ours(model, h, lengths: list[int], decode: int):
    """Our layer over each row: a padded prefill of the prompts, then `decode` steps. Returns [2, tokens, hidden]."""
    import torch

    out = torch.zeros_like(h)
    cache = model.new_cache(h.shape[0], max(lengths) + decode)
    longest = max(lengths)
    out[:, :longest] = model.forward(h[:, :longest], cache, torch.tensor(lengths))
    rows = torch.arange(h.shape[0], device=h.device)
    at = torch.tensor(lengths, device=h.device)
    for t in range(decode):
        out[rows, at + t] = model.decode(h[rows, at + t], cache)
    return out


class Reference:
    """transformers' ErgoDecoderLayer with the weights of one layer of the checkpoint."""

    def __init__(self, folder: Path, config, index: int, tensors: dict):
        import torch
        from transformers import ErgoConfig
        from transformers.integrations.mxfp4 import convert_moe_packed_tensors
        from transformers.models.ergo.modeling_ergo import ErgoDecoderLayer, ErgoRotaryEmbedding

        self.config = ErgoConfig.from_pretrained(folder)
        self.config._attn_implementation = "sdpa"
        self.index, self.window, self.is_global = index, config.local_attention_window, config.is_global(index)
        device = next(iter(tensors.values())).device
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("meta"):
            layer = ErgoDecoderLayer(self.config, index)
        torch.set_default_dtype(torch.float32)
        t = {name.removeprefix(f"layers.{index}."): tensor for name, tensor in tensors.items()}
        weights = {
            "self_attn.qkv_proj.weight": t["attention.wqkv.weight"], "self_attn.o_proj.weight": t["attention.wo.weight"],
            "self_attn.q_norm.weight": t["attention.q_norm.weight"], "self_attn.k_norm.weight": t["attention.k_norm.weight"],
            "input_layernorm.weight": t["attention_norm.weight"],
            "post_attention_layernorm.weight": t["post_attention_norm.weight"],
            "pre_feedforward_layernorm.weight": t["ffn_norm.weight"],
            "post_feedforward_layernorm.weight": t["post_ffn_norm.weight"],
            "attention_residual_gate.weight": t["post_attention_residual.scale"],
            "feedforward_residual_gate.weight": t["post_ffn_residual.scale"],
        }
        if config.is_dense(index):
            weights |= {"mlp.up_proj.weight": t["feed_forward.up.weight"],
                        "mlp.down_proj.weight": t["feed_forward.down.weight"]}
        else:
            weights |= {"mlp.gate.linear.weight": t["feed_forward.gate_kernel"].t(),
                        "mlp.gate.e_score_correction_bias": t["feed_forward.router_bias"],
                        "mlp.experts.post_expert_norm.weight": t["feed_forward.expert_output_norm.scale"],
                        "mlp.shared_experts.up_proj.weight": t["feed_forward.shared_up_proj"].t(),
                        "mlp.shared_experts.down_proj.weight": t["feed_forward.shared_down_proj"].t(),
                        "mlp.shared_experts.norm.weight": t["feed_forward.shared_expert_output_norm.scale"]}
            for proj in ("up_proj", "down_proj"):  # a few experts at a time, to bound the memory
                blocks, scales = t[f"feed_forward.{proj}"], t[f"feed_forward.{proj}_scale"]
                full = torch.empty(blocks.shape[0], blocks.shape[2] * 2, blocks.shape[1], dtype=torch.bfloat16,
                                   device=device)
                for start in range(0, blocks.shape[0], 16):
                    part = slice(start, start + 16)
                    full[part] = convert_moe_packed_tensors(blocks[part].view(*scales[part].shape, 16), scales[part])
                weights[f"mlp.experts.{proj}"] = full
        params = dict(layer.named_parameters()) | dict(layer.named_buffers())
        layer.load_state_dict({n: v.to(params[n].dtype) for n, v in weights.items()}, strict=False, assign=True)
        layer.to(device)
        missing = [n for n, p in [*layer.named_parameters(), *layer.named_buffers()] if p.is_meta]
        assert not missing, missing
        self.layer = layer.eval()
        self.rotary = ErgoRotaryEmbedding(self.config, device=device)

    def run(self, h, lengths: list[int], decode: int, experts: str, own_masks: bool):
        """Each row alone over its prompt and decoded tokens, in one full pass. Returns [2, tokens, hidden]."""
        import torch
        from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

        self.config._experts_implementation = experts
        out = torch.zeros_like(h)
        for row, length in enumerate(lengths):
            x = h[row:row + 1, :length + decode]
            positions = torch.arange(x.shape[1], device=x.device)[None]
            embeddings = None if self.is_global else self.rotary(x, positions, "sliding_attention")
            if own_masks:
                make = create_causal_mask if self.is_global else create_sliding_window_causal_mask
                mask = make(config=self.config, inputs_embeds=x, attention_mask=None, cache=None,
                            position_ids=positions)
            else:  # the boolean mask that our code gives sdpa
                keys, query = positions[0], positions[0][:, None]
                mask = keys <= query
                if not self.is_global:
                    mask &= keys > query - self.window
                mask = mask[None, None]
            with torch.no_grad():
                out[row, :x.shape[1]] = self.layer(x, position_embeddings=embeddings, attention_mask=mask).squeeze(0)
        return out


def report(index: int, what: str, ours, theirs, real, lengths: list[int], prefill: bool | None) -> None:
    import torch

    keep = real.clone()
    if prefill is not None:
        for row, length in enumerate(lengths):
            if prefill:
                keep[row, length:] = False
            else:
                keep[row, :length] = False
    keep = keep.to(ours.device)
    a, b = ours[keep].float(), theirs[keep].float()
    error = ((a - b).norm() / b.norm()).item()
    print(f"{index:>5} {what:<34} {error:>14.3e} {(a - b).abs().max().item():>14.3e}")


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
