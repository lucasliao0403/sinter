"""Finds the first tensor of one linear-attention layer where the start code of Qwen 3.8 and transformers 5.25.0 differ,
on the real weights. A paid GPU run of a few minutes: start it from this machine with

    .venv/bin/python targets/qwen/diagnose_layer.py --modal [--gpu B200] [--yes]

after `sinter weights --target qwen`. It prints what it found. Nothing is saved.

transformers' Qwen3_5ForCausalLM runs a prefill of 2 random prompts of 2,048 tokens with `use_cache=True`, as
gpu_check.py does, then one decode step, with hooks that keep every intermediate of the layer (layer 0 by default). Our
code then computes the same intermediates in the order of `Layer.linear_attention` and `Layer.__call__`, with the
functions that `Layer` takes on that device (the GPU kernels of kernels.py on a GPU), from the same token ids: "chained" from our own previous step, and "fed" with transformers' own input of that step, so that each step
is judged alone. A line "our layer, whole" checks that these steps give what our `Layer` gives.

It runs twice: transformers with `use_kernels=True`, what `from_pretrained` does by default when the `kernels` package
is installed, and which our code follows: on a GPU it then takes the Hub kernels of its mapping (FLA's chunked and
recurrent delta rule and gated norm, the causal convolution of mamba-ssm); then with `use_kernels=False`, its PyTorch
code.

Also printed: the settings that change float results, when each side runs; whether the model was kernelized; the dtype
of every tensor; whether each weight of the layer is bit-equal on both sides; and two runs of each side's layer on the
same input, to see whether each is deterministic.

`--small` runs it on a tiny checkpoint on a CPU with `use_kernels=False`, as a test of the script.
"""

import argparse
import importlib.util
import json
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent


def launch(gpu: str | None, layer: int, yes: bool) -> None:
    sys.path.insert(0, str(HERE.parents[1]))
    from harness.config import load_env
    from harness import runtime
    from harness.runners import ModalRunner, confirm

    load_env()
    code = HERE / "code" / "qwen"
    files = {f"qwen/{path.relative_to(code)}": path.read_text() for path in code.rglob("*")
             if path.is_file() and "__pycache__" not in path.parts}
    folder = f"/weights/{runtime.read('qwen')['weights']['folder']}"
    runner = ModalRunner("qwen", "", gpu=gpu)
    confirm(runner.gpu, yes)
    print(f"running on {runner.gpu}; the output comes when the script ends")
    print(runner.python(Path(__file__).read_text(), files, folder, "--layer", str(layer), timeout_s=1800, gpu=True))


def settings() -> str:
    import torch

    found = {
        "matmul.allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "matmul.bf16_reduced": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        "cudnn.allow_tf32": torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cudnn.benchmark": torch.backends.cudnn.benchmark,
        "cudnn.deterministic": torch.backends.cudnn.deterministic,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "autocast cuda": torch.is_autocast_enabled("cuda"),
        "autocast cpu": torch.is_autocast_enabled("cpu"),
        "default dtype": str(torch.get_default_dtype()),
        "grad": torch.is_grad_enabled(),
    }
    return json.dumps(found)


def compare(name: str, ours, theirs, kind: str) -> None:
    import torch

    if theirs is None:
        print(f"{name:<34} {kind:<8} reference has no such tensor")
        return
    theirs = theirs.reshape(ours.shape) if theirs.numel() == ours.numel() else theirs
    if theirs.shape != ours.shape:
        print(f"{name:<34} {kind:<8} shapes differ: ours {tuple(ours.shape)}, theirs {tuple(theirs.shape)}")
        return
    a, b = ours.float(), theirs.float().to(ours.device)
    error = ((a - b).norm() / b.norm().clamp_min(1e-30)).item()
    equal = torch.equal(ours, theirs.to(ours.device)) and ours.dtype == theirs.dtype
    print(f"{name:<34} {kind:<8} {str(ours.dtype)[6:]:>9} {str(theirs.dtype)[6:]:>9} {error:>11.3e} "
          f"{(a - b).abs().max().item():>11.3e}  {'EQUAL' if equal else 'differs'}")


def main(folder: Path, device: str, small: bool, index: int, hub_kernels: bool = False) -> None:
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, str(Path(__file__).parent))  # /job in the sandbox, which holds qwen/
    sys.path.insert(0, str(HERE / "code"))
    from qwen import Config, Model
    from qwen.layers import (
        chunk_gated_delta_rule,
        gated_rms_norm,
        recurrent_gated_delta_rule,
        rms_norm,
    )
    from qwen.model import Step
    from transformers import DynamicCache, Qwen3_5ForCausalLM
    from transformers.models.qwen3_5 import modeling_qwen3_5 as reference_code

    print(f"settings at the start: {settings()}")
    print(f"packages: fla {importlib.util.find_spec('fla') is not None}, causal_conv1d "
          f"{importlib.util.find_spec('causal_conv1d') is not None}, torch {torch.__version__}")
    config = Config.load(folder)
    if config.layer_type(index) != "linear_attention":
        raise SystemExit(f"layer {index} is not a linear-attention layer")
    prompt = 40 if small else 2048
    tokens = torch.randint(0, config.vocab_size, (2, prompt + 1), generator=torch.Generator().manual_seed(0)).to(device)

    # transformers, with every intermediate of the layer kept
    print(f"\n=== transformers with use_kernels={hub_kernels} (from_pretrained's default is True when the `kernels` "
          f"package is installed: it then takes the Hub kernels of its mapping, such as FLA's chunked delta rule) ===")
    ref = Qwen3_5ForCausalLM.from_pretrained(folder, dtype=torch.bfloat16, device_map=device,
                                             attn_implementation="sdpa", use_kernels=hub_kernels).eval()
    print(f"settings after transformers' load: {settings()}")
    layer_ref = ref.model.layers[index]
    attn = layer_ref.linear_attn
    print(f"kernelized: {getattr(ref, '_use_kernels', None)}; gated norm forward from "
          f"{getattr(attn.norm.forward, '__func__', attn.norm.forward).__module__}")  # kernelize sets it on the instance
    kept, calls = {}, {}

    def detached(value):
        return value.detach().clone() if torch.is_tensor(value) else value

    def keep(name):
        def hook(module, args, kwargs, output):
            if name not in kept:
                kept[name] = ([detached(a) for a in args if torch.is_tensor(a)],
                              {k: detached(v) for k, v in kwargs.items()}, output)
        return hook

    modules = {"embed": ref.model.embed_tokens, "layer": layer_ref, "input_norm": layer_ref.input_layernorm,
               "in_proj_qkv": attn.in_proj_qkv, "in_proj_z": attn.in_proj_z, "in_proj_b": attn.in_proj_b,
               "in_proj_a": attn.in_proj_a, "gated_norm": attn.norm, "out_proj": attn.out_proj,
               "post_norm": layer_ref.post_attention_layernorm, "gate_proj": layer_ref.mlp.gate_proj,
               "up_proj": layer_ref.mlp.up_proj, "down_proj": layer_ref.mlp.down_proj}
    def run_reference(*args, **kwargs):
        """One forward of transformers, keeping the intermediates of the layer in `kept` and `calls` (the inputs are
        copied before the call, as the cache changes in place)."""
        kept.clear()
        calls.clear()
        hooks = [m.register_forward_hook(keep(name), with_kwargs=True) for name, m in modules.items()]
        originals = {}
        for name in ("causal_conv1d_forward", "torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"):
            function = getattr(reference_code, name)
            originals[name] = function

            def wrapped(*a, _name=name, _function=function, **k):
                inputs = ([detached(x) for x in a], {key: detached(v) for key, v in k.items()})
                out = _function(*a, **k)
                layer_idx = a[3] if _name == "causal_conv1d_forward" else None
                if _name not in calls and (layer_idx is None or layer_idx == index):
                    calls[_name] = (*inputs, out, settings())
                return out
            setattr(reference_code, name, wrapped)
        try:
            with torch.no_grad():
                return ref(*args, **kwargs)
        finally:
            for hook in hooks:
                hook.remove()
            for name, function in originals.items():
                setattr(reference_code, name, function)

    prefill_out = run_reference(tokens[:, :prompt], use_cache=True)
    print(f"settings while transformers ran its delta rule: {calls['torch_chunk_gated_delta_rule'][3]}")
    layer_kwargs = kept["layer"][1]
    mask = layer_kwargs.get("attention_mask")
    print(f"transformers' layer {index} got attention_mask "
          f"{None if mask is None else (tuple(mask.shape), mask.dtype, bool(mask.all()))}, kwargs "
          f"{sorted(k for k in layer_kwargs)}")
    if index > 0:
        print("layers before this one ran in transformers only; ours gets transformers' input of the layer")

    # our side: the layer and the embeddings
    model = Model.load(folder, layers=[index], devices=[device], embeddings=True, head=False)
    print(f"settings after our load: {settings()}")
    ours_layer = model.layers[index]
    params = dict(layer_ref.named_parameters())
    names = {"input_layernorm.weight": ours_layer.input_norm, "post_attention_layernorm.weight": ours_layer.post_norm,
             "mlp.gate_proj.weight": ours_layer.gate, "mlp.up_proj.weight": ours_layer.up,
             "mlp.down_proj.weight": ours_layer.down, "linear_attn.in_proj_qkv.weight": ours_layer.in_proj_qkv,
             "linear_attn.in_proj_z.weight": ours_layer.in_proj_z, "linear_attn.in_proj_a.weight": ours_layer.in_proj_a,
             "linear_attn.in_proj_b.weight": ours_layer.in_proj_b, "linear_attn.conv1d.weight": ours_layer.conv,
             "linear_attn.A_log": ours_layer.A_log, "linear_attn.dt_bias": ours_layer.dt_bias,
             "linear_attn.norm.weight": ours_layer.norm, "linear_attn.out_proj.weight": ours_layer.out_proj}
    print(f"\n{'step':<34} {'input':<8} {'ours':>9} {'theirs':>9} {'rel error':>11} {'max diff':>11}")
    for name, tensor in names.items():
        compare("weight " + name, tensor, params[name].data, "-")

    cuda = torch.device(device).type == "cuda"
    if cuda:
        from qwen import kernels

    L_conv = ours_layer.conv  # [channels, 1, kernel]
    kernel = L_conv.shape[-1]

    def conv(mixed):  # [batch, channels, tokens], as Layer.linear_attention runs it in a prefill from token 0
        if cuda:
            return kernels.causal_conv1d(mixed, L_conv.squeeze(1))[..., -mixed.shape[-1]:]
        y = F.conv1d(mixed, L_conv, padding=kernel - 1, groups=mixed.shape[1])[..., :mixed.shape[-1]]
        return F.silu(y)

    def conv_step(conv_state, x):  # one decode token x [batch, channels, 1] after the cached ones
        if cuda:
            return kernels.causal_conv1d_step(x, conv_state.clone(), L_conv.squeeze(1))
        joined = torch.cat([conv_state, x], dim=-1)
        return F.silu(F.conv1d(joined, L_conv, groups=joined.shape[1])[..., -1:])

    def rule(q, k, v, g, beta, state=None):  # q, k with the key heads; state None before the first token
        if cuda:
            function = kernels.chunk_gated_delta_rule if state is None else kernels.fused_recurrent_gated_delta_rule
            return function(q, k, v, g=g, beta=beta, initial_state=None if state is None else state.clone(),
                            output_final_state=True, use_qk_l2norm_in_kernel=True, cu_seqlens=None)
        repeat = v.shape[2] // q.shape[2]
        q, k = q.repeat_interleave(repeat, dim=2), k.repeat_interleave(repeat, dim=2)
        if state is None:
            state = torch.zeros(*v.shape[:1], v.shape[2], q.shape[-1], v.shape[-1], dtype=torch.float32,
                                device=q.device)
            core, state = chunk_gated_delta_rule(q, k, v, g, beta, state)
        else:
            core, state = recurrent_gated_delta_rule(q, k, v, g, beta, state)
        return core.to(v.dtype), state

    def gated_norm(x, gate):
        if cuda:
            dv = x.shape[-1]
            return kernels.rms_norm_gated(x.reshape(-1, dv), gate.reshape(-1, dv), ours_layer.norm, None, "silu",
                                          residual=None, eps=config.rms_norm_eps, prenorm=False,
                                          residual_in_fp32=False).view(x.shape)
        return gated_rms_norm(x, gate, ours_layer.norm, config.rms_norm_eps)

    r = kept  # run_reference refills it for the decode step
    out = lambda name: r[name][2]  # noqa: E731
    inp = lambda name: r[name][0][0] if r[name][0] else next(iter(r[name][1].values()))  # noqa: E731
    c, eps, L = config, config.rms_norm_eps, ours_layer
    b, t = tokens.shape[0], prompt
    heads, dk, dv = c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim
    with torch.no_grad():
        x0 = model.embeddings[tokens[:, :prompt]] if index == 0 else inp("layer")
        if index == 0:
            compare("embeddings (layer input)", x0, out("embed"), "chained")
        compare("layer input", x0, inp("layer"), "chained")
        n1 = rms_norm(x0, L.input_norm, eps)
        compare("input norm", n1, out("input_norm"), "chained")
        compare("input norm", rms_norm(inp("input_norm"), L.input_norm, eps), out("input_norm"), "fed")
        steps = {}
        for name in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"):
            steps[name] = F.linear(n1, getattr(L, name))
            compare(name, steps[name], out(name), "chained")
            compare(name, F.linear(inp(name), getattr(L, name)), out(name), "fed")

        conv_args, conv_kwargs, conv_out, _ = calls["causal_conv1d_forward"]
        mixed = conv(steps["in_proj_qkv"].transpose(1, 2))
        compare("convolution and silu", mixed, conv_out, "chained")
        compare("convolution and silu", conv(conv_args[1]), conv_out, "fed")
        print(f"  transformers' convolution: activation {conv_kwargs.get('activation')}, input "
              f"{tuple(conv_args[1].shape)} {conv_args[1].dtype}, stride {conv_args[1].stride()}")

        def rule_inputs(mixed_btc, a, bb):
            key_dim = c.linear_num_key_heads * dk
            q, k, v = mixed_btc.split([key_dim, key_dim, c.value_dim], dim=-1)
            q, k, v = q.reshape(b, t, -1, dk), k.reshape(b, t, -1, dk), v.reshape(b, t, heads, dv)
            g = -L.A_log.float().exp() * F.softplus(a.float() + L.dt_bias)
            return q, k, v, g, bb.sigmoid()

        rule_args, rule_kwargs, rule_out, _ = calls["torch_chunk_gated_delta_rule"]
        theirs_in = dict(zip(("query", "key", "value"), rule_args[:3])) | rule_kwargs
        print(f"  transformers' delta rule: initial_state "
              f"{None if theirs_in.get('initial_state') is None else theirs_in['initial_state'].dtype}, "
              f"use_qk_l2norm {theirs_in.get('use_qk_l2norm_in_kernel')}, chunk_size {theirs_in.get('chunk_size', 64)}")
        ours_in = rule_inputs(mixed.transpose(1, 2), steps["in_proj_a"], steps["in_proj_b"])
        fed_in = rule_inputs(conv_out.transpose(1, 2), out("in_proj_a"), out("in_proj_b"))
        for name, ours_t, fed_t in zip(("query", "key", "value", "g", "beta"), ours_in, fed_in):
            compare(f"delta rule input {name}", ours_t, theirs_in[name], "chained")
            compare(f"delta rule input {name}", fed_t, theirs_in[name], "fed")

        core, state = rule(*ours_in)
        fed_core, fed_state = rule(*(theirs_in[n] for n in ("query", "key", "value", "g", "beta")))
        compare("delta rule output", core, rule_out[0], "chained")
        compare("delta rule output", fed_core, rule_out[0], "fed")
        if rule_out[1] is not None:
            compare("delta rule final state", state, rule_out[1], "chained")
            compare("delta rule final state", fed_state, rule_out[1], "fed")

        z = steps["in_proj_z"].view(b, t, heads, dv)
        normed = gated_norm(core, z)
        norm_args = r["gated_norm"][0] + list(r["gated_norm"][1].values())
        compare("gated norm", normed, out("gated_norm"), "chained")
        compare("gated norm", gated_norm(norm_args[0], norm_args[1]), out("gated_norm"), "fed")
        attended = F.linear(normed.reshape(b, t, -1), L.out_proj)
        compare("out_proj", attended, out("out_proj"), "chained")
        compare("out_proj", F.linear(inp("out_proj"), L.out_proj), out("out_proj"), "fed")
        h1 = x0 + attended
        compare("residual sum", h1, inp("post_norm"), "chained")
        compare("residual sum", inp("layer") + out("out_proj"), inp("post_norm"), "fed")
        n2 = rms_norm(h1, L.post_norm, eps)
        compare("post-attention norm", n2, out("post_norm"), "chained")
        compare("post-attention norm", rms_norm(inp("post_norm"), L.post_norm, eps), out("post_norm"), "fed")
        gate, up = F.linear(n2, L.gate), F.linear(n2, L.up)
        compare("gate_proj", gate, out("gate_proj"), "chained")
        compare("gate_proj", F.linear(inp("gate_proj"), L.gate), out("gate_proj"), "fed")
        compare("up_proj", up, out("up_proj"), "chained")
        compare("up_proj", F.linear(inp("up_proj"), L.up), out("up_proj"), "fed")
        act = F.silu(gate) * up
        compare("silu(gate) * up", act, inp("down_proj"), "chained")
        compare("silu(gate) * up", F.silu(out("gate_proj")) * out("up_proj"), inp("down_proj"), "fed")
        down = F.linear(act, L.down)
        compare("down_proj", down, out("down_proj"), "chained")
        compare("down_proj", F.linear(inp("down_proj"), L.down), out("down_proj"), "fed")
        h2 = h1 + down
        compare("layer output", h2, out("layer"), "chained")
        compare("layer output", inp("post_norm") + out("down_proj"), out("layer"), "fed")
        print(f"settings while ours ran: {settings()}")

        # our Layer itself, and two runs of each side on the same input
        def ours_run():
            return L(x0, Step(c, 0, t, x0.device, x0.dtype), model.new_cache(b, t))

        first = ours_run()
        compare("our layer, whole, against steps", first, h2, "-")
        compare("our layer, run twice", ours_run(), first, "-")
        args, kwargs = list(r["layer"][0]), dict(r["layer"][1])

        def ref_run():
            return layer_ref(*args, **(kwargs | {"cache": DynamicCache(config=ref.config)}))

        again = ref_run()
        compare("transformers' layer, run twice", ref_run(), again, "-")
        compare("transformers' layer, rerun vs first", again, out("layer"), "-")

        # one decode step after the prefill, from the caches that each side's prefill left
        print(f"\none decode step after the prefill of {prompt} tokens")
        ref_cache = prefill_out.past_key_values.layers[index]
        their_conv, their_state = ref_cache.conv_states[0].clone(), ref_cache.recurrent_states[0].clone()
        cache = model.new_cache(b, prompt + 1)
        L(x0, Step(c, 0, t, x0.device, x0.dtype), cache)
        compare("conv state after the prefill", cache.conv[index], their_conv, "chained")
        compare("delta state after the prefill", cache.state[index], their_state, "chained")
        run_reference(tokens[:, prompt:], cache=prefill_out.past_key_values, use_cache=True)
        x1 = model.embeddings[tokens[:, prompt:]] if index == 0 else inp("layer")
        compare("decode layer input", x1, inp("layer"), "chained")
        decoded = L(x1, Step(c, prompt, 1, x1.device, x1.dtype), cache)
        compare("decode layer output", decoded, out("layer"), "chained")
        compare("decode conv state", cache.conv[index], ref_cache.conv_states[0], "chained")
        compare("decode delta state", cache.state[index], ref_cache.recurrent_states[0], "chained")
        conv_args, _, conv_out, _ = calls["causal_conv1d_forward"]
        compare("decode convolution and silu", conv_step(their_conv, conv_args[1]), conv_out, "fed")
        rule_args, rule_kwargs, rule_out, _ = calls["torch_recurrent_gated_delta_rule"]
        theirs_in = dict(zip(("query", "key", "value"), rule_args[:3])) | rule_kwargs
        core, state = rule(*(theirs_in[n] for n in ("query", "key", "value", "g", "beta")), theirs_in["initial_state"])
        compare("decode delta rule output", core, rule_out[0], "fed")
        compare("decode delta rule state", state, rule_out[1], "fed")
        norm_args = r["gated_norm"][0] + list(r["gated_norm"][1].values())
        compare("decode gated norm", gated_norm(norm_args[0], norm_args[1]), out("gated_norm"), "fed")
        compare("decode out_proj", F.linear(inp("out_proj"), L.out_proj), out("out_proj"), "fed")
        compare("decode post-attention norm", rms_norm(inp("post_norm"), L.post_norm, eps), out("post_norm"), "fed")
        compare("decode down_proj", F.linear(inp("down_proj"), L.down), out("down_proj"), "fed")
        compare("decode layer output", inp("post_norm") + out("down_proj"), out("layer"), "fed")
    del ref, model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", nargs="?", type=Path, help="the checkpoint folder, where the script runs")
    parser.add_argument("--modal", action="store_true", help="run on a Modal GPU with the weights volume")
    parser.add_argument("--gpu", help="the Modal GPU type; the default is the runtime's")
    parser.add_argument("--yes", "-y", action="store_true", help="start the paid Modal run without asking")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--layer", type=int, default=0, help="a linear-attention layer")
    parser.add_argument("--small", action="store_true", help="tiny sizes, for a CPU trial on a tiny checkpoint")
    parsed = parser.parse_args()
    if parsed.modal:
        launch(parsed.gpu, parsed.layer, parsed.yes)
    else:
        try:
            for hub_kernels in (False,) if parsed.small else (True, False):
                main(parsed.folder, parsed.device, parsed.small, parsed.layer, hub_kernels)
        except Exception:  # printed to stdout, so that the lines before it come back from the sandbox too
            traceback.print_exc(file=sys.stdout)
            print("the check failed")
