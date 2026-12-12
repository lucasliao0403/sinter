"""What the adapters of language models share. A model's adapter subclasses `LanguageModel` and names what is its own:
the package of its start code, the frozen copy of that code, its weight folder, its tokens and its numbers.

The start code of a model provides:

  <package>.Model.load(folder, layers=[...], devices=[device], embeddings=False, head=False) -> model
  model.new_cache(batch, capacity) -> cache
  model.forward(hidden [batch, tokens, hidden], cache) -> hidden [batch, tokens, hidden]
  model.prefill(hidden [batch, tokens, hidden], cache) -> hidden [batch, tokens, hidden]
  model.decode(hidden [batch, hidden], cache) -> hidden [batch, hidden]

The hidden states are in the dtype of the model's residual stream: what its frozen layers return.

The option `layers` selects the layers that run, as consecutive layers ("2-3", "0-7", "all"); the model's
`layers` is the default. The layers go in order across the visible GPUs, as many as there are layers, and so do the
frozen layers before them. A selection that starts at layer 0 runs the embeddings too and takes token ids. The final
norm and the output head never run: `top_token.py` turns two outputs of the last layer into the share of positions
with the same top token.

A case is `batch` requests of `prompt_tokens` tokens, then `new_tokens` decode steps of one token of each request
(`Workload`). The input of the selected layers is the hidden states that enter the first of them: the embeddings and
the layers before it make them, with the frozen copy of the start code, which a candidate cannot change. They are made
once per case and kept, and their time is left out of the time of the case (`clock`). The decode is teacher-forced:
the input of each step is the hidden state of the next token of the text, not of a sampled one.

The output is the hidden states that leave the last selected layer at some positions of the case, [positions, hidden]
in float32 (`positions`): every decoded position, the last prompt position of each request, and a sample of the other
prompt positions. The positions are chosen with the input, outside the timed call.

Memory: after the load and after each output, the selected layers may hold at most `rest_bytes_per_layer` each at
rest, over all the GPUs. A selection that starts at layer 0 holds the embeddings too, which all the layers share: it
may also hold the share of the embeddings of the layers that it leaves out. The peak of one output on each GPU, with the frozen layers and the input, may be at most
`peak_bytes`.
"""

import hashlib
import io
import json
import os
import struct
import sys
import time
from functools import cache
from importlib import import_module
from pathlib import Path

import numpy as np

from harness.adapter import Target
from harness.cases import Case
from harness.errors import HarnessError

WEIGHTS_ENV = "WEIGHTS_DIR"  # the folder that holds the weight folders
PROMPT_SAMPLE = 256  # the prompt positions of a case, besides the last of each request, in its output
CHUNK_TOKENS = 8192  # the frozen layers make the input a few requests at a time, to bound their memory
WARM_DECODE = 2  # decode steps of a warm-up
WORST = 1e9  # the difference of outputs that cannot be compared


class MemoryRule(RuntimeError):
    pass


class Workload:
    """The token ids of the cases of a model: a fixed text, tokenized once with the model's tokenizer and stored as
    `tokens` (int32), with no special tokens. The ids are never tokenized again, and their digest is checked when they
    are read, so the ids of a case cannot change. Request b of a case starts at a place in them that a hash of the
    case's seed and b picks, after the token `bos`. Its decoded tokens are the ids that follow its prompt."""

    def __init__(self, tokens: Path, sha256: str, bos: int):
        self.tokens, self.sha256, self.bos = tokens, sha256, bos

    @cache
    def text_ids(self) -> np.ndarray:
        ids = np.load(self.tokens).astype("<i4")
        if hashlib.sha256(ids.tobytes()).hexdigest() != self.sha256:
            raise ValueError(f"{self.tokens} changed: the originals of the cases belong to its old ids")
        return ids

    def case_ids(self, case: Case) -> np.ndarray:
        """The token ids [batch, prompt_tokens + new_tokens] of a case."""
        ids = self.text_ids()
        batch, length = case.params["batch"], case.params["prompt_tokens"] + case.params["new_tokens"]
        places = len(ids) - (length - 1) + 1
        rows = []
        for request in range(batch):
            digest = hashlib.sha256(f"{case.seed}:{request}".encode()).digest()
            start = int.from_bytes(digest[:8], "little") % places
            rows.append(np.concatenate([[self.bos], ids[start:start + length - 1]]))
        return np.stack(rows).astype(np.int64)


def positions(case: Case, sample: int = PROMPT_SAMPLE) -> tuple[np.ndarray, np.ndarray]:
    """The (request, position) pairs of the output of a case, in order: each request's last prompt position and its
    decoded positions, and `sample` other prompt positions of the case (all of them when it has fewer), which a hash
    of the seed picks."""
    batch, prompt, new = (case.params[name] for name in ("batch", "prompt_tokens", "new_tokens"))
    rank = lambda b, t: hashlib.sha256(f"{case.seed}:position:{b}:{t}".encode()).digest()
    others = sorted(((b, t) for b in range(batch) for t in range(prompt - 1)), key=lambda bt: rank(*bt))
    chosen = set(others[:sample]) | {(b, t) for b in range(batch) for t in range(prompt - 1, prompt + new)}
    rows, columns = np.array(sorted(chosen)).T
    return rows, columns


def relative_error(made: np.ndarray, original: np.ndarray) -> dict[str, float]:
    """mean and worst over the positions of |made - original| / |original|, each over the last axis."""
    if made.shape != original.shape or made.dtype.kind != "f":
        return {"mean": WORST, "worst": WORST}
    made, original = made.astype(np.float64), original.astype(np.float64)
    per = np.linalg.norm(made - original, axis=-1) / np.maximum(np.linalg.norm(original, axis=-1), 1e-30)
    per = np.where(np.isfinite(per), per, WORST)
    return {"mean": float(per.mean()), "worst": float(per.max())}


class BF16Rows:
    """Rows of a bfloat16 table in a weight file, read in place and returned in float32, which holds them exactly."""

    def __init__(self, raw: np.memmap):
        self.raw = raw

    def __getitem__(self, rows) -> np.ndarray:
        return (self.raw[rows].astype(np.uint32) << 16).view(np.float32)


def embedding_table(folder: Path, name: str):
    """The embeddings [vocabulary, hidden] read in place from the weight file, with no copy in memory. A float32 table
    is a memmap; a bfloat16 one gives its rows in float32."""
    index = folder / "model.safetensors.index.json"
    file = json.loads(index.read_text())["weight_map"][name] if index.exists() else "model.safetensors"
    with open(folder / file, "rb") as f:
        length = struct.unpack("<Q", f.read(8))[0]
        entry = json.loads(f.read(length))[name]
    if entry["dtype"] not in ("F32", "BF16"):
        raise ValueError(f"the embeddings are {entry['dtype']}, not F32 or BF16")
    start, _ = entry["data_offsets"]
    kind = "<f4" if entry["dtype"] == "F32" else "<u2"
    table = np.memmap(folder / file, dtype=kind, mode="r", offset=8 + length + start, shape=tuple(entry["shape"]))
    return table if entry["dtype"] == "F32" else BF16Rows(table)


class LanguageModel(Target):
    # What a model supplies
    package: str  # the package of the start code in code/, such as "ergo"
    frozen: str  # the import path of the frozen copy of the start code, such as "targets.ergo.frozen"
    folder: str  # the weight folder under $WEIGHTS_DIR
    embeddings: str  # the name of the embedding tensor in the weight files
    workload: Workload
    layers: tuple[int, ...]  # the layers that run by default: consecutive
    num_layers: int  # the layers of the model
    rest_bytes_per_layer: int  # what a layer may hold at rest
    peak_bytes: int  # the peak of one output

    stages = ("prefill", "decode")
    output = "output"
    kind = "one batch size with one prompt length and one number of new tokens"
    limits_text = ("For each position of the workload, the relative error of the hidden states that leave the last "
                   "layer is |output - original| / |original|, over the hidden dimension. Its average over the "
                   "positions must be at most {mean:.4g}, and its largest at most {worst:.4g}.")
    floor = {"mean": 1e-3, "worst": 1e-2}

    @property
    def options(self) -> dict[str, str]:
        return {"layers": self.text(self.layers)}

    def selection(self, value: str) -> tuple[int, ...]:
        """The layers of a value of the option `layers`: "all", "<first>-<last>", or consecutive layers separated by
        commas."""
        if value == "all":
            return tuple(range(self.num_layers))
        try:
            first, _, last = value.partition("-")
            chosen = tuple(range(int(first), int(last) + 1)) if last else tuple(int(n) for n in value.split(","))
        except ValueError:
            chosen = ()
        if not chosen or chosen != tuple(range(chosen[0], chosen[-1] + 1)):
            raise HarnessError(f"layers={value}: give consecutive layers as <first>-<last>, as a list, or all")
        if chosen[0] < 0 or chosen[-1] >= self.num_layers:
            raise HarnessError(f"layers={value}: the model has layers 0 to {self.num_layers - 1}")
        return chosen

    @staticmethod
    def text(layers: tuple[int, ...]) -> str:
        return f"{layers[0]}-{layers[-1]}" if len(layers) > 1 else str(layers[0])

    def canonical(self, name: str, value: str) -> str:
        return self.text(self.selection(value))

    def configure(self, chosen: dict[str, str]) -> None:
        if "layers" in chosen:
            self.layers = self.selection(chosen["layers"])

    def weights(self, spec: dict) -> dict:
        """Another selection than the default reads every weight file."""
        return spec if self.layers == type(self).layers else spec | {"files": [*spec["files"], "*.safetensors"]}

    def load(self, code_dir: Path) -> None:
        sys.path.insert(0, str(code_dir))
        import torch

        code, frozen = import_module(self.package), import_module(self.frozen)
        self.torch = torch
        self.cuda = torch.cuda.is_available()
        count = torch.cuda.device_count() if self.cuda else 1
        self.devices = [f"cuda:{i}" for i in range(count)] if self.cuda else ["cpu"]
        self.weights_folder = Path(os.environ[WEIGHTS_ENV]) / self.folder
        self.excluded, self.spans, self.peak = 0.0, {}, 0
        self.inputs_of, self.inputs, self.picked = None, None, None
        self.base = self.allocated()
        self.frozen_model, self.table = None, None
        if self.layers[0] > 0:
            before = list(range(self.layers[0]))
            self.frozen_model = frozen.Model.load(self.weights_folder, layers=before,
                                                  devices=self.devices[:len(before)], embeddings=False, head=False)
            self.table = embedding_table(self.weights_folder, self.embeddings)
        self.frozen_bytes = self.allocated() - self.base
        used = self.devices[:len(self.layers)]
        self.first, self.last = used[0], used[-1]
        self.model = code.Model.load(self.weights_folder, layers=list(self.layers), devices=used,
                                     embeddings=self.layers[0] == 0, head=False)
        # The allowance of all the layers holds the embeddings; a shorter selection from layer 0 gets the share of the
        # layers that it leaves out.
        table = embedding_table(self.weights_folder, self.embeddings) if self.layers[0] == 0 else None
        self.embedding_share = (getattr(table, "raw", table).nbytes * (self.num_layers - len(self.layers))
                                // self.num_layers if table is not None else 0)
        self.check_rest("after the load")

    # Memory

    def allocated(self) -> int:
        if not self.cuda:
            return 0
        return sum(self.torch.cuda.memory_allocated(device) for device in self.devices)

    def held(self) -> int:
        """The GPU memory that the selected layers hold: all of it but the frozen layers and the kept input."""
        kept = sum(t.nbytes for t in (self.inputs, *self.picked) if t.is_cuda) if self.inputs is not None else 0
        return self.allocated() - self.base - self.frozen_bytes - kept

    def check_rest(self, when: str) -> None:
        allowed = self.rest_bytes_per_layer * len(self.layers) + self.embedding_share
        if (held := self.held()) > allowed:
            share = (f", and {self.embedding_share / 1e9:.1f} GB for the embeddings of the layers left out"
                     if self.embedding_share else "")
            raise MemoryRule(f"{when}, the {len(self.layers)} layers hold {held / 1e9:.1f} GB of GPU memory at rest, "
                             f"and may hold at most {allowed / 1e9:.1f} GB: "
                             f"{self.rest_bytes_per_layer / 1e9:.1f} GB per layer, as each layer of the full model "
                             f"may hold on its GPUs{share}")

    # The input of a case

    def case_input(self, case: Case):
        """The hidden states that enter the first selected layer, [batch, tokens, hidden], or the token ids when the
        selection starts at layer 0. Their time is left out of the time of the case, and their memory out of the
        memory that the layers hold."""
        key = (case.id, case.seed, json.dumps(case.params, sort_keys=True))
        if self.inputs_of == key:
            return self.inputs
        self.sync()
        start = time.perf_counter()
        self.inputs_of, self.inputs, self.picked = None, None, None
        ids = self.workload.case_ids(case)
        if self.frozen_model is None:  # the selection starts at layer 0, with the embeddings
            self.inputs = self.torch.from_numpy(ids).to(self.first)
        else:
            rows = max(1, CHUNK_TOKENS // ids.shape[1])
            parts = []
            with self.torch.no_grad():
                for first in range(0, len(ids), rows):
                    chunk = ids[first:first + rows]
                    h = self.torch.from_numpy(self.table[chunk.reshape(-1)].reshape(*chunk.shape, -1))
                    h = self.frozen_model.forward(h.to(self.devices[0]), self.frozen_model.new_cache(*chunk.shape))
                    parts.append(h.to(self.first))
            self.inputs = self.torch.cat(parts)
            del parts, h
        self.inputs_of = key
        self.picked = tuple(self.torch.from_numpy(index).to(self.last) for index in positions(case))
        self.sync()
        self.excluded += time.perf_counter() - start
        return self.inputs

    def clock(self) -> float:
        """The wall time without the time of making inputs."""
        return time.perf_counter() - self.excluded

    # Outputs

    def run(self, x, prompt: int, decode_steps: int | None = None):
        """Prefill of the first `prompt` tokens of `x`, then decode steps over the rest, each request one token per
        step. Returns the hidden states of every position."""
        torch = self.torch
        steps = x.shape[1] - prompt if decode_steps is None else decode_steps
        with torch.no_grad():
            cache = self.model.new_cache(x.shape[0], prompt + steps)
            self.sync()
            start = time.perf_counter()
            with torch.profiler.record_function("stage:prefill"):
                made = [self.model.prefill(x[:, :prompt], cache)]
                self.sync()
            middle = time.perf_counter()
            with torch.profiler.record_function("stage:decode"):
                made += [self.model.decode(x[:, prompt + t], cache)[:, None] for t in range(steps)]
                self.sync()
            self.spans = {"prefill": middle - start, "decode": time.perf_counter() - middle}
            return torch.cat(made, 1)

    def generate(self, case: Case) -> np.ndarray:
        x = self.case_input(case)
        if self.cuda:
            for device in self.devices:
                self.torch.cuda.reset_peak_memory_stats(device)
        output = self.run(x, case.params["prompt_tokens"])[self.picked].float().cpu().numpy()
        peaks = [self.torch.cuda.max_memory_allocated(device) for device in self.devices] if self.cuda else [0]
        self.peak = max(peaks)
        if self.peak > self.peak_bytes:
            raise MemoryRule(f"the peak GPU memory of this output was {self.peak / 2**30:.1f} GiB on one GPU, with "
                             f"the frozen layers and the input; at most {self.peak_bytes / 2**30:.0f} GiB, so that two "
                             f"arms fit on one GPU")
        self.check_rest("after an output")
        return output

    def warm(self, case: Case) -> None:
        """The input of the case, then its prefill and a few decode steps."""
        self.run(self.case_input(case), case.params["prompt_tokens"], decode_steps=WARM_DECODE)

    def difference(self, made: np.ndarray, original: np.ndarray) -> dict[str, float]:
        return relative_error(made, original)

    def output_file(self, output: np.ndarray) -> tuple[str, bytes]:
        buffer = io.BytesIO()
        np.save(buffer, output)
        return "npy", buffer.getvalue()

    def profile(self, case: Case, trace_path: str | None) -> dict:
        from harness.gpu.torch_profile import profile

        self.case_input(case)
        return profile(lambda: self.generate(case), self.sync, trace_path, rest="other")

    def sync(self) -> None:
        if self.cuda:
            self.torch.cuda.synchronize()

    def stage_seconds(self) -> dict[str, float]:
        return dict(self.spans)

    def peak_memory_bytes(self) -> int:
        return self.peak

    def device(self) -> str:
        return self.torch.cuda.get_device_name(0) if self.cuda else "cpu"

    def release_memory(self) -> None:
        if self.cuda:
            self.torch.cuda.empty_cache()
