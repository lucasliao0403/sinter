"""The adapter of FLUX 3 Image Klein: the step-distilled model with the FP8 weights, text to image.

The harness uses these things of the inference code, and a candidate must keep them:

  flux3.pipeline.Pipeline(dits, text_encoder, autoencoder)
  Pipeline.generate(model, prompt, references, width, height, steps, guidance, seed) -> PIL image
  Pipeline.start(width, height, seed) -> the image tokens before the first step, fp32
  Pipeline.step(model, prompt, width, height, steps, state, index) -> the image tokens after step ``index``
  Pipeline.decode(state, width, height) -> PIL image

``generate`` with no references must give the image of the chain: ``decode`` of the tokens after the last ``step``,
starting from ``start``. A state crosses to the harness as a float32 array of tokens x channels.

A case of more than one image (``batch``) makes them in one call of

  Pipeline.generate_batch(model, prompt, width, height, steps, guidance, seeds) -> a list of PIL images

when the code has it, and else with one ``generate`` for each seed. Each image must be the one that ``generate`` makes
with its seed. The single steps of such a case run image by image, and its state is the states of its images stacked.
"""

import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from harness.adapter import Target as Base, seeds, stacked, unstacked
from harness.cases import Case

MODEL, STEPS = "distilled", 16
WARM_STEPS = 2  # the first step records what a shape needs, and the second step uses it
WEIGHTS_ENV = "WEIGHTS_DIR"  # the folder that holds flux-3-image-klein/
WATCHED = (("text_encode", "text_encoder", "encode"), ("decode", "autoencoder", "decode"))


@contextmanager
def no_fill_of_copies(torch):
    """transformers 5.8.1, at the end of ``from_pretrained``, fills a float32 copy of each bf16 linear weight of the
    text encoder with random numbers and drops the copy (``PreTrainedModel._init_weights``): 10 to 16 s of a load that
    change no weight. Inside this, its ``normal_`` fills parameters only, so a weight that the checkpoint lacks is
    still filled. Only the global random state after the load differs, and no output reads it."""
    try:
        from transformers import initialization
    except ImportError:
        yield
        return
    fill = initialization.normal_

    def normal_(tensor, *args, **kwargs):
        return fill(tensor, *args, **kwargs) if isinstance(tensor, torch.nn.Parameter) else tensor

    initialization.normal_ = normal_
    try:
        yield
    finally:
        initialization.normal_ = fill


def size(case: Case) -> tuple[int, int]:
    """The width and the height of the image of ``case``."""
    return case.params["width"], case.params["height"]


class Target(Base):
    name = "flux3_klein"
    stages = ("text_encode", "denoise", "decode")

    def import_paths(self, code_dir: Path) -> list[Path]:
        return [code_dir / "src"]

    def load(self, code_dir: Path) -> None:
        import torch
        from flux3.pipeline import Pipeline

        self.torch = torch
        root = Path(os.environ[WEIGHTS_ENV]) / "flux-3-image-klein"
        dits = {MODEL: str(root / "variants" / "fp8r")}
        with no_fill_of_copies(torch):
            self.pipeline = Pipeline(dits, str(root / "text_encoder"), str(root / "ae.safetensors"))
        self.spans, self.total = {}, 0.0
        for stage, owner, method in WATCHED:
            self._watch(stage, getattr(self.pipeline, owner, None), method)

    def _watch(self, stage: str, owner, method: str) -> None:
        """Times one method of the pipeline. A candidate that removes the method loses the stage times only."""
        inner = getattr(owner, method, None)
        if inner is None:
            return

        def timed(*args, **kwargs):
            self.sync()
            start = time.perf_counter()
            with self.torch.profiler.record_function(f"stage:{stage}"):
                result = inner(*args, **kwargs)
                self.sync()
            self.spans[stage] = self.spans.get(stage, 0.0) + time.perf_counter() - start
            return result

        setattr(owner, method, timed)

    def images(self, case: Case, steps: int) -> list:
        """The images of ``case``, made with ``steps`` steps: in one call when the code can, and else one by one."""
        many = getattr(self.pipeline, "generate_batch", None)
        if many and len(seeds(case)) > 1:
            return list(many(MODEL, case.prompt, *size(case), steps, None, seeds(case)))
        return [self.pipeline.generate(MODEL, case.prompt, [], *size(case), steps, None, seed) for seed in seeds(case)]

    def generate(self, case: Case) -> np.ndarray:
        self.torch.cuda.reset_peak_memory_stats()
        self.spans = {}
        self.sync()
        start = time.perf_counter()
        images = self.images(case, STEPS)
        self.sync()
        self.total = time.perf_counter() - start
        return stacked([np.asarray(image.convert("RGB")) for image in images])

    def steps(self, case: Case) -> int:
        return STEPS if hasattr(self.pipeline, "step") else 0

    def start(self, case: Case) -> np.ndarray:
        return stacked([self.pipeline.start(*size(case), seed).float().cpu().numpy() for seed in seeds(case)])

    def step(self, case: Case, state: np.ndarray, index: int) -> np.ndarray:
        made = [self.pipeline.step(MODEL, case.prompt, *size(case), STEPS, self.torch.from_numpy(one).to("cuda"), index)
                for one in unstacked(case, state)]
        return stacked([tokens.float().cpu().numpy() for tokens in made])

    def decode(self, case: Case, state: np.ndarray) -> np.ndarray:
        return stacked([np.asarray(self.pipeline.decode(self.torch.from_numpy(one).to("cuda"), *size(case))
                                   .convert("RGB")) for one in unstacked(case, state)])

    def warm(self, case: Case) -> None:
        self.images(case, WARM_STEPS)
        self.sync()

    def profile(self, case: Case, trace_path: str | None) -> dict:
        """Each call of the DiT is one occurrence of the stage "step", when the pipeline still calls it from
        ``Pipeline.dits``. The DiT itself is not changed, so a compiled DiT does not compile again."""
        from harness.gpu.torch_profile import profile

        dits = getattr(self.pipeline, "dits", None)
        dit = dits.get(MODEL) if isinstance(dits, dict) else None
        if dit is None:
            return profile(lambda: self.generate(case), self.sync, trace_path, rest="denoise")
        dits[MODEL] = Marked(dit, self.torch)
        try:
            return profile(lambda: self.generate(case), self.sync, trace_path, rest="other")
        finally:
            dits[MODEL] = dit

    def sync(self) -> None:
        self.torch.cuda.synchronize()

    def stage_seconds(self) -> dict[str, float]:
        if set(self.spans) != {"text_encode", "decode"}:
            return {}
        return self.spans | {"denoise": self.total - sum(self.spans.values())}

    def peak_memory_bytes(self) -> int:
        return self.torch.cuda.max_memory_allocated()

    def device(self) -> str:
        return self.torch.cuda.get_device_name(0)

    def release_memory(self) -> None:
        self.torch.cuda.empty_cache()


class Marked:
    """A DiT whose every call is one occurrence of the stage "step" in a profile."""

    def __init__(self, dit, torch):
        self.__dict__.update(_dit=dit, _torch=torch)

    def __getattr__(self, name: str):
        return getattr(self._dit, name)

    def __call__(self, *args, **kwargs):
        with self._torch.profiler.record_function("stage:step"):
            return self._dit(*args, **kwargs)
