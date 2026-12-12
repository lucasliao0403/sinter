"""The adapter of Ming-Image-0.2-Design: text to image, with the maker's defaults.

The harness uses these things of the inference code, and a candidate must keep them:

  text_to_image.TextToImage(model_directory)
  TextToImage.generate(prompt, width, height, seed, steps=None) -> PIL image in RGBA, width x height
  TextToImage.steps -> the number of steps of generate
  TextToImage.start(prompt, width, height, seed) -> the state before the first step
  TextToImage.step(prompt, width, height, seed, state, index) -> the state after step ``index``
  TextToImage.decode(prompt, width, height, seed, state) -> the image of the state after the last step

``generate`` must give the image of the chain: ``decode`` of the state after the last ``step``, starting from
``start``. A state crosses to the harness as a float32 array. An image keeps its alpha channel: the model makes
transparent images, and the alpha is compared like the colors.

A case of more than one image (``batch``) makes them in one call of

  TextToImage.generate_batch(prompt, width, height, seeds, steps=None) -> a list of PIL images in RGBA

when the code has it, and else with one ``generate`` for each seed. Each image must be the one that ``generate`` makes
with its seed. The single steps of such a case run image by image, and its state is the states of its images stacked.
"""

import os
from pathlib import Path

import numpy as np

from harness.adapter import seeds, stacked, unstacked
from harness.cases import Case
from targets.shared.image import WEIGHTS_ENV, ImageModel, size

FOLDER = "Ming-Image-0.2-Design"


class Target(ImageModel):
    watched = ("condition", "decode")
    warm_steps = 2  # the first step meets the shape, and the second step runs with what the first one set up

    def load(self, code_dir: Path) -> None:
        import torch
        from text_to_image import TextToImage

        self.torch = torch
        self.ming = TextToImage(Path(os.environ[WEIGHTS_ENV]) / FOLDER)
        self.spans, self.total = {}, 0.0
        model = getattr(self.ming, "model", None)
        self.watch("condition", model, "get_condition_embeds_for_image_gen")
        self.watch("decode", self._pipeline(), "decode")

    def _pipeline(self):
        """The diffusion pipeline of the starting code, or None when a candidate has moved it."""
        return getattr(getattr(getattr(self.ming, "model", None), "diffusion_loss", None), "pipelines", None)

    def maker(self):
        return self.ming

    def one(self, case: Case, seed: int, **steps):
        return self.ming.generate(case.prompt, *size(case), seed, **steps)

    def many(self, case: Case, **steps) -> list:
        return self.ming.generate_batch(case.prompt, *size(case), seeds(case), **steps)

    def steps(self, case: Case) -> int:
        return self.ming.steps if hasattr(self.ming, "step") else 0

    def start(self, case: Case) -> np.ndarray:
        return stacked([self.ming.start(case.prompt, *size(case), seed).float().cpu().numpy() for seed in seeds(case)])

    def step(self, case: Case, state: np.ndarray, index: int) -> np.ndarray:
        made = [self.ming.step(case.prompt, *size(case), seed, self.torch.from_numpy(one).to("cuda"), index)
                for seed, one in zip(seeds(case), unstacked(case, state))]
        return stacked([one.float().cpu().numpy() for one in made])

    def decode(self, case: Case, state: np.ndarray) -> np.ndarray:
        given = [self.torch.from_numpy(one).to("cuda") for one in unstacked(case, state)]
        return stacked([np.asarray(self.ming.decode(case.prompt, *size(case), seed, one))
                        for seed, one in zip(seeds(case), given)])

    def profile(self, case: Case, trace_path: str | None) -> dict:
        """Each call of the pipeline's ``step`` is one occurrence of the stage "step", when the code still has it."""
        from harness.gpu.torch_profile import profile

        pipeline = self._pipeline()
        inner = getattr(pipeline, "step", None)
        if inner is None:
            return profile(lambda: self.generate(case), self.sync, trace_path, rest="denoise")

        def step(*args, **kwargs):
            with self.torch.profiler.record_function("stage:step"):
                return inner(*args, **kwargs)

        pipeline.step = step
        try:
            return profile(lambda: self.generate(case), self.sync, trace_path, rest="other")
        finally:
            del pipeline.step
