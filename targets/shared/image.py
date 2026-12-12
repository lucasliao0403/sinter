"""What the adapters of image models on a GPU share. A model's adapter subclasses `ImageModel`. Its `load` sets `torch`
and `spans` and times the stages of the code with `watch`; the time of an output outside them is the stage
"denoise". The adapter names how its code makes one image (`one`) and several in one call (`many`).
"""

import time

import numpy as np

from harness.adapter import Target, seeds, stacked
from harness.cases import Case

WEIGHTS_ENV = "WEIGHTS_DIR"  # the folder that holds the weight folders


def size(case: Case) -> tuple[int, int]:
    """The width and the height of the image of ``case``."""
    return case.params["width"], case.params["height"]


class ImageModel(Target):
    # What a model supplies
    watched: tuple[str, ...]  # the stages that ``watch`` times
    warm_steps: int  # the steps of a warm-up

    def maker(self):
        """The object of the code whose ``generate`` makes an image, and whose ``generate_batch``, when it has one,
        makes several in one call."""
        raise NotImplementedError

    def one(self, case: Case, seed: int, **steps):
        """The image of ``seed`` of ``case``, as a PIL image."""
        raise NotImplementedError

    def many(self, case: Case, **steps) -> list:
        """The images of ``case`` in one call of ``generate_batch``."""
        raise NotImplementedError

    def pixels(self, image) -> np.ndarray:
        """An image of the code as the array of an output."""
        return np.asarray(image)

    def watch(self, stage: str, owner, method: str) -> None:
        """Times one method of the code. A candidate that removes the method loses the stage times only."""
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

    def images(self, case: Case, **steps) -> list:
        """The images of ``case``: in one call when the code can, and else one by one."""
        if getattr(self.maker(), "generate_batch", None) and len(seeds(case)) > 1:
            return list(self.many(case, **steps))
        return [self.one(case, seed, **steps) for seed in seeds(case)]

    def generate(self, case: Case) -> np.ndarray:
        self.torch.cuda.reset_peak_memory_stats()
        self.spans = {}
        self.sync()
        start = time.perf_counter()
        images = self.images(case)
        self.sync()
        self.total = time.perf_counter() - start
        return stacked([self.pixels(image) for image in images])

    def warm(self, case: Case) -> None:
        self.images(case, steps=self.warm_steps)
        self.sync()

    def sync(self) -> None:
        self.torch.cuda.synchronize()

    def stage_seconds(self) -> dict[str, float]:
        if set(self.spans) != set(self.watched):
            return {}
        return self.spans | {"denoise": self.total - sum(self.spans.values())}

    def peak_memory_bytes(self) -> int:
        return self.torch.cuda.max_memory_allocated()

    def device(self) -> str:
        return self.torch.cuda.get_device_name(0)

    def release_memory(self) -> None:
        self.torch.cuda.empty_cache()
