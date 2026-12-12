"""The adapter of the fake language model. It runs on a laptop, with no GPU.

A case has the parameters ``batch``, ``prompt_tokens`` and ``new_tokens``. The output is the scores of the new tokens,
float32. Its single steps are the layers, and a state is the hidden states between two layers. Its clock counts the
work that the model does, so a time is the same on every run and on every machine.
"""

import io
import math
from pathlib import Path

import numpy as np

from harness.adapter import Target as Base
from harness.cases import Case


def shape(case: Case) -> tuple[int, int, int]:
    """The batch, the prompt tokens and the new tokens of ``case``."""
    return case.params["batch"], case.params["prompt_tokens"], case.params["new_tokens"]


class Target(Base):
    name = "fake_llm"
    stages = ("generate",)
    output = "output"
    kind = "one batch of requests, with one prompt length and one number of new tokens"
    limits_text = ("An output is the scores of the new tokens. Each difference of a score is divided by the root mean "
                   "square of the original scores: the mean of these must be at most {mean:.4g}, and the largest at "
                   "most {worst:.4g}.")
    floor = {"mean": 1e-6, "worst": 1e-5}
    SECONDS_PER_POSITION = 1e-5  # one hidden state of one position, computed once by one layer

    def load(self, code_dir: Path) -> None:
        import fakellm

        self.code, self.model = fakellm, fakellm.Model()
        self.seconds = 0.0

    def generate(self, case: Case) -> np.ndarray:
        start = self.clock()
        scores = self.model.generate(case.prompt, case.seed, *shape(case))
        self.seconds = self.clock() - start
        return scores

    def difference(self, made: np.ndarray, original: np.ndarray) -> dict[str, float]:
        if made.shape != original.shape or made.dtype != original.dtype:
            return {"mean": math.inf, "worst": math.inf}
        miss = np.abs(made.astype(np.float64) - original)
        scale = float(np.sqrt(np.mean(np.square(original.astype(np.float64))))) or 1.0
        return {"mean": float(miss.mean()) / scale, "worst": float(miss.max()) / scale}

    def output_file(self, output: np.ndarray) -> tuple[str, bytes]:
        buffer = io.BytesIO()
        np.save(buffer, output)
        return "npy", buffer.getvalue()

    def steps(self, case: Case) -> int:
        return self.code.LAYERS if hasattr(self.model, "layer") else 0

    def start(self, case: Case) -> np.ndarray:
        return self.model.start(case.prompt, case.seed, *shape(case))

    def step(self, case: Case, state: np.ndarray, index: int) -> np.ndarray:
        return self.model.layer(state, index)

    def decode(self, case: Case, state: np.ndarray) -> np.ndarray:
        return self.model.scores(state, case.params["prompt_tokens"])

    def warm(self, case: Case) -> None:
        self.model.generate(case.prompt, case.seed, *shape(case), layers=1)

    def clock(self) -> float:
        return self.code.WORK[0] * self.SECONDS_PER_POSITION

    def stage_seconds(self) -> dict[str, float]:
        return {"generate": self.seconds}
