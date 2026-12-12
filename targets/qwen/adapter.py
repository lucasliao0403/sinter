"""The adapter of Qwen 3.8 27B: all 64 layers of the language model serve a batch of requests, a prefill and then
decode steps, on one GPU. See `targets/shared/llm.py` for what a case, its input and its output are, and for the entry
points of `code/` that a candidate must keep. A selection from layer 0 takes token ids and runs the embeddings; the
input of a later first layer comes from `frozen/`.

Memory: the 64 layers and the embeddings hold 51.2 GB of weights in bfloat16. A layer may hold 1.2 GB at rest, 77 GB
for all 64. The peak of one output, with the frozen layers and the input, may be at most 85 GiB, so that the two arms
of a test fit on one B200 (178 GiB).
"""

from targets.qwen.workload import WORKLOAD
from targets.shared.llm import LanguageModel, MemoryRule, relative_error  # noqa: F401

FOLDER = "Qwen3.8-27B"


class Target(LanguageModel):
    package = "qwen"
    frozen = "targets.qwen.frozen"
    folder = FOLDER
    embeddings = "model.language_model.embed_tokens.weight"
    workload = WORKLOAD
    layers = tuple(range(64))  # the whole language model
    num_layers = 64
    rest_bytes_per_layer = 12 * 10**8  # 0.8 GB of weights, and room for a cache kept between outputs
    peak_bytes = 85 * 2**30  # the peak of one arm, so that two fit on one B200 (178 GiB)
