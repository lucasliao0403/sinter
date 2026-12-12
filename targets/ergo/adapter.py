"""The adapter of Ergo: layers 2 and 3 of the model serve a batch of requests, a prefill and then decode steps. See
`targets/shared/llm.py` for what a case, its input and its output are, and for the entry points of `code/` that a
candidate must keep. The input of layer 2 comes from `frozen/`: the embeddings and layers 0 and 1.

Memory: the full model is 64 layers on 8 GPUs, so a layer may hold about 21 GB at rest. The peak of one output, with
the frozen layers and the input, may be at most 80 GiB, so that the two arms of a test fit on one B200.
"""

from targets.ergo.workload import WORKLOAD
from targets.shared.llm import LanguageModel, MemoryRule, relative_error  # noqa: F401

FOLDER = "Ergo"


class Target(LanguageModel):
    package = "ergo"
    frozen = "targets.ergo.frozen"
    folder = FOLDER
    embeddings = "tok_embeddings.weight"
    workload = WORKLOAD
    layers = (2, 3)  # the development model
    num_layers = 64
    rest_bytes_per_layer = 21 * 10**9  # what each of the 64 layers may hold on 8 GPUs
    peak_bytes = 80 * 2**30  # the peak of one arm, so that two fit on one B200 (178 GiB)
