"""The token ids of a case of Qwen 3.8 (see `targets.shared.llm.Workload`). `cases/tokens.npy` is `cases/text.txt`
tokenized once with the checkpoint's tokenizer at the pinned revision, with no special tokens added."""

from pathlib import Path

from harness.cases import Case
from targets.shared.llm import Workload

TOKENS = Path(__file__).parent / "cases" / "tokens.npy"
TOKENS_SHA256 = "f9f7e10b9a34aac0cfbe0678d30aae442c40f6dfc70e4a64ca4d073015483c18"  # of the ids as little-endian int32
BOS = 248044  # <|endoftext|>, bos_token_id of the checkpoint's config, which ends a document in pretraining
WORKLOAD = Workload(TOKENS, TOKENS_SHA256, BOS)


def case_ids(case: Case):
    return WORKLOAD.case_ids(case)
