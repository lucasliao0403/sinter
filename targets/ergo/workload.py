"""The token ids of a case of Ergo (see `targets.shared.llm.Workload`). `cases/tokens.npy` is `cases/text.txt`
tokenized once with the checkpoint's tokenizer at the pinned revision, with no special tokens."""

from pathlib import Path

from harness.cases import Case
from targets.shared.llm import Workload

TOKENS = Path(__file__).parent / "cases" / "tokens.npy"
TOKENS_SHA256 = "6465b6f74faa074e725d7302a3fb28f31010dfe04f1c87f55961b0b4306af765"  # of the ids as little-endian int32
BOS = 2  # <bos>, bos_token_id of the checkpoint's config
WORKLOAD = Workload(TOKENS, TOKENS_SHA256, BOS)


def case_ids(case: Case):
    return WORKLOAD.case_ids(case)
