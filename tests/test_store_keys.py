"""The store keys of the originals of image cases are pinned: the originals in the store stay valid."""

import hashlib

import pytest

from harness.workload import practice_cases
from harness.cases import loads
from harness import keys

# A hidden case as the store holds it.
STORED = '[{"id": "h03", "prompt": "a kite over the sea", "seed": 12, "width": 1344, "height": 768, ' \
         '"group": "hidden", "kind": "3"}]'


def test_the_keys_of_a_stored_case_are_pinned():
    case, = loads(STORED)
    assert keys.original("o", case) == "o/h03-fbd887c43abf.npy"
    assert keys.original_state("o", case, 3) == "o/states/h03-fbd887c43abf/3.npy"
    assert keys.original_state("o", case, "chain") == "o/states/h03-fbd887c43abf/chain.json"


def test_the_keys_of_a_practice_case_are_pinned():
    case = practice_cases("fake")[0]
    assert keys.original("o", case) == "o/p1-f2e1815f8498.npy"
    assert keys.original("o", practice_cases("flux3_klein")[0]) == "o/p01-d24112073106.npy"
    assert keys.original("o", practice_cases("ming_image_02_design")[0]) == "o/p01-50adecf0da88.npy"


@pytest.mark.parametrize("target, digest", [("flux3_klein", "8cd802f3b15ceec8"),
                                            ("ming_image_02_design", "86acd1781127b86e")])
def test_the_keys_of_every_practice_case_are_pinned(target, digest):
    listed = "\n".join(keys.original("o", case) for case in practice_cases(target))
    assert hashlib.sha256(listed.encode()).hexdigest()[:16] == digest
