import pytest

from harness.errors import HarnessError, entry


def test_an_entry_point_ends_with_the_message_of_a_harness_error():
    @entry
    def main(given: int) -> int:
        if given:
            raise HarnessError(f"stop at {given}")
        return 7

    assert main(0) == 7
    with pytest.raises(SystemExit, match="^stop at 2$") as stopped:
        main(2)
    assert not isinstance(stopped.value.code, int)
