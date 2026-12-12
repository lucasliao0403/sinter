"""The error that stops a command of the harness with a message for the user, how much of a log or an error a
message quotes, and the failures that a campaign prints and goes on after. Host and GPU code both import it."""

import functools
from contextlib import contextmanager

LOG_TAIL = 3000  # the characters of the end of a log that a failure shows
ERROR_TAIL = 2000  # the characters of the end of an error that a message quotes


class HarnessError(Exception):
    """A failure that the user acts on, such as a missing setup or a wrong flag, with a message that says what to
    do. An entry point ends with the message (``entry``); the campaign loop answers the agent with it."""


def entry(main):
    """``main`` of a command, which ends the process with the message of a HarnessError, as ``SystemExit`` does."""
    @functools.wraps(main)
    def run(*args, **kwargs):
        try:
            return main(*args, **kwargs)
        except HarnessError as error:
            raise SystemExit(str(error)) from None
    return run


@contextmanager
def printed_failure(what: str):
    """Runs the block, and prints a failure in it as "could not <what>", so that the campaign goes on."""
    try:
        yield
    except Exception as error:
        print(f"could not {what}: {error!r}", flush=True)
