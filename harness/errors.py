"""The error that stops a command of the harness with a message for the user. Host and GPU code both import it."""

import functools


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
