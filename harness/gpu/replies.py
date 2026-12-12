"""The replies of a process that writes one JSON object per line to a pipe: the worker of an arm
(``harness.gpu.arm``) and a warm session (``harness.gpu.warm``)."""

import json
import os
import select
import time
from typing import Callable

LATE, ENDED = "late", "ended"  # why no reply came: its deadline passed, or the process ended


class Replies:
    def __init__(self, fd: int):
        self.fd, self.pending = fd, b""

    def next(self, deadline: float, alive: Callable[[], bool] | None = None) -> tuple[dict | None, str | None]:
        """The next reply by ``deadline`` (``time.monotonic``), or None and why there is none: ``LATE``, ``ENDED``
        when the pipe has no writer left, or "a reply that is not JSON: ..." with the start of the line.

        With ``alive``, it waits for data a second at a time and is ``ENDED`` when there is none and ``alive()`` is
        false; it is ``LATE`` once the deadline has passed, also with data waiting."""
        while b"\n" not in self.pending:
            left = deadline - time.monotonic()
            if alive is not None and left <= 0:
                return None, LATE
            ready, _, _ = select.select([self.fd], [], [], min(left, 1.0) if alive is not None else max(0.0, left))
            if not ready:
                if alive is None:
                    return None, LATE
                if not alive():
                    return None, ENDED
                continue
            chunk = os.read(self.fd, 65536)
            if not chunk:
                return None, ENDED
            self.pending += chunk
        line, _, self.pending = self.pending.partition(b"\n")
        try:
            return json.loads(line), None
        except ValueError:
            return None, f"a reply that is not JSON: {line[:200]!r}"
