"""The harness's side of the agent's commands (``harness/client.py``).

A command leaves a request file in ``requests/`` of the harness's folder in the workspace and waits for its answer
file in ``answers/``. ``Server`` answers each request in a thread of its own, so that a command does not wait for the
GPU run of another. A notice file next to the answer holds what the command prints before its answer, such as a wait
for the GPU.
"""

import json
import threading
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

from harness import keys
from harness.errors import HarnessError, printed_failure


class Server:
    def __init__(self, home: Path, answer: Callable[[dict], tuple[str, int]], store):
        """``home`` is the harness's folder in the workspace. ``answer`` gives the text and the exit code of one
        request. ``store`` keeps the answer of each test."""
        self.home, self.answer, self.store = home, answer, store
        # Each command holds the lock while it reads or changes the campaign, and lets it go while it waits for a GPU
        # run, so that other commands run then.
        self.lock, self.local = threading.Lock(), threading.local()
        self.answering = {}  # the thread that answers each request of the session, by the name of its file

    @property
    def notes(self) -> list[str]:
        """The lines that the answer to the command of this thread starts with."""
        return self.local.__dict__.setdefault("notes", [])

    @property
    def evaluated(self) -> str | None:
        """The store prefix of the test that the command of this thread ran."""
        return getattr(self.local, "evaluated", None)

    @evaluated.setter
    def evaluated(self, out: str | None) -> None:
        self.local.evaluated = out

    @contextmanager
    def released(self):
        """Around a GPU run: the command of this thread lets the lock go until the run ends."""
        held = getattr(self.local, "held", False)
        if held:
            self.lock.release()
        try:
            yield
        finally:
            if held:
                self.lock.acquire()

    def notice(self, text: str) -> bool:
        """Adds a line to the notice of the request of this thread, which its command prints at once. False when this
        thread answers no request, as in a run of the harness between sessions."""
        if (request := getattr(self.local, "request", None)) is None:
            return False
        notice = self.home / "answers" / f"{request}.notice"
        draft = notice.with_suffix(".notice.tmp")
        draft.write_text((notice.read_text() if notice.exists() else "") + text + "\n")
        draft.rename(notice)
        return True

    def serve(self) -> None:
        """Starts to answer each request that the agent's commands have left in the workspace, each in a thread of its
        own, so that a command does not wait for the GPU run of another."""
        for path in sorted((self.home / "requests").glob("*.json")):
            if path.name not in self.answering:
                self.answering[path.name] = threading.Thread(target=self.reply, args=(path,), daemon=True)
                self.answering[path.name].start()

    def served(self) -> None:
        """Waits until every command that has started has its answer."""
        for thread in list(self.answering.values()):
            thread.join()

    def reply(self, path: Path) -> None:
        """Answers one request."""
        with self.lock:
            self.local.held, self.local.notes, self.local.request, self.evaluated = True, [], path.stem, None
            try:
                text, code = self.answer(json.loads(path.read_text()))
            except (HarnessError, SystemExit) as error:  # a failure with a message for the user
                text, code = f"The harness failed: {error}", 1
            except Exception as error:  # the agent gets an answer in every case, so its command never hangs
                text, code = f"The harness failed: {error!r}", 1
            finally:
                self.local.held = False
            text = "\n".join(self.notes + [text])
            if self.evaluated:
                with printed_failure(f"store the answer of {self.evaluated}"):
                    self.store.put(keys.answer(self.evaluated), text.encode())
            draft = self.home / "answers" / f"{path.stem}.tmp"
            draft.write_text(json.dumps({"text": text, "code": code}))
            draft.rename(draft.with_suffix(".json"))
            path.unlink()
