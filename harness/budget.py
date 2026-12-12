"""The caps of a campaign and what it has used of them: GPU and agent dollars, time, and evaluations in a row that
kept no change. ``Budget`` reads and changes the campaign's state, which the campaign saves."""

import time
from collections.abc import Callable
from contextlib import contextmanager

ENDING = ("{why}, so the campaign is ending and this command runs nothing. Write your handoff with "
          ".harness/bin/handoff now, then stop.")
STOPPING = "a stop is requested"


class Budget:
    def __init__(self, state: dict, runner, stop_requested: Callable[[], bool]):
        """``runner`` prices the GPU time. ``stop_requested`` says whether ``sinter stop --finish`` asked the campaign
        to end."""
        self.state, self.runner, self.stop_requested = state, runner, stop_requested
        self.started = None  # when the session in progress started
        self.running = 0  # the GPU runs in progress

    @contextmanager
    def gpu_run(self):
        """Around a GPU run, which counts as one in progress."""
        self.running += 1
        try:
            yield
        finally:
            self.running -= 1

    def pay(self, run) -> None:
        """Adds the cost of a paid GPU run to the campaign."""
        self.state["gpu_dollars"] += run.dollars
        self.state["run_dollars"] = run.dollars

    def pay_scratch(self, run, ran: bool) -> None:
        """Adds the GPU time of scratch runs to the campaign. ``ran``: a script ran in it."""
        state = self.state
        state["gpu_dollars"] += run.dollars
        state["scratch_runs"] = state.get("scratch_runs", 0) + ran
        state["scratch_seconds"] = state.get("scratch_seconds", 0.0) + run.seconds
        state["scratch_dollars"] = state.get("scratch_dollars", 0.0) + run.dollars

    def seconds(self) -> float:
        """The time of the campaign: of its sessions, with the one in progress. A pause does not count."""
        return self.state["seconds"] + (time.time() - self.started if self.started else 0.0)

    def final_dollars(self) -> float:
        """What the final measurement is expected to cost: the most that one test with a full stage has cost, in one
        arm times the 2 ROUNDS loads of the final measurement. Until a test has run its full stage, a tenth of the GPU
        cap."""
        known = self.state.get("final_dollars")
        return 0.1 * self.state["caps"]["gpu_dollars"] if known is None else known

    def left(self) -> float:
        """The GPU budget that is left for sessions: the cap, less the spend so far and the expected cost of the
        final measurement, which runs after the loop and must fit in the cap too."""
        return self.state["caps"]["gpu_dollars"] - self.state["gpu_dollars"] - self.final_dollars()

    def spent(self) -> str | None:
        """Why the agent's GPU commands run nothing more: what is left of the GPU budget for sessions does not pay
        for one more run at the cost of the last one, or the time of the campaign is used. A GPU that costs nothing, as in a local
        campaign, uses no budget, so even a cap of 0 lets it run."""
        state, caps, left = self.state, self.state["caps"], self.left()
        paid = self.runner.price > 0
        # Each run in progress may cost as much as the last one.
        if left < 0 or left < (state.get("run_dollars") or 0.0) * (1 + self.running) or (left == 0 and paid):
            return "the GPU budget is used"
        if self.seconds() >= caps["hours"] * 3600:
            return "the time limit is reached"
        if self.stop_requested():
            return STOPPING
        return None

    def ending(self) -> tuple[str, int] | None:
        """The answer of a GPU command once the campaign is ending."""
        why = self.spent()
        return (ENDING.format(why=why[0].upper() + why[1:]), 1) if why else None

    def stop_reason(self) -> str | None:
        state, caps = self.state, self.state["caps"]
        if why := self.spent():
            return why
        # The budget is also used when what is left does not pay for one more session at the mean cost so far.
        # With less than that, the agent can start work and cannot test it.
        if self.left() < state["gpu_dollars"] / max(1, state["sessions"]):
            return "the GPU budget is used"
        if state["agent_dollars"] >= caps["agent_dollars"]:
            return "the agent budget is used"
        if state["streak"] >= caps["max_failures_in_a_row"]:
            return f"{caps['max_failures_in_a_row']} evaluations in a row kept no change"
        return None
