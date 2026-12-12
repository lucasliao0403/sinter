"""The plain text that the agent reads in the answers of its commands and in the notices of the harness."""

from harness.config import gpu_type
from harness.verdict import Rule, stored_times


def span(seconds: float) -> str:
    return f"{seconds:.0f} s" if seconds < 100 else f"{seconds / 60:.1f} min"


def wait_text(busy: dict, gpu: str, now: float) -> str:
    """What a command whose GPU run waits says at once: the run in progress (``machine.holder``), how long it has
    run and is expected to run, and how many other runs wait too."""
    the = "The GPU is" if gpu_type(gpu)[1] == 1 else "The GPUs are"
    text = f"{the} busy with {busy.get('what') or 'another GPU run'}"
    expected, ran = busy.get("expected_s"), now - busy["started"] if "started" in busy else None
    if ran is not None:
        text += f", which has run for {span(ran)}"
    if expected and ran is not None and expected > ran:
        text += (f". About {span(expected - ran)} is left: such runs of this campaign took {span(expected)} at the "
                 "median")
    else:
        text += ". The time left is unknown"
    if queued := busy.get("queued"):
        text += (f". {queued} other GPU command{'s wait' if queued > 1 else ' waits'} too, and the GPU goes to any one "
                 "of them first")
    return text + ". This command starts when the GPU is free; the run in progress is not disturbed."


def single_steps(row: dict, limits) -> str:
    """The single-step checks of one practice row, for the agent."""
    found, steps, parts = row["checks"], limits.steps, []
    if "step_error" in found:
        parts += [f"step error {found['step_error']:.2e} at step {found['step']} ({steps.error:.2e})",
                  f"bias {found['bias']:.2f} ({steps.bias:.2f})"]
    pair = lambda diff: f"{diff['mean']:.4g} / {diff['worst']:.4g}"
    if "decode" in found:
        parts.append(f"decode of the original's last state {pair(found['decode'])}")
    if "loop" in found:
        parts.append(f"loop {pair(found['loop'])}")
    elif "step_error" in found:
        parts.append("loop not drawn")
    parts.append(f"backstop {pair(row)} ({steps.backstop_mean:.4g} / {steps.backstop_worst:.4g})")
    line = "      single steps: " + ", ".join(parts)
    if found["failed"]:
        line += f". Fails: {', '.join(found['failed'])}"
    return line + (f"\n      the checks failed: {found['error'][-1500:]}" if "error" in found else "")


def timings_text(speed: dict, looks: list[dict], rule: Rule, passes: int, one_arm: bool = False) -> str:
    """How many times the test timed each hidden prompt, and what each look at the gain found. A test looks first
    after ``passes`` timings. ``one_arm``: the test timed your commit alone, against stored times of the best."""
    low, high = speed["timings"]
    arms, fresh = (" of your commit", "your commit again in a fresh process") if one_arm else (
        " in each arm", "both arms again in a fresh pair of processes")
    text = f"Each hidden prompt ran {low if low == high else f'{low} to {high}'} times{arms}."
    if looks:
        text += " The looks at the gain: " + "; ".join(
            f"look {look['look']} after {look['timings']} timings{arms}"
            + (f" and a fresh process, {look['extra_seconds']:.0f} s more" if look["extra_seconds"] else "")
            + f": {look['improvement']:.2%} ± {look['uncertainty']:.2%}, needed {look['needed']:.2%}, "
            + look["outcome"]
            for look in looks) + "."
    return text + (f" A test looks at the gain after {passes} timings of every kind. While the gain is neither "
                   f"kept nor out of reach, it loads {fresh}, times the kinds there, most those whose timings spread "
                   f"most for the time of one run, for at most {rule.extra_seconds:.0f} s with the load, and looks "
                   f"again: {rule.looks} looks at most.")


def load_text(result: dict) -> str:
    """How long the arms of a test took to load, or "" when the candidate did not load."""
    arms = result["arms"]
    mine = arms["candidate"].get("load_seconds")
    best = arms["best"].get("load_seconds") if "best" in arms else (stored_times(result) or {}).get("load_seconds")
    if mine is None:
        return ""
    return (f"Your commit loaded in {mine:.1f} s" + (f", the current best in {best:.1f} s" if best is not None else "")
            + ". A load includes the kernels that the code compiles then, unless an earlier load of the campaign "
            "compiled them from the same files.")


def mode_text(one_arm: bool, rule: Rule) -> str:
    """Which arms a test loads, for the agent."""
    if not one_arm:
        return ("This test loaded your commit and the current best side by side and timed them in turns (two arms, "
                "the campaign's --two-arms option).")
    return ("This test loaded your commit alone and compared its times with stored times of the current best on this "
            "GPU (one arm, the default). The times of the best were measured earlier, so the uncertainty of the gain "
            f"includes an allowance of {rule.drift:.1%} for a drift of the machine.")


def handoff_text(entry: dict) -> str:
    by = " (its closing message: it wrote no handoff)" if entry["by"] != "agent" else ""
    return f"## Session {entry['session']}{by}\n\n{entry['text']}"
