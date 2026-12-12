"""The single-step checks of one arm: rule B of one case, and the checks summed up over the cases.
``harness.gpu.evaluate`` measures them per case."""

from harness.compare import Limits, within


def rule_b(check: dict | None, diffs: list[dict], limits: Limits) -> list[str]:
    """The parts of rule B that a case fails: "unchecked", "steps", "step", "bias", "decode", "loop" and "backstop".
    None of them when its single steps show that its outputs are correct.

    ``check`` is the case's record in ``checks`` of the arm, or None when the case was not checked, and ``diffs`` are
    the differences of the arm's outputs of the case from the original. A check that did not finish, or that has no
    step check, is "unchecked", or "steps" when the code takes another number of steps than the original, which a
    check of the original's steps can trip on. A case with no loop check passes that part: the loop check runs on a
    few cases only.
    """
    steps = limits.steps
    if steps is None or check is None:
        return ["unchecked"]
    if "error" in check or "step" not in check:
        return ["steps" if "arm_steps" in check else "unchecked"]
    failed = ["steps"] if "arm_steps" in check else []  # the code takes another number of steps
    failed += ["step"] if check["step"]["error"] > steps.error else []
    failed += ["bias"] if check["step"]["bias"] > steps.bias else []
    failed += ["decode"] if "decode" not in check or not within(check["decode"], limits) else []
    failed += ["loop"] if "loop" in check and not within(check["loop"], limits) else []
    failed += ["backstop"] if not all(within(diff, steps.backstop) for diff in diffs) else []
    return failed


def summary(arm: dict) -> dict | None:
    """The worst of each check over the cases: None when the arm checked no case.

    step_error, bias  the worst step error and the worst bias, with the case and the step of the worst error
    decode            the largest mean and worst difference of the decode of the original's final state
    loop              the largest difference between the arm's output and the chain of its own steps, and whether
                      every checked case gave the same output both ways
    failed            the cases whose checks did not finish, with the first error
    """
    cases = arm.get("checks", {}).get("cases")
    if not cases:
        return None
    made = {"cases": len(cases), "failed": [case["case"] for case in cases if "error" in case]}
    if made["failed"]:
        made["error"] = next(case["error"] for case in cases if "error" in case)
    stepped = [case for case in cases if "step" in case]
    if stepped:
        worst = max(stepped, key=lambda case: case["step"]["error"])
        made |= {"step_error": worst["step"]["error"], "step_case": worst["case"], "step": worst["step"]["error_step"],
                 "bias": max(case["step"]["bias"] for case in stepped)}
    for check in ("decode", "loop"):
        found = [case[check] for case in cases if check in case]
        if found:
            made[check] = {"mean": max(item["mean"] for item in found), "worst": max(item["worst"] for item in found),
                           "cases": len(found)}
    if "loop" in made:
        made["loop"]["same"] = all(case["loop"]["same"] for case in cases if "loop" in case)
    return made
