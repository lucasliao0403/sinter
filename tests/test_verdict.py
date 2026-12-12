import json
import math
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import FAST, FAST_BUT_ONE_KIND_SLOW, FEWER_STEPS, HIDDEN, base_job, edited

from harness.adapter import starting_code
from harness.campaign import Campaign
from harness.compare import Limits, StepLimits
from harness.gpu.evaluate import run_job
from harness.verdict import (Rule, between, change, decide, early_stop, hidden_report, judge, look_z, memory, plan,
                             kind_table, pool, speed, spread, timed, variance)

RULE = Rule()
LIMITS = Limits(mean=0.01, worst=0.5)


def kinds(*times: tuple[float, float]) -> list[dict]:
    return [{"kind": str(index + 1), "size": "96x96", "best_s": best, "candidate_s": candidate, "best_runs": [best],
             "candidate_runs": [candidate]} for index, (best, candidate) in enumerate(times)]


def test_a_change_that_is_faster_on_average_is_faster():
    verdict = speed(kinds((1.0, 0.9), (1.0, 0.95), (1.0, 1.05)), Rule())
    assert verdict["faster"] and 0.03 < verdict["improvement"] < 0.04
    assert verdict["slowest_kind"] == "3" and verdict["slowest_change"] == pytest.approx(-0.05)


def test_speed_leaves_its_rows_as_they_are():
    rows = kinds((1.0, 0.9), (1.0, 0.95))
    made = speed(rows, Rule())
    assert rows == kinds((1.0, 0.9), (1.0, 0.95)) and made["kinds"][0]["faster"] == pytest.approx(0.1)


def test_an_average_below_the_minimum_effect_is_not_faster():
    verdict = speed(kinds((1.0, 0.999), (1.0, 0.999), (1.0, 0.999)), Rule())
    assert not verdict["faster"] and verdict["uncertainty"] == 0 and verdict["needed"] == Rule().min_effect
    assert verdict["reasons"][0].startswith("faster by 0.10% ± 0.00% on average over the kinds")


def noisy(gain: float, spread: float, count: int = 24) -> list[dict]:
    """``count`` kinds whose three runs change by gain, gain - spread and gain + spread."""
    ratios = [1 - gain, 1 - gain + spread, 1 - gain - spread]
    return [{"kind": str(index + 1), "size": "96x96", "best_s": 1.0, "candidate_s": 1 - gain, "best_runs": [1.0] * 3,
             "candidate_runs": ratios} for index in range(count)]


def test_a_gain_must_be_clearly_more_than_the_noise_measured_in_the_test():
    # Runs that spread by 1% give each kind an uncertainty of 0.58%, and the mean over 24 kinds one of 0.12%.
    verdict = speed(noisy(0.005, 0.01), Rule())
    assert verdict["uncertainty"] == pytest.approx(0.01 / 3 ** 0.5 / 24 ** 0.5, rel=0.01)
    assert verdict["faster"] and verdict["needed"] == pytest.approx(look_z(RULE, 1) * verdict["uncertainty"], rel=0.01)
    assert verdict["kinds"][0]["uncertainty"] == pytest.approx(0.01 / 3 ** 0.5, rel=0.01)
    assert not speed(noisy(0.005, 0.03), Rule())["faster"]  # three times the spread: the bar is at 0.88%


def test_one_kind_that_is_much_slower_is_not_faster():
    verdict = speed(kinds((1.0, 0.5), (1.0, 0.5), (1.0, 1.12)), Rule())
    assert verdict["improvement"] > 0.3 and not verdict["faster"] and "kind 3" in verdict["reasons"][0]
    assert speed(kinds((1.0, 0.5), (1.0, 0.5), (1.0, 1.09)), Rule())["faster"]


def test_one_slow_run_of_a_noisy_kind_does_not_reject_a_change():
    rows = kinds(*[(1.0, 0.9)] * 5)
    # Kind 6 is 10.5% slower on the mean of its four runs, from one slow run: its noise explains that.
    rows.append({"kind": "6", "size": "64x64", "best_s": 1.0, "candidate_s": 1.105, "best_runs": [1.0] * 4,
                 "candidate_runs": [0.99, 1.0, 1.01, 1.42]})
    made = speed(rows, Rule())
    assert not any("slower" in reason for reason in made["reasons"])
    assert early_stop(rows, 0, Rule()) != "a kind is more than 10% slower"
    # The same change on every run is plain.
    rows[-1]["candidate_runs"] = [1.14, 1.15, 1.16, 1.15]
    assert any("kind 6 is more than 10% slower" in reason for reason in speed(rows, Rule())["reasons"])
    assert early_stop(rows, 0, Rule()) == "a kind is more than 10% slower"


def test_each_kind_counts_the_same_whatever_its_time():
    verdict = speed(kinds((10.0, 10.0), (0.1, 0.05)), Rule())
    assert verdict["improvement"] == pytest.approx(1 - 0.5 ** 0.5)


def test_a_gain_that_only_later_runs_of_a_prompt_have_does_not_count():
    cached = noisy(0.0, 0.01)
    for row in cached:  # the first run as fast as the best, the others half its time
        row["candidate_runs"] = [row["candidate_runs"][0], 0.5, 0.5]
    verdict = speed(cached, Rule())
    assert verdict["improvement"] > 0.3 and not verdict["faster"]
    assert verdict["reasons"] == [next(reason for reason in verdict["reasons"] if "earlier run" in reason)]
    assert speed(noisy(0.005, 0.01), Rule())["faster"]  # the runs of a steady gain spread on both sides
    for row in cached:  # a second pair of processes whose first run is slow again: each process starts over
        row |= {"best_runs": [1.0] * 6, "candidate_runs": row["candidate_runs"] * 2, "processes": [1] * 3 + [2] * 3}
    assert "earlier run" in " ".join(speed(cached, Rule())["reasons"])


def test_a_test_stops_when_the_kinds_that_are_left_cannot_bring_the_average_up():
    same = kinds(*[(1.0, 1.0)] * 22)
    assert early_stop(same[:21], 3, Rule()) is None  # 3 kinds at 2% each would still reach 0.25% on average
    assert "out of reach" in early_stop(same, 2, Rule())
    assert early_stop(kinds((1.0, 0.9), *[(1.0, 1.0)] * 21), 2, Rule()) is None  # a kind gained 10%, so more can
    # The noise of the kinds that ran raises the bar: 12 kinds at 0.5% with a spread of 3% cannot reach it.
    assert early_stop(noisy(0.005, 0.03, 12), 12, Rule()) is None
    assert "out of reach" in early_stop(noisy(0.0, 0.03, 20), 4, Rule())
    assert "slower" in early_stop(kinds((1.0, 0.5), (1.0, 1.12)), 22, Rule())


def test_each_look_needs_more_times_the_uncertainty_and_all_looks_keep_no_more_than_one_look_at_noise_z():
    tail = lambda z: 0.5 * math.erfc(z / 2 ** 0.5)
    shares = [tail(look_z(RULE, look)) / tail(RULE.noise_z) for look in range(1, 200)]
    assert shares[:3] == pytest.approx([1 / 2, 1 / 6, 1 / 12]) and sum(shares) == pytest.approx(1, abs=0.01)
    assert 2.7 < look_z(RULE, 1) < look_z(RULE, 2) < look_z(RULE, 3) < 3.3


def spread_kinds(spreads: list[float], seconds: list[float], gain: float = 0.0, runs: int = 4) -> list[dict]:
    """Kinds whose runs alternate around ``gain`` by ``spread``, and whose images take ``seconds`` in each arm."""
    return [{"kind": str(index + 1), "best_runs": [time] * runs,
             "candidate_runs": [time * (1 - gain + spread * (-1) ** run) for run in range(runs)]}
            for index, (spread, time) in enumerate(zip(spreads, seconds))]


def test_each_pair_of_processes_counts_the_same_and_their_difference_counts_as_noise():
    row = {"best_runs": [1.0] * 6, "candidate_runs": [0.99, 0.99, 0.97, 0.97, 0.97, 0.97],
           "processes": [1, 1, 2, 2, 2, 2]}
    assert change(row) == pytest.approx((np.log(0.99) + np.log(0.97)) / 2)
    assert variance(row) == 0  # no spread inside either pair
    assert spread([row]) == between(row) == pytest.approx(np.var([np.log(0.99), np.log(0.97)], ddof=1) / 2)
    alone = {"best_runs": [1.0] * 4, "candidate_runs": [0.98, 0.99, 0.98, 0.99]}
    assert between(alone) == variance(alone) and change(alone) == pytest.approx(np.mean(np.log([0.98, 0.99])))


def test_a_fresh_pair_of_processes_times_most_the_kinds_that_are_noisy_and_cheap():
    rows = spread_kinds([0.02, 0.02, 0.002], [0.05, 0.4, 2.4])
    runs = plan(rows, 30.0)
    assert runs[0] > runs[1] >= 2 and runs[2] == 0
    assert sum(count * 2 * row["best_runs"][0] for count, row in zip(runs, rows)) <= 30.0
    rows[0]["warm_s"] = 31.0  # a kind whose warm-up costs more than the time left is not timed
    assert plan(rows, 30.0)[0] == 0
    assert plan(spread_kinds([0.0, 0.0], [1.0, 1.0]), 100.0) == [0, 0]  # no spread: more runs cut nothing


def test_a_look_keeps_a_clear_gain_drops_a_gain_out_of_reach_and_times_more_in_between():
    seconds = [0.05] * 12 + [0.4] * 12
    clear, nothing = spread_kinds([0.01] * 24, seconds, 0.01), spread_kinds([0.01] * 24, seconds, 0.0)
    assert judge(clear, 1, 240, RULE)["outcome"] == "kept"
    assert judge(nothing, 1, 240, RULE)["outcome"] == "out of reach"
    close = judge(spread_kinds([0.01] * 24, seconds, 0.0025), 1, 240, RULE)
    assert close["outcome"] == "undecided" and close["timings"] == 96
    assert close["improvement"] < close["needed"] and close["runs"][0] > close["runs"][-1] >= 0
    # At the last look, or with no time left, nothing more is timed.
    assert judge(spread_kinds([0.01] * 24, seconds, 0.0025), RULE.looks, 240, RULE)["outcome"] == "out of reach"
    assert judge(spread_kinds([0.01] * 24, seconds, 0.0025), 1, 0.0, RULE)["outcome"] == "out of reach"


def test_the_early_stop_allows_for_the_extra_timing_of_the_test():
    # 4 kinds that gain 2% each would bring 20 kinds at -0.1% to 0.25%: one look at 4 timings does not keep that,
    # and a second pair of processes that times the cheap kinds more can.
    rows = spread_kinds([0.01] * 20, [0.05] * 20, -0.001)
    assert early_stop(rows, 4, Rule(extra_seconds=0)) is not None
    assert early_stop(rows, 4, RULE) is None


def test_the_runs_of_earlier_tests_pool_as_pairs_of_processes_of_their_own():
    own = [{"kind": "1", "best_s": 1.0, "candidate_s": 0.99, "best_runs": [1.0, 1.0], "candidate_runs": [0.99, 0.99]}]
    earlier = [{"test": "t1", "kinds": [{"kind": "1", "best_runs": [1.0] * 4, "candidate_runs": [0.97] * 4,
                                         "processes": [1, 1, 2, 2]},
                                        {"kind": "2", "best_runs": [1.0], "candidate_runs": [0.5], "processes": [1]}]}]
    (row,) = pool(own, earlier)
    assert row["processes"] == ["1", "1", "t1/1", "t1/1", "t1/2", "t1/2"]
    assert change(row) == pytest.approx((np.log(0.99) + 2 * np.log(0.97)) / 3)  # each pair counts the same
    assert row["candidate_s"] == pytest.approx(0.99 ** (1 / 3) * 0.97 ** (2 / 3)) and own[0]["best_runs"] == [1.0, 1.0]
    assert pool(own, []) is own


def test_a_practice_case_is_timed_without_its_first_run():
    assert timed([3.0, 1.0, 2.0]) == 1.5 and timed([2.0]) == 2.0  # the first run of several warms the shape


STOP = {"limits": asdict(LIMITS), "rule": asdict(RULE)}


def decision(store, tmp_path, candidate, **fields) -> dict:
    arms = {"best": str(starting_code("fake")), "candidate": str(candidate)}
    run_job(base_job(store, mode="evaluate", arms=arms, out="attempt", **fields), tmp_path)
    return decide(json.loads(store.get("attempt/result.json")), LIMITS, RULE)


def shows_no_hidden_case(made: dict) -> bool:
    text = json.dumps(made)
    return not any(case.id in text or case.prompt in text for case in HIDDEN)


def test_a_correct_and_faster_candidate_is_kept(store, tmp_path):
    made = decision(store, tmp_path, edited(tmp_path, "fast", *FAST))
    assert made["verdict"] == "kept" and made["reasons"] == []
    assert made["speed"]["improvement"] > 0.3 and [row["kind"] for row in made["speed"]["kinds"]] == ["1", "2", "3"]
    assert all(row["pass"] for row in made["practice"]) and shows_no_hidden_case(made)


def test_a_candidate_that_needs_much_more_gpu_memory_is_rejected(store, tmp_path):
    arms = {"best": str(starting_code("fake")), "candidate": str(edited(tmp_path, "fast", *FAST))}
    run_job(base_job(store, mode="evaluate", arms=arms, out="attempt"), tmp_path)
    result = json.loads(store.get("attempt/result.json"))
    for arm, peaks in (("best", (20, 24)), ("candidate", (20, 71))):  # the last image is the largest
        for run in result["arms"][arm]["runs"]:
            run["peak_memory_bytes"] = peaks[run is result["arms"][arm]["runs"][-1]] * 2**30
    made = decide(result, LIMITS, RULE)
    assert made["verdict"] == "rejected" and made["speed"]["faster"]
    assert made["reasons"] == ["the peak GPU memory is 71.0 GiB, more than 1.25 times the 24.0 GiB of the best"]
    assert shows_no_hidden_case(made)
    result["arms"]["candidate"]["runs"][-1]["peak_memory_bytes"] = 30 * 2**30
    assert decide(result, LIMITS, RULE)["verdict"] == "kept"


def test_the_answer_of_the_quick_stage_shows_the_memory_of_both_arms(store, tmp_path):
    arms = {"best": str(starting_code("fake")), "candidate": str(edited(tmp_path, "fast", *FAST))}
    run_job(base_job(store, mode="evaluate", arms=arms, out="attempt", groups=["practice"]), tmp_path)
    result = json.loads(store.get("attempt/result.json"))
    table = lambda: Campaign.practice_table(SimpleNamespace(limits=LIMITS, rule=RULE, output="image"), result, "")
    assert "memory" not in table()
    for arm, gib in (("best", 24), ("candidate", 71)):
        result["arms"][arm]["runs"][0]["peak_memory_bytes"] = gib * 2**30
    assert "best 24.0 GiB, yours 71.0 GiB. Allowed over all kinds: 1.25 times the best." in table()


def test_a_target_that_reports_no_memory_passes_the_memory_rule():
    assert memory([{"peak_memory_bytes": 0}], [{"peak_memory_bytes": 0}], RULE)["ok"]
    assert memory([{}], [{}], RULE) == {"best_bytes": 0, "candidate_bytes": 0, "ok": True}


def test_a_candidate_that_is_slower_on_one_kind_is_rejected(store, tmp_path):
    made = decision(store, tmp_path, edited(tmp_path, "slow", *FAST_BUT_ONE_KIND_SLOW))
    assert made["verdict"] == "rejected" and made["correct"] == {"practice": True, "hidden": True}
    assert made["speed"]["slowest_kind"] == "2" and any("kind 2" in reason for reason in made["reasons"])


def test_a_lossy_candidate_is_rejected_without_detail_on_hidden_cases(store, tmp_path):
    made = decision(store, tmp_path, edited(tmp_path, "steps", *FEWER_STEPS))
    assert made["verdict"] == "rejected" and made["correct"] == {"practice": False, "hidden": False}
    assert not any(row["pass"] for row in made["practice"]) and shows_no_hidden_case(made)


def test_an_unchanged_candidate_is_rejected_as_not_faster(store, tmp_path):
    made = decision(store, tmp_path, starting_code("fake"))
    assert made["verdict"] == "rejected" and made["correct"] == {"practice": True, "hidden": True}
    assert made["speed"]["improvement"] == pytest.approx(0) and len(made["reasons"]) == 1
    assert made["reasons"][0].startswith("faster by 0.00% ± 0.00% on average over the kinds, and a kept change needs")


def test_a_crash_is_rejected_with_its_error(store, tmp_path):
    broken = edited(tmp_path, "broken", "STEPS = 8", "STEPS = 8\nraise RuntimeError('broken on purpose')")
    made = decision(store, tmp_path, broken)
    assert made["verdict"] == "rejected" and "broken on purpose" in made["candidate_error"]


def test_short_warmups_count_as_warmup_and_give_no_practice_rows(store, tmp_path):
    made = decision(store, tmp_path, edited(tmp_path, "fast", *FAST), short_warmup=["best", "candidate"])
    load = json.loads(store.get("attempt/result.json"))["arms"]["candidate"]["load_seconds"]
    assert made["practice"] == [] and made["correct"]["hidden"] and made["load_warmup"]["seconds"] > load


def test_a_test_that_stopped_early_is_rejected_with_the_reason(store, tmp_path):
    made = decision(store, tmp_path, edited(tmp_path, "steps", *FEWER_STEPS), stop=STOP)
    assert made["verdict"] == "rejected" and made["correct"]["hidden"] is False and shows_no_hidden_case(made)
    assert "the test stopped after 1 of 3 kinds: an output differs from its original" in made["reasons"]
    assert len(made["speed"]["kinds"]) == 1


def test_a_test_that_stopped_after_the_quick_stage_says_so(store, tmp_path):
    made = decision(store, tmp_path, edited(tmp_path, "steps", *FEWER_STEPS), stop=STOP, quick=["1"])
    assert made["verdict"] == "rejected" and not made["practice"][0]["pass"]
    assert "the test stopped after the quick stage: an output differs from its original" in made["reasons"]


STEPS = Limits(0.01, 0.5, StepLimits(error=0.01, bias=0.5, backstop_mean=1.0, backstop_worst=5.0))
NEAR, FAR = {"mean": 0.0, "worst": 0.0}, {"mean": 0.3, "worst": 2.0}


def stepped(*cases: tuple[str, str, dict, dict | None]) -> dict:
    """A result with the single-step checks of the candidate. Each case is (id, group, diff of its image, its check)."""
    arm = lambda seconds, diffs: {"status": "ok", "load_seconds": 1.0, "runs": [
        {"case": case, "seconds": seconds, "diff": diff} for (case, *_), diff in zip(cases, diffs)]}
    result = {"cases": [{"id": case, "group": group, "kind": str(index), "width": 8, "height": 8}
                        for index, (case, group, _, _) in enumerate(cases)],
              "arms": {"best": arm(1.0, [NEAR] * len(cases)), "candidate": arm(0.5, [diff for _, _, diff, _ in cases])}}
    result["arms"]["candidate"]["checks"] = {"seed": 1, "cases": [check | {"case": case}
                                                                  for case, _, _, check in cases if check]}
    return result


def check(error: float = 0.001, bias: float = 0.1, decode: dict = NEAR, **more) -> dict:
    return {"steps": 8, "step": {"error": error, "error_step": 3, "bias": bias, "bias_step": 1, "steps": []},
            "decode": decode} | more


def test_rule_b_passes_an_image_outside_the_tight_limits_when_its_single_steps_pass():
    result = stepped(("p1", "practice", FAR, check()), ("h1", "hidden", NEAR, None), ("h2", "hidden", FAR, check()))
    made = decide(result, STEPS, RULE)
    assert made["verdict"] == "kept" and made["correct"] == {"practice": True, "hidden": True}
    assert made["rules"] == {"practice": {"A": 0, "B": 1, "failed": 0}, "hidden": {"A": 1, "B": 1, "failed": 0}}
    row, = made["practice"]
    assert row["rule"] == "B" and row["checks"] == {"failed": [], "step_error": 0.001, "step": 3, "bias": 0.1,
                                                    "decode": NEAR}
    assert shows_no_hidden_case(made) and "h2" not in json.dumps(made)
    # Without step limits, the same result is judged by rule A alone, as for a target that has none.
    plain = decide(result, LIMITS, RULE)
    assert plain["correct"] == {"practice": False, "hidden": False} and "rules" not in plain
    assert "rule" not in plain["practice"][0] and "an output of a hidden case differs from its original" in plain["reasons"]


@pytest.mark.parametrize("bad, part", [
    (check(error=0.05), "step"), (check(bias=0.9), "bias"), (check(decode=FAR), "decode"),
    (check(loop=FAR | {"same": False}), "loop"), (check(arm_steps=7), "steps"), (check(error="x") | {"error": "boom"},
                                                                                 "unchecked"), (None, "unchecked"),
    ({"steps": 12, "arm_steps": 11, "error": "IndexError: index 11 is out of bounds"}, "steps")])
def test_rule_b_fails_a_case_on_any_part_of_it(bad, part):
    made = decide(stepped(("p1", "practice", FAR, bad), ("h1", "hidden", NEAR, None)), STEPS, RULE)
    assert made["correct"] == {"practice": False, "hidden": True} and made["practice"][0]["checks"]["failed"] == [part]
    assert "an output of a practice case differs from its original, and its single steps do not pass the checks" \
        in made["reasons"]


def test_the_backstop_fails_an_image_far_from_its_original_and_hidden_cases_show_pass_or_fail_only():
    result = stepped(("p1", "practice", NEAR, None), ("h1", "hidden", {"mean": 3.0, "worst": 30.0}, check()))
    made = decide(result, STEPS, RULE)
    assert made["correct"] == {"practice": True, "hidden": False} and made["practice"][0]["rule"] == "A"
    assert "checks" not in made["practice"][0] and made["rules"]["hidden"] == {"A": 0, "B": 0, "failed": 1}
    assert "backstop" not in json.dumps(made) and "h1" not in json.dumps(made)
    assert [row["rule"] for row in hidden_report(result, STEPS)] == [None]


def test_the_error_of_a_check_after_a_hidden_case_is_not_shown():
    made = decide(stepped(("p1", "practice", FAR, check() | {"error": "secret", "late": True})), STEPS, RULE)
    assert "secret" not in json.dumps(made)
    made = decide(stepped(("p1", "practice", FAR, check() | {"error": "my bug"})), STEPS, RULE)
    assert made["practice"][0]["checks"]["error"] == "my bug"


def test_the_table_of_kinds_shows_the_change_that_the_verdict_counts():
    row = {"kind": "1", "size": "96x96", "best_s": 1.0, "candidate_s": 0.97 ** 0.75 * 0.99 ** 0.25,
           "best_runs": [1.0] * 4, "candidate_runs": [0.99, 0.97, 0.97, 0.97], "processes": [1, 2, 2, 2]}
    table = kind_table(speed([row], RULE)["kinds"])
    assert f"{1 - (0.99 * 0.97) ** 0.5:.1%}" in table.splitlines()[1]  # each pair of processes counts the same


def test_the_size_column_of_the_table_of_kinds_fits_a_long_label():
    rows = [{"kind": "1", "size": size, "best_s": 1.0, "candidate_s": 0.9} for size in ("8x8", "16x2048x512x8")]
    lines = kind_table(rows).splitlines()
    assert len({len(line) for line in lines}) == 1 and lines[2].startswith("1     16x2048x512x8  ")


def one_arm(gain: float, spread: float, count: int = 3, runs: int = 3) -> list[dict]:
    """``count`` kinds whose candidate runs change by gain, gain - spread and gain + spread against stored runs of the
    best, timed earlier in a process of their own."""
    rows = noisy(gain, spread, count)
    return [row | {"best_runs": [1.0] * runs, "best_processes": [1] * runs} for row in rows]


def test_in_one_arm_the_candidate_is_set_against_the_mean_of_the_stored_runs_of_the_best():
    row = {"kind": "1", "best_runs": [1.0, 1.02, 0.96, 0.98], "best_processes": [1, 1, 2, 2],
           "candidate_runs": [0.97, 0.97]}
    base = (np.mean(np.log([1.0, 1.02])) + np.mean(np.log([0.96, 0.98]))) / 2  # each process counts the same
    assert change(row) == pytest.approx(np.log(0.97) - base)
    inside = (np.var(np.log([1.0, 1.02]), ddof=1) / 2 + np.var(np.log([0.96, 0.98]), ddof=1) / 2) / 4
    assert variance(row) == pytest.approx(inside)  # the candidate's runs do not spread
    means = [np.mean(np.log([1.0, 1.02])), np.mean(np.log([0.96, 0.98]))]
    assert between(row) == pytest.approx(np.var(means, ddof=1) / 2)


def test_in_one_arm_the_drift_allowance_adds_to_the_uncertainty_of_the_gain():
    steady = one_arm(0.01, 0.0)
    made = speed(steady, RULE)
    assert made["uncertainty"] == pytest.approx(1 - np.exp(-RULE.drift))
    assert made["needed"] == pytest.approx(1 - np.exp(-look_z(RULE, 1) * RULE.drift)) and made["faster"] is False
    assert speed(one_arm(0.015, 0.0), RULE)["faster"]
    assert speed(kinds((1.0, 0.99), (1.0, 0.99), (1.0, 0.99)), RULE)["faster"]  # two arms have no allowance
    assert judge(steady, 1, 0.0, RULE)["needed"] == pytest.approx(made["needed"])
    assert early_stop(one_arm(0.0, 0.0), 1, RULE) is not None


def test_in_one_arm_unchanged_code_is_kept_rarely_though_the_machine_drifts():
    """Unchanged code, three kinds of three runs that spread by 0.5%, and a drift of the machine as large as the
    allowance between the stored runs of the best and the test. Without the allowance it would be kept 1 time in 10."""
    rng, rule = np.random.default_rng(1), Rule()

    def kept(rule: Rule) -> float:
        made = 0
        for _ in range(600):
            shift = rng.normal(0, Rule().drift)
            rows = [{"kind": str(kind), "best_s": 1.0, "candidate_s": 1.0, "best_processes": [1] * 3,
                     "best_runs": list(np.exp(rng.normal(0, 0.005, 3))),
                     "candidate_runs": list(np.exp(shift + rng.normal(0, 0.005, 3)))} for kind in range(3)]
            made += speed(rows, rule)["faster"]
        return made / 600

    assert kept(rule) < 0.01 and kept(Rule(drift=0.0)) > 0.05


def test_in_one_arm_a_first_run_that_the_best_also_has_is_no_gain_from_a_repeat():
    rows = one_arm(0.0, 0.0, 24)
    for row in rows:  # both versions are slow on their first run after a warm-up
        row |= {"best_runs": [1.1, 1.0, 1.0], "candidate_runs": [1.1 * 0.95, 0.95, 0.95]}
    assert not any("earlier run" in reason for reason in speed(rows, RULE)["reasons"])
    for row in rows:
        row["best_runs"] = [1.0, 1.0, 1.0]
    assert any("earlier run" in reason for reason in speed(rows, RULE)["reasons"])


def test_in_one_arm_earlier_tests_pool_their_candidate_runs_and_not_the_stored_runs_of_the_best():
    own = one_arm(0.01, 0.0, 1)
    earlier = [{"test": "t1", "kinds": [{"kind": "1", "best_runs": [1.0] * 3, "best_processes": [1] * 3,
                                         "candidate_runs": [0.97] * 3, "processes": [1] * 3}]}]
    (row,) = pool(own, earlier)
    assert row["best_runs"] == [1.0] * 3 and len(row["candidate_runs"]) == 6
    assert change(row) == pytest.approx((np.log(0.99) + np.log(0.97)) / 2)
