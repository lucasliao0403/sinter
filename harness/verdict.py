"""The verdict on a candidate, computed from the raw result of an evaluation.

The outputs of a case are correct by one of two rules:

  A  every output of the case is within the tight limits of its original;
  B  the single-step checks of the case pass (``harness.checks.rule_b``): only for a target with step limits.

The time of a kind is the time of one request of that kind: one call, which makes all the outputs of the call. The
gain is the mean over the kinds of the log of the ratio of the times of the best and the candidate, each kind
weighted by its share of the workload ("share" of a row, ``harness.workload``): a weighted geometric mean of the
ratios. Rows with no share count the same.

A decision holds nothing about a single hidden output, so the agent may see all of it.
"""

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Required, TypedDict

import numpy as np

from harness.cases import label
from harness.checks import rule_b
from harness.compare import Limits, within


@dataclass(frozen=True)
class Rule:
    # The time per request, averaged over the kinds by their shares, must go down by more than noise_z times its uncertainty, measured
    # from the runs of the test, and by at least min_effect.
    noise_z: float = 2.5
    min_effect: float = 0.002
    worst_kind: float = 0.10  # no kind may be slower by more than this
    load_warmup_cap_s: float = 900.0  # load plus practice cases, so that work cannot move out of the timed part
    # For a test that stops early: a kind that has not run yet is assumed to gain at most reach_factor times the
    # best gain of a kind so far, and at least reach_floor.
    reach_floor: float = 0.02
    reach_factor: float = 1.5
    # The peak GPU memory may go up by at most this, so that in two arms the best and a candidate still fit on one GPU.
    more_memory: float = 0.25
    # A test looks at its gain up to `looks` times. While the gain is neither kept nor out of reach, the test loads
    # the candidate again (with the best in two arms), in fresh processes, and times the hidden prompts there before
    # its next look, for at most extra_seconds in all with the load. The gain is out of reach when, if the true gain
    # were the one measured so far, the timings that the seconds left allow would reach the bar of the last look
    # less than reach_chance of the time.
    looks: int = 2
    extra_seconds: float = 240.0
    reach_chance: float = 0.1
    # A test in one arm compares the candidate's runs with runs of the best timed earlier, in processes of their own,
    # so a drift of the machine between the two timings does not cancel. The uncertainty of its mean gain gets this
    # allowance for a drift of the mean time, in quadrature. One process of the starting code of FLUX 3 Image Klein on
    # an AWS L40S drifted from its first 5 minutes by 0.2 to 0.4% typically, and by up to 0.78%, over 30 minutes.
    drift: float = 0.004


# How a test in one arm timed the best: "one_arm" of its decision (``one_arm``). A test in two arms has none.
STORED = "stored"  # against the stored times of the best (``stored_times``)
ALTERNATED = "alternated"  # one arm at a time, in turns (``harness.evaluation.alternated``)


class KindRow(TypedDict, total=False):
    """The runs of one hidden kind, as the verdict counts them. A row is a plain dict, as records store it.

    kind, size                 the kind and the parameters of its cases (``size_of``)
    best_s, candidate_s        the geometric means of the runs of each arm
    best_runs, candidate_runs  the seconds of each run, in the order of the runs
    processes                  the pair of processes of each candidate run; one pair without it
    best_processes             in one arm, the process of each stored run of the best (``stored``)
    share                      the share of the kind in the workload (``weights``); 1 without it
    pair_s, warm_s             what one more timing of the kind costs, and its warm-up (``plan``)
    """

    kind: Required[str]
    best_runs: Required[list[float]]
    candidate_runs: Required[list[float]]
    size: str
    best_s: float
    candidate_s: float
    processes: list
    best_processes: list
    share: float
    pair_s: float
    warm_s: float


class SpeedRow(KindRow, total=False):
    """A row of ``speed``: the change of the kind as the verdict counts it ("faster"), and its uncertainty."""

    faster: float
    uncertainty: float


class HiddenRow(KindRow, total=False):
    """A row of ``hidden_report``, for a person: whether the hidden outputs of the kind are correct ("same"), their
    largest "worst" difference, and with step limits the rule that passed the last of them ("rule")."""

    same: bool
    worst: float
    rule: str | None


def geomean(values: list[float], weights: np.ndarray | None = None) -> float:
    """The geometric mean of ``values``; with ``weights``, which sum to 1, the weighted one."""
    logs = np.log(values)
    return float(np.exp(np.mean(logs) if weights is None else np.dot(weights, logs)))


def stored(row: KindRow) -> bool:
    """Whether the best's runs of a kind were timed apart from the candidate's, earlier and in processes of their own
    ("best_processes" of the row): a test in one arm. Else each candidate run has a run of the best next to it."""
    return "best_processes" in row


def grouped(logs: np.ndarray, index: list) -> list[np.ndarray]:
    index = np.array(index or [1] * len(logs))
    return [logs[index == process] for process in dict.fromkeys(index.tolist())]


def best_parts(row: KindRow) -> list[np.ndarray]:
    """The logs of the stored runs of the best of one kind, by the process that ran them."""
    return grouped(np.log(np.array(row["best_runs"])), row["best_processes"])


def processes(row: KindRow) -> list[np.ndarray]:
    """The logs of the time ratios of the runs of one kind, by the pair of processes that ran them ("processes" of the
    row, one number per run; one pair without it): each candidate run against the best run next to it, or in one arm
    against the mean of the stored runs of the best, each of their processes counting the same."""
    candidate = np.log(np.array(row["candidate_runs"]))
    if stored(row):
        logs = candidate - np.mean([part.mean() for part in best_parts(row)])
    else:
        logs = candidate - np.log(np.array(row["best_runs"]))
    return grouped(logs, row.get("processes"))


def change(row: KindRow) -> float:
    """The log of the time ratio of one kind: the mean over its pairs of processes of the mean of their runs. Each pair
    counts the same, however many runs it made: a process can be faster or slower on a kind for as long as it runs."""
    return float(np.mean([logs.mean() for logs in processes(row)]))


def inside(parts: list[np.ndarray]) -> float:
    """The variance of the mean of the means of ``parts`` from the spread of the runs inside each. A part with one run
    shows no spread: 0."""
    return float(sum(np.var(logs, ddof=1) / len(logs) for logs in parts if len(logs) > 1) / len(parts) ** 2)


def across(parts: list[np.ndarray]) -> float:
    """The variance of the mean of the means of ``parts`` from the spread between them; with one part, ``inside``."""
    if len(parts) < 2:
        return inside(parts)
    return float(np.var([logs.mean() for logs in parts], ddof=1) / len(parts))


def variance(row: KindRow) -> float:
    """The variance of ``change`` from the spread of the runs inside each pair of processes, and in one arm inside
    each process of the stored runs of the best."""
    return inside(processes(row)) + (inside(best_parts(row)) if stored(row) else 0.0)


def between(row: KindRow) -> float:
    """The variance of ``change`` from the spread between its pairs of processes, and in one arm between the
    processes of the stored runs of the best; with one of each, ``variance``."""
    return across(processes(row)) + (across(best_parts(row)) if stored(row) else 0.0)


def allowance(kinds: list[KindRow], rule: Rule) -> float:
    """The variance that a drift of the machine adds to the mean change when the times of the best are stored."""
    return rule.drift ** 2 if any(stored(row) for row in kinds) else 0.0


def weights(kinds: list[KindRow], left: float = 0.0) -> np.ndarray:
    """The weight of each kind in the mean: its "share", or 1 for a row with none, over the sum of the weights with
    ``left``, the weight of the kinds that have not run yet."""
    raw = np.array([float(row.get("share", 1.0)) for row in kinds])
    return raw / (raw.sum() + left)


def with_shares(kinds: list[KindRow], shares: dict[str, float] | None) -> list[KindRow]:
    """``kinds`` with the "share" of each kind from ``shares``, the shares of the workload of a job; unchanged when it
    has none, so that each kind counts the same."""
    return [row | {"share": shares[row["kind"]]} for row in kinds] if shares else kinds


def spread(kinds: list[KindRow], left: float = 0.0) -> float:
    """The variance of the weighted mean change (see ``weights``): from the runs inside each pair of processes, or
    from the differences between the pairs when they differ more, as they do when a process is faster or slower on a
    kind for as long as it runs. Inside one pair of processes, more runs do not make such a difference smaller."""
    squares = weights(kinds, left) ** 2
    return max(float(np.dot(squares, [variance(row) for row in kinds])),
               float(np.dot(squares, [between(row) for row in kinds])))


def mean_change(kinds: list[KindRow], left: float = 0.0) -> float:
    """The weighted mean of the log of the time ratio over the kinds."""
    return float(np.dot(weights(kinds, left), [change(row) for row in kinds]))


def pool(kinds: list[KindRow], earlier: list[dict]) -> list[KindRow]:
    """``kinds`` with the runs of earlier tests of the same files against the same best added to the kind of the same
    name. Each pair of processes of an earlier test is a pair of its own. ``earlier`` holds "test", the id of each
    earlier test, and "kinds", its own rows. In one arm the earlier tests compared with the same stored runs of the
    best, so only their candidate runs are added."""
    if not earlier:
        return kinds
    made = []
    for row in kinds:
        row = dict(row)
        own = [str(process) for process in row.get("processes") or [1] * len(row["candidate_runs"])]
        best, candidate = list(row["best_runs"]), list(row["candidate_runs"])
        for test in earlier:
            for other in (other for other in test["kinds"] if other["kind"] == row["kind"]):
                best += [] if stored(row) else other["best_runs"]
                candidate += other["candidate_runs"]
                pairs = other.get("processes") or [1] * len(other["candidate_runs"])
                own += [f"{test['test']}/{process}" for process in pairs]
        row |= {"best_runs": best, "candidate_runs": candidate, "processes": own}
        if "best_s" in row:  # the geometric means, as in hidden_report
            row["best_s"], row["candidate_s"] = geomean(row["best_runs"]), geomean(row["candidate_runs"])
        made.append(row)
    return made


def look_z(rule: Rule, look: int) -> float:
    """How many times its uncertainty the gain must be at the look-th look at it. Look j keeps unchanged code by
    chance at most 1 / (j (j + 1)) as often as one look at noise_z does. These shares add up to 1 over any number of
    looks, so all the looks together keep unchanged code no more often than one look at noise_z."""
    normal = NormalDist()
    return normal.inv_cdf(1 - normal.cdf(-rule.noise_z) / (look * (look + 1)))


def freedom(kinds: list[KindRow], left: float = 0.0) -> float:
    """The degrees of freedom of ``spread`` (Welch and Satterthwaite), for kinds whose runs spread alike: the variance
    of the weighted mean is a sum of estimated variances, each from the runs of one pair of processes less one, or
    from the pairs of a kind less one when the spread between the pairs is the larger; in one arm the stored runs of
    the best add theirs alike. It counts on the weights and the runs alone, since a plug-in of the estimated variances
    is itself as noisy as they are, so it leaves out the drift allowance, which has no spread of its own."""
    squares, parts = weights(kinds, left) ** 2, []
    within = float(np.dot(squares, [variance(row) for row in kinds]))
    for square, row in zip(squares, kinds):
        for pairs in [processes(row)] + ([best_parts(row)] if stored(row) else []):
            if within >= float(np.dot(squares, [between(other) for other in kinds])) or len(pairs) < 2:
                parts += [(square / len(logs) / len(pairs) ** 2, len(logs) - 1) for logs in pairs if len(logs) > 1]
            else:
                parts.append((square / len(pairs), len(pairs) - 1))
    total, spread_of_total = sum(part for part, _ in parts), sum(part ** 2 / free for part, free in parts)
    return total ** 2 / spread_of_total if spread_of_total else math.inf


def t_quantile(chance: float, free: float) -> float:
    """The quantile of Student's t distribution with ``free`` degrees of freedom: the x that it stays under with
    ``chance``, above 1/2. The normal quantile for infinite ``free``."""
    if math.isinf(free):
        return NormalDist().inv_cdf(chance)

    def above(x: float) -> float:  # the chance of a value above x > 0: half the regularized incomplete beta function
        a, b, at = free / 2, 0.5, free / (free + x * x)
        front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(at) + b * math.log1p(-at))
        c, d = 1.0, 1 - (a + b) * at / (a + 1)  # the continued fraction, by the method of Lentz
        d = 1 / d
        made = d
        for m in range(1, 300):
            for number in (m * (b - m) * at / ((a + 2 * m - 1) * (a + 2 * m)),
                           -(a + m) * (a + b + m) * at / ((a + 2 * m) * (a + 2 * m + 1))):
                d, c = 1 / (1 + number * d), 1 + number / c
                made *= d * c
            if abs(d * c - 1) < 1e-12:
                break
        return front * made / a / 2

    low, high = 0.0, 1.0
    while above(high) > 1 - chance:
        low, high = high, high * 2
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if above(middle) > 1 - chance else (low, middle)
    return (low + high) / 2


def scale(kinds: list[KindRow], rule: Rule, look: int) -> float:
    """How much more than ``look_z`` the gain must be when the shares of the kinds leave the spread fewer degrees of
    freedom than equal shares would (``freedom``): the quantile of the t distribution at the chance of the look, with
    the degrees of freedom of the shares, over the one with equal shares. With a few runs of each kind, a mean with most
    of its weight on one kind has an uncertainty that is itself uncertain; this keeps its chance to keep unchanged code
    that of equal shares. Never below 1, and 1 with equal shares."""
    shared, equal = freedom(kinds), freedom([{k: v for k, v in row.items() if k != "share"} for row in kinds])
    if shared >= equal:
        return 1.0
    chance = NormalDist().cdf(look_z(rule, look))
    return t_quantile(chance, shared) / t_quantile(chance, equal)


def needed(variance: float, rule: Rule, look: int = 1, times: float = 1.0) -> tuple[float, float]:
    """The uncertainty of the mean change whose variance is ``variance``, as a fraction of the time, and the gain that
    a kept change needs at its look-th look, with ``look_z`` multiplied by ``times`` (``scale``)."""
    uncertainty = float(np.sqrt(variance))
    bar = 1 - np.exp(-look_z(rule, look) * times * uncertainty)
    return float(1 - np.exp(-uncertainty)), float(max(rule.min_effect, bar))


def pair_seconds(row: KindRow) -> float:
    """What one more timing of a kind in the arms of the test costs: measured by the test in "pair_s", or the times
    of its outputs."""
    return row.get("pair_s") or float(np.mean(row["candidate_runs"]) + (0.0 if stored(row) else
                                                                        np.mean(row["best_runs"])))


def run_spread(row: KindRow) -> float:
    """The standard deviation of one run of a kind inside a pair of processes."""
    parts = processes(row)
    free = sum(len(logs) - 1 for logs in parts)
    return float(np.sqrt(sum(np.sum((logs - logs.mean()) ** 2) for logs in parts) / free)) if free else 0.0


def plan(kinds: list[KindRow], seconds: float) -> list[int]:
    """How many times a fresh pair of processes times each kind within ``seconds``, where the runs cut the uncertainty
    of the weighted mean most for their time: in proportion to w_k s_k / sqrt(c_k), with w_k the weight of kind k
    (``weights``), s_k the spread of its runs (``run_spread``) and c_k the cost of one run in both arms
    (``pair_seconds``). A kind that is timed pays its warm-up, "warm_s", and gets two runs at least, so that their
    spread shows."""
    weight = weights(kinds) * np.array([run_spread(row) / np.sqrt(pair_seconds(row)) for row in kinds])
    cost = np.array([pair_seconds(row) for row in kinds])
    warm = np.array([row.get("warm_s", 0.0) for row in kinds])

    def runs(scale: float) -> tuple[np.ndarray, float]:
        made = np.floor(scale * weight)
        made[made < 2] = 0
        return made, float(np.sum(made * cost) + np.sum(warm[made > 0]))

    low, high = 0.0, 1.0
    while runs(high)[1] <= seconds and high < 1e12:
        low, high = high, high * 2
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if runs(middle)[1] <= seconds else (low, middle)
    return [int(count) for count in runs(low)[0]]


def projected(kinds: list[KindRow], runs: list[int], left: float = 0.0) -> float:
    """The variance of the weighted mean change from the runs inside the pairs of processes, once a fresh pair has
    timed each kind ``runs`` times."""
    total = 0.0
    for row, count, weight in zip(kinds, runs, weights(kinds, left)):
        parts = processes(row)
        own = inside(parts) * len(parts) ** 2  # the sum over the pairs of the variance of their means
        fixed = inside(best_parts(row)) if stored(row) else 0.0  # the stored runs of the best stay as they are
        total += weight ** 2 * ((own + run_spread(row) ** 2 / count) / (len(parts) + 1) ** 2 + fixed if count
                                else variance(row))
    return total


def judge(kinds: list[KindRow], look: int, seconds: float, rule: Rule, last: int | None = None) -> dict:
    """The outcome of the look-th look at the gain: "kept", "out of reach", or "undecided" with "runs", how many times a
    fresh pair of processes is to time each kind within ``seconds`` before the next look. The last look is ``last``,
    look ``rule.looks`` by default."""
    last = last or rule.looks
    drift = allowance(kinds, rule)
    now = spread(kinds) + drift
    gain = -mean_change(kinds)
    uncertainty, bar = needed(now, rule, look, scale(kinds, rule, look))
    made = {"look": look, "timings": sum(len(row["candidate_runs"]) for row in kinds),
            "improvement": float(1 - np.exp(-gain)), "uncertainty": uncertainty, "needed": bar}
    if made["improvement"] >= bar:
        return made | {"outcome": "kept"}
    runs = plan(kinds, seconds) if look < last else [0] * len(kinds)
    then = projected(kinds, runs) + drift
    if not any(runs) or then >= now:
        return made | {"outcome": "out of reach"}
    # If the true gain were the one measured so far, the gain at the next look would spread around it by this much.
    around = np.sqrt(1 / then - 1 / now) * then
    target = max(-np.log(1 - rule.min_effect), look_z(rule, look + 1) * scale(kinds, rule, look + 1) * np.sqrt(then))
    if NormalDist().cdf((gain - target) / around) < rule.reach_chance:
        return made | {"outcome": "out of reach"}
    return made | {"outcome": "undecided", "runs": runs}


def plainly_slower(row: KindRow, rule: Rule) -> bool:
    """Whether a kind is slower than the rule allows by more than its noise explains: its change, less noise_z times
    its uncertainty, is still past the limit. One slow run of a noisy kind does not reject a change."""
    return float(1 - np.exp(change(row) - rule.noise_z * np.sqrt(variance(row)))) < -rule.worst_kind


def first_gains(parts: list[np.ndarray]) -> list[tuple[float, float]]:
    """For each part of more than one run: how much slower its first run is than the mean of the others, and the
    variance of that from the spread of its runs."""
    return [(logs[0] - np.mean(logs[1:]), np.var(logs, ddof=1) * len(logs) / (len(logs) - 1))
            for logs in parts if len(logs) > 1]


def repeat_gain(kinds: list[KindRow], rule: Rule) -> tuple[float, float]:
    """How much more the candidate gains on the later runs of a hidden case than on its first, on average over the
    kinds and their pairs of processes, and the most that noise explains: noise_z times the uncertainty, and at least
    min_effect. A gain that holds only from the second run of a process on comes from an earlier run of the same
    prompt, such as a cache of its results. In one arm, the first run of the candidate is set against the first run
    of the stored runs of the best in the same way."""
    differences, variances = [], []
    for row in kinds:
        own = first_gains(processes(row))
        base = first_gains(best_parts(row)) if stored(row) and own else []
        shift = float(np.mean([gain for gain, _ in base])) if base else 0.0
        differences += [gain - shift for gain, _ in own]
        variances += [part for _, part in own]
        if base:  # the shift is common to the parts of the kind
            variances.append(len(own) ** 2 * sum(part for _, part in base) / len(base) ** 2)
    if not differences:
        return 0.0, rule.min_effect
    uncertainty = float(np.sqrt(sum(variances))) / len(differences)
    return float(np.mean(differences)), max(rule.min_effect, rule.noise_z * uncertainty)


def speed(kinds: list[KindRow], rule: Rule, look: int = 1) -> dict:
    """``kinds`` has one row per kind of input: kind, size, best_s, candidate_s, best_runs and candidate_runs, and
    share. In two arms the runs of the best and the candidate are in pairs, in the order in which they ran; in one
    arm (``stored``) the best's runs are stored times, by process in ``best_processes``. Each kind counts by its share
    (``weights``). ``look`` is the look of the test at its gain that these runs make. Its "kinds" are new rows
    (``SpeedRow``)."""
    if not kinds:
        return {"kinds": [], "faster": False, "reasons": ["no timed output"]}
    kinds = [row | {"faster": float(1 - np.exp(change(row))), "uncertainty": float(1 - np.exp(-np.sqrt(variance(row))))}
             for row in kinds]
    # The weighted geometric mean of the times, so that a large request counts by its share and not by its time.
    share = weights(kinds)
    best, candidate = (geomean([row[key] for row in kinds], share) for key in ("best_s", "candidate_s"))
    improvement = float(1 - np.exp(mean_change(kinds)))
    times = scale(kinds, rule, look)
    uncertainty, bar = needed(spread(kinds) + allowance(kinds, rule), rule, look, times)
    slowest = min(kinds, key=lambda row: row["faster"])
    reasons = []
    if improvement < bar:
        reasons.append(f"faster by {improvement:.2%} ± {uncertainty:.2%} on average over the kinds, and a kept change "
                       f"needs {bar:.2%} at look {look}: {look_z(rule, look) * times:.2f} times the uncertainty, and at "
                       f"least {rule.min_effect:.1%}")
    repeat, explained = repeat_gain(kinds, rule)
    if repeat > explained:
        reasons.append(f"the later runs of a hidden prompt gain {repeat:.2%} more than its first run, more than the "
                       f"{explained:.2%} that noise explains: a gain from an earlier run of the same prompt does not count")
    for row in kinds:
        if plainly_slower(row, rule):
            reasons.append(f"kind {row['kind']} is more than {rule.worst_kind:.0%} slower: {row['faster']:.1%} ± "
                           f"{row['uncertainty']:.1%}")
    return {"kinds": kinds, "improvement": improvement, "uncertainty": uncertainty, "needed": bar, "look": look,
            "timings": [min(len(row["candidate_runs"]) for row in kinds),
                        max(len(row["candidate_runs"]) for row in kinds)],
            "slowest_kind": slowest["kind"],
            "slowest_change": slowest["faster"], "best_s": best, "candidate_s": candidate,
            "faster": not reasons, "reasons": reasons}


def measured(speed: dict) -> str:
    """The gain of ``speed`` with its uncertainty and the gain that a kept change needed."""
    if "needed" not in speed:
        return f"{speed['improvement']:.1%}"
    return f"{speed['improvement']:.2%} ± {speed['uncertainty']:.2%} (a kept change needed {speed['needed']:.2%})"


def arms(decision: dict) -> str:
    """How the verdict timed the two versions, in a few words."""
    return {STORED: "one arm, against stored times of the best",
            ALTERNATED: "one arm at a time, in turns"}.get(decision.get("one_arm"), "two arms")


def memory(best: list[dict], candidate: list[dict], rule: Rule) -> dict:
    """The largest peak GPU memory of an output in each arm, from the runs of the arms, and whether the candidate's
    is within the rule. A target that reports no memory always passes."""
    peak = lambda runs: max((run.get("peak_memory_bytes", 0) for run in runs), default=0)
    made = {"best_bytes": peak(best), "candidate_bytes": peak(candidate)}
    made["ok"] = not made["best_bytes"] or made["candidate_bytes"] <= (1 + rule.more_memory) * made["best_bytes"]
    return made


def timed(seconds: list[float]) -> float:
    """The time of a case from its runs in a row. The first run of more than one warms the shape and is left out."""
    return float(np.mean(seconds[1:] or seconds))


def early_stop(kinds: list[KindRow], left: float, rule: Rule, seconds: float | None = None,
               first: int = 1) -> str | None:
    """Why a candidate can no longer be faster by the rule, while kinds of weight ``left`` have not run (the sum of
    their shares, or their count when the rows have no share). None while it can.

    ``kinds`` has best_runs and candidate_runs of each kind that has run, in the order of the runs. The kinds that are
    left are assumed to add no uncertainty, and a fresh pair of processes to time the kinds that have run for
    ``seconds`` (the extra seconds of the rule by default) with no difference between the pairs, so the gain that this
    needs is never more than the rule needs at either look of the test, the first of which is look ``first``.
    """
    gains = [1 - np.exp(change(row)) for row in kinds]
    if plainly_slower(kinds[-1], rule):
        return f"a kind is more than {rule.worst_kind:.0%} slower"
    most = min(0.99, max(rule.reach_floor, rule.reach_factor * max(gains)))
    share = weights(kinds, left)
    logs = mean_change(kinds, left) + (1 - share.sum()) * np.log(1 - most)
    drift = allowance(kinds, rule)
    more = projected(kinds, plan(kinds, rule.extra_seconds if seconds is None else seconds), left) + drift
    bar = min(needed(spread(kinds, left) + drift, rule, first)[1],
              needed(more, rule, first + 1)[1] if rule.looks > 1 else 1.0)
    if 1 - np.exp(logs) < bar:
        return "the gain on average that a kept change needs is out of reach"
    return None


def outcomes(runs: list[dict], checked: list[dict], limits: Limits) -> dict[str, dict]:
    """For each case of ``runs``: "rule", the rule by which its outputs are correct ("A", "B" or None for neither),
    and "failed", the parts of rule B that it fails. ``checked`` holds the records of the single-step checks of the
    arm. Without step limits, only rule A can pass a case."""
    diffs, records = {}, {record["case"]: record for record in checked}
    for run in runs:
        diffs.setdefault(run["case"], []).append(run["diff"])
    made = {}
    for case, found in diffs.items():
        if all(within(diff, limits) for diff in found):
            made[case] = {"rule": "A", "failed": []}
        else:
            failed = rule_b(records.get(case), found, limits)
            made[case] = {"rule": None if failed else "B", "failed": failed}
    return made


def arm_outcomes(result: dict, limits: Limits, arm: str) -> dict[str, dict]:
    candidate = result["arms"][arm]
    return outcomes(candidate.get("runs", []), candidate.get("checks", {}).get("cases", []), limits)


def check_detail(record: dict | None, outcome: dict) -> dict:
    """What the agent sees of the single-step checks of a practice case."""
    if record is None:
        return {"failed": outcome["failed"]}
    detail = {"failed": outcome["failed"]}
    if "step" in record:
        detail |= {"step_error": record["step"]["error"], "step": record["step"]["error_step"],
                   "bias": record["step"]["bias"]}
    for name in ("decode", "loop"):
        if name in record:
            detail[name] = record[name]
    if "error" in record and not record.get("late"):  # a check after a hidden case could carry it into the error
        detail["error"] = record["error"]
    return detail


def kind_of(case: dict) -> str:
    return case.get("kind", "1")


def size_of(case: dict) -> str:
    """The parameters of a case of ``result["cases"]``, in a few characters."""
    return label({name: value for name, value in case.items() if name not in ("id", "group", "kind")})


def stored_times(result: dict) -> dict | None:
    """The stored times of the best that a test in one arm compared with (``times_of``), or None in two arms."""
    return result.get("job", {}).get("best_times")


def with_stored(rows: list[KindRow], times: dict | None) -> list[KindRow]:
    """``rows`` with the stored runs of the best of their kind from ``times``; unchanged without them."""
    return [row | times["kinds"][row["kind"]] for row in rows] if times else rows


def times_of(result: dict, limits: Limits, arm: str) -> dict:
    """The times of one arm of a result, to be stored as the times of the best for later tests in one arm: the runs
    of each hidden kind with their processes, the time of each practice case by kind (``timed``), the peak GPU
    memory, and the time of its load."""
    rows = hidden_report(result, limits, arm)
    return {"kinds": {row["kind"]: {"best_runs": row["candidate_runs"], "best_processes": row["processes"]}
                      for row in rows},
            "practice": {row["kind"]: row["candidate_seconds"] for row in practice_report(result, limits, arm)},
            "peak_memory_bytes": memory([], result["arms"][arm]["runs"], Rule())["candidate_bytes"],
            "load_seconds": result["arms"][arm].get("load_seconds")}


def practice_report(result: dict, limits: Limits, arm: str = "candidate") -> list[dict]:
    """One row per practice case, with full detail. The time of a case that ran more than once is ``timed``. With step
    limits, a row also has the rule that passed it and the single-step checks of a case outside the tight limits."""
    cases = {case["id"]: case for case in result["cases"]}
    judged = arm_outcomes(result, limits, arm)
    records = {record["case"]: record for record in result["arms"][arm].get("checks", {}).get("cases", [])}
    seconds = {name: {} for name in ("best", arm)}
    for name, by_case in seconds.items():
        for run in result["arms"].get(name, {}).get("runs", []):
            by_case.setdefault(run["case"], []).append(run["seconds"])
    rows: dict[str, dict] = {}
    for run in result["arms"][arm]["runs"]:
        case = cases[run["case"]]
        if case["group"] != "practice":
            continue
        row = rows.setdefault(run["case"], {"case": run["case"], "kind": kind_of(case), "size": size_of(case),
                                            "mean": 0.0, "worst": 0.0, "pass": True})
        best = seconds["best"].get(run["case"])
        best = best and timed(best) or (stored_times(result) or {}).get("practice", {}).get(kind_of(case))
        row |= {"mean": max(row["mean"], run["diff"]["mean"]), "worst": max(row["worst"], run["diff"]["worst"]),
                "pass": judged[run["case"]]["rule"] is not None, "best_seconds": best,
                "candidate_seconds": timed(seconds[arm][run["case"]])}
        if limits.steps:
            row["rule"] = judged[run["case"]]["rule"]
            if row["rule"] != "A":
                row["checks"] = check_detail(records.get(run["case"]), judged[run["case"]])
    return list(rows.values())


def hidden_report(result: dict, limits: Limits, arm: str = "candidate") -> list[HiddenRow]:
    """One row per kind for a person: whether the hidden output is correct, by which rule, and the times. Not for the
    agent. In one arm the runs of the best are its stored runs."""
    cases = {case["id"]: case for case in result["cases"]}
    judged = arm_outcomes(result, limits, arm)
    rows: dict[str, dict] = {}
    times = stored_times(result)
    best_runs = None if times or arm == "best" else result["arms"]["best"]["runs"]
    for best, candidate in paired(best_runs, result["arms"][arm]["runs"]):
        case = cases[candidate["case"]]
        if case["group"] != "hidden":
            continue
        row = rows.setdefault(kind_of(case), {"kind": kind_of(case), "size": size_of(case), "same": True, "worst": 0.0,
                                              "best_runs": [], "candidate_runs": [], "processes": []})
        row["same"] &= judged[candidate["case"]]["rule"] is not None
        if limits.steps:
            row["rule"] = judged[candidate["case"]]["rule"]
        row["worst"] = max(row["worst"], candidate["diff"]["worst"])
        row["best_runs"] += [best["seconds"]] if best else []
        row["candidate_runs"].append(candidate["seconds"])
        row["processes"].append(candidate.get("process", 1))
    rows = {kind: row for kind, row in zip(rows, with_stored(list(rows.values()), times))}
    for row in rows.values():  # the geometric means, so that candidate_s / best_s is the mean change of the runs
        row["best_s"], row["candidate_s"] = geomean(row["best_runs"] or row["candidate_runs"]), geomean(
            row["candidate_runs"])
    return with_shares(list(rows.values()), result.get("job", {}).get("shares"))


def paired(best: list[dict] | None, candidate: list[dict]) -> list[tuple[dict | None, dict]]:
    """The runs of the candidate, each with the run of the best next to it, or with None when there is none: in one
    arm, or for the times of the best itself."""
    return list(zip(best, candidate)) if best is not None else [(None, run) for run in candidate]


Part = tuple[dict, list[str]]  # fields of a decision and its reasons to reject the candidate


def correctness(result: dict, limits: Limits, rule: Rule, arm: str) -> Part:
    """Whether the outputs of the practice cases and of the hidden cases are all correct ("correct"), and with step
    limits how many cases each rule passed ("rules"), with nothing about a single case."""
    cases = {case["id"]: case for case in result["cases"]}
    judged = arm_outcomes(result, limits, arm)
    by_group = {name: [outcome["rule"] for case, outcome in judged.items() if cases[case]["group"] == name]
                for name in ("practice", "hidden")}
    ok = {name: None not in rules for name, rules in by_group.items()}
    made: dict = {"correct": ok}
    if limits.steps:
        made["rules"] = {name: {"A": rules.count("A"), "B": rules.count("B"), "failed": rules.count(None)}
                         for name, rules in by_group.items()}
    beyond = ", and its single steps do not pass the checks" if limits.steps else ""
    return made, [f"an output of a {name} case differs from its original{beyond}" for name, good in ok.items()
                  if not good]


def timing(result: dict, limits: Limits, rule: Rule, arm: str) -> Part:
    """The ``speed`` of the hidden kinds. The runs of earlier tests of the same files against the same best count too,
    and so do their looks."""
    kinds = [{key: row[key] for key in ("kind", "size", "best_s", "candidate_s", "best_runs", "candidate_runs",
                                        "processes", "best_processes", "share") if key in row}
             for row in hidden_report(result, limits, arm)]
    job = result.get("job", {})
    look = job.get("first_look", 1) - 1 + (len(result["arms"][arm].get("looks", [])) or 1)
    made = speed(pool(kinds, job.get("pooled", [])), rule, look)
    return {"speed": made}, made["reasons"]


def load_warmup(result: dict, limits: Limits, rule: Rule, arm: str) -> Part:
    """The seconds of the load, the warm-up and the practice cases, which must stay within the cap."""
    cases = {case["id"]: case for case in result["cases"]}
    candidate = result["arms"][arm]
    seconds = candidate["load_seconds"] + candidate.get("warmup_seconds", 0.0) \
        + sum(run["seconds"] for run in candidate["runs"] if cases[run["case"]]["group"] == "practice")
    ok = seconds <= rule.load_warmup_cap_s
    return {"load_warmup": {"seconds": seconds, "ok": ok}}, [] if ok else ["load plus warmup is over the cap"]


def memory_use(result: dict, limits: Limits, rule: Rule, arm: str) -> Part:
    """The peak GPU memory of the candidate against that of the best (``memory``)."""
    times = stored_times(result)
    made = memory([times] if times else result["arms"]["best"]["runs"], result["arms"][arm]["runs"], rule)
    if made["ok"]:
        return {"memory": made}, []
    gib = lambda name: made[name] / 2**30
    return {"memory": made}, [f"the peak GPU memory is {gib('candidate_bytes'):.1f} GiB, more than "
                              f"{1 + rule.more_memory:.2f} times the {gib('best_bytes'):.1f} GiB of the best"]


def stopped_early(result: dict, limits: Limits, rule: Rule, arm: str) -> Part:
    """A test that stopped early is never kept."""
    if not (stopped := result["arms"][arm].get("stopped")):
        return {}, []
    where = "the quick stage" if stopped["stage"] == "quick" else f"{stopped['kinds']} of {stopped['of']} kinds"
    return {}, [f"the test stopped after {where}: {stopped['why']}"]


def one_arm(result: dict) -> str | None:
    """How the test of ``result`` timed the best in one arm, ``ALTERNATED`` or ``STORED``; None in two arms."""
    if result.get("job", {}).get("rounds"):
        return ALTERNATED
    return STORED if stored_times(result) else None


def candidate_failure(candidate: dict) -> dict:
    """The reason and the error of a candidate that failed. An error on a hidden case can show the case, so it is
    left out."""
    where = candidate["failed_in"]
    made = {"reasons": [f"the candidate failed ({candidate['status']}) during {where}"]}
    return made | ({"candidate_error": candidate["error"]} if where != "hidden" else {})


def same_cases(best: list[dict], candidate: list[dict]) -> bool:
    """Whether the runs of the two arms are of the same cases in one order."""
    return len(best) == len(candidate) and all(b["case"] == c["case"] for b, c in zip(best, candidate))


def decide(result: dict, limits: Limits, rule: Rule = Rule(), arm: str = "candidate") -> dict:
    """The verdict on one arm of the result, against the arm "best", or in one arm against the stored times of the
    best. The candidate is kept when no part of the decision gives a reason to reject it."""
    if "harness_error" in result:
        return {"verdict": "error", "reasons": ["the harness failed"]}
    times = stored_times(result)
    best, candidate = result["arms"].get("best"), result["arms"][arm]
    if not times and best["status"] != "ok":
        return {"verdict": "error", "reasons": [f"the current best failed: {best['status']}"]}
    decision = {"verdict": "rejected", "reasons": [], "practice": practice_report(result, limits, arm)}
    if mode := one_arm(result):
        decision["one_arm"] = mode
    if candidate["status"] != "ok":
        return decision | candidate_failure(candidate)
    if not times and not same_cases(best["runs"], candidate["runs"]):
        return {"verdict": "error", "reasons": ["the arms did not run the same cases"]}
    for part in (correctness, timing, load_warmup, memory_use, stopped_early):
        fields, reasons = part(result, limits, rule, arm)
        decision |= fields
        decision["reasons"] += reasons
    if not decision["reasons"]:
        decision["verdict"] = "kept"
    return decision


def kind_table(rows: list[SpeedRow] | list[HiddenRow]) -> str:
    """The time of each kind before and after: the geometric means of its runs. With the rows of ``speed`` it shows
    the change of each kind as the verdict counts it, each pair of processes the same, and its uncertainty. With the rows of hidden_report, it shows the output check, and the
    rule that passed it with step limits."""
    private = bool(rows) and "same" in rows[0]
    rules = private and "rule" in rows[0]
    spread = bool(rows) and "uncertainty" in rows[0]
    size = max([11] + [len(row["size"]) + 2 for row in rows])
    lines = [f"{'kind':<6}{'size':<{size}}" + (f"{'same':<6}" + (f"{'rule':<5}" if rules else "") + f"{'worst':>11}"
                                           if private else "") + f"{'best s':>9}{'yours s':>9}{'faster':>8}" + (f"{'±':>7}" if spread else "")]
    for row in rows:
        rule = f"{row['rule'] or '-':<5}" if rules else ""
        check = f"{str(row['same']):<6}{rule}{row['worst']:>11.4g}" if private else ""
        lines.append(f"{row['kind']:<6}{row['size']:<{size}}{check}{row['best_s']:>9.3f}{row['candidate_s']:>9.3f}"
                     f"{row.get('faster', 1 - row['candidate_s'] / row['best_s']):>8.1%}"
                     + (f"{row['uncertainty']:>7.1%}" if spread else ""))
    return "\n".join(lines)
