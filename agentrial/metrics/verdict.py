"""Verdict on a pass rate, read from its confidence interval.

A pass rate measured on a few trials can sit on either side of the threshold
by chance. The interval says whether the trials are enough to tell.
"""

import math
from enum import StrEnum

from scipy import special, stats

from agentrial.metrics.statistical import wilson_confidence_interval
from agentrial.types import ConfidenceInterval

MAX_TRIALS_ESTIMATE = 10_000


class Verdict(StrEnum):
    """Where the true pass rate stands against the threshold."""

    PASSED = "passed"
    FAILED = "failed"
    INCONCLUSIVE = "inconclusive"


def decide(interval: ConfidenceInterval, threshold: float) -> Verdict:
    """Compare a confidence interval with a threshold.

    Args:
        interval: Confidence interval of the pass rate.
        threshold: Lowest acceptable pass rate.

    Returns:
        PASSED if the whole interval is at or above the threshold, FAILED if
        it is all below, INCONCLUSIVE if the threshold falls inside it.
    """
    if interval.lower >= threshold:
        return Verdict.PASSED
    if interval.upper < threshold:
        return Verdict.FAILED
    return Verdict.INCONCLUSIVE


def trials_to_decide(pass_rate: float, threshold: float) -> int | None:
    """Estimate how many trials would settle the verdict.

    Assumes that the pass rate seen so far is the true one, so this is a guide
    for choosing ``--trials`` and not a guarantee.

    Args:
        pass_rate: Pass rate observed so far.
        threshold: Lowest acceptable pass rate.

    Returns:
        The number of trials, or None if it is above 10,000. A pass rate equal
        to the threshold is never settled.
    """

    def settled(trials: int) -> bool:
        # The count is left fractional: rounding it would make the answer jump
        # up and down as the number of trials grows.
        interval = wilson_confidence_interval(pass_rate * trials, trials)
        return decide(interval, threshold) is not Verdict.INCONCLUSIVE

    if not settled(MAX_TRIALS_ESTIMATE):
        return None

    low, high = 1, MAX_TRIALS_ESTIMATE
    while low < high:
        middle = (low + high) // 2
        if settled(middle):
            high = middle
        else:
            low = middle + 1
    return low


def decide_so_far(successes: int, trials: int, threshold: float, alpha: float = 0.05) -> Verdict:
    """Decide after any trial if there is enough evidence to stop.

    Reading the confidence interval after each trial and stopping when it looks
    good gives a wrong verdict far more often than its level says. This test
    can be read at every trial: a pass rate at or above the threshold is called
    failed with probability at most alpha, one at or below it is called passed
    with probability at most alpha, however many trials are run.

    It is a mixture likelihood ratio: how likely the results are if the pass
    rate is anywhere above (or below) the threshold, over how likely they are
    at the threshold. By Ville's inequality the ratio reaches 1/alpha with
    probability at most alpha when the threshold is the true rate, and less
    often when the rate is on the other side.

    Args:
        successes: Trials passed so far.
        trials: Trials run so far.
        threshold: Lowest acceptable pass rate.
        alpha: Highest probability of each of the two wrong verdicts.

    Returns:
        PASSED or FAILED when the run can stop, INCONCLUSIVE to go on.
    """
    failures = trials - successes
    if threshold <= 0:
        return Verdict.PASSED
    if threshold >= 1:
        # No number of passes proves a rate of 1, one failure disproves it
        return Verdict.FAILED if failures else Verdict.INCONCLUSIVE

    a, b = successes + 1, failures + 1
    log_at_threshold = successes * math.log(threshold) + failures * math.log(1 - threshold)
    log_needed = log_at_threshold - math.log(alpha) - float(special.betaln(a, b))

    # Uniform weight over each side of the threshold
    log_above = float(stats.beta.logsf(threshold, a, b)) - math.log(1 - threshold)
    log_below = float(stats.beta.logcdf(threshold, a, b)) - math.log(threshold)
    if log_above >= log_needed:
        return Verdict.PASSED
    if log_below >= log_needed:
        return Verdict.FAILED
    return Verdict.INCONCLUSIVE
