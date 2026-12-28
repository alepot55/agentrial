"""Verdict on a pass rate, read from its confidence interval.

A pass rate measured on a few trials can sit on either side of the threshold
by chance. The interval says whether the trials are enough to tell.
"""

from enum import StrEnum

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
