"""Tell a real change between two runs from noise.

The two runs share their test cases, so each case is compared with itself.
Within a case, if nothing changed, the passes fall on either run by chance:
given how many there are, the number in the new run is hypergeometric. The
total over the cases is the sum of these, and its exact distribution gives the
p-value. With one case this is Fisher's exact test, with one trial per case it
is McNemar's exact test.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from agentrial.importers import RunCounts
from agentrial.metrics.statistical import benjamini_hochberg_correction, fisher_exact_test

# (passes before, trials before, passes now, trials now)
Counts = tuple[int, int, int, int]

# Probabilities this close count as equal, as in scipy's Fisher test
_TIE = 1 + 1e-7


@dataclass
class CaseChange:
    """One test case in the two runs. The p-value is corrected for the number of cases."""

    name: str
    counts: Counts
    p_value: float = 1.0
    significant: bool = False

    @property
    def delta(self) -> float:
        """Change of the pass rate."""
        before, n_before, now, n_now = self.counts
        return now / n_now - before / n_before


@dataclass
class Comparison:
    """Two runs compared on the test cases they share.

    Attributes:
        cases: The shared cases.
        p_value: How often chance alone gives a total this far from even.
        worse: Whether the new run passes less than its share.
        alpha: Significance level.
        smallest_drop: Smallest measured fall of the average pass rate that
            would have counted, with trials as noisy as these. None if not
            even failing every trial would.
        added: Cases only in the new run.
        removed: Cases only in the old run.
    """

    cases: list[CaseChange]
    p_value: float
    worse: bool
    alpha: float
    smallest_drop: float | None
    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)

    @property
    def delta(self) -> float:
        """Average change of the pass rate, each case counting the same."""
        return float(np.mean([c.delta for c in self.cases]))

    @property
    def regressed_cases(self) -> list[CaseChange]:
        """Cases that pass less than before beyond chance."""
        return [c for c in self.cases if c.significant and c.delta < 0]

    @property
    def regression(self) -> bool:
        """Whether the run as a whole, or a single case, got worse."""
        return (self.p_value < self.alpha and self.worse) or bool(self.regressed_cases)


def stratified_exact_test(cases: list[Counts]) -> tuple[float, float]:
    """Test whether two runs pass their shared cases equally often.

    Args:
        cases: Passes and trials of each case, before and now.

    Returns:
        The two-sided p-value, and how many passes the new run has above its
        expected share (negative if it does worse).
    """
    distribution, lowest_total = _passes_by_chance(cases)
    likely = distribution[sum(now for _, _, now, _ in cases) - lowest_total]
    p_value = float(distribution[distribution <= likely * _TIE].sum())
    return min(1.0, p_value), _excess(cases)


def _excess(cases: list[Counts]) -> float:
    """Passes of the new run above its share of all the passes."""
    return sum(now - (b + now) * n_now / (n_b + n_now) for b, n_b, now, n_now in cases)


def _passes_by_chance(cases: list[Counts]) -> tuple[np.ndarray, int]:
    """Distribution of the passes of the new run if nothing changed.

    Returns:
        The probability of each total, and the total that the first one is for.
    """
    distribution = np.ones(1)
    lowest_total = 0
    for before, n_before, now, n_now in cases:
        passes, trials = before + now, n_before + n_now
        lowest, highest = max(0, passes - n_before), min(n_now, passes)
        lowest_total += lowest
        if lowest == highest:
            continue  # all passed or all failed: this case cannot tell anything
        share = stats.hypergeom.pmf(np.arange(lowest, highest + 1), trials, passes, n_now)
        distribution = np.convolve(distribution, share)
    return distribution, lowest_total


def compare_runs(new: RunCounts, old: RunCounts, alpha: float = 0.05) -> Comparison:
    """Compare two runs case by case and as a whole.

    Args:
        new: The run to judge.
        old: The run to compare it with.
        alpha: Significance level.

    Returns:
        The comparison.

    Raises:
        ValueError: If the runs share no test case.
    """
    shared = [name for name in old.trials if name in new.trials]
    if not shared:
        raise ValueError("the two runs have no test case in common")

    cases = [
        CaseChange(n, (old.passes[n], old.trials[n], new.passes[n], new.trials[n])) for n in shared
    ]
    raw = [fisher_exact_test(*c.counts)[1] for c in cases]
    significant, adjusted = benjamini_hochberg_correction(raw, alpha)
    for case, p_value, flag in zip(cases, adjusted, significant, strict=True):
        case.p_value, case.significant = p_value, flag

    counts = [c.counts for c in cases]
    p_value, excess = stratified_exact_test(counts)
    return Comparison(
        cases=cases,
        p_value=p_value,
        worse=excess < 0,
        alpha=alpha,
        smallest_drop=_smallest_drop(counts, alpha),
        added=sorted(new.trials.keys() - old.trials.keys()),
        removed=sorted(old.trials.keys() - new.trials.keys()),
    )


def _smallest_drop(cases: list[Counts], alpha: float) -> float | None:
    """Find the smallest fall in average pass rate that would be significant.

    The larger of two answers. One takes the passes and failures as they are
    and asks how unevenly they would have to fall. It says nothing when almost
    every trial passed, so the other asks how many passes a run like the old
    one would have to lose.
    """
    drops = [_drop_with_this_noise(cases, alpha), _drop_without_noise(cases, alpha)]
    return max((d for d in drops if d is not None), default=None)


def _drop_with_this_noise(cases: list[Counts], alpha: float) -> float | None:
    distribution, lowest_total = _passes_by_chance(cases)
    share = sum((b + now) * n_now / (n_b + n_now) for b, n_b, now, n_now in cases)
    per_pass = float(np.mean([1 / n_b + 1 / n_now for _, n_b, _, n_now in cases])) / len(cases)
    for i in range(len(distribution) - 1, -1, -1):
        missing = share - (lowest_total + i)
        if missing > 0 and distribution[distribution <= distribution[i] * _TIE].sum() < alpha:
            return missing * per_pass
    return None


def _drop_without_noise(cases: list[Counts], alpha: float) -> float | None:
    """Lose passes from a run like the old one until it is significant.

    Starts from a new run that passes like the old one and takes passes away,
    spread over the cases as evenly as they go.
    """
    like_before = [round(before * n_now / n_before) for before, n_before, _, n_now in cases]
    # The order in which passes go: one from each case, then a second, ...
    order = sorted((k, i) for i, passes in enumerate(like_before) for k in range(passes))

    def after(lost: int) -> list[Counts]:
        now = list(like_before)
        for _, i in order[:lost]:
            now[i] -= 1
        return [(b, nb, n, nn) for (b, nb, _, nn), n in zip(cases, now, strict=True)]

    def detected(lost: int) -> bool:
        p_value, excess = stratified_exact_test(after(lost))
        return p_value < alpha and excess < 0

    if not detected(len(order)):
        return None
    low, high = 1, len(order)
    while low < high:
        middle = (low + high) // 2
        if detected(middle):
            high = middle
        else:
            low = middle + 1
    return float(np.mean([b / nb - n / nn for b, nb, n, nn in after(low)]))
