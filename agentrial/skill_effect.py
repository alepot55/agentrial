"""Say if a skill helps, or if the difference is luck.

A run is graded by several assertions, and those of one run stand or fall
together. So the unit is the run, not the assertion. If the skill does
nothing, the runs of a test case could have been dealt to the two sides in any
way: the p-value is the share of the ways to deal them, over all the cases,
that give a difference at least as large as the one seen. It is counted
exactly, without assuming anything about how the scores are spread.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from scipy import signal, stats

from agentrial.skill_results import SkillResults, SkillRun

# (scores without the skill, scores with it)
Sides = tuple[list[float], list[float]]

# Scores are rounded to this step, so that their sums can be counted
_STEP = 1e-3
# Beyond this many runs per case the plan says "too many"
MAX_PLANNED_RUNS = 100
# Normal quantile for 80 percent power
_POWER = 0.84


class Effect(StrEnum):
    """What the runs say about the skill."""

    HELPS = "helps"
    HURTS = "hurts"
    UNSURE = "unsure"


@dataclass
class Change:
    """The average of a quantity on the two sides, each test case counting the same."""

    before: float
    after: float
    p_value: float


@dataclass
class SkillEffect:
    """The verdict on a skill.

    Attributes:
        effect: Whether it helps, hurts, or cannot be told.
        score: Share of assertions passed, without and with the skill.
        tokens: Tokens per run, if recorded.
        seconds: Duration of a run, if recorded.
        alpha: Significance level.
        runs_needed: Runs of each case on each side that would settle it, if
            the difference is as large as it looks. None if it is settled, or
            if they are more than MAX_PLANNED_RUNS.
        idle_assertions: Assertions with the same result in every run of both sides.
        assertions: All the assertions.
    """

    effect: Effect
    score: Change
    tokens: Change | None
    seconds: Change | None
    alpha: float
    runs_needed: int | None
    idle_assertions: list[tuple[str, str]]
    assertions: int


def permutation_test(cases: list[Sides]) -> float:
    """Test whether the two sides score the same, dealing the runs within each case.

    Args:
        cases: The scores of each case on the two sides.

    Returns:
        The exact two-sided p-value for scores rounded to three decimals.
    """
    rounded = [([round(s / _STEP) for s in a], [round(s / _STEP) for s in b]) for a, b in cases]
    unit = math.gcd(*(s - a[0] for a, b in rounded for s in a + b)) or 1

    distribution = np.ones(1)
    seen, expected = 0, 0.0
    for a, b in rounded:
        lowest = min(a + b)
        scores = [(s - lowest) // unit for s in a + b]
        if not any(scores):
            continue  # every run scored the same: this case cannot tell anything
        distribution = signal.convolve(distribution, _share_of_sums(scores, len(b)))
        seen += sum(scores[len(a) :])
        expected += sum(scores) * len(b) / len(scores)
    distance = np.abs(np.arange(len(distribution)) - expected)
    p_value = float(distribution[distance >= abs(seen - expected) - 1e-6].sum())
    return min(1.0, max(0.0, p_value))


def _share_of_sums(scores: list[int], size: int) -> np.ndarray:
    """How often each sum comes up when ``size`` of the scores are drawn."""
    ways = np.zeros((size + 1, sum(sorted(scores)[-size:]) + 1))
    ways[0, 0] = 1
    for score in scores:
        for k in range(size, 0, -1):
            ways[k, score:] += ways[k - 1, : ways.shape[1] - score]
    share: np.ndarray = ways[size] / math.comb(len(scores), size)
    return share


def judge_skill(results: SkillResults, alpha: float = 0.05) -> SkillEffect:
    """Say if the skill helps.

    Args:
        results: The runs with and without the skill.
        alpha: Significance level.

    Returns:
        The verdict, with what the skill costs.
    """
    cases: list[Sides] = [
        ([r.score for r in without], [r.score for r in with_])
        for without, with_ in results.cases.values()
    ]
    score = _change(cases, permutation_test(cases))
    if score.p_value >= alpha:
        effect = Effect.UNSURE
    else:
        effect = Effect.HELPS if score.after > score.before else Effect.HURTS

    idle, total = _idle_assertions(results)
    return SkillEffect(
        effect=effect,
        score=score,
        tokens=_cost(results, lambda r: r.tokens),
        seconds=_cost(results, lambda r: r.seconds),
        alpha=alpha,
        runs_needed=runs_needed(cases, alpha) if effect is Effect.UNSURE else None,
        idle_assertions=idle,
        assertions=total,
    )


def _change(cases: list[Sides], p_value: float) -> Change:
    return Change(
        before=float(np.mean([np.mean(a) for a, _ in cases])),
        after=float(np.mean([np.mean(b) for _, b in cases])),
        p_value=p_value,
    )


def _cost(results: SkillResults, read: Callable[[SkillRun], float | None]) -> Change | None:
    """Compare a cost. Each case is scaled by its average, so a long one does not decide alone."""
    cases = []
    for sides in results.cases.values():
        without, with_ = ([v for r in runs if (v := read(r)) is not None] for runs in sides)
        if without and with_:
            cases.append((without, with_))
    if not cases:
        return None
    scaled = [([v / np.mean(a + b) for v in a], [v / np.mean(a + b) for v in b]) for a, b in cases]
    return _change(cases, permutation_test(scaled))


def runs_needed(cases: list[Sides], alpha: float) -> int | None:
    """Estimate the runs of each case, on each side, that would settle the question.

    It takes the difference and the noise of these runs as the true ones, and
    asks for 80 percent of the chances to see it.

    Returns:
        The number, or None if there is no difference or it is too small.
    """
    difference = abs(sum(float(np.mean(b) - np.mean(a)) for a, b in cases))
    if difference < 1e-9:
        return None
    # The noise around the common average, which is what the test sees
    noise = sum(float(np.var(a + b)) for a, b in cases)
    informative = sum(len(set(a + b)) > 1 for a, b in cases)
    reach = float(stats.norm.ppf(1 - alpha / 2)) + _POWER
    runs = max(1, math.ceil(2 * noise * (reach / difference) ** 2))
    # With too few runs not even a perfect split is significant
    while 2 / math.comb(2 * runs, runs) ** informative >= alpha:
        runs += 1
    runs = max(runs, 1 + min(min(len(a), len(b)) for a, b in cases))
    return runs if runs <= MAX_PLANNED_RUNS else None


def _idle_assertions(results: SkillResults) -> tuple[list[tuple[str, str]], int]:
    idle, total = [], 0
    for case, (without, with_) in results.cases.items():
        runs = [r.assertions for r in without + with_]
        for text in dict.fromkeys(t for r in runs for t in r):
            total += 1
            outcomes = [r.get(text) for r in runs]
            if len(runs) > 2 and None not in outcomes and len(set(outcomes)) == 1:
                idle.append((case, text))
    return idle, total
