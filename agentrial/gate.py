"""Decide on a change to an agent while its runs come in.

The change is tested on all the cases together and on each group of cases,
because a drop in one group can hide behind a flat total. After every run the
answer is one of three: the change makes something worse, no sign that it
does, or run it once more.

If the change does nothing, the passes of a case could have come in any order
over all its trials, old and new. So the trials of each case are shuffled many
times, and the drop is compared with the ones the shuffles give. No pass rate
has to be known or assumed. Looking after every run would raise the false
alarms, so the runs share one error level: each may use a part of it, and the
part grows with the runs done (error spending).

The trials are taken as independent from a case to another. If a whole run can
go wrong at once, because a service was down, there are more false alarms.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import numpy.typing as npt

from agentrial.importers import RunCounts

Array = npt.NDArray[np.float32]

# After a share t of the runs, alpha * t ** _SPENDING has been used
_SPENDING = 1.5
# A lost pass counts more in a case that is almost always passed, or almost
# never: its weight is the variance of one trial to this power. At 0 all the
# cases count the same, at -1 a drop of the same points in each is seen best
_WEIGHT = -0.5
# From half of the runs on, stop if a drop like this one or larger comes by
# chance more often than this
_NO_SIGN = 0.3
SHUFFLES = 10_000
_SEED = 20261230


class Decision(StrEnum):
    """What to do with the change."""

    WORSE = "worse"
    NO_SIGN = "no_sign"
    RUN_AGAIN = "run_again"


@dataclass
class GroupChange:
    """The average pass rate of a group, each case counting the same.

    Attributes:
        name: The group, or None for all the cases together.
        cases: How many cases it has.
        before: Pass rate of the unchanged agent.
        now: Pass rate of the changed one.
        worse: Whether its drop, by itself, is large enough to block.
    """

    name: str | None
    cases: int
    before: float
    now: float
    worse: bool = False


@dataclass
class GateResult:
    """The decision on a change.

    Attributes:
        decision: Worse, no sign of a drop, or run it again.
        runs: Runs read to get to the decision.
        runs_given: Runs given.
        budget: The most runs planned.
        p_value: How often chance gives a drop at least this large in at least
            one group, on this look alone.
        groups: All the cases first, then each group, at the last run read.
        trials_before: Trials of the unchanged agent.
        trials_now: Trials of the changed one, in the runs read.
        left_out: Cases that some file does not have.
        errors_before: Trials of the unchanged agent that ended in an error.
        errors_now: The same for the changed one, in the runs read.
        other_task: Whether the logs are of tasks with different names.
    """

    decision: Decision
    runs: int
    runs_given: int
    budget: int
    p_value: float
    groups: list[GroupChange]
    trials_before: int
    trials_now: int
    left_out: list[str]
    errors_before: int = 0
    errors_now: int = 0
    other_task: bool = False


def gate(
    runs: Sequence[RunCounts],
    baseline: RunCounts,
    budget: int,
    group_of: Callable[[str], str | None] | None = None,
    alpha: float = 0.05,
) -> GateResult:
    """Decide on a change from the runs done so far.

    Args:
        runs: The runs of the changed agent, in the order they were made.
        baseline: The trials of the unchanged agent, all together.
        budget: The most runs that will be made. Choose it before the first
            one and keep it.
        group_of: The group of a case, or None if it has none.
        alpha: How often a change that does nothing may be blocked.

    Returns:
        The decision. A drop found at one run stands, whatever comes after.

    Raises:
        ValueError: If there are more runs than planned, or no case that all
            the files have.
    """
    if not runs:
        raise ValueError("there is no run to judge")
    if len(runs) > budget:
        raise ValueError(f"{len(runs)} runs are more than the budget of {budget}")
    files = [baseline, *runs]
    cases = [c for c in baseline.trials if all(c in f.trials for f in files)]
    if not cases:
        raise ValueError("no test case is in all the files")
    everything = {c for f in files for c in f.trials}

    def table(counts: Sequence[Mapping[str, int]]) -> npt.NDArray[np.int64]:
        return np.array([[c[case] for case in cases] for c in counts], dtype=np.int64)

    names, scopes = _scopes([group_of(c) if group_of else None for c in cases])
    passes, trials = table([f.passes for f in files]), table([f.trials for f in files])
    for look in looks(passes, trials, scopes, budget, alpha):
        if look.decision is Decision.WORSE:
            break

    before = passes[0] / trials[0]
    now = passes[1 : look.runs + 1].sum(0) / trials[1 : look.runs + 1].sum(0)
    size = scopes.sum(1)
    groups = [
        GroupChange(name, int(n), float(b), float(a), bool(w))
        for name, n, b, a, w in zip(
            names, size, scopes @ before / size, scopes @ now / size, look.worse, strict=True
        )
    ]
    return GateResult(
        decision=look.decision,
        runs=look.runs,
        runs_given=len(runs),
        budget=budget,
        p_value=look.p_value,
        groups=groups,
        trials_before=int(trials[0].sum()),
        trials_now=int(trials[1 : look.runs + 1].sum()),
        left_out=sorted(everything - set(cases)),
        errors_before=baseline.errors,
        errors_now=sum(f.errors for f in runs[: look.runs]),
        other_task=any(f.tasks and f.tasks != baseline.tasks for f in runs[: look.runs]),
    )


def _scopes(groups: list[str | None]) -> tuple[list[str | None], Array]:
    """All the cases, then each group, as rows of zeros and ones."""
    names = sorted({g for g in groups if g is not None})
    rows = [np.ones(len(groups))] + [np.array([g == n for g in groups]) for n in names]
    # One group with every case would be tested twice
    keep = [i for i, row in enumerate(rows) if i == 0 or not row.all()]
    labels: list[str | None] = [None, *names]
    return [labels[i] for i in keep], np.array([rows[i] for i in keep], dtype=np.float32)


@dataclass
class Look:
    """What the runs up to one of them say. ``worse`` has a flag for each scope."""

    decision: Decision
    runs: int
    p_value: float
    worse: npt.NDArray[np.bool_]


def looks(
    passes: npt.NDArray[np.int64],
    trials: npt.NDArray[np.int64],
    scopes: Array,
    budget: int,
    alpha: float = 0.05,
    shuffles: int = SHUFFLES,
) -> Iterator[Look]:
    """Look at the runs one after the other, up to the first drop.

    Args:
        passes: Passes, one row for the baseline and one for each run, one
            column for each case.
        trials: Trials, in the same shape.
        scopes: One row for each set of cases to test, with 1 where a case is
            in it.
        budget: The most runs that will be made.
        alpha: How often a change that does nothing may be blocked.
        shuffles: How many times the trials are shuffled.

    Yields:
        What there is to do after each run.
    """
    limits: list[float] = []
    for k in range(1, len(passes)):
        # The seed depends on the run only: a later run changes no earlier look
        rng = np.random.default_rng([_SEED, k])
        seen = _drops(passes[: k + 1], trials[: k + 1], scopes)[-1]
        by_chance = _shuffled_drops(rng, passes[: k + 1], trials[: k + 1], scopes, shuffles)

        crossed = (by_chance[:-1] >= np.array(limits, dtype=np.float32)[:, None]).any(0)
        spent = alpha * (k / budget) ** _SPENDING * shuffles - crossed.sum()
        limits.append(_limit(np.where(crossed, -np.inf, by_chance[-1]), int(spent)))

        p_value = float((1 + (by_chance[-1] >= seen.max()).sum()) / (1 + shuffles))
        look = Look(Decision.RUN_AGAIN, k, p_value, seen >= limits[-1])
        if look.worse.any():
            look.decision = Decision.WORSE
        elif k == budget or (2 * k >= budget and look.p_value > _NO_SIGN):
            look.decision = Decision.NO_SIGN
        yield look
        if look.decision is Decision.WORSE:
            return


def _limit(drops: Array, room: int) -> float:
    """The lowest value that at most ``room`` of the drops reach."""
    if room <= 0:
        return float("inf")
    above = np.sort(drops)[::-1][: room + 1]
    if len(above) <= room or above[room - 1] > above[room]:
        return float(above[min(room, len(above)) - 1])
    larger = above[above > above[room]]  # a tie would let too many in
    return float(larger[-1]) if len(larger) else float("inf")


def _drops(passes: npt.NDArray[np.int64], trials: npt.NDArray[np.int64], scopes: Array) -> Array:
    """How far the passes of the change are below their share, after each run.

    Returns:
        One row for each run, one column for each scope, in standard errors.
    """
    pooled, new = passes[0].astype(np.float32), np.zeros(passes.shape[1], np.float32)
    n_new = np.zeros(passes.shape[1], np.float32)
    rows = []
    for x, n in zip(passes[1:], trials[1:], strict=True):
        pooled, new, n_new = pooled + x, new + x, n_new + n.astype(np.float32)
        total = trials[0].astype(np.float32) + n_new
        rows.append(_drop(new[None], n_new, pooled[None], total, scopes)[0])
    return np.array(rows)


def _drop(new: Array, n_new: Array, pooled: Array, total: Array, scopes: Array) -> Array:
    rate = (pooled + 0.5) / (total + 1)
    weight = (rate * (1 - rate)) ** _WEIGHT
    # New passes, given all the passes of the case, are hypergeometric
    missing = pooled * n_new / total - new
    noise = n_new * (total - n_new) * pooled * (total - pooled) / (total**2 * (total - 1))
    spread = np.sqrt(np.maximum((weight**2 * noise) @ scopes.T, 1e-9))
    # Rounded, so that equal drops stay equal whatever the order of the sums
    drop: Array = np.round((weight * missing) @ scopes.T / spread, 3).astype(np.float32)
    return drop


def _shuffled_drops(
    rng: np.random.Generator,
    passes: npt.NDArray[np.int64],
    trials: npt.NDArray[np.int64],
    scopes: Array,
    shuffles: int,
) -> Array:
    """The largest drop over the scopes, after each run, in every shuffle."""
    all_passed = passes.sum(0)
    # A case with one result only stays the same however it is shuffled
    mixed = (all_passed > 0) & (all_passed < trials.sum(0))
    trials, scopes = trials[:, mixed], scopes[:, mixed]

    # Deal the passes of each case to the runs, from the last one back
    left = np.broadcast_to(all_passed[mixed].astype(np.float32), (shuffles, mixed.sum()))
    dealt = []
    for j in range(len(trials) - 1, 0, -1):
        cells = trials[: j + 1].sum(0)
        if (trials[j] == 1).all():
            x = (rng.random(left.shape, np.float32) * cells < left).astype(np.float32)
        else:
            x = rng.hypergeometric(left.astype(int), (cells - left).astype(int), trials[j])
            x = x.astype(np.float32)
        left = left - x
        dealt.append(x)

    pooled, new = left, np.zeros_like(left)
    n_new = np.zeros(mixed.sum(), np.float32)
    rows = []
    for x, n in zip(reversed(dealt), trials[1:], strict=True):
        pooled, new, n_new = pooled + x, new + x, n_new + n.astype(np.float32)
        total = (trials[0] + n_new).astype(np.float32)
        rows.append(_drop(new, n_new, pooled, total, scopes).max(1))
    return np.array(rows)
