"""How far does the score of an agent move when nothing changed?

passes.csv says how many of 5 trials each system passed on each task of
Terminal-Bench 2.0. Two trials of the same system on the same task differ only
by chance, so splitting the 5 at random gives pairs of runs with no change
between them.

Run it with: python examples/noise_floor/measure.py
"""

import csv
from pathlib import Path

import numpy as np

from agentrial.comparison import compare_runs, stratified_exact_test
from agentrial.importers import RunCounts

TRIALS = 5
PAIRS = 2000  # random pairs of runs for each system
CHECKED = 40  # how many of them go through the exact test, which is slower


def load() -> np.ndarray:
    """Return the outcomes as systems x tasks x trials, passes first."""
    with open(Path(__file__).parent / "passes.csv", newline="") as f:
        rows = list(csv.reader(f))
    passes = np.array([[int(n) for n in row[1:]] for row in rows[1:]]).T
    return (np.arange(TRIALS) < passes[:, :, None]).astype(np.int64)


def counts(passes: np.ndarray, trials: int) -> RunCounts:
    """Turn the passes of each task into a run that agentrial can compare."""
    run = RunCounts()
    for task, passed in enumerate(passes):
        run.trials[str(task)], run.passes[str(task)] = trials, int(passed)
    return run


def main() -> None:
    outcomes = load()
    systems, tasks, _ = outcomes.shape
    rng = np.random.default_rng(0)
    print(f"{systems} systems, {tasks} tasks")

    for k in (1, 2):
        drops, alarms, visible = [], 0, []
        for system in outcomes:
            order = np.argsort(rng.random((PAIRS, tasks, TRIALS)), axis=2)
            shuffled = np.take_along_axis(np.broadcast_to(system, order.shape), order, axis=2)
            before, now = shuffled[:, :, :k].sum(2), shuffled[:, :, k : 2 * k].sum(2)
            drops.append((before.sum(1) - now.sum(1)) / (tasks * k) * 100)

            for b, n in zip(before[:CHECKED], now[:CHECKED], strict=True):
                cases = [(int(x), k, int(y), k) for x, y in zip(b, n, strict=True)]
                p_value, excess = stratified_exact_test(cases)
                alarms += p_value < 0.05 and excess < 0

            smallest = compare_runs(counts(now[0], k), counts(before[0], k)).smallest_drop
            if smallest is not None:
                visible.append(smallest * 100)

        drop = np.concatenate(drops)
        print(f"\n{k} trial(s) per task on each side, the same system twice")
        for points in (1, 2, 3, 5, 10):
            print(f"  score lower by {points:>2} points or more: {(drop >= points).mean():.1%}")
        print(f"  called worse by agentrial compare: {alarms / (systems * CHECKED):.1%}")
        print(f"  smallest measured drop that counts, median: {np.median(visible):.1f} points")


if __name__ == "__main__":
    main()
