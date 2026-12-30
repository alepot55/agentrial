"""Measure how often a skill that does nothing seems to help.

Takes tasks at random from the public trials of SkillsBench and draws the runs
of both sides from the same three trials, so nothing differs between them.
"""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from agentrial.skill_effect import permutation_test

BENCHMARKS = 4000
RUNS = 3
SIZES = (3, 5, 10)


def draw(rng: np.random.Generator, scores: list[float]) -> list[float]:
    """Draw the runs of one side."""
    return [float(s) for s in rng.choice(scores, RUNS)]


def gain(cases: list[tuple[list[float], list[float]]]) -> float:
    """Average difference between the two sides, in points."""
    return 100 * float(np.mean([np.mean(b) - np.mean(a) for a, b in cases]))


def main() -> None:
    """Print the two tables of the README."""
    trials: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(dict)
    with open(Path(__file__).parent / "scores.csv", newline="") as f:
        for row in csv.DictReader(f):
            scores = [float(row[f"score_{i}"]) for i in (1, 2, 3)]
            trials[row["model"], row["skills"]][row["task"]] = scores

    rng = np.random.default_rng(0)
    print(f"Nothing differs between the two sides, {RUNS} runs of each case on each side")
    for size in SIZES:
        gains, called = [], 0
        for i in range(BENCHMARKS):
            pool = list(trials[sorted(trials)[i % len(trials)]].values())
            chosen = [pool[j] for j in rng.choice(len(pool), size, replace=False)]
            cases = [(draw(rng, s), draw(rng, s)) for s in chosen]
            gains.append(gain(cases))
            called += permutation_test(cases) < 0.05 and gains[-1] > 0
        better = [np.mean(np.array(gains) >= points - 1e-9) for points in (10, 20)]
        print(
            f"  {size:2} cases: 10 points better {better[0]:.1%}, 20 points {better[1]:.1%}, "
            f"called helpful {called / BENCHMARKS:.1%}"
        )

    print("The skills of the benchmark against no skills")
    for model in sorted({m for m, _ in trials}):
        without, with_ = trials[model, "without"], trials[model, "with"]
        shared = sorted(without.keys() & with_.keys())
        whole = [(without[t], with_[t]) for t in shared]
        print(f"  {model}, {len(shared)} tasks: {gain(whole):+.1f} points")
        for size in SIZES:
            found = 0
            for _ in range(BENCHMARKS // 4):
                chosen = [shared[j] for j in rng.choice(len(shared), size, replace=False)]
                cases = [(draw(rng, without[t]), draw(rng, with_[t])) for t in chosen]
                found += permutation_test(cases) < 0.05 and gain(cases) > 0
            print(f"    {size:2} cases: called helpful {found / (BENCHMARKS // 4):.0%}")


if __name__ == "__main__":
    main()
