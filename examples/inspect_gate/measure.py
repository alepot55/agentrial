"""What `agentrial gate` says of the runs in outcomes.csv.

    python measure.py              # needs agentrial only
    python measure.py --logs runs  # writes outcomes.csv again from the logs, needs inspect-ai

The gate reads the runs in the order they were made, and then in 300 random
orders, to see how much the answer depends on it.
"""

import argparse
import csv
import os
import re
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

# One process for each core, so one thread for each process. Numpy reads this when it loads
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402

from agentrial.gate import SHUFFLES, Decision, looks  # noqa: E402
from agentrial.importers import load_counts  # noqa: E402

TABLE = Path(__file__).parent / "outcomes.csv"
BUDGET = 10
ORDERS = 300


def write_table(logs: Path) -> None:
    """One row for each condition and case, with the results in the order of the runs."""
    rows, groups = defaultdict(dict), {}
    paths = sorted(logs.glob("*/*.eval"), key=lambda p: int(re.findall(r"\d+", p.stem)[-1]))
    for path in sorted(paths, key=lambda p: p.parent.name):
        run = load_counts([path], group_field="category_name", errors_fail=True)
        groups |= run.groups
        for case in run.trials:
            rows[path.parent.name].setdefault(case, []).append(run.passes[case])
    with open(TABLE, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["condition", "case", "group", "runs"])
        for condition, cases in rows.items():
            for case, results in sorted(cases.items()):
                out.writerow([condition, case, groups[case], "".join(map(str, results))])


def read_table() -> tuple[dict[str, np.ndarray], np.ndarray]:
    """The results of each condition, runs by cases, and the group of each case."""
    rows, groups = defaultdict(list), {}
    with open(TABLE, newline="") as f:
        for row in sorted(csv.DictReader(f), key=lambda r: r["case"]):
            rows[row["condition"]].append([int(x) for x in row["runs"]])
            groups[row["case"]] = row["group"]
    return {name: np.array(r).T for name, r in rows.items()}, np.array(list(groups.values()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", type=Path)
    args = parser.parse_args()
    if args.logs:
        write_table(args.logs)

    conditions, kinds = read_table()
    names = sorted(set(kinds))
    scopes = np.array([np.ones(len(kinds)), *(kinds == n for n in names)], dtype=np.float32)
    base = conditions.pop("base")

    def rates(runs: np.ndarray) -> np.ndarray:
        return 100 * scopes @ runs.mean(0) / scopes.sum(1)

    print("Pass rate of the unchanged model, and the points each change moved in all its runs")
    print(f"{'':10}" + "".join(f"{n[:9]:>10}" for n in ("all", *names)))
    print(f"{'base':10}" + "".join(f"{x:10.1f}" for x in rates(base)))
    for name, runs in conditions.items():
        print(f"{name:10}" + "".join(f"{x:+10.1f}" for x in rates(runs) - rates(base)))

    print(f"\n{'':10}{'in the order made':44}blocked, and runs used, in {ORDERS} random orders")
    print(f"{'':54}{'agentrial':>9} {'runs':>5}   {'study':>7} {'runs':>5}")
    rng = np.random.default_rng(31)
    with Pool() as pool:
        limit = study_limit(rng, base, scopes)
        for name, runs in conditions.items():
            worse, after = decide(base, runs, scopes, SHUFFLES)
            said = "no sign of a drop"
            if worse.any():
                said = "worse" if worse[0] else "not worse"
                said += f" in all, and in {worse[1:].sum()} of {len(names)} groups"
            orders = [(base, rng.permutation(runs)) for _ in range(ORDERS)]
            row = f"{name:10}{f'{said}, after {after} runs':44}"
            print(row + both(pool, orders, scopes, limit), flush=True)

        # The runs of one model, dealt to the two sides at random: a block is a false alarm
        alike = np.concatenate([base, conditions["same"]])
        deals = [np.split(rng.permutation(alike), [BUDGET]) for _ in range(ORDERS)]
        print(f"\n{'Runs with no change, dealt at random':54}{both(pool, deals, scopes, limit)}")


def both(pool, pairs: list, scopes: np.ndarray, limit: float) -> str:
    """The share blocked and the runs used, by agentrial and by the gate of the study."""
    blocked, used = often(pool, pairs, scopes)
    crossed = lowest_z(*(np.array(side) for side in zip(*pairs, strict=True)), scopes) < -limit
    theirs = crossed.any(1)
    runs = np.where(theirs, crossed.argmax(1) + 1, BUDGET)
    return f"{blocked:9.1%} {used:5.1f}   {theirs.mean():7.1%} {runs.mean():5.1f}"


def lowest_z(old: np.ndarray, new: np.ndarray, scopes: np.ndarray) -> np.ndarray:
    """The gate of arXiv 2612.45641: the lowest z of the scopes after each run.

    Both sides are experiments by runs by cases.
    """
    k = np.arange(1, new.shape[1] + 1)[:, None]
    n = old.shape[1]
    before, now = old.sum(1)[:, None], new.cumsum(1)
    pooled = (before + now) / (n + k)
    effect = (now / k - before / n) @ scopes.T
    noise = (pooled * (1 - pooled) * (1 / n + 1 / k)) @ scopes.T
    return (effect / np.sqrt(np.maximum(noise, 1e-12))).min(2)


def study_limit(rng: np.random.Generator, base: np.ndarray, scopes: np.ndarray) -> float:
    """The limit that 5% of simulated changes with no effect cross, as in the study."""
    old, new = (rng.random((2, 4_000, *base.shape)) < base.mean(0)).astype(np.int16)
    return -np.quantile(lowest_z(old, new, scopes).min(1), 0.05)


def often(pool, pairs: list, scopes: np.ndarray) -> tuple[float, float]:
    """How often the change is blocked, and after how many runs on average."""
    answers = pool.starmap(decide, [(old, new, scopes, 2_000) for old, new in pairs], 4)
    return np.mean([w.any() for w, _ in answers]), np.mean([n for _, n in answers])


def decide(
    old: np.ndarray, new: np.ndarray, scopes: np.ndarray, shuffles: int
) -> tuple[np.ndarray, int]:
    """Ask after each run and do what it says: what got worse, and the runs it took."""
    passes = np.vstack([old.sum(0), new])
    trials = np.vstack([np.full(old.shape[1], len(old)), np.ones_like(new)])
    for look in looks(passes, trials, scopes, BUDGET, shuffles=shuffles):
        if look.decision is not Decision.RUN_AGAIN:
            break
    return look.worse & (look.decision is Decision.WORSE), look.runs


if __name__ == "__main__":
    main()
