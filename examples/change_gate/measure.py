"""Score agentrial gate and the gate of arXiv 2612.45641 on the same experiments.

    python measure.py mini         # gpt-4.1-mini, used to choose the settings
    python measure.py qwen         # Qwen-3-32B, run once when they were fixed
    python measure.py mini --budget 5

It takes about 20 minutes on 4 cores. --experiments 100 is enough for a try.
"""

import argparse
import csv
import os
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

# One process for each core, so one thread for each process. Numpy reads this when it loads
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402
from scipy.special import expit, logit  # noqa: E402

from agentrial.gate import Decision, looks  # noqa: E402

BASELINES = {
    "mini": ("step2-baseline", "change-C00", "change-"),
    "qwen": ("qwen-baseline", "qwen-change-C00", "qwen-change-"),
}
OLD_RUNS = 10  # runs of the unchanged agent
SHUFFLES = 2_000  # the command uses 10,000


def load() -> tuple[dict[str, np.ndarray], np.ndarray]:
    """The outcomes of each condition, runs by tasks, and the type of each task."""
    rows, types = defaultdict(list), {}
    with open(Path(__file__).parent / "outcomes.csv") as f:
        for row in csv.DictReader(f):
            rows[row["condition"]].append((int(row["task"]), [int(x) for x in row["runs"]]))
            types[int(row["task"])] = row["type"]
    outcomes = {c: np.array([runs for _, runs in sorted(tasks)]).T for c, tasks in rows.items()}
    return outcomes, np.array([types[t] for t in sorted(types)])


OUTCOMES, TYPES = load()
SCOPES = np.array(
    [np.ones(len(TYPES)), *(TYPES == t for t in sorted(set(TYPES)))], dtype=np.float32
)


# --- The changes ---


def hidden(rates: np.ndarray, kind: str, drop: float) -> np.ndarray:
    """Every task of a type loses the same points, the others gain them (section 4.4)."""
    inside, new = kind == TYPES, rates.copy()
    new[inside] = np.maximum(0, rates[inside] - drop)
    room = 1 - rates[~inside]
    new[~inside] += room * (rates - new).sum() / room.sum()
    return new


def harder(rates: np.ndarray, inside: np.ndarray, drop: float) -> np.ndarray:
    """The tasks lose the same log odds, so those near 50 percent fall the most."""
    odds = logit(np.clip(rates[inside], 1e-6, 1 - 1e-6))
    low, high = 0.0, 20.0
    for _ in range(60):
        middle = (low + high) / 2
        fallen = (rates[inside] - expit(odds - middle)).mean()
        low, high = (middle, high) if fallen < drop else (low, middle)
    new = rates.copy()
    new[inside] = expit(odds - low)
    return new


def changes(rates: np.ndarray) -> dict[str, np.ndarray]:
    found = {"nothing changed": rates}
    for kind in ("multi", "exchange", "cancel"):
        for drop in (10, 20):
            found[f"{kind} -{drop}, hidden"] = hidden(rates, kind, drop / 100)
    for kind in ("multi", "exchange"):
        found[f"{kind} -10, by odds"] = harder(rates, kind == TYPES, 0.10)
    everything = np.ones(len(rates), bool)
    found["all types -5, by odds"] = harder(rates, everything, 0.05)
    return found


# --- The gate of the paper: a fixed limit on z, found by simulation (appendix E) ---


def lowest_z(old: np.ndarray, new: np.ndarray) -> np.ndarray:
    """The lowest z over the scopes. old is experiments by tasks, new has the runs between."""
    k = np.arange(1, new.shape[1] + 1)[:, None]
    now = new.cumsum(1)
    pooled = (old[:, None] + now) / (OLD_RUNS + k)
    effect = (now / k - old[:, None] / OLD_RUNS) @ SCOPES.T
    noise = (pooled * (1 - pooled) * (1 / OLD_RUNS + 1 / k)) @ SCOPES.T
    return (effect / np.sqrt(np.maximum(noise, 1e-12))).min(2)


def draw(rng, before, after, budget, experiments):
    old = rng.binomial(OLD_RUNS, before, (experiments, len(before)))
    new = rng.random((experiments, budget, len(before))) < after
    return old, new.astype(np.int64)


def paper_gate(old: np.ndarray, new: np.ndarray, limit: float) -> np.ndarray:
    """Whether each experiment is blocked, and the runs it took."""
    crossed = lowest_z(old, new) < -limit
    blocked = crossed.any(1)
    return np.array([blocked, np.where(blocked, crossed.argmax(1) + 1, new.shape[1])]).T


# --- agentrial ---


def agentrial_gate(experiment: tuple[np.ndarray, np.ndarray]) -> tuple[bool, int]:
    old, new = experiment
    passes = np.vstack([old, new])
    trials = np.vstack([np.full(len(old), OLD_RUNS), np.ones_like(new)])
    for look in looks(passes, trials, SCOPES, len(new), shuffles=SHUFFLES):
        if look.decision is not Decision.RUN_AGAIN:
            break
    return look.decision is Decision.WORSE, look.runs


def report(name: str, old: np.ndarray, new: np.ndarray, limit: float, pool) -> None:
    paper = paper_gate(old, new, limit).mean(0)
    ours = np.array(pool.map(agentrial_gate, list(zip(old, new, strict=True)), 8)).mean(0)
    print(f"{name:24} {paper[0]:7.1%} {paper[1]:5.1f}  {ours[0]:9.1%} {ours[1]:5.1f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=BASELINES)
    parser.add_argument("--budget", type=int, default=10)
    parser.add_argument("--experiments", type=int, default=2000)
    parser.add_argument("--real-only", action="store_true", help="skip the simulated changes")
    args = parser.parse_args()

    baseline, unchanged, prefix = BASELINES[args.model]
    rates = np.concatenate([OUTCOMES[baseline], OUTCOMES[unchanged]]).mean(0)
    rng = np.random.default_rng(23)
    limit = -np.quantile(lowest_z(*draw(rng, rates, rates, args.budget, 4000)).min(1), 0.05)

    with Pool() as pool:
        print(f"{'':24} {'paper':>7} {'runs':>5}  {'agentrial':>9} {'runs':>5}")
        print("Simulated changes: how often they are blocked, and after how many runs")
        for name, after in changes(rates).items() if not args.real_only else ():
            old, new = draw(rng, rates, after, args.budget, args.experiments)
            report(name, old, new, limit, pool)

        print("Real runs of the real changes, in random order")
        for name, runs in OUTCOMES.items():
            if name == baseline or not name.startswith(prefix):
                continue
            new = np.array([rng.permutation(runs)[: args.budget] for _ in range(300)])
            old = np.tile(OUTCOMES[baseline].sum(0), (300, 1))
            report(name.removeprefix(prefix), old, new, limit, pool)


if __name__ == "__main__":
    main()
