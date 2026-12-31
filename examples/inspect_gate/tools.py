"""BFCL, the public benchmark of tool calls, with the first cases of each kind.

The cases of a kind are shuffled with a fixed seed and the first ones kept, so
every run has the same ones.
"""

import random

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset
from inspect_evals.bfcl import bfcl

KINDS = [
    "simple_python",
    "multiple",
    "parallel",
    "parallel_multiple",
    "irrelevance",
    "live_simple",
    "live_multiple",
]


@task
def tools(each: int = 20, kinds: str = ",".join(KINDS)) -> Task:
    whole = bfcl(categories=kinds.split(","))
    by_kind: dict[str, list] = {}
    for sample in whole.dataset:
        by_kind.setdefault(sample.metadata["category_name"], []).append(sample)
    kept = []
    for kind, samples in sorted(by_kind.items()):
        samples.sort(key=lambda s: str(s.id))
        random.Random(f"{kind}-1").shuffle(samples)
        kept += samples[:each]
    whole.dataset = MemoryDataset(kept)
    return whole
