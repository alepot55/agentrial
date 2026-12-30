"""Write scores.csv from the public trials of SkillsBench 1.1.

Source: huggingface.co/datasets/benchflow/skillsbench-leaderboard, Apache 2.0,
at the revision below. Standard library only.
"""

import csv
import json
import urllib.request
from collections import defaultdict
from pathlib import Path

REVISION = "f104580363a9642563593c475620196ecd36687d"
URL = (
    "https://huggingface.co/datasets/benchflow/skillsbench-leaderboard/resolve/"
    f"{REVISION}/analysis/skillsbench/v1.1/official-selected/selected_runs.jsonl"
)
TRIALS = 3
# The third model of the file has all three trials without skills on one task only
MODELS = ("gemini-3.5-flash", "minimax-m3")


def main() -> None:
    """Keep the tasks with all three trials, of the models that have most of them."""
    with urllib.request.urlopen(URL, timeout=120) as response:
        runs = [json.loads(line) for line in response]
    scores = defaultdict(list)
    for run in sorted(runs, key=lambda r: r["trial_id"]):
        if run["model"] in MODELS:
            scores[run["model"], run["mode"], run["task"]].append(run["reward"])

    with open(Path(__file__).parent / "scores.csv", "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["model", "skills", "task", "score_1", "score_2", "score_3"])
        for (model, mode, task), rewards in sorted(scores.items()):
            if len(rewards) == TRIALS:
                writer.writerow([model, mode, task, *rewards])


if __name__ == "__main__":
    main()
