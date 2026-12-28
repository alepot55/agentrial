"""Write passes.csv from the public results of the Terminal-Bench 2.0 leaderboard.

Source: huggingface.co/datasets/harborframework/terminal-bench-2-leaderboard,
Apache 2.0, at the revision below. It downloads about 1,900 small files and
takes a few minutes. Standard library only.
"""

import csv
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REVISION = "572b2614be2c0cb2527e14f5b1e4026f1072e6c1"
DATASET = "datasets/harborframework/terminal-bench-2-leaderboard"
TREE = f"https://huggingface.co/api/{DATASET}/tree/{REVISION}/"
FILES = f"https://huggingface.co/{DATASET}/resolve/{REVISION}/"
ROOT = "submissions/terminal-bench/2.0"

TASKS = 89
TRIALS = 5
MOST_WITHOUT_REWARD = 0.1


def get(url: str) -> tuple[bytes | None, str]:
    """Download a URL. Returns its body, None if missing, and its Link header."""
    for attempt in range(6):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return response.read(), response.headers.get("Link") or ""
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None, ""
        except OSError:
            pass
        time.sleep(3 * (attempt + 1))
    raise SystemExit(f"cannot download {url}")


def folders(path: str) -> list[str]:
    """List the folders inside a folder of the dataset."""
    found, url = [], TREE + urllib.parse.quote(path)
    while url:
        body, link = get(url)
        found += [x["path"] for x in json.loads(body or b"[]") if x["type"] == "directory"]
        following = re.search(r'<([^>]+)>; rel="next"', link)
        url = following[1] if following else ""
    return found


def read_json(path: str) -> dict:
    body, _ = get(FILES + urllib.parse.quote(path))
    return json.loads(body) if body else {}


def rewards_of(submission: str) -> dict[str, float | None]:
    """Reward of every trial, None for those that never reached the verifier."""
    rewards: dict[str, float | None] = {}
    for job in folders(submission):
        summary = read_json(f"{job}/result.json").get("stats", {}).get("evals", {})
        listed = {
            trial: float(reward)
            for stats in summary.values()
            for reward, trials in (stats["reward_stats"].get("reward") or {}).items()
            for trial in trials
        }
        for path in folders(job):
            trial = path.rsplit("/", 1)[1]
            if trial not in listed:
                # The summary of a resumed job misses trials that have a result
                verifier = read_json(f"{path}/result.json").get("verifier_result") or {}
                listed[trial] = (verifier.get("rewards") or {}).get("reward")
            rewards[path] = listed[trial]
    return rewards


def main() -> None:
    submissions = sorted(folders(ROOT))
    with ThreadPoolExecutor(12) as pool:
        results = list(pool.map(rewards_of, submissions))

    table: dict[str, Counter[str]] = {}
    for submission, rewards in zip(submissions, results, strict=True):
        name = submission.rsplit("/", 1)[1]
        passes: Counter[str] = Counter()
        trials: Counter[str] = Counter()
        for path, reward in rewards.items():
            # One task is written in two ways, install-windows-3.11 and 3-11
            task = path.rsplit("/", 1)[1].rsplit("__", 1)[0].replace("3-11", "3.11")
            trials[task] += 1
            passes[task] += reward == 1
        missing = sum(reward is None for reward in rewards.values())
        if len(trials) != TASKS or set(trials.values()) != {TRIALS}:
            print(f"left out, not {TRIALS} trials on each of {TASKS} tasks: {name}")
        elif missing > MOST_WITHOUT_REWARD * TASKS * TRIALS:
            print(f"left out, {missing} trials without a reward: {name}")
        else:
            table[name] = passes

    tasks = sorted({task for passes in table.values() for task in passes})
    with open(Path(__file__).parent / "passes.csv", "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["task", *table])
        writer.writerows([task, *(passes[task] for passes in table.values())] for task in tasks)
    print(f"{len(table)} systems, {len(tasks)} tasks")


if __name__ == "__main__":
    main()
