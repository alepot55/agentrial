# The same agent, run twice on Terminal-Bench 2.0

With one trial per task, the second run scores at least 2 points lower one time in three. Nothing changed in between.

<p><picture>
  <source media="(min-width: 1100px) and (prefers-color-scheme: dark)" srcset="../../.github/readme/noise-wide-dark.svg">
  <source media="(prefers-color-scheme: dark)" srcset="../../.github/readme/noise-narrow-dark.svg">
  <source media="(min-width: 1100px)" srcset="../../.github/readme/noise-wide-light.svg">
  <img src="../../.github/readme/noise-narrow-light.svg" width="100%" alt="How the score changes from a run to the next of the same system, one column for each task won or lost out of 89. The columns fall off evenly on both sides of no change. 33 percent of the second runs are at least 2 points lower.">
</picture></p>

The data is the public [Terminal-Bench 2.0 leaderboard](https://huggingface.co/datasets/harborframework/terminal-bench-2-leaderboard) (Apache 2.0, revision `572b261`). Each system there tried each of the 89 tasks 5 times. Two of these trials differ only by chance, so splitting them at random gives pairs of runs with no change in between: 2,000 pairs for each of 67 systems. The figure has the exact chances, the table comes from the pairs.

| The second run is | 1 trial per task | 2 trials per task |
| --- | --- | --- |
| lower by 1 point or more | 43.6% | 37.3% |
| lower by 2 points or more | 32.8% | 23.6% |
| lower by 3 points or more | 23.4% | 13.3% |
| lower by 5 points or more | 10.1% | 4.6% |
| lower by 10 points or more | 1.0% | 0.1% |
| called worse by `agentrial compare` | 1.1% | 2.1% |

`agentrial compare` takes two result files and tests each task against itself. The caution has a price. With one trial per task a measured drop has to reach about 10 points to count, with two about 7 (medians over the systems). Smaller real drops go unseen until there are more trials.

## What it does not say

- This is version 2.0 of the benchmark. The current one is [4.1](https://www.tbench.ai/news/terminal-bench-4-1), with 66 tasks, and it was not measured here.
- The tasks are the same in both runs. How the score would move on other tasks is a different question, and a larger number.
- The trials of a system were run close in time. A model that its provider changes in the meantime is not in here.
- 8 of the 75 submissions are left out: 5 do not have 5 trials on each task, 3 have no reward for more than a tenth of their trials. Elsewhere a trial without a reward counts as failed.

## Repeat it

```bash
python examples/noise_floor/measure.py   # 15 seconds, from passes.csv
python examples/noise_floor/fetch.py     # writes passes.csv again, about 3 minutes
```
