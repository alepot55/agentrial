# A skill that does nothing

Test it on 3 cases, 3 runs each with it and 3 without, as is usual. One time in five it looks at least 10 points better.

The runs come from [SkillsBench 1.1](https://huggingface.co/datasets/benchflow/skillsbench-leaderboard) (Apache 2.0, revision `f104580`), which tried each task 3 times with skills and 3 times without. Here both sides are drawn from the same 3 trials of a task, so nothing differs between them.

| 3 runs of each case on each side | 3 cases | 5 cases | 10 cases |
| --- | --- | --- | --- |
| looks 10 points better or more | 22.2% | 13.3% | 9.0% |
| looks 20 points better or more | 8.0% | 3.9% | 0.3% |
| called helpful by `agentrial skill` | 0.2% | 0.3% | 0.8% |

The caution has a price. These are the real skills of the benchmark against no skills, and how often so few runs are enough to see that they help:

| Model | Gain over all the tasks | 3 cases | 5 cases | 10 cases |
| --- | --- | --- | --- | --- |
| Gemini 3.5 Flash | +8.1 points | 5% | 11% | 23% |
| MiniMax M3 | +24.1 points | 19% | 36% | 63% |

So "cannot tell yet" is the usual answer to a small benchmark. It comes with the number of runs that would settle it.

## What it does not say

- Three trials show little of how much a task varies: one that passed three times counts here as one that always passes. The real chance of a lucky 10 points is probably higher.
- The score of a task is almost always 0 or 1. A skill graded by many independent assertions moves less.
- Two models only, the ones with all three trials on most tasks: 87 and 85 tasks for Gemini 3.5 Flash, with and without skills, 77 and 79 for MiniMax M3. The gain is over the tasks that have both.

## Repeat it

```bash
python examples/skill_luck/measure.py   # 10 seconds, from scores.csv
python examples/skill_luck/fetch.py     # writes scores.csv again
```
