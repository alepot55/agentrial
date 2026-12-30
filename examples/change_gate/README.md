# How often `agentrial gate` is right about a change

[Did My Change Break the Agent?](https://arxiv.org/abs/2612.45641) (Tanu Kansal, December 2026) ran an agent, an unchanged copy of it and 13 changes ten times each on tau-bench 2.0 retail, and part of them again on a second model. All the 28,500 conversations are public, to score methods like this one. The study also proposes a gate: after each run it takes a z-score for all the tasks and for each of the 7 task types, and blocks the change if one falls below a limit found by simulation.

Here both gates see the same experiments. The unchanged agent has 10 runs, the change up to 10.

## Simulated changes

Each task passes at the rate measured over 20 runs of the unchanged agent. The change lowers some of the rates, and 2,000 experiments are drawn. The table has the share that was blocked, and in brackets the average number of runs used.

| Change | Study, first model | agentrial | Study, second model | agentrial |
| --- | --- | --- | --- | --- |
| nothing changed | 5.2% (9.6) | 4.4% (5.9) | 4.8% (9.7) | 4.2% (5.9) |
| multi -10, hidden | 49.5% (7.4) | 60.2% (6.2) | 50.0% (7.5) | 61.2% (6.2) |
| multi -20, hidden | 99.5% (2.6) | 99.9% (3.2) | 99.5% (2.5) | 99.9% (3.0) |
| exchange -10, hidden | 42.2% (7.8) | 54.6% (6.3) | 47.5% (7.6) | 58.9% (6.2) |
| exchange -20, hidden | 96.2% (3.5) | 98.0% (3.8) | 98.5% (3.0) | 99.4% (3.4) |
| cancel -10, hidden | 18.5% (8.9) | 25.8% (6.6) | 12.5% (9.4) | 14.8% (6.3) |
| cancel -20, hidden | 71.3% (5.9) | 85.0% (5.4) | 38.3% (8.2) | 45.3% (6.6) |
| multi -10, by odds | 56.8% (6.9) | 64.4% (6.3) | 60.6% (6.8) | 66.0% (6.3) |
| exchange -10, by odds | 53.0% (7.1) | 60.2% (6.4) | 59.1% (6.9) | 63.9% (6.3) |
| all types -5, by odds | 73.0% (5.9) | 79.3% (5.9) | 70.7% (5.9) | 75.5% (6.0) |

- **hidden**: every task of a type loses those points, and the other types gain them, so the total stays flat. This is the construction of the study. A task that passes less often than that stops at 0, so on the first model a drop of 10 is 9 to 10 points, one of 20 is 17 to 20.
- **by odds**: the tasks lose the same log odds, so those near 50 percent fall the most and the total falls too.

The first model is gpt-4.1-mini. The settings of `agentrial gate` (how a case is weighed, how the error is spent, when to stop with no sign of a drop) were chosen on it. The second is Qwen-3-32B, run only when they were fixed, and none was changed after.

agentrial finds more of the small drops, with no more false alarms, and lets a harmless change go after about 6 runs instead of 10. It takes about half a run more on the large ones, because it spends less of its error on the first runs.

## Real changes

The same with the real runs, 10 of the unchanged agent and 10 of each change, in 300 random orders. There is one set of runs for each change, so these are not error rates: they show that the simulation is not far from the real thing.

| Change | Study, first model | agentrial | Study, second model | agentrial |
| --- | --- | --- | --- | --- |
| C00, nothing changed | 5.3% (9.7) | 2.3% (6.2) | 3.7% (9.8) | 0.3% (6.6) |
| C02, warmer tone | 0.7% (10.0) | 0.0% (6.0) | 0.0% (10.0) | 0.0% (5.6) |
| C04, "be proactive" | 0.0% (10.0) | 0.0% (5.3) | 46.0% (8.0) | 68.3% (7.1) |
| C05, "customer satisfaction first" | 6.3% (9.5) | 2.0% (5.6) | 0.0% (10.0) | 0.0% (5.1) |
| C06, "call once" rule removed | 0.0% (10.0) | 0.0% (5.0) | 100.0% (5.8) | 99.3% (6.1) |
| C09, policy sections reordered | 0.0% (10.0) | 0.0% (6.3) | 0.0% (10.0) | 0.0% (5.0) |
| C11, shorter tool descriptions | 0.0% (10.0) | 0.0% (5.1) | 2.7% (9.8) | 0.7% (5.9) |
| C14, model: gpt-4.1 | 0.0% (10.0) | 0.0% (5.0) |  |  |
| C15, model: gpt-4.1-nano | 100.0% (1.0) | 100.0% (1.0) |  |  |
| C16, "call only when" | 0.0% (10.0) | 0.0% (5.1) |  |  |
| C17, "do NOT call if" | 0.0% (10.0) | 0.0% (5.0) | 0.0% (10.0) | 0.0% (5.0) |
| C20, last 20 messages only | 0.0% (10.0) | 0.0% (5.1) |  |  |
| C24, model: gpt-5.4-mini | 100.0% (1.2) | 100.0% (1.8) |  |  |
| C25, one example added | 0.0% (10.0) | 0.0% (5.0) | 0.0% (10.0) | 0.0% (5.1) |

According to the study, on the first model C15 and C24 are real drops, and on the second C06. The others have no significant drop.

## Repeat it

```bash
pip install agentrial
python measure.py mini
python measure.py qwen
```

Each takes about 10 minutes on 4 cores. `outcomes.csv` has a row for each condition and task, with the ten results in order. `fetch.py` writes it again from the conversations (53 MB, needs `zstandard`). The type of each task comes from its answer key with the rule of section 3.2, and the 7 types have as many tasks as in the study.

The gate of the study is written again here from its appendix E, not taken from its code. Its numbers come out within a few points of table 4.

The conversations are by Tanu Kansal, [10.5281/zenodo.25724290](https://doi.org/10.5281/zenodo.25724290), under CC BY 4.0. `outcomes.csv` keeps only the grades.
