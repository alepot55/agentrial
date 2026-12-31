# Did a change make it worse? Ask after each run of an Inspect eval

Two runs of the same eval never give the same score. `agentrial gate` reads the logs that [Inspect](https://inspect.aisi.org.uk) leaves and says if a change to a prompt, a tool or a model made something worse, or if the difference is luck. It looks at the whole eval and at each group of samples, because a drop in one kind of task can hide behind a flat total.

```bash
pip install agentrial inspect-ai

# ten runs of what you have now, made once
for i in $(seq 10); do inspect eval my_eval.py --model $OLD --log-dir old; done

# then the change, one run at a time, until it knows
for i in $(seq 10); do
  inspect eval my_eval.py --model $NEW --log-dir new
  agentrial gate new/*.eval $(printf -- '-b %s ' old/*.eval) --budget 10 --group-field category
  [ $? -eq 3 ] || break
done
```

- `--group-field` is the field of the sample metadata that names its group, the same you would give to `grouped()`.
- `--budget` is the most runs you will make. Choose it before the first one.
- It stops with 1 if something got worse, 0 if there is no sign of it, 3 if it takes one more run.
- A sample that ended in an error, or that the scorer left unscored, is not counted. The number is printed for both sides, and `--errors-fail` counts them as failures.
- A score from 0 to 1 needs `--pass-score`, where a pass starts. With several scorers, `--scorer` picks one.
- Files in `.eval` format are read from their summaries, so large transcripts are not loaded.

For two logs you already have, with or without epochs: `agentrial compare new.eval -b old.eval`.

## On a real model

`tools.py` takes 140 cases of [BFCL](https://gorilla.cs.berkeley.edu/leaderboard.html), the public benchmark of tool calls, 20 for each of 7 kinds. The model is Qwen2.5-1.5B-Instruct, compressed to 4 bits, on a CPU, at temperature 0.7. It ran them 10 times unchanged, then 10 times for each change. The changes, the number of runs and the command were fixed before the first of these runs.

With nothing changed, one run gave 66% and another 74%.

| Change | Points moved, in 10 runs | What the gate said |
| --- | ---: | --- |
| Asked to be friendly and greet the user | -13.8 | worse, at run 1 |
| Compressed to 2 bits | -42.1 | worse, at run 1 |
| Asked to check that nothing is missing | -1.3 | no sign of a drop, at run 6 |
| Temperature 1.0 | -1.8 | no sign of a drop, at run 10 |
| Nothing | +1.1 | no sign of a drop, at run 5 |

The friendly model greets, explains what it is about to do, and often stops there: when a tool was needed it called none 30% of the time, up from 7%. The cases that need no tool did not move.

The gate of [a study on the same question](https://arxiv.org/abs/2612.45641), rebuilt here, also sees the two large drops at run 1. The difference is in the changes that do no visible harm. With the runs in 300 random orders:

| Change | agentrial blocks | after | the study blocks | after |
| --- | ---: | ---: | ---: | ---: |
| Asked to check that nothing is missing | 0% | 7.1 runs | 9.3% | 9.3 runs |
| Temperature 1.0 | 5.7% | 8.2 runs | 5.0% | 9.7 runs |
| Unchanged runs, dealt to the two sides at random | 5.3% | 5.7 runs | 5.7% | 9.6 runs |

The last row counts false alarms, and both gates aim at 5%.

What this does not show:

- It is one small model on one benchmark, and each case is a single answer, not a long task.
- "No sign of a drop" is not a proof that there is none. Two of the changes lost 5 to 7 points in `parallel_multiple`, and 10 runs of 20 cases cannot tell that from luck.
- The random orders reuse the same runs, so they say how much the order matters, not how other runs would go.

`python measure.py` prints these numbers from `outcomes.csv`, which has the result of every case in every run.
