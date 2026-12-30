---
name: agentrial
description: Tell a real improvement from luck in the results of an AI agent or a skill. Use after benchmarking a skill with and without it, after running evals twice (before and after a change of prompt, model or tool), or before saying that a skill, prompt or model is better, worse or unchanged.
---

# agentrial

Agents do not give the same result twice, so two averages differ even when nothing changed. Run the
command below before you say that something helped. It reads result files, runs no agent and needs
no API key. It needs Python 3.11 or later; if `uvx` is missing, use `pip install agentrial` and
drop the `uvx`.

## A skill, with and without it

```bash
uvx agentrial skill <workspace> --json
```

`<workspace>` is what skill-creator or agent-skills-eval leaves: a `benchmark.json`, the folder of
an iteration, or the folder that holds `iteration-1`, `iteration-2` and so on (the last one is
read). Several paths are added together, so runs made later count with the earlier ones.

Read `verdict`:

- `helps` or `hurts`: say so, with the two scores and the p-value.
- `unsure`: say that these runs cannot tell. Do not call it an improvement, however large the
  difference looks. `runs_per_case_needed` is how many runs of each case on each side would
  probably settle it. Tell the user what they would cost before you start them. If it is null,
  suggest harder test cases instead.

Then report:

- `tokens` and `seconds`, if their `p_value` is below `alpha`: what the skill costs.
- `idle_assertions`: assertions with the same result in every run. Propose harder ones.
- `left_out`: runs or cases that were not counted, if there are any.

Adding runs once, up to the number it gives, is fine. Do not add a few, look, and repeat until it
says `helps`: that finds an effect where there is none.

## Two runs of an eval

```bash
uvx agentrial compare new.json --baseline old.json
```

It reads Inspect logs, promptfoo exports, Harbor job results, JUnit XML, and CSV files with the
columns `case` and `passed`. It exits with 1 when the new run is worse beyond chance. "No change
beyond noise" does not mean that they are equal: report the smallest drop it says it could see.
