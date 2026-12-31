# agentrial

agentrial runs each test of an AI agent many times and reports the pass rate with its 95 percent confidence interval. It also takes two runs you already have, from Inspect, promptfoo, Harbor or pytest, and [says if a drop is real or noise](#compare-two-runs-of-another-tool). While you test a change, it says after each run [if you can stop](#test-a-change-run-by-run). And it says [if a skill helps](#does-your-skill-help), from the benchmark of Anthropic's skill-creator.

<p><picture>
  <source media="(min-width: 1100px) and (prefers-color-scheme: dark)" srcset=".github/readme/cases-wide-dark.svg">
  <source media="(prefers-color-scheme: dark)" srcset=".github/readme/cases-narrow-dark.svg">
  <source media="(min-width: 1100px)" srcset=".github/readme/cases-wide-light.svg">
  <img src=".github/readme/cases-narrow-light.svg" width="100%" alt="Seven tests of one agent, after 3 trials and after 20. After 3 trials six tests have passed every time, and their intervals run from 44 to 100 percent. After 20 trials the test 247 x 18 has passed 14 times, with an interval from 48 to 85 percent, two tests 19 times and four tests 20 times.">
</picture></p>

One [recorded run](examples/benchmark) of a small agent on Claude 3 Haiku. Green is the 95 percent interval of the true pass rate, the line is the rate so far. After 3 trials `247 x 18` has passed every time. After 20 it has failed six times: the model wrote 4,446 and the test expected 4446, says the note written with the run. The results file has the failed check, not the answer.

## Try it without an API key

```bash
pip install agentrial
agentrial init
agentrial run
```

`init` writes a small rule-based agent and four tests into the current folder, and `run` tries each test five times. It needs Python 3.11 or later. The last lines:

```
Overall Pass Rate: 100.0% (83.9%-100.0%)
Total Cost: $0.0000
Total Duration: 46ms
```

With your own agent every trial is a full run of it, on the API key it uses and at your expense. The run in the figure was 140 trials, one after the other: 11 cents and 15 minutes in February 2026. agentrial itself sends nothing anywhere, except when you ask for `--judge`.

## Test your own agent

An agent is a function that takes an `AgentInput` and returns an `AgentOutput`. In this one a random number stands in for the model, and sometimes it picks the wrong tool.

```python
# my_agent.py
import random

from agentrial import AgentInput, AgentOutput, TrajectoryStep
from agentrial.types import StepType

rng = random.Random(1)


def agent(input: AgentInput) -> AgentOutput:
    tool = "calculate" if rng.random() < 0.7 else "search"
    answer = "4446" if tool == "calculate" else "about 4,400"
    step = TrajectoryStep(0, StepType.TOOL_CALL, tool, {"query": input.query}, answer)
    return AgentOutput(output=answer, steps=[step])
```

```yaml
# test_product.yml
suite: product
agent: my_agent.agent
threshold: 0.9
cases:
  - name: product
    input:
      query: "What is 247 * 18?"
    expected:
      output_contains: ["4446"]
```

`agentrial run -n 20` prints a table with one row per test, then this:

```
Overall Pass Rate: 60.0% (38.7%-78.1%)
Total Cost: $0.0000
Total Duration: 17ms

Failures: product (60.0% pass rate)
  Analysis: Step 0 shows highly
significant divergence (adjusted p=0.000).
Successful runs typically use
'tool_call:calculate', while failed runs
use 'tool_call:search'.
  Most common failures: (8/20 trials)
    - Missing expected substrings:
['4446'] (8x)
```

The analysis compares the steps of the runs that passed with those of the runs that failed, using Fisher's exact test. With three or more actions at a step, it tests each action against the rest and applies a Bonferroni correction within that step. It names a step only if the difference survives the Benjamini-Hochberg correction across steps. The command exits with 1 when the pass rate is below `threshold`.

<details>
<summary>Every check a test can make</summary>
<br>

| Under `expected` | Passes when |
| --- | --- |
| `output_contains` | the output has every string of the list |
| `output_contains_any` | the output has at least one of them |
| `exact_match` | the output is this string |
| `regex` | the pattern is found in the output |
| `tool_calls` | each `tool` was called, in any order. `params_contain` is compared with its first call only |

| Beside `expected` | Passes when |
| --- | --- |
| `steps` | the step at `step_index` has this `expected_tool`, `params_contain` or `output_contains`. A step the agent never reached is skipped |
| `max_cost` | the trial cost at most this many dollars |
| `max_latency_ms` | the trial took at most this long |

The same checks in Python, on one output:

```python
from agentrial import AgentInput, expect
from my_agent import agent

check = expect(agent(AgentInput(query="What is 247 * 18?")))
check.succeeded().tool_called("calculate").cost_below(0.15).latency_below(5000)
assert check.passed(), check.get_failures()
```

As a pytest test, which receives the results of all its trials. This one fails, because the agent misses the tool in 8 trials of 20:

```python
from agentrial.pytest_plugin import agent_test

@agent_test(agent="my_agent.agent", query="What is 247 * 18?", trials=20)
def test_uses_the_calculator(agent_result):
    assert agent_result.tool_called_in_all("calculate")
```

</details>

<details>
<summary>LangGraph, CrewAI, OpenAI Agents and other frameworks</summary>
<br>

```python
from agentrial.runner.adapters import wrap_langgraph_agent

agent = wrap_langgraph_agent(compiled_graph)
```

Each adapter was run in December 2026 with the version shown and a scripted model.

| Framework | Function, and what it records |
| --- | --- |
| LangGraph 1.3 | `wrap_langgraph_agent`: steps. Tokens and cost with Anthropic models, 0 for both with OpenAI models |
| OpenAI Agents SDK 0.29 | `wrap_openai_agent`: steps and tokens |
| CrewAI 1.15 | `wrap_crewai_agent`: one step per task, and tokens |
| AutoGen 0.7 | `wrap_autogen_agent`: one step per message |
| smolagents 1.20 and 1.26 | `wrap_smolagents_agent`: steps and tokens |
| Pydantic AI 0.5 and 2.84 | `wrap_pydantic_ai_agent`: steps and tokens |

A CrewAI crew keeps counting tokens from one trial to the next, and an AutoGen agent remembers the earlier trials. Build them inside the function:

```python
def agent(input):
    return wrap_autogen_agent(build_my_agent())(input)
```

For any other agent fill in the `AgentOutput` yourself, with `metadata=AgentMetadata(total_tokens=..., cost=...)` for tokens and cost. `calculate_cost(model, input_tokens, output_tokens)` in `agentrial.runner.adapters` knows 45 model names at their price of February 2026. An unknown name gets the price of its family, or 1 dollar per million tokens in and 3 out.

</details>

## Does your skill help?

Anthropic's skill-creator tries a skill with and without it and reports two averages. `agentrial skill` reads the same folder and says if the difference is more than luck. It runs no agent and needs no API key.

```bash
agentrial skill my-skill-workspace/
```

```
3 test cases, 9 runs of without_skill and 9 of with_skill
Read from my-skill-workspace/iteration-1

Cannot tell yet: assertions passed 64% to 82% (+18 points, p 0.121)
A skill that does nothing moves the score this much, up or down, 12% of the time. If it is
real, about 7 runs of each case on each side would show it. More cases do the same.
Tokens per run: 3,973 to 5,293 (+33%, p <0.001)
```

The scores in this example are made up. Below these lines it prints the runs of each case, and the assertions that gave the same result every time.

Take a skill that does nothing and test it the usual way, 3 cases and 3 runs on each side. One time in five it looks at least 10 points better, on the public trials of SkillsBench. `agentrial skill` calls it helpful less than 1 time in 100. [How it was measured](examples/skill_luck).

[Try it in the browser](https://alepot55.github.io/agentrial/), on a skill that does nothing or on your own `benchmark.json`. Nothing is uploaded.

When it cannot tell, it says how many runs would. Give it the new ones together with the old: `agentrial skill first/ second/`. It also reads the folders of agent-skills-eval. With `--strict` the exit code is 0 only if the skill helps.

To let your coding agent do it, copy [the skill](skills/agentrial/SKILL.md) into its skills folder:

```bash
mkdir -p ~/.claude/skills/agentrial
curl -o ~/.claude/skills/agentrial/SKILL.md https://raw.githubusercontent.com/alepot55/agentrial/main/skills/agentrial/SKILL.md
```

<details>
<summary>How it works</summary>

The assertions of one run stand or fall together, so the unit is the run. If the skill does nothing, the runs of a test case could have been dealt to the two sides in any other way. The p-value is the share of all the ways to deal them, over all the cases, that give a difference at least as large. It is counted exactly. With 3 runs on each side one case is never enough, whatever the scores: it takes at least two.

</details>

## Compare two runs of another tool

`agentrial compare` takes the result files of two runs and says if the difference is more than noise. It runs no agent and needs no API key.

```bash
agentrial compare new.json --baseline old.json
```

```
2 test cases in both runs, 40 trials before and 40 now

No change beyond noise: average pass rate 100.0% to 87.5% (-12.5 points, p 0.056)
With these trials only a measured drop of about 15.0 points or more counts. A smaller one can be real and stay unseen.
```

This is a promptfoo export of two tests, each repeated 20 times. The exit code is 0 here, 1 when the new run is worse, 2 when the files cannot be compared.

| Tool | File |
| --- | --- |
| [Inspect](examples/inspect_gate) | the log, `.json` or `.eval`. For `.eval` the `inspect-ai` package has to be installed |
| promptfoo | `promptfoo eval --repeat 5 --no-cache -o run.json` |
| Harbor, which runs Terminal-Bench | `result.json` of the job |
| pytest, and what runs on it | `pytest --junitxml=run.xml`, with `--count 5` if pytest-repeat is there |
| agentrial | `agentrial run -o run.json` |
| anything else | a CSV with the columns `case` and `passed`, one row per trial, and `group` if you like |

Why a fixed limit is not enough: take one agent, run it twice on the 89 tasks of Terminal-Bench 2.0 and change nothing. One time in three the second score is at least 2 points lower, one in ten at least 5. This comes from the public trials of 67 systems on its leaderboard. On the same pairs `agentrial compare` calls the second run worse about 1 time in 100. [How it was measured](examples/noise_floor).

Several files on one side are added together: `agentrial compare new-1.xml new-2.xml -b old-1.xml -b old-2.xml`.

<details>
<summary>How it decides</summary>
<br>

Each test is compared with itself. If nothing changed, its passes fall on either run by chance, so their number in the new run is hypergeometric. The p-value comes from the exact distribution of the sum over all the tests. With one test this is Fisher's exact test, with one trial per test McNemar's. It needs no repetitions, but every test must be in both runs: the others are left out, and counted.

Single tests are checked too, with Fisher's exact test and the Benjamini-Hochberg correction. The run is worse if the total or a single test is.

In 1,500 simulated pairs of runs with no difference, 7 tests of 20 trials each, it called the new one worse in 1.9 percent. With every pass rate 10 points lower it found the drop in half of them.

The result is about these tests. It does not say how the agent does on others.

</details>

## Test a change, run by run

You changed a prompt, a tool or the model. Run the benchmark again, and after each run ask what to do:

```bash
agentrial gate new-*.csv -b old.csv --budget 10
```

```
114 test cases, 1,140 trials before and 228 now, in 2 of at most 10 runs

Worse, seen at run 2: all the cases 54.6% to 44.7% (-9.9 points)
```

These are real runs: Qwen-3-32B on tau-bench 2.0, after one rule was taken out of its instructions. There are three answers:

| Exit code | Answer |
| --- | --- |
| 1 | worse: something dropped beyond chance |
| 0 | no sign of a drop: you can stop, from half of the budget on |
| 3 | not clear yet: run it again |

2 is for files that cannot be compared. `old.csv` has all the runs of the unchanged agent, ten if you can: you make them once. Each file of the change is one run, from any tool of the table above.

It looks at all the test cases together and at each group of them, because a drop in one kind of task can hide behind a flat total. The group is the `group` column of a CSV, the suite of an agentrial report, a field of the metadata with `--group-field` (Inspect and promptfoo), or what `--group-by '^[^/]+'` finds in the names.

It was measured on the [28,500 public conversations](examples/change_gate) of a study of December 2026, next to the gate that the study proposes. On the model that was not used to choose the settings:

| The change | Blocked by the study's gate | Blocked by agentrial |
| --- | --- | --- |
| does nothing | 4.8%, after 9.7 runs | 4.2%, after 5.9 runs |
| 10 points lost in one group of 30 cases | 50% | 61% |
| 10 points lost in one group of 24 | 47% | 59% |
| 20 points lost in one group of 8 | 38% | 45% |

A large drop takes it a little longer: 3.0 runs in place of 2.5 for 20 points in the group of 30.

<details>
<summary>How it decides</summary>
<br>

If the change does nothing, the passes of a test case could have come in any order over its trials, old and new. So the trials of each case are shuffled 10,000 times, and the largest drop over all the groups is compared with those of the shuffles. Cases that almost always pass weigh more, because there a failure says more.

Looking after each run would raise the false alarms. The runs share one error level of 5 percent (`--alpha`), and each may use a part of it that grows with the runs done. So choose `--budget` before the first run and keep it.

"No sign of a drop" is not a proof that there is none. A drop of 10 points in a group of 8 cases is seen about 1 time in 5. The trials of different cases are taken as independent: if a service is down for a whole run, leave that run out.

</details>

## Pass, fail or unsure

The table gives each test a verdict, read from its interval:

| Verdict | The interval is |
| --- | --- |
| pass | all at or above `threshold` |
| fail | all below it |
| unsure | on both sides: the trials are too few to tell |

A test that fails fails the suite, even when the other tests keep the average above the threshold. For a test that is unsure the output says about how many trials would settle it, if the pass rate stays the same. In the first figure, with a threshold of 80 percent, `247 x 18` is unsure after 20 trials: it needs about 62.

An unsure test does not change the exit code. With `agentrial run --strict` it does.

| Exit code | Meaning |
| --- | --- |
| 0 | every suite passed |
| 1 | a suite failed |
| 2 | a suite could not be loaded, so it was never tested |

Each test is judged on its own interval, at 95 percent. A test whose true pass rate is exactly the threshold comes out as a fail by chance in 2 to 9 runs of 100, depending on the threshold and the trials (from 5 to 100). With many tests, keep the threshold a little below what the agent really does.

## Stop when it is sure

```bash
agentrial run --until-sure --trials 100
```

Each test runs until its verdict is sure, up to 100 trials. A test that always passes stops after 20 with a threshold of 80 percent, one that always fails after 3.

Doing this by hand, reading the interval after each trial and stopping when it clears the threshold, is not safe. With a true pass rate exactly at 80 percent and up to 200 trials, it called the test a fail in 22 percent of 1,000 simulations. `--until-sure` uses a test made to be read at every trial, and was wrong in 3 percent. Its limit is 5 percent for each kind of mistake.

A pass rate close to the threshold can use all the trials and stay unsure. The suite fails if a test fails, and the average is not looked at, because the tests have different numbers of trials.

## How many trials

<p><picture>
  <source media="(min-width: 1100px) and (prefers-color-scheme: dark)" srcset=".github/readme/trials-wide-dark.svg">
  <source media="(prefers-color-scheme: dark)" srcset=".github/readme/trials-narrow-dark.svg">
  <source media="(min-width: 1100px)" srcset=".github/readme/trials-wide-light.svg">
  <img src=".github/readme/trials-narrow-light.svg" width="100%" alt="The interval of the test 247 x 18 after each of its 20 trials. It starts from 21 to 100 percent after one pass, reaches 57 to 100 after five, and ends from 48 to 85 percent. Trials 6, 10, 11, 13, 16 and 20 failed.">
</picture></p>

`247 x 18` again, one column for each trial, from 0 to 100 percent. The row underneath marks the six that failed.

The interval in percent, for a test that always passes and for one that passes 9 times in 10:

| Trials | All pass | 9 in 10 pass |
| --- | --- | --- |
| 10 | 72 to 100 | 60 to 98 |
| 20 | 84 to 100 | 70 to 97 |
| 50 | 93 to 100 | 79 to 96 |
| 100 | 96 to 100 | 83 to 94 |

The default is 10. Set it with `-n`, with `trials:` in the suite file, or with `trials:` in `agentrial.yml`, in this order. These are Wilson intervals, which hold up when the count is small or the rate is near 100 percent.

Identical runs differ even at settings meant to be deterministic: over ten of them, [Atil et al.](https://arxiv.org/abs/2408.04667) saw accuracy move by up to 15 percent.

## Catch a regression

```bash
# save today's behaviour
agentrial snapshot update -n 20
# exits with 1 if a pass rate fell
agentrial snapshot check -n 20
```

The snapshot is a JSON file in `.agentrial/snapshots`, to commit with the code. `check` compares pass rates with Fisher's exact test, cost and latency with Mann-Whitney U, and corrects for the number of comparisons. Only a lower pass rate makes it fail. `agentrial run` makes the same comparison when it finds a snapshot.

<details>
<summary>In GitHub Actions</summary>
<br>

```yaml
name: agent tests
on: [push, pull_request]
jobs:
  agentrial:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install agentrial -e .
      - run: agentrial run -n 20 -o results.json
        env:
          ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
```

The repository is also an action, `alepot55/agentrial@v0.6.0`, which posts the table as a comment on the pull request if the job has `pull-requests: write`. Its inputs are `trials` (10), `threshold` (0.9), `config` (`agentrial.yml`), `test-path` (`tests/`), `python-version` (3.11) and `post-comment` (true).

</details>

## Limits

- **Cost is often 0.** Of the adapters above only LangGraph reported it, and only with Anthropic models. Where it is 0, `max_cost` never fails.
- **Trials run one at a time** unless you ask for more with `-j`. They are then threads of one process, so the agent must not keep anything from a trial to the next.
- **Version 0.6.0 is an alpha.**

## Reference

<details>
<summary>Every command</summary>
<br>

| Command | What it does |
| --- | --- |
| `init` | Writes the sample agent, its tests and `agentrial.yml` |
| `run [path]` | Runs the file given, or every `test_*.yml` here and in `tests/`. Exits with 1 below the threshold, with 2 if a suite does not load |
| `snapshot update`, `snapshot check` | Saves a baseline, or compares with it. `check` exits with 2 if there is no baseline |
| `skill workspace/` | Says if a skill helps, from the results of skill-creator or agent-skills-eval. Options: `--strict`, `--json`, `--baseline` for a benchmark with both `without_skill` and `old_skill`, `--alpha` |
| `compare new.json -b old.json` | Tells a regression from noise, on the results of agentrial or of another tool. Options: `--scorer` for Inspect, `--pass-score` for Inspect and Harbor, `--errors-fail` for Inspect and promptfoo, `--alpha` |
| `gate new-*.json -b old.json --budget 10` | After each run of a change, says if it made something worse, if you can stop, or to run it again. Options: `--group-by`, `--group-field`, `--json`, and those of `compare` |
| `baseline results.json` | Copies a report to `baseline.json` |
| `ars results.json` | One score from 0 to 100: pass rate 40, consistency between tests 20, and 10 each for cost, latency, steps and recovery. Recovery counts the tests with both passes and failures, so a run with no failure gets at most 90 |
| `pareto --models a,b` | Runs the first suite once per name and shows which ones no other beats on both cost and pass rate. Your agent must read the name from `input.context["model"]` |
| `prompt track`, `diff`, `list` | Keeps the versions of a prompt file in `.agentrial/prompts` |
| `security scan --mcp-config f.json` | Looks for 6 kinds of risk in the MCP tools the file describes: prompt injection, names that imitate known tools, hidden permissions, dangerous pairs of tools, write tools on a read-only server, credentials in clear. A file that only names its servers has no tools to check, and passes |
| `monitor --baseline s.json` | Prints the settings of the drift detectors. They run from Python, one observation at a time |
| `publish`, `verify` | Saves a result with a checksum in `~/.agentrial/registry`, and checks it. The suite is stored as `unknown`, so verify with `--suite-name unknown` |
| `packs list` | Lists the test packs installed as Python entry points |
| `dashboard` | Serves a JSON API on port 8080, documented at `/docs`. It has no login, and refuses requests from other websites. It answers to `localhost` and to IP addresses, other names go in `--allowed-host`. Needs `pip install "agentrial[dashboard]"` |
| `config` | Prints the configuration in use |

| Option of `run` | What it does |
| --- | --- |
| `-n`, `--trials` | Trials per test |
| `-j`, `--parallel` | Trials of a test that run at once. With `--until-sure` the verdict is read after each batch of them |
| `-t`, `--threshold` | Lowest pass rate that succeeds. Without it, the one in the suite file, then in `agentrial.yml`, then 0.85 |
| `--strict` | Fails when a test is unsure |
| `--until-sure` | Stops each test once its verdict is sure. `-n` is then the limit |
| `-o`, `--output` | Saves a JSON report of all the suites, with every trial and its steps, and bootstrap intervals for cost and latency |
| `-c`, `--config` | Reads another file in place of `agentrial.yml` |
| `--flamegraph`, `--html f.html` | Shows the pass rate at each step, in the terminal or in a page |
| `--judge` | Scores the last output of each test from 1 to 5. With `agentrial[judge]` and an OpenAI key the judge is `gpt-4o-mini`, without the package it is a rule on length and error words. It does not change the exit code |
| `--update-snapshots` | Saves the run as the new baseline |
| `--json` | Prints the report after two lines of text. To parse it use `-o` |

</details>

<details>
<summary>From Python: drift, judges, several agents</summary>
<br>

- `DriftDetector` in `agentrial.monitor` takes one `Observation` at a time and returns alerts. CUSUM, Page-Hinkley and a sliding window watch the pass rate, Kolmogorov-Smirnov watches cost and latency.
- `LLMJudge` in `agentrial.evaluators.llm_judge` is a judge with your own `llm_fn`: repeated scores and their interval, the agreement between them, and a correction for bias if you give it labelled examples.
- `evaluate_multi_agent` in `agentrial.evaluators.multi_agent` says which agents took part, which tool calls were repeated, how far a failure spread and how many tokens went into changes of agent.
- `OTelTrajectoryCapture` in `agentrial.runner.otel` turns OpenTelemetry spans into steps. It works once per process, so it records the first trial only.
- `compute_cost_per_correct` in `agentrial.metrics.basic` divides the cost by the trials that passed.

</details>

<details>
<summary>Repeat the recorded run</summary>
<br>

```bash
git clone https://github.com/alepot55/agentrial
cd agentrial
pip install agentrial anthropic
export ANTHROPIC_API_KEY=...
export AGENT_MODEL=claude-haiku-4-5-20251001
agentrial run examples/benchmark/agentrial.yml -n 20 -o results.json
```

The model of the figure, `claude-3-haiku-20240307`, was retired on 20 April 2026, so a new run uses another one and gives other numbers. The recorded trials are in [results_haiku.json](examples/benchmark/results_haiku.json), and [draw.py](.github/readme/draw.py) draws both figures from them.

</details>

<details>
<summary>Work on the code</summary>
<br>

```bash
git clone https://github.com/alepot55/agentrial
cd agentrial
pip install -e ".[dev,dashboard]" httpx
pytest
ruff check agentrial tests
```

This runs 576 tests. Without the dashboard packages it runs 549 and skips the file that tests its API. See [CONTRIBUTING.md](CONTRIBUTING.md) and the [changelog](CHANGELOG.md).

</details>

There is a [VS Code extension](https://marketplace.visualstudio.com/items?itemName=alepot55.agentrial-vscode) with the suites in the sidebar, and the [package is on PyPI](https://pypi.org/project/agentrial/).

[MIT licence](LICENSE). Written by [Alessandro Potenza](https://alepot55.github.io/alepot55/projects/agentrial/).
