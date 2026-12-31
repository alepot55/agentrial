# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.6.0] - 2026-12-31

### Added
- `agentrial gate --group-field kind` takes the group of a case from its metadata, in Inspect logs and
  promptfoo exports.
- `--errors-fail` counts the trials that ended in an error as failed, in `gate` and `compare`. Without it
  they are left out, as before.
- `gate` says how many trials ended in an error, and if the Inspect logs are of tasks with different names.
- `examples/inspect_gate`: a guide for Inspect, with what the gate said of 60 real runs of a model on BFCL.

### Changed
- `.eval` logs are read from their summaries, without loading the transcripts.

### Fixed
- An Inspect sample with no score counted as a failure. It is left out, as Inspect's own metrics do.
- Inspect scores written as `yes`, `no`, `true`, `false` or as a number in a string are read.

## [0.5.0] - 2026-12-31

### Added
- `agentrial gate` judges a change while its runs come in: it blocks it, lets it go, or asks for one more
  run. It tests all the cases together and each group of them.
- `examples/change_gate`: how often it is right, on 28,500 public conversations of tau-bench 2.0.
- `agentrial run -j 8` runs the trials of a test case at once.
- CSV files can have a `group` column.
- The page of `agentrial skill` is online, at https://alepot55.github.io/agentrial/. It tests a skill that
  does nothing on public runs, and draws the difference among all those that luck can give.

### Changed
- `parallel` in `agentrial.yml` works. It was read and ignored.

### Fixed
- `agentrial run -o` keeps all the suites. It saved only the last one. With several, the names of the
  test cases start with their suite.

## [0.4.0] - 2026-12-30

### Added
- `agentrial skill` says if a skill helps, hurts, or cannot be told from luck. It reads the results of
  Anthropic's skill-creator and of agent-skills-eval, and also judges the tokens and the time. When
  it cannot tell, it estimates how many runs would.
- `skills/agentrial`: a skill that makes a coding agent check its benchmarks before calling them an
  improvement.
- `site`: a page that gives the same verdict in the browser, from a `benchmark.json`.
- `examples/skill_luck`: how often a skill that does nothing looks better, on the public trials of
  SkillsBench.

## [0.3.1] - 2026-12-30

### Security
- While `agentrial dashboard` was running, a website open in the same browser could read its data and
  add to it. Requests from other sites are now refused, and so are host names other than `localhost`:
  add yours with `--allowed-host`. Found by OrbisAI Security.

### Fixed
- The step named as the cause of the failures could change from a run to the next when several
  actions were equally common ([#14](https://github.com/alepot55/agentrial/pull/14), by [DX39062](https://github.com/DX39062)).

## [0.3.0] - 2026-12-28

### Added
- Each test case gets a verdict from its confidence interval: pass, fail, or unsure when the
  threshold falls inside the interval. For an unsure one the output estimates how many trials
  would settle it. The verdict is also in the JSON report.
- `agentrial run --strict` fails when a test case is unsure.
- `agentrial run --until-sure` stops each test case once there is enough evidence, with a test that
  can be read after every trial.
- `examples/noise_floor`: how far the score of 67 systems on Terminal-Bench 2.0 moves between two
  runs with no change.
- `agentrial compare` reads the results of other tools: Inspect logs, promptfoo exports,
  Harbor job results, JUnit XML and CSV files. It also says the smallest measured drop that would have counted.

### Changed
- A suite fails when one test case is below the threshold beyond doubt, even if the average of
  the suite is above it.
- `agentrial run` exits with 2 when a suite cannot be loaded. It printed an error and exited
  with 0.
- `agentrial snapshot check` exits with 2 when a suite has no snapshot. It exited with 0.
- `agentrial compare` uses an exact test over all the test cases, and Fisher's test on each one. It
  called a regression any fall of more than 10 points.
- The results table fits in 80 columns.
- The GitHub action installs the version of its own tag, and its comment has the verdict of each test.
  It installed the latest release.

### Fixed
- `trials` in a suite file was ignored on the command line, and `threshold` in `agentrial.yml`
  was ignored everywhere. The order is now command line, suite file, `agentrial.yml`, default.
  A `Suite` built in Python uses its own `trials`, 10 if it does not set them.
- `snapshot update`, `snapshot check` and `pareto` crashed with `--config`.
- The `config` input of the GitHub action was ignored.
- The links and the pictures of the README did not work on PyPI.
- The Pydantic AI adapter failed on every trial with version 0.6 and later.
- The smolagents adapter recorded no steps with version 1.21 and later.

## [0.2.0] - 2026-02-06

### Added
- **Agent Reliability Score (ARS)**: Composite 0-100 reliability metric with 6 weighted components (accuracy, consistency, cost efficiency, latency, trajectory quality, recovery). CLI: `agentrial ars`
- **Benchmark Registry**: Publish and verify evaluation results with SHA-256 integrity (`agentrial publish`, `agentrial verify`)
- **Eval Packs**: Plugin infrastructure for domain-specific evaluation packages via Python entry points (`agentrial packs list`)
- **VS Code Extension**: Marketplace-ready extension with suite explorer, flame graph viewer, snapshot comparison, security scan
- **45+ model pricing**: Expanded cost tracking to cover Anthropic, OpenAI, Google, Mistral, Meta, DeepSeek models
- **CLI integration tests**: 15 commands verified with automated testing
- **Reporter tests**: Terminal and JSON reporter coverage
- **OTel tests**: OpenTelemetry span capture verification
- **Dashboard store tests**: Persistence layer coverage

### Fixed
- `action.yml` default config changed from `agenteval.yml` to `agentrial.yml`
- Legacy `agenteval` references removed from config.py and github_action.py
- VS Code extension `compareSnapshot()` implemented (was stub)
- VS Code extension threshold now configurable (was hardcoded 85%)

### Changed
- Test count: 349 → 438
- Total CLI commands: 10 → 15
- Model pricing table: 20 → 45 models

## [0.2.0-alpha.2] - 2026-02-06

### Fixed

- **CLI crash on pytest files**: `agentrial run` no longer crashes when encountering
  pytest files that use `importorskip` or raise `BaseException` subclasses.
- **Noisy auto-discovery**: `agentrial run` without arguments now only discovers YAML
  test files (`test_*.yml`, `test_*.yaml`), avoiding false positives from pytest files.
  Python suite files can still be passed explicitly.
- **6 ruff lint errors**: Fixed unused variables (`detector`, `loop`, `original_emit`),
  missing `import logging`, and E402 import ordering in test files.

## [0.2.0-alpha.1] - 2026-02-06

### Added

- **Trajectory Flame Graphs** (`agentrial.reporters.flamegraph`): SVG visualization of agent
  execution trajectories with collapsible stack frames.
- **Statistical Snapshot Testing** (`agentrial.snapshots`): Golden-file regression testing with
  configurable tolerance via Mann-Whitney U and Fisher exact tests.
- **Calibrated LLM-as-Judge** (`agentrial.evaluators.llm_judge`): Multi-rubric evaluation with
  inter-rater reliability (Krippendorff's alpha) and bias detection.
- **Multi-Agent Evaluation** (`agentrial.evaluators.multi_agent`): Evaluate multi-agent systems
  with per-agent trajectory tracking and interaction metrics.
- **Framework Adapters**: First-class support for 6 agent frameworks:
  - LangGraph (`agentrial.runner.adapters.langgraph`)
  - CrewAI (`agentrial.runner.adapters.crewai`)
  - AutoGen (`agentrial.runner.adapters.autogen`)
  - Pydantic AI (`agentrial.runner.adapters.pydantic_ai`)
  - OpenAI Agents SDK (`agentrial.runner.adapters.openai_agents`)
  - smolagents (`agentrial.runner.adapters.smolagents`)
- **MCP Security Scanner** (`agentrial.security.scanner`): Static analysis for MCP server
  configurations detecting prompt injection, tool shadowing, credential exposure, rug pulls,
  dangerous combinations, and permission escalation.
- **Pytest Plugin** (`agentrial.pytest_plugin`): `@agent_test` decorator for writing agent tests
  with automatic trajectory capture and statistical assertions.
- **Cost-Accuracy Pareto Frontier** (`agentrial.pareto`): Multi-objective optimization analysis
  with dominated-solution pruning and frontier visualization.
- **Prompt Version Control** (`agentrial.prompts`): Git-inspired prompt versioning with diff,
  track, and list operations.
- **Production Drift Detection** (`agentrial.monitor`): Real-time monitoring with CUSUM,
  Page-Hinkley, Kolmogorov-Smirnov, and sliding window detectors.
- **Cloud Dashboard** (`agentrial.dashboard`): FastAPI-based web dashboard for viewing evaluation
  results, with persistent storage and REST API.
- **VS Code Extension** (`vscode-extension/`): TypeScript scaffold for IDE integration.

### Changed

- Renamed package from `agenteval` to `agentrial`.
- `FunctionAdapter` now returns `success=False` when the wrapped function returns `None`.
- `wrap_smolagent` renamed to `wrap_smolagents_agent` (old name kept as alias).
- `snapshot update`, `snapshot check`, and `pareto` CLI commands now accept `--config/-c`.
- Statistical tests (Wilson CI, Bootstrap CI, Fisher exact) bounds tightened for accuracy.

### Fixed

- Scanner no longer crashes on malformed config (non-dict server entries, non-dict tools,
  non-dict env).
- Empty MCP config no longer returns a perfect 10/10 score.
- Prompt versioning handles corrupt JSON gracefully instead of crashing.
- `t_ppf` approximation for large degrees of freedom (df > 120) now returns 1.96 correctly.
- Krippendorff's alpha handles single-item degenerate case with scale-relative consistency.
- LangGraph adapter properly inherits from `BaseAdapter`.
- CUSUM detector respects `min_observations` warmup period.
- `SlidingWindowDetector` uses Fisher exact test for small windows (n < 30).

## [0.1.4] - 2025-12-01

### Added

- Initial release with core evaluation runner, statistical comparisons, and CLI.
- Basic `AgentInput`/`AgentOutput`/`TrajectoryStep` types.
- Wilson score confidence intervals and bootstrap resampling.
- Fisher exact test and Mann-Whitney U test.
- `agentrial run`, `agentrial compare`, `agentrial init` CLI commands.
