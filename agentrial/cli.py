"""Agentrial CLI - Statistical evaluation for AI agents."""

import json
import logging
import os
import re
import sys
from pathlib import Path

import click
import yaml
from rich.console import Console
from rich.markup import escape

from agentrial import __version__
from agentrial.config import discover_test_files, load_config, load_suite
from agentrial.reporters.json_report import (
    export_all,
    load_json_report,
)
from agentrial.reporters.terminal import print_results
from agentrial.runner.engine import MultiTrialEngine, load_agent

console = Console()
logger = logging.getLogger("agentrial")


def _ensure_cwd_in_path() -> None:
    """Ensure current working directory is in Python path for agent imports.

    This allows users to run agentrial without manually setting PYTHONPATH
    when their agent module is in the current directory.
    """
    cwd = os.getcwd()
    if cwd not in sys.path:
        sys.path.insert(0, cwd)
        logger.debug(f"Added {cwd} to sys.path for agent discovery")


@click.group()
@click.version_option(version=__version__)
@click.option("-v", "--verbose", is_flag=True, help="Enable verbose output")
@click.pass_context
def main(ctx: click.Context, verbose: bool) -> None:
    """Agentrial - Statistical evaluation framework for AI agents.

    The pytest for agent trajectories. Test your agents with multi-trial
    execution, confidence intervals, and step-level failure attribution.
    """
    ctx.ensure_object(dict)
    ctx.obj["verbose"] = verbose

    # Setup logging
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(levelname)s: %(message)s",
    )


@main.command()
@click.argument("test_path", type=click.Path(exists=True), required=False)
@click.option(
    "-c",
    "--config",
    "config_path",
    type=click.Path(exists=True),
    help="Path to config file",
)
@click.option(
    "-n",
    "--trials",
    type=click.IntRange(min=1),
    help="Number of trials per test case (overrides suite and config)",
)
@click.option(
    "-j",
    "--parallel",
    type=click.IntRange(min=1),
    help="Trials of a test case that run at once, in threads  [default: 1]",
)
@click.option(
    "-t",
    "--threshold",
    type=float,
    help="Minimum pass rate threshold (overrides suite and config)",
)
@click.option(
    "--until-sure",
    is_flag=True,
    help="Stop each test case once its verdict is sure. --trials is then the limit",
)
@click.option(
    "--strict",
    is_flag=True,
    help="Fail when the trials are too few to tell if a test case passes",
)
@click.option(
    "-o",
    "--output",
    "output_path",
    type=click.Path(),
    help="Path to save JSON report",
)
@click.option(
    "--json",
    "json_output",
    is_flag=True,
    help="Output results as JSON to stdout",
)
@click.option(
    "--flamegraph",
    is_flag=True,
    help="Show trajectory flame graph for each test case",
)
@click.option(
    "--html",
    "html_path",
    type=click.Path(),
    help="Export flame graph as HTML file",
)
@click.option(
    "--update-snapshots",
    is_flag=True,
    help="Save results as new snapshot baseline",
)
@click.option(
    "--judge",
    is_flag=True,
    help="Enable LLM-as-Judge evaluation of agent outputs",
)
@click.pass_context
def run(
    ctx: click.Context,
    test_path: str | None,
    config_path: str | None,
    trials: int | None,
    parallel: int | None,
    threshold: float | None,
    until_sure: bool,
    strict: bool,
    output_path: str | None,
    json_output: bool,
    flamegraph: bool,
    html_path: str | None,
    update_snapshots: bool,
    judge: bool,
) -> None:
    """Run evaluation suite(s).

    TEST_PATH can be a test file (YAML or Python) or a directory.
    If not specified, looks for test files in current directory.

    Examples:

        agentrial run tests/test_flight_search.yml

        agentrial run --trials 20 --threshold 0.9

        agentrial run --until-sure --trials 100

        agentrial run -o results.json

    Exit codes: 0 if every suite passed, 1 if one failed, 2 if one could not
    be loaded and so was never tested.
    """
    verbose = ctx.obj.get("verbose", False)

    # Load configuration
    cfg_path = Path(config_path) if config_path else None
    config = load_config(cfg_path)

    # Find test files
    if test_path:
        path = Path(test_path)
        if path.is_file():
            test_files = [path]
        else:
            test_files = discover_test_files(path)
    else:
        # Auto-discover: search cwd and tests/ directory for test files
        test_files = discover_test_files(Path.cwd())
        tests_dir = Path.cwd() / "tests"
        if tests_dir.is_dir():
            test_files.extend(discover_test_files(tests_dir))
        test_files = sorted(set(test_files))

    if not test_files:
        console.print("[red]No test files found.[/red]")
        console.print(
            "Agentrial looks for files matching test_*.yml or test_*.yaml "
            "in the current directory and tests/."
        )
        console.print(
            "[dim]Python suite files (test_*.py) must be passed explicitly.[/dim]"
        )
        console.print("\nTo get started quickly, run:")
        console.print("  [bold]agentrial init[/bold]  — creates a working sample project")
        console.print("  [bold]agentrial run[/bold]   — runs evaluation")
        sys.exit(1)

    console.print(f"Found {len(test_files)} test file(s)")

    # Run each suite
    all_results = []
    total_passed = True
    not_run: list[Path] = []

    for test_file in test_files:
        console.print(f"\n[bold]Running:[/bold] {test_file}")

        try:
            suite = load_suite(test_file, config)
        except yaml.YAMLError as e:
            console.print(f"[red]YAML parse error in {test_file}:[/red]")
            console.print(f"  {e}")
            console.print("[dim]Hint: check indentation and quoting in your YAML file.[/dim]")
            not_run.append(test_file)
            continue
        except ValueError as e:
            console.print(f"[red]Invalid test file {test_file}: {e}[/red]")
            console.print(
                "[dim]Hint: ensure your YAML has 'suite', 'agent', and 'cases' fields.[/dim]"
            )
            not_run.append(test_file)
            continue
        except Exception as e:
            console.print(f"[red]Error loading {test_file}: {e}[/red]")
            not_run.append(test_file)
            continue

        # Override suite settings
        if trials is not None:
            suite.trials = trials
        if threshold is not None:
            suite.threshold = threshold

        # Create engine and run
        # Disable progress bar for JSON output to avoid interfering with stdout
        engine = MultiTrialEngine(
            trials=suite.trials,
            parallel=parallel or config.parallel,
            show_progress=not json_output,
            until_sure=until_sure,
        )

        # Ensure cwd is in path for agent imports
        _ensure_cwd_in_path()

        try:
            agent = load_agent(suite.agent)
        except ImportError as e:
            console.print(f"[red]Error loading agent '{suite.agent}': {e}[/red]")
            # Provide targeted hints based on the error
            agent_module = suite.agent.rsplit(".", 1)[0] if "." in suite.agent else suite.agent
            console.print("[dim]Troubleshooting:[/dim]")
            if "." not in suite.agent:
                console.print(
                    "  Agent path must be 'module.function' format "
                    f"(got '{suite.agent}')"
                )
            else:
                console.print(f"  1. Is '{agent_module}.py' in your project?")
                console.print("  2. Is the function name spelled correctly?")
                console.print(
                    "  3. Does the module have import errors? "
                    f"Try: python -c \"import {agent_module}\""
                )
            not_run.append(test_file)
            continue

        suite_result = engine.run_suite(agent, suite)
        all_results.append(suite_result)

        if not suite_result.passed or (strict and suite_result.unsure):
            total_passed = False

        # Print results
        if not json_output:
            print_results(suite_result, verbose=verbose, strict=strict)

        # Show flame graph if requested
        if flamegraph and not json_output:
            from agentrial.reporters.flamegraph import print_suite_flamegraphs

            print_suite_flamegraphs(suite_result, console)

        # Export HTML flame graph if requested
        if html_path:
            from agentrial.reporters.flamegraph import export_suite_flamegraphs_html

            html_content = export_suite_flamegraphs_html(suite_result)
            Path(html_path).write_text(html_content)
            console.print(f"[dim]Flame graph saved to {html_path}[/dim]")

        # LLM-as-Judge evaluation
        if judge and not json_output:
            from agentrial.evaluators.llm_judge import LLMJudge, Rubric

            llm_judge = LLMJudge(
                rubric=Rubric(criteria="Evaluate correctness and quality of the agent output."),
                repeats=3,
            )
            console.print("\n[bold]LLM-as-Judge evaluation:[/bold]")
            for eval_result in suite_result.results:
                case_name = eval_result.test_case.name
                # Judge the last trial's output
                last_trial = eval_result.trials[-1] if eval_result.trials else None
                if last_trial:
                    query = eval_result.test_case.input.query
                    judgment = llm_judge.evaluate(query, last_trial.agent_output.output)
                    judge_type = "rule-based" if llm_judge._rule_based else "LLM"
                    style = "green" if judgment.passed else "red"
                    console.print(
                        f"  {case_name}: [{style}]{judgment.mean_score:.1f}/5.0[/{style}] "
                        f"(alpha={judgment.alpha:.2f}, {judge_type})"
                    )
                    if judgment.reasoning_samples:
                        console.print(f"    [dim]{judgment.reasoning_samples[0]}[/dim]")

        # Snapshot handling
        if update_snapshots:
            from agentrial.snapshots import create_snapshot, save_snapshot

            snap = create_snapshot(suite_result)
            snap_path = save_snapshot(snap)
            console.print(f"[green]Snapshot saved: {snap_path}[/green]")
        elif not json_output:
            # Auto-compare with existing snapshot if available
            from agentrial.snapshots import (
                compare_with_snapshot,
                find_snapshot,
                load_snapshot,
                print_snapshot_comparison,
            )

            snap_path = find_snapshot(suite.name)
            if snap_path:
                snap = load_snapshot(snap_path)
                comparison = compare_with_snapshot(suite_result, snap)
                print_snapshot_comparison(comparison, console)
                if not comparison.overall_passed:
                    total_passed = False

    if all_results and (json_output or output_path):
        report = json.dumps(export_all(all_results), indent=2)
        if json_output:
            print(report)
        if output_path:
            Path(output_path).write_text(report)
            console.print(f"[dim]Report saved to {output_path}[/dim]")

    if not_run:
        console.print(f"\n[red]{len(not_run)} test file(s) could not be run:[/red]")
        for test_file in not_run:
            console.print(f"  {test_file}")
        sys.exit(2)

    # Exit with appropriate code
    sys.exit(0 if total_passed else 1)


@main.command()
@click.argument("current_paths", type=click.Path(exists=True), nargs=-1, required=True)
@click.option(
    "-b",
    "--baseline",
    "baseline_paths",
    type=click.Path(exists=True),
    required=True,
    multiple=True,
    help="Results to compare with. Repeat it to add the trials of several files",
)
@click.option("--scorer", help="Scorer to read, for Inspect logs with more than one")
@click.option(
    "--pass-score",
    type=float,
    default=1.0,
    show_default=True,
    help="Lowest numeric score that counts as a pass, for Inspect and Harbor",
)
@click.option(
    "--errors-fail",
    is_flag=True,
    help="Count trials that ended in an error as failed, for Inspect and promptfoo",
)
@click.option(
    "--alpha",
    type=click.FloatRange(0, 1, min_open=True, max_open=True),
    default=0.05,
    show_default=True,
    help="Significance level",
)
def compare(
    current_paths: tuple[str, ...],
    baseline_paths: tuple[str, ...],
    scorer: str | None,
    pass_score: float,
    errors_fail: bool,
    alpha: float,
) -> None:
    """Tell a regression from noise, given the results of two runs.

    Reads agentrial reports, Inspect logs, promptfoo JSON exports, Harbor job
    results, JUnit XML and CSV files with the columns case and passed. Several files on one side
    are one run.

    Exit codes: 0 if nothing got worse beyond chance, 1 if something did, 2 if
    the files cannot be compared.

    Examples:

        agentrial compare results.json --baseline baseline.json

        agentrial compare new-1.xml new-2.xml -b old-1.xml -b old-2.xml
    """
    from agentrial.comparison import compare_runs
    from agentrial.importers import load_counts
    from agentrial.reporters.comparison_report import print_run_comparison

    try:
        new = load_counts(current_paths, scorer, pass_score, errors_fail=errors_fail)
        old = load_counts(baseline_paths, scorer, pass_score, errors_fail=errors_fail)
        comparison = compare_runs(new, old, alpha)
    except (ValueError, KeyError, TypeError) as e:
        # KeyError and TypeError: the right format, with a part missing
        console.print(f"[red]Cannot compare:[/red] {escape(str(e))}", soft_wrap=True)
        sys.exit(2)

    print_run_comparison(comparison, new, old, console)
    sys.exit(1 if comparison.regression else 0)


@main.command("gate")
@click.argument("run_paths", type=click.Path(exists=True), nargs=-1, required=True)
@click.option(
    "-b",
    "--baseline",
    "baseline_paths",
    type=click.Path(exists=True),
    required=True,
    multiple=True,
    help="Results of the unchanged agent. Repeat it for every run of it",
)
@click.option(
    "--budget",
    type=click.IntRange(min=1),
    required=True,
    help="The most runs of the change you will make. Choose it first and keep it",
)
@click.option(
    "--group-by",
    help="Regular expression that finds the group in the name of a case, such as '^[^/]+'",
)
@click.option(
    "--group-field",
    help="Field of the metadata that names the group of a case, for Inspect and promptfoo",
)
@click.option("--json", "as_json", is_flag=True, help="Print the decision as JSON")
@click.option("--scorer", help="Scorer to read, for Inspect logs with more than one")
@click.option(
    "--pass-score",
    type=float,
    default=1.0,
    show_default=True,
    help="Lowest numeric score that counts as a pass, for Inspect and Harbor",
)
@click.option(
    "--errors-fail",
    is_flag=True,
    help="Count trials that ended in an error as failed, for Inspect and promptfoo",
)
@click.option(
    "--alpha",
    type=click.FloatRange(0, 1, min_open=True, max_open=True),
    default=0.05,
    show_default=True,
    help="How often a change that does nothing may be blocked",
)
def gate_cmd(
    run_paths: tuple[str, ...],
    baseline_paths: tuple[str, ...],
    budget: int,
    group_by: str | None,
    group_field: str | None,
    as_json: bool,
    scorer: str | None,
    pass_score: float,
    errors_fail: bool,
    alpha: float,
) -> None:
    """Block a change, let it go, or ask for one more run.

    Each file of RUN_PATHS is one run of the changed agent, in the order they
    were made. Call it after every run, with all the files so far. It looks
    for a drop in all the cases together and in each group of them. It reads
    the same files as compare.

    Exit codes: 0 if there is no sign of a drop, 1 if something got worse, 2
    if the files cannot be compared, 3 if it takes one more run.

    Examples:

        agentrial gate new-*.json -b old.json --budget 10

        agentrial gate new-*.csv -b old.csv --budget 10 --group-by '^[^/]+'

        agentrial gate new/*.eval -b old.eval --budget 10 --group-field kind
    """
    from agentrial.gate import Decision, gate
    from agentrial.importers import load_counts
    from agentrial.reporters.gate_report import gate_report_json, print_gate

    try:
        if group_by and group_field:
            raise ValueError("choose one of --group-by and --group-field")
        pattern = re.compile(group_by) if group_by else None
        baseline = load_counts(baseline_paths, scorer, pass_score, group_field, errors_fail)
        if group_field and not baseline.groups:
            raise ValueError(f"no test case of the baseline has {group_field!r} in its metadata")
        runs = [
            load_counts([p], scorer, pass_score, group_field, errors_fail)
            for p in _in_order(run_paths)
        ]

        def group_of(case: str) -> str | None:
            if pattern is None:
                return baseline.groups.get(case)
            match = pattern.search(case)
            return match and match[1 if pattern.groups else 0]

        result = gate(runs, baseline, budget, group_of, alpha)
    except re.error as e:
        console.print(f"[red]Cannot read --group-by:[/red] {escape(str(e))}", soft_wrap=True)
        sys.exit(2)
    except (ValueError, KeyError, TypeError) as e:
        console.print(f"[red]Cannot compare:[/red] {escape(str(e))}", soft_wrap=True)
        sys.exit(2)

    if as_json:
        click.echo(gate_report_json(result))
    else:
        print_gate(result, console)
    sys.exit({Decision.NO_SIGN: 0, Decision.WORSE: 1, Decision.RUN_AGAIN: 3}[result.decision])


def _in_order(paths: tuple[str, ...]) -> list[str]:
    """Put run-10 after run-9 when a shell pattern listed the files by letter."""
    if list(paths) != sorted(paths):
        return list(paths)  # the order was chosen

    def by_number(path: str) -> list[str | int]:
        return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", path)]

    return sorted(paths, key=by_number)


@main.command()
@click.argument("paths", type=click.Path(exists=True), nargs=-1, required=True)
@click.option(
    "-b",
    "--baseline",
    type=click.Choice(["without_skill", "old_skill"]),
    help="What to compare with, if there are runs of both",
)
@click.option("--strict", is_flag=True, help="Exit with 1 unless the skill helps beyond doubt")
@click.option("--json", "as_json", is_flag=True, help="Print the verdict as JSON")
@click.option(
    "--alpha",
    type=click.FloatRange(0, 1, min_open=True, max_open=True),
    default=0.05,
    show_default=True,
    help="Significance level",
)
def skill(
    paths: tuple[str, ...], baseline: str | None, strict: bool, as_json: bool, alpha: float
) -> None:
    """Say if a skill helps, or if the difference is luck.

    PATHS is what Anthropic's skill-creator or agent-skills-eval leaves: a
    benchmark.json, the folder of an iteration, or a workspace with several
    iterations, of which the last is read. The runs of several paths are added
    together. It runs nothing.

    Exit codes: 0, or 1 if the skill makes it worse, or 2 if there is nothing
    to compare. With --strict also 1 if it cannot tell.

    Examples:

        agentrial skill my-skill-workspace/

        agentrial skill benchmark.json --json
    """
    from agentrial.reporters.skill_report import print_skill_effect, skill_report_json
    from agentrial.skill_effect import Effect, judge_skill
    from agentrial.skill_results import load_skill_results

    try:
        results = load_skill_results(paths, baseline)
    except (ValueError, OSError) as e:
        console.print(f"[red]Cannot compare:[/red] {escape(str(e))}", soft_wrap=True)
        sys.exit(2)

    effect = judge_skill(results, alpha)
    if as_json:
        click.echo(json.dumps(skill_report_json(effect, results), indent=2))
    else:
        print_skill_effect(effect, results, console)
    failing = {Effect.HURTS, Effect.UNSURE} if strict else {Effect.HURTS}
    sys.exit(1 if effect.effect in failing else 0)


@main.command()
@click.option(
    "-o",
    "--output",
    "output_path",
    type=click.Path(),
    default="baseline.json",
    help="Path to save baseline (default: baseline.json)",
)
@click.argument("results_path", type=click.Path(exists=True))
def baseline(results_path: str, output_path: str) -> None:
    """Save results as a new baseline.

    Use this to establish a baseline for regression detection.

    Examples:

        agentrial baseline results.json

        agentrial baseline results.json -o my_baseline.json
    """
    import shutil

    shutil.copy(results_path, output_path)
    console.print(f"[green]Baseline saved to {output_path}[/green]")


@main.command("config")
@click.option(
    "-c",
    "--config",
    "config_path",
    type=click.Path(exists=True),
    help="Path to config file",
)
def show_config(config_path: str | None) -> None:
    """Show current configuration.

    Displays merged configuration from file and defaults.
    """
    cfg_path = Path(config_path) if config_path else None
    config = load_config(cfg_path)

    console.print("[bold]Current Configuration[/bold]")
    console.print(f"  trials: {config.trials}")
    console.print(f"  threshold: {config.threshold}")
    console.print(f"  output_format: {config.output_format}")
    console.print(f"  parallel: {config.parallel}")
    console.print(f"  verbose: {config.verbose}")


@main.command()
def init() -> None:
    """Initialize Agentrial in current directory.

    Creates a sample agent, test suite, and configuration so you can
    run `agentrial run` immediately and see real results.
    """
    # Create sample config
    config_content = """\
# Agentrial configuration
trials: 5
threshold: 0.8
output_format: terminal
verbose: false
"""

    # Create a working sample agent that needs no external dependencies
    agent_content = """\
\"\"\"Sample agent for Agentrial demo.

This is a simple rule-based agent that answers questions about capitals,
math, and greetings. Replace it with your own LLM-based agent.
\"\"\"

import time

from agentrial.types import (
    AgentInput,
    AgentMetadata,
    AgentOutput,
    StepType,
    TrajectoryStep,
)

# Simple knowledge base
CAPITALS = {
    "france": "Paris",
    "italy": "Rome",
    "japan": "Tokyo",
    "germany": "Berlin",
    "spain": "Madrid",
    "uk": "London",
    "united kingdom": "London",
    "usa": "Washington, D.C.",
    "united states": "Washington, D.C.",
    "brazil": "Brasilia",
    "australia": "Canberra",
}


def sample_agent(input: AgentInput) -> AgentOutput:
    \"\"\"A demo agent that answers simple questions.

    Supports:
    - Capital city lookups ("What is the capital of France?")
    - Basic greetings ("Hello", "Hi")
    - Math questions ("What is 2 + 3?")

    Replace this with your own agent (LangGraph, CrewAI, custom, etc.)
    \"\"\"
    query = input.query.lower().strip()
    steps: list[TrajectoryStep] = []
    start = time.time()

    # Step 1: classify intent
    if "capital" in query:
        intent = "capital_lookup"
    elif any(greet in query for greet in ["hello", "hi", "hey", "help"]):
        intent = "greeting"
    elif any(op in query for op in ["+", "-", "*", "/", "plus", "minus", "times"]):
        intent = "math"
    else:
        intent = "general"

    steps.append(
        TrajectoryStep(
            step_index=0,
            step_type=StepType.REASONING,
            name="classify_intent",
            parameters={"query": input.query},
            output=intent,
            duration_ms=1.0,
        )
    )

    # Step 2: generate answer
    if intent == "capital_lookup":
        # Look up capital
        answer = None
        for country, capital in CAPITALS.items():
            if country in query:
                answer = f"The capital of {country.title()} is {capital}."
                break
        if answer is None:
            answer = "I don't know the capital of that country."

        steps.append(
            TrajectoryStep(
                step_index=1,
                step_type=StepType.TOOL_CALL,
                name="lookup_capital",
                parameters={"query": query},
                output=answer,
                duration_ms=2.0,
            )
        )

    elif intent == "greeting":
        answer = (
            "Hello! I'm a demo agent. I can help you with capital city lookups, "
            "basic math, and general questions. How can I help you today?"
        )
        steps.append(
            TrajectoryStep(
                step_index=1,
                step_type=StepType.LLM_CALL,
                name="generate_greeting",
                parameters={},
                output=answer,
                duration_ms=1.0,
            )
        )

    elif intent == "math":
        import re

        nums = re.findall(r"\\d+", query)
        if len(nums) >= 2:
            a, b = int(nums[0]), int(nums[1])
            if "+" in query or "plus" in query:
                result = a + b
            elif "-" in query or "minus" in query:
                result = a - b
            elif "*" in query or "times" in query:
                result = a * b
            elif "/" in query:
                result = a / b if b != 0 else "undefined (division by zero)"
            else:
                result = a + b
            answer = f"The answer is {result}."
        else:
            answer = "I couldn't parse the math expression."

        steps.append(
            TrajectoryStep(
                step_index=1,
                step_type=StepType.TOOL_CALL,
                name="calculate",
                parameters={"expression": query},
                output=answer,
                duration_ms=1.0,
            )
        )

    else:
        answer = "I'm not sure how to answer that. Try asking about capitals or math!"
        steps.append(
            TrajectoryStep(
                step_index=1,
                step_type=StepType.LLM_CALL,
                name="generate_response",
                parameters={"query": query},
                output=answer,
                duration_ms=1.0,
            )
        )

    duration_ms = (time.time() - start) * 1000

    return AgentOutput(
        output=answer,
        steps=steps,
        metadata=AgentMetadata(
            total_tokens=0,
            prompt_tokens=0,
            completion_tokens=0,
            cost=0.0,
            duration_ms=duration_ms,
        ),
        success=True,
    )
"""

    # Create sample test suite that works with the sample agent
    test_content = """\
# Agentrial sample test suite
# Run with: agentrial run
suite: sample-demo
agent: sample_agent.sample_agent
trials: 5
threshold: 0.8

cases:
  - name: greeting
    input:
      query: "Hello, what can you help me with?"
    expected:
      output_contains:
        - "help"

  - name: capital-france
    input:
      query: "What is the capital of France?"
    expected:
      output_contains:
        - "Paris"
      tool_calls:
        - tool: lookup_capital

  - name: capital-japan
    input:
      query: "What is the capital of Japan?"
    expected:
      output_contains:
        - "Tokyo"

  - name: basic-math
    input:
      query: "What is 15 + 27?"
    expected:
      output_contains:
        - "42"
      tool_calls:
        - tool: calculate
"""

    config_path = Path("agentrial.yml")
    agent_path = Path("sample_agent.py")
    test_path = Path("tests/test_sample.yml")

    created_files = []

    if config_path.exists():
        console.print(f"[yellow]Config already exists: {config_path}[/yellow]")
    else:
        config_path.write_text(config_content)
        created_files.append(str(config_path))
        console.print(f"[green]Created config: {config_path}[/green]")

    if agent_path.exists():
        console.print(f"[yellow]Agent already exists: {agent_path}[/yellow]")
    else:
        agent_path.write_text(agent_content)
        created_files.append(str(agent_path))
        console.print(f"[green]Created sample agent: {agent_path}[/green]")

    test_path.parent.mkdir(parents=True, exist_ok=True)
    if test_path.exists():
        console.print(f"[yellow]Test already exists: {test_path}[/yellow]")
    else:
        test_path.write_text(test_content)
        created_files.append(str(test_path))
        console.print(f"[green]Created sample test: {test_path}[/green]")

    if created_files:
        console.print("\n[bold green]Ready to go![/bold green] Run your first evaluation:")
        console.print("  [bold]agentrial run[/bold]")
        console.print(
            "\nThen replace sample_agent.py with your own agent "
            "and update tests/test_sample.yml."
        )
    else:
        console.print("\n[dim]All files already exist. Run: agentrial run[/dim]")


# --- Snapshot commands ---


@main.group()
def snapshot() -> None:
    """Manage statistical snapshots."""


@snapshot.command("update")
@click.argument("test_path", type=click.Path(exists=True), required=False)
@click.option("-n", "--trials", type=click.IntRange(min=1), default=None, help="Number of trials")
@click.option(
    "-c", "--config", "cfg_path", type=click.Path(exists=True), help="Config file path"
)
@click.option(
    "-o", "--output", "output_path", type=click.Path(), help="Snapshot output path"
)
def snapshot_update(
    test_path: str | None, trials: int | None, cfg_path: str | None,
    output_path: str | None,
) -> None:
    """Run tests and save results as a new snapshot baseline."""
    from agentrial.snapshots import create_snapshot, save_snapshot

    config = load_config(Path(cfg_path) if cfg_path else None)

    test_files = _resolve_test_files(test_path)
    if not test_files:
        console.print("[red]No test files found.[/red]")
        sys.exit(1)

    _ensure_cwd_in_path()
    for test_file in test_files:
        console.print(f"\n[bold]Running:[/bold] {test_file}")
        suite = load_suite(test_file, config)
        if trials is not None:
            suite.trials = trials
        engine = MultiTrialEngine(trials=suite.trials, parallel=config.parallel)
        agent = load_agent(suite.agent)
        suite_result = engine.run_suite(agent, suite)
        snap = create_snapshot(suite_result)
        snap_path = save_snapshot(snap, path=output_path)
        console.print(f"[green]Snapshot saved: {snap_path}[/green]")


@snapshot.command("check")
@click.argument("test_path", type=click.Path(exists=True), required=False)
@click.option("-n", "--trials", type=click.IntRange(min=1), default=None, help="Number of trials")
@click.option(
    "-c", "--config", "cfg_path", type=click.Path(exists=True), help="Config file path"
)
def snapshot_check(
    test_path: str | None, trials: int | None, cfg_path: str | None
) -> None:
    """Run tests and compare against existing snapshot.

    Exits with 1 if a pass rate fell, and with 2 if a suite has no snapshot.
    """
    from agentrial.snapshots import (
        compare_with_snapshot,
        find_snapshot,
        load_snapshot,
        print_snapshot_comparison,
    )

    config = load_config(Path(cfg_path) if cfg_path else None)

    test_files = _resolve_test_files(test_path)
    if not test_files:
        console.print("[red]No test files found.[/red]")
        sys.exit(1)

    _ensure_cwd_in_path()
    any_regression = False
    any_missing = False
    for test_file in test_files:
        console.print(f"\n[bold]Running:[/bold] {test_file}")
        suite = load_suite(test_file, config)
        if trials is not None:
            suite.trials = trials
        engine = MultiTrialEngine(trials=suite.trials, parallel=config.parallel)
        agent = load_agent(suite.agent)
        suite_result = engine.run_suite(agent, suite)

        snap_path = find_snapshot(suite.name)
        if not snap_path:
            console.print(
                f"[yellow]No snapshot found for '{suite.name}'. "
                f"Run 'agentrial snapshot update' first.[/yellow]"
            )
            any_missing = True
            continue

        snap = load_snapshot(snap_path)
        comparison = compare_with_snapshot(suite_result, snap)
        print_snapshot_comparison(comparison, console)
        if not comparison.overall_passed:
            any_regression = True

    if any_missing:
        sys.exit(2)
    sys.exit(1 if any_regression else 0)


# --- Security commands ---


@main.group()
def security() -> None:
    """MCP security scanning."""


@security.command("scan")
@click.option(
    "--mcp-config",
    "mcp_config",
    type=click.Path(exists=True),
    required=True,
    help="Path to MCP config JSON file",
)
@click.option(
    "-o", "--output", "output_path", type=click.Path(), help="Save results as JSON"
)
def security_scan(mcp_config: str, output_path: str | None) -> None:
    """Scan an MCP configuration for security vulnerabilities."""
    import json as json_mod

    from agentrial.security.scanner import print_scan_result, scan_mcp_config

    result = scan_mcp_config(config_path=mcp_config)
    print_scan_result(result, console)

    if output_path:
        report = {
            "score": result.score,
            "passed": result.passed,
            "servers_scanned": result.servers_scanned,
            "tools_scanned": result.tools_scanned,
            "findings": [
                {
                    "severity": f.severity.value,
                    "category": f.category,
                    "title": f.title,
                    "description": f.description,
                    "tool_name": f.tool_name,
                    "server_name": f.server_name,
                }
                for f in result.findings
            ],
        }
        Path(output_path).write_text(json_mod.dumps(report, indent=2))
        console.print(f"[dim]Report saved to {output_path}[/dim]")

    sys.exit(0 if result.passed else 1)


# --- Pareto commands ---


@main.command("pareto")
@click.option(
    "--models",
    required=True,
    help="Comma-separated list of model names",
)
@click.option("-n", "--trials", type=click.IntRange(min=1), default=None, help="Trials per model")
@click.option(
    "-c", "--config", "cfg_path", type=click.Path(exists=True), help="Config file path"
)
@click.argument("test_path", type=click.Path(exists=True), required=False)
def pareto_cmd(
    models: str, trials: int | None, cfg_path: str | None, test_path: str | None
) -> None:
    """Run Pareto frontier analysis across models.

    Evaluates the same test suite with different models and identifies
    which models are Pareto-optimal (best cost-accuracy trade-off).
    """
    from agentrial.pareto import analyze_from_results, print_pareto

    config = load_config(Path(cfg_path) if cfg_path else None)

    model_list = [m.strip() for m in models.split(",")]
    test_files = _resolve_test_files(test_path)
    if not test_files:
        console.print("[red]No test files found.[/red]")
        sys.exit(1)

    _ensure_cwd_in_path()
    test_file = test_files[0]
    suite = load_suite(test_file, config)
    if trials is not None:
        suite.trials = trials

    console.print(
        f"[bold]Pareto analysis:[/bold] {suite.name} with "
        f"{len(model_list)} models x {suite.trials} trials"
    )

    model_results = {}
    for model_name in model_list:
        console.print(f"  Running model: {model_name}...")
        # Inject model name into each test case's context
        for case in suite.cases:
            case.input.context["model"] = model_name
        engine = MultiTrialEngine(
            trials=suite.trials, parallel=config.parallel, show_progress=False
        )
        agent = load_agent(suite.agent)
        result = engine.run_suite(agent, suite)
        model_results[model_name] = {
            "pass_rate": result.overall_pass_rate,
            "mean_cost": result.total_cost / max(len(result.results), 1),
            "mean_latency_ms": result.total_duration_ms / max(len(result.results), 1),
            "trials": suite.trials,
        }

    pareto_result = analyze_from_results(model_results)
    print_pareto(pareto_result, console)


# --- Prompt commands ---


@main.group()
def prompt() -> None:
    """Prompt version control."""


@prompt.command("track")
@click.argument("prompt_file", type=click.Path(exists=True))
@click.option("--version", "version_name", help="Explicit version name")
@click.option("--tag", multiple=True, help="Tags in key=value format")
def prompt_track(
    prompt_file: str, version_name: str | None, tag: tuple[str, ...]
) -> None:
    """Track a new prompt version from a file."""
    from agentrial.prompts import PromptStore

    text = Path(prompt_file).read_text()
    tags = {}
    for t in tag:
        if "=" in t:
            k, v = t.split("=", 1)
            tags[k] = v

    store = PromptStore()
    pv = store.track(text, version=version_name, tags=tags or None)
    console.print(
        f"[green]Tracked prompt version {pv.version}[/green] "
        f"(hash: {pv.hash})"
    )


@prompt.command("diff")
@click.argument("version_a")
@click.argument("version_b")
def prompt_diff(version_a: str, version_b: str) -> None:
    """Show diff between two prompt versions."""
    from agentrial.prompts import PromptStore, print_prompt_diff

    store = PromptStore()
    try:
        diff = store.diff(version_a, version_b)
    except ValueError as e:
        console.print(f"[red]{e}[/red]")
        sys.exit(1)
    print_prompt_diff(diff, console)


@prompt.command("list")
def prompt_list() -> None:
    """List all tracked prompt versions."""
    from agentrial.prompts import PromptStore

    store = PromptStore()
    versions = store.list_versions()
    if not versions:
        console.print("[dim]No prompt versions tracked yet.[/dim]")
        return
    for v in versions:
        pv = store.get_version(v)
        if pv:
            preview = pv.prompt_text[:60].replace("\n", " ")
            console.print(f"  {pv.version}  {pv.hash}  {preview}...")
        else:
            console.print(f"  {v}")


# --- Monitor commands ---


@main.command("monitor")
@click.option(
    "--baseline",
    "baseline_path",
    type=click.Path(exists=True),
    required=True,
    help="Path to baseline snapshot JSON",
)
@click.option("--dry-run", is_flag=True, help="Show detector config without running")
@click.option("--window", type=int, default=50, help="Sliding window size")
@click.option(
    "--cusum-threshold", type=float, default=5.0, help="CUSUM detection threshold"
)
def monitor_cmd(
    baseline_path: str, dry_run: bool, window: int, cusum_threshold: float
) -> None:
    """Configure production drift monitoring from a baseline snapshot."""
    import json as json_mod

    from agentrial.monitor import DriftDetector

    baseline = json_mod.loads(Path(baseline_path).read_text())

    baseline_pass_rate = baseline.get("overall", {}).get("pass_rate", 0.85)

    # Collect baseline cost/latency values from cases
    baseline_costs: list[float] = []
    baseline_latencies: list[float] = []
    for case in baseline.get("cases", []):
        metrics = case.get("metrics", {})
        baseline_costs.extend(metrics.get("cost", {}).get("values", []))
        baseline_latencies.extend(metrics.get("latency", {}).get("values", []))

    _detector = DriftDetector(
        baseline_pass_rate=baseline_pass_rate,
        baseline_costs=baseline_costs or None,
        baseline_latencies=baseline_latencies or None,
        cusum_threshold=cusum_threshold,
        window_size=window,
    )

    if dry_run:
        console.print("[bold]Drift detector configuration:[/bold]")
        console.print(f"  Baseline pass rate: {baseline_pass_rate:.0%}")
        console.print(f"  CUSUM threshold: {cusum_threshold}")
        console.print(f"  Window size: {window}")
        console.print(f"  Baseline costs: {len(baseline_costs)} samples")
        console.print(f"  Baseline latencies: {len(baseline_latencies)} samples")
        console.print("\n[dim]Detector ready. Use the Python API to feed observations.[/dim]")
        return

    console.print(
        f"[bold]Monitor initialized[/bold] "
        f"(baseline: {baseline_pass_rate:.0%}, window: {window})"
    )
    console.print("[dim]Feed observations via the Python API:[/dim]")
    console.print("  from agentrial.monitor import DriftDetector, Observation")
    console.print(f"  detector = DriftDetector(baseline_pass_rate={baseline_pass_rate})")
    console.print("  alerts = detector.observe(Observation(passed=True, cost=0.01))")


# --- Dashboard command ---


@main.command("dashboard")
@click.option("--port", type=int, default=8080, help="Server port")
@click.option("--host", default="127.0.0.1", help="Server host")
@click.option(
    "--data-dir", type=click.Path(), help="Data directory for persistence"
)
@click.option(
    "--allowed-host", "allowed_hosts", multiple=True,
    help="Name the dashboard answers to, besides localhost and IP addresses. Repeatable",
)
def dashboard_cmd(
    port: int, host: str, data_dir: str | None, allowed_hosts: tuple[str, ...]
) -> None:
    """Launch the dashboard web server. It has no login."""
    try:
        import uvicorn
    except ImportError:
        console.print(
            "[red]uvicorn not installed. Install with: "
            "pip install 'agentrial[dashboard]'[/red]"
        )
        sys.exit(1)

    from agentrial.dashboard.app import create_app

    app = create_app(data_dir=data_dir, allowed_hosts=(host, *allowed_hosts))
    if host not in ("127.0.0.1", "localhost", "::1"):
        console.print(
            "[yellow]The dashboard has no login: who can reach this address can read "
            "and change its data.[/yellow]"
        )
    console.print(f"[bold]Starting dashboard at http://{host}:{port}[/bold]")
    uvicorn.run(app, host=host, port=port)


# --- ARS command ---


@main.command("ars")
@click.argument("results_path", type=click.Path(exists=True))
@click.option("--cost-ceiling", type=float, default=1.0, help="Max expected cost per case")
@click.option(
    "--latency-ceiling", type=float, default=30000.0,
    help="Max expected latency in ms",
)
def ars_cmd(results_path: str, cost_ceiling: float, latency_ceiling: float) -> None:
    """Compute Agent Reliability Score from a results JSON file.

    ARS is a composite 0-100 score measuring accuracy, consistency,
    cost efficiency, latency, trajectory quality, and recovery.

    Examples:

        agentrial ars results.json

        agentrial ars results.json --cost-ceiling 0.5
    """
    from agentrial.ars import compute_ars_from_json

    report = load_json_report(results_path)
    breakdown = compute_ars_from_json(
        report, cost_ceiling=cost_ceiling, latency_ceiling_ms=latency_ceiling
    )

    if breakdown.score >= 70:
        style = "green"
    elif breakdown.score >= 50:
        style = "yellow"
    else:
        style = "red"
    console.print(
        f"\n[bold]Agent Reliability Score:[/bold] [{style}]{breakdown.score}/100[/{style}]"
    )
    console.print()
    console.print(f"  Accuracy:           {breakdown.accuracy:5.1f}  (40%)")
    console.print(f"  Consistency:        {breakdown.consistency:5.1f}  (20%)")
    console.print(f"  Cost efficiency:    {breakdown.cost_efficiency:5.1f}  (10%)")
    console.print(f"  Latency:            {breakdown.latency:5.1f}  (10%)")
    console.print(f"  Trajectory quality: {breakdown.trajectory_quality:5.1f}  (10%)")
    console.print(f"  Recovery:           {breakdown.recovery:5.1f}  (10%)")


# --- Packs commands ---


@main.group()
def packs() -> None:
    """Manage eval packs."""


@packs.command("list")
def packs_list() -> None:
    """List available eval packs (installed and runtime)."""
    from agentrial.packs import discover_packs, list_runtime_packs

    installed = discover_packs()
    runtime = list_runtime_packs()

    if not installed and not runtime:
        console.print("[dim]No eval packs found.[/dim]")
        console.print(
            "\nInstall packs with pip, e.g.:"
            "\n  pip install agentrial-pack-rag"
        )
        return

    if installed:
        console.print("[bold]Installed packs:[/bold]")
        for pack in installed:
            suites_str = ", ".join(pack.suites) if pack.suites else "no suites"
            ver = f" v{pack.version}" if pack.version else ""
            console.print(f"  {pack.name}{ver}  ({suites_str})")
            if pack.description:
                console.print(f"    {pack.description}")

    if runtime:
        console.print("[bold]Runtime packs:[/bold]")
        for name in runtime:
            console.print(f"  {name}")


# --- Registry commands ---


@main.command("publish")
@click.argument("results_path", type=click.Path(exists=True))
@click.option("--agent-name", required=True, help="Agent name")
@click.option("--agent-version", required=True, help="Agent version")
@click.option("--registry-dir", type=click.Path(), help="Registry directory")
def publish_cmd(
    results_path: str,
    agent_name: str,
    agent_version: str,
    registry_dir: str | None,
) -> None:
    """Publish benchmark results to the local registry.

    Examples:

        agentrial publish results.json --agent-name my-agent --agent-version 1.0.0
    """
    from agentrial.ars import compute_ars_from_json
    from agentrial.registry import BenchmarkRegistry

    report = load_json_report(results_path)
    ars = compute_ars_from_json(report)
    summary = report.get("summary", {})

    registry = BenchmarkRegistry(registry_dir=registry_dir)
    entry = registry.publish(
        agent_name=agent_name,
        agent_version=agent_version,
        suite_name=summary.get("suite_name", "unknown"),
        ars=ars,
        trials=summary.get("trials", 0),
        pass_rate=summary.get("overall_pass_rate", 0.0),
        total_cost=summary.get("total_cost", 0.0),
        total_duration_ms=summary.get("total_duration_ms", 0.0),
    )

    console.print(f"[green]Published {agent_name} v{agent_version}[/green]")
    console.print(f"  ARS: {entry.ars_score}/100")
    console.print(f"  Hash: {entry.hash}")


@main.command("verify")
@click.option("--agent-name", required=True, help="Agent name")
@click.option("--agent-version", required=True, help="Agent version")
@click.option("--suite-name", required=True, help="Suite name")
@click.option("--registry-dir", type=click.Path(), help="Registry directory")
def verify_cmd(
    agent_name: str,
    agent_version: str,
    suite_name: str,
    registry_dir: str | None,
) -> None:
    """Verify a published benchmark result.

    Checks the integrity hash of a registry entry.
    """
    from agentrial.registry import BenchmarkRegistry

    registry = BenchmarkRegistry(registry_dir=registry_dir)
    entry = registry.get_entry(agent_name, agent_version, suite_name)

    if not entry:
        console.print(f"[red]Entry not found: {agent_name} v{agent_version} / {suite_name}[/red]")
        sys.exit(1)

    valid = registry.verify(entry)
    if valid:
        console.print(f"[green]Verified: {agent_name} v{agent_version}[/green]")
        console.print(f"  ARS: {entry.ars_score}/100")
        console.print(f"  Pass rate: {entry.pass_rate:.0%}")
        console.print(f"  Hash: {entry.hash}")
    else:
        console.print(f"[red]INTEGRITY CHECK FAILED for {agent_name} v{agent_version}[/red]")
        console.print("The entry may have been tampered with.")
        sys.exit(1)


# --- Helper ---


def _resolve_test_files(test_path: str | None) -> list[Path]:
    """Resolve test files from a path argument or auto-discover."""
    if test_path:
        path = Path(test_path)
        if path.is_file():
            return [path]
        return discover_test_files(path)

    test_files = discover_test_files(Path.cwd())
    tests_dir = Path.cwd() / "tests"
    if tests_dir.is_dir():
        test_files.extend(discover_test_files(tests_dir))
    return sorted(set(test_files))


if __name__ == "__main__":
    main()
