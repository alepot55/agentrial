"""Tests for verdicts, exit codes and where trials and threshold come from."""

import json
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from agentrial.cli import main
from agentrial.metrics.statistical import wilson_confidence_interval
from agentrial.metrics.verdict import Verdict, decide, decide_so_far, trials_to_decide

AGENT = """
from collections import Counter

from agentrial import AgentOutput

calls = Counter()


def agent(input):
    # The query is a pattern of passes and failures, one character per trial
    n = calls[input.query]
    calls[input.query] += 1
    return AgentOutput(output=input.query[n % len(input.query)])
"""


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(__import__("sys").modules, "verdict_agent", raising=False)
    (tmp_path / "verdict_agent.py").write_text(AGENT)
    return tmp_path


def write_suite(folder: Path, *patterns: str, name: str = "test_a.yml", head: str = "") -> None:
    cases = "\n".join(
        f'  - {{name: case{i}, input: "{p}", expected: {{exact_match: "P"}}}}'
        for i, p in enumerate(patterns)
    )
    (folder / name).write_text(
        f"suite: {name}\nagent: verdict_agent.agent\n{head}\ncases:\n{cases}\n"
    )


def run(*args: str):
    return CliRunner().invoke(main, list(args))


@pytest.mark.parametrize(
    ("passes", "trials", "threshold", "expected"),
    [
        (3, 3, 0.8, Verdict.INCONCLUSIVE),
        (20, 20, 0.8, Verdict.PASSED),
        (14, 20, 0.8, Verdict.INCONCLUSIVE),
        (8, 20, 0.8, Verdict.FAILED),
        (0, 5, 0.0, Verdict.PASSED),
        # No number of trials proves a rate of exactly 100 percent
        (1000, 1000, 1.0, Verdict.INCONCLUSIVE),
        (19, 20, 1.0, Verdict.FAILED),
    ],
)
def test_decide(passes: int, trials: int, threshold: float, expected: Verdict) -> None:
    assert decide(wilson_confidence_interval(passes, trials), threshold) is expected


@pytest.mark.parametrize(("rate", "threshold"), [(1.0, 0.8), (0.7, 0.8), (0.95, 0.9), (0.2, 0.5)])
def test_trials_to_decide_is_the_smallest_that_settles(rate: float, threshold: float) -> None:
    n = trials_to_decide(rate, threshold)
    assert n is not None and n > 1
    settled = decide(wilson_confidence_interval(rate * n, n), threshold)
    before = decide(wilson_confidence_interval(rate * (n - 1), n - 1), threshold)
    assert settled is not Verdict.INCONCLUSIVE
    assert before is Verdict.INCONCLUSIVE


def test_trials_to_decide_gives_up_at_the_threshold() -> None:
    assert trials_to_decide(0.8, 0.8) is None
    assert trials_to_decide(1.0, 1.0) is None


def test_failing_case_is_not_hidden_by_the_average(project: Path) -> None:
    # 68 of 80 trials pass, 85 percent, but the last case passes 40 percent of its own
    write_suite(project, "P", "P", "P", "PPFFF", head="threshold: 0.8")
    result = run("run", "-n", "20")
    assert "85.0%" in result.output
    assert result.exit_code == 1


def test_unsure_case_fails_only_with_strict(project: Path) -> None:
    write_suite(project, "P", head="threshold: 0.8")
    result = run("run", "-n", "3")
    assert result.exit_code == 0
    assert "about 16 trials" in result.output
    assert run("run", "-n", "3", "--strict").exit_code == 1
    assert run("run", "-n", "20", "--strict").exit_code == 0


@pytest.mark.parametrize(
    "content",
    [
        "suite: broken\nagent: no_such_module.agent\ncases: []\n",
        "suite: [unclosed\n",
        "",
        "suite: x\nagent: verdict_agent.agent\ncases:\n  - input: no name\n",
    ],
)
def test_suite_that_does_not_load_is_an_error(project: Path, content: str) -> None:
    write_suite(project, "P")
    (project / "test_broken.yml").write_text(content)
    result = run("run")
    assert result.exit_code == 2
    assert "1 test file(s) could not be run" in result.output


@pytest.mark.parametrize(
    ("args", "head", "config", "trials"),
    [
        ([], "", "", 10),
        ([], "", "trials: 4", 4),
        ([], "trials: 6", "trials: 4", 6),
        (["-n", "7"], "trials: 6", "trials: 4", 7),
    ],
)
def test_where_trials_come_from(
    project: Path, args: list[str], head: str, config: str, trials: int
) -> None:
    write_suite(project, "F", head=head)
    (project / "agentrial.yml").write_text(config)
    assert f"({trials}/{trials} trials)" in run("run", *args).output


def test_threshold_from_config(project: Path) -> None:
    write_suite(project, "PF")
    (project / "agentrial.yml").write_text("threshold: 0.4")
    result = run("run")
    assert "Threshold: 40.0%" in result.output
    assert result.exit_code == 0


def test_snapshot_check_without_snapshot_is_an_error(project: Path) -> None:
    write_suite(project, "P")
    (project / "other.yml").write_text("trials: 3")
    assert run("snapshot", "check").exit_code == 2
    assert run("snapshot", "update", "-c", "other.yml").exit_code == 0
    assert run("snapshot", "check", "-c", "other.yml").exit_code == 0


@pytest.mark.parametrize("threshold", [0.5, 0.8, 0.9])
def test_stopping_early_is_rarely_wrong_at_the_threshold(threshold: float) -> None:
    rng = np.random.default_rng(0)
    wrong = {Verdict.PASSED: 0, Verdict.FAILED: 0}
    for passes in (rng.random((400, 60)) < threshold).cumsum(axis=1):
        for n, k in enumerate(passes, 1):
            verdict = decide_so_far(int(k), n, threshold)
            if verdict is not Verdict.INCONCLUSIVE:
                wrong[verdict] += 1
                break
    assert max(wrong.values()) / 400 < 0.05


def test_decide_so_far_at_the_ends() -> None:
    assert decide_so_far(0, 1, 0.0) is Verdict.PASSED
    assert decide_so_far(500, 500, 1.0) is Verdict.INCONCLUSIVE
    assert decide_so_far(499, 500, 1.0) is Verdict.FAILED
    assert decide_so_far(0, 5000, 0.8) is Verdict.FAILED


def test_until_sure_stops_each_case_on_its_own(project: Path) -> None:
    write_suite(project, "P", "F", "PPPPF", head="threshold: 0.8")
    result = run("run", "--until-sure", "-n", "40", "-o", "out.json")
    report = json.loads((project / "out.json").read_text())
    cases = [(len(r["trials"]), r["verdict"]) for r in report["results"]]
    assert cases == [(20, "passed"), (3, "failed"), (40, "inconclusive")]
    assert result.exit_code == 1


def test_until_sure_ignores_the_average(project: Path) -> None:
    # The unsure case has most of the trials and brings the average to 79 percent
    write_suite(project, "P", "PPPF", head="threshold: 0.8")
    result = run("run", "--until-sure", "-n", "100")
    assert result.exit_code == 0, result.output
    assert run("run", "--until-sure", "-n", "100", "--strict").exit_code == 1
