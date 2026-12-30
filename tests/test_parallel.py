"""Tests for trials that run at once, and for reports of several suites."""

import json
import threading
import time
from pathlib import Path

import pytest

from agentrial.importers import load_counts
from agentrial.runner.engine import MultiTrialEngine
from agentrial.types import AgentInput, AgentOutput, ExpectedOutput, Suite, TestCase
from tests.test_verdict import project, run, write_suite  # noqa: F401


def suite(threshold: float = 0.8) -> Suite:
    expected = ExpectedOutput(exact_match="P")
    case = TestCase(name="case", input=AgentInput(query="q"), expected=expected)
    return Suite(name="s", agent="", cases=[case], threshold=threshold)


def test_trials_run_at_once_and_stay_in_order() -> None:
    # The barrier opens only when four trials are inside together
    together = threading.Barrier(4, timeout=5)

    def agent(_: AgentInput) -> AgentOutput:
        together.wait()
        return AgentOutput(output="P")

    engine = MultiTrialEngine(trials=8, parallel=4, show_progress=False)
    trials = engine.run_suite(agent, suite()).results[0].trials
    assert [t.trial_index for t in trials] == list(range(8))
    assert all(t.passed for t in trials)


def test_an_error_in_one_trial_does_not_lose_the_others() -> None:
    lock, calls = threading.Lock(), []

    def agent(_: AgentInput) -> AgentOutput:
        with lock:
            calls.append(1)
            first = len(calls) == 1
        if first:
            raise RuntimeError("down")
        time.sleep(0.01)
        return AgentOutput(output="P")

    engine = MultiTrialEngine(trials=6, parallel=3, show_progress=False)
    trials = engine.run_suite(agent, suite()).results[0].trials
    assert sum(t.passed for t in trials) == 5


@pytest.mark.parametrize(("parallel", "trials"), [(1, 20), (8, 24)])
def test_until_sure_stops_after_a_batch(parallel: int, trials: int) -> None:
    engine = MultiTrialEngine(
        trials=100, parallel=parallel, show_progress=False, until_sure=True
    )
    result = engine.run_suite(lambda _: AgentOutput(output="P"), suite())
    assert len(result.results[0].trials) == trials


def test_a_report_keeps_every_suite(project: Path) -> None:  # noqa: F811
    write_suite(project, "P", "F", name="test_a.yml")
    write_suite(project, "P", name="test_b.yml")
    assert run("run", "-n", "4", "-o", "out.json").exit_code == 1

    report = json.loads((project / "out.json").read_text())
    names = [r["test_case"]["name"] for r in report["results"]]
    assert names == ["test_a.yml/case0", "test_a.yml/case1", "test_b.yml/case0"]
    assert report["summary"]["overall_pass_rate"] == pytest.approx(2 / 3)
    assert report["summary"]["passed"] is False

    counts = load_counts([project / "out.json"])
    assert counts.trials["test_b.yml/case0"] == 4
    assert counts.groups["test_a.yml/case1"] == "test_a.yml"
    assert run("ars", "out.json").exit_code == 0
