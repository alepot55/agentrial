"""Tests for comparing two runs and for reading the results of other tools."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner
from scipy import stats

from agentrial.cli import main
from agentrial.comparison import compare_runs, stratified_exact_test
from agentrial.importers import ResultsError, RunCounts, load_counts


def make_run(**cases: tuple[int, int]) -> RunCounts:
    return RunCounts(
        passes=Counter({k: v[0] for k, v in cases.items()}),
        trials=Counter({k: v[1] for k, v in cases.items()}),
    )


def write(path: Path, data: object) -> Path:
    path.write_text(data if isinstance(data, str) else json.dumps(data))
    return path


class TestExactTest:
    def test_one_case_is_fisher(self) -> None:
        rng = np.random.default_rng(0)
        for _ in range(100):
            n_old, n_new = (int(n) for n in rng.integers(1, 30, 2))
            old, new = int(rng.integers(0, n_old + 1)), int(rng.integers(0, n_new + 1))
            p_value, _ = stratified_exact_test([(old, n_old, new, n_new)])
            fisher = stats.fisher_exact([[old, n_old - old], [new, n_new - new]])[1]
            assert p_value == pytest.approx(fisher)

    def test_one_trial_per_case_is_mcnemar(self) -> None:
        # 9 cases only passed before, 2 only pass now, the others did not move
        cases = [(1, 1, 0, 1)] * 9 + [(0, 1, 1, 1)] * 2 + [(1, 1, 1, 1)] * 20
        p_value, excess = stratified_exact_test(cases)
        assert p_value == pytest.approx(stats.binomtest(2, 11).pvalue)
        assert excess < 0

    def test_false_alarms_stay_below_alpha(self) -> None:
        rng = np.random.default_rng(1)
        alarms = 0
        for _ in range(300):
            rates = rng.beta(4, 1, 10)
            old, new = rng.binomial(5, rates), rng.binomial(5, rates)
            counts = [(int(a), 5, int(b), 5) for a, b in zip(old, new, strict=True)]
            alarms += stratified_exact_test(counts)[0] < 0.05
        assert alarms / 300 < 0.05


class TestCompareRuns:
    def test_small_drops_add_up_across_cases(self) -> None:
        # No case is significant alone, the total is
        old = make_run(**{f"c{i}": (10, 10) for i in range(8)})
        new = make_run(**{f"c{i}": (8, 10) for i in range(8)})
        comparison = compare_runs(new, old)
        assert not comparison.regressed_cases
        assert comparison.regression
        assert comparison.delta == pytest.approx(-0.2)

    def test_one_broken_case_is_found_when_the_total_is_even(self) -> None:
        old = make_run(broken=(20, 20), fixed=(0, 20))
        new = make_run(broken=(0, 20), fixed=(20, 20))
        comparison = compare_runs(new, old)
        assert comparison.p_value > 0.05
        assert [c.name for c in comparison.regressed_cases] == ["broken"]
        assert comparison.regression

    def test_improvement_is_not_a_regression(self) -> None:
        comparison = compare_runs(make_run(a=(20, 20)), make_run(a=(5, 20)))
        assert comparison.p_value < 0.05
        assert not comparison.regression

    def test_smallest_drop_is_the_edge_of_what_is_detected(self) -> None:
        old = make_run(a=(20, 20))
        drop = compare_runs(old, old).smallest_drop
        assert drop is not None
        lost = round(drop * 20)
        assert compare_runs(make_run(a=(20 - lost, 20)), old).regression
        assert not compare_runs(make_run(a=(21 - lost, 20)), old).regression

    def test_smallest_drop_grows_with_the_noise(self) -> None:
        # 30 cases, one trial each. Without noise 6 lost passes are enough.
        old = {f"c{i}": (1, 1) for i in range(30)}
        quiet = compare_runs(make_run(**old), make_run(**old)).smallest_drop
        assert quiet == pytest.approx(6 / 30)
        # With 10 cases that flip, 5 each way, it takes 9 against 1
        flips = {f"d{i}": (int(i < 5), 1) for i in range(10)}
        flipped = {name: (1 - passed, 1) for name, (passed, _) in flips.items()}
        noisy = compare_runs(make_run(**old, **flipped), make_run(**old, **flips)).smallest_drop
        assert noisy == pytest.approx(8 / 40)

    def test_too_few_trials_to_detect_anything(self) -> None:
        run = make_run(a=(2, 2))
        assert compare_runs(run, run).smallest_drop is None

    def test_cases_in_one_run_only_are_left_out(self) -> None:
        comparison = compare_runs(make_run(a=(1, 1), new=(0, 9)), make_run(a=(1, 1), old=(9, 9)))
        assert comparison.added == ["new"]
        assert comparison.removed == ["old"]
        assert not comparison.regression


def inspect_log(path: Path, *samples: tuple[str, object], **metadata: object) -> Path:
    """An Inspect log with one score for each sample."""
    return write(
        path,
        {
            "eval": {"task": "shop"},
            "plan": {},
            "samples": [
                {"id": name, "scores": {"match": {"value": value}}, "metadata": metadata}
                for name, value in samples
            ],
        },
    )


class TestImporters:
    def test_inspect_json(self, tmp_path: Path) -> None:
        def sample(name: object, value: object, **more: object) -> dict[str, object]:
            return {"id": name, "scores": {"match": {"value": value}}, **more}

        log = {
            "eval": {},
            "plan": {},
            "samples": [
                sample(1, "C"),
                sample(1, "I"),
                sample(2, 0.7),
                sample(2, "C", error={"message": "timeout"}),
                {"id": 3, "scores": None},
            ],
        }
        path = write(tmp_path / "log.json", log)
        run = load_counts([path])
        assert run.trials == {"1": 2, "2": 1}
        assert run.passes["1"] == 1
        assert run.passes["2"] == 0
        assert run.errors == 2
        assert run.partial == 1
        assert load_counts([path], pass_score=0.5).passes["2"] == 1

    def test_inspect_with_two_scorers_asks_which(self, tmp_path: Path) -> None:
        scores = {"match": {"value": "C"}, "judge": {"value": "I"}}
        path = write(
            tmp_path / "log.json",
            {"eval": {}, "plan": {}, "samples": [{"id": "a", "scores": scores}]},
        )
        with pytest.raises(ResultsError, match="judge, match"):
            load_counts([path])
        assert load_counts([path], scorer="judge").passes["a"] == 0

    @pytest.mark.parametrize(
        ("value", "passes"), [("yes", 1), ("False", 0), ("1.0", 1), (True, 1), ("N", 0)]
    )
    def test_inspect_scores_read_as_inspect_does(
        self, tmp_path: Path, value: object, passes: int
    ) -> None:
        run = load_counts([inspect_log(tmp_path / "log.json", ("a", value))])
        assert (run.passes["a"], run.trials["a"], run.partial) == (passes, 1, 0)

    @pytest.mark.parametrize("value", [float("nan"), None])
    def test_unscored_inspect_sample_is_not_a_failure(self, tmp_path: Path, value: object) -> None:
        run = load_counts([inspect_log(tmp_path / "log.json", ("a", "C"), ("a", value))])
        assert (run.passes["a"], run.trials["a"], run.errors) == (1, 1, 1)

    def test_group_from_the_metadata(self, tmp_path: Path) -> None:
        path = inspect_log(tmp_path / "log.json", ("a", "C"), ("b", "I"), kind="refund")
        assert load_counts([path], group_field="kind").groups == {"a": "refund", "b": "refund"}
        assert load_counts([path], group_field="other").groups == {}
        assert load_counts([path]).groups == {}

    def test_eval_archive_gives_the_same_as_its_json(self, tmp_path: Path) -> None:
        log = pytest.importorskip("inspect_ai.log")
        source = inspect_log(
            tmp_path / "log.json", ("a", "C"), ("a", "I"), ("b", float("nan")), kind="refund"
        )
        data = json.loads(source.read_text())
        data["version"] = 2
        data["status"] = "success"
        data["eval"] |= {
            "created": "2026-12-31T00:00:00+00:00",
            "dataset": {},
            "model": "m",
            "config": {},
        }
        for epoch, sample in enumerate(data["samples"], 1):
            sample |= {"epoch": epoch, "input": "?", "target": "!"}
        whole = log.EvalLog.model_validate(data)
        for name in ("run.eval", "run.json"):
            log.write_eval_log(whole, str(tmp_path / name))
        one, two = (
            load_counts([tmp_path / name], group_field="kind") for name in ("run.eval", "run.json")
        )
        assert one == two
        assert one.trials == {"a": 2}
        assert (one.errors, one.tasks, one.groups) == (1, {"shop"}, {"a": "refund", "b": "refund"})

    def test_promptfoo_groups_repetitions(self, tmp_path: Path) -> None:
        def result(index: int, success: bool, reason: int = 0) -> dict[str, object]:
            return {
                "testIdx": index,
                "promptIdx": 0,
                "provider": {"id": "openai:x"},
                "vars": {"q": "hi"},
                "testCase": {"description": "greets"},
                "success": success,
                "failureReason": reason,
            }

        results = [result(0, True), result(1, False, 1), result(2, False, 2)]
        path = write(tmp_path / "out.json", {"evalId": "e", "results": {"results": results}})
        run = load_counts([path])
        assert run.trials == {"greets | q=hi": 2}
        assert run.passes["greets | q=hi"] == 1
        assert run.errors == 1

    def test_harbor_job(self, tmp_path: Path) -> None:
        rewards = {"1.0": ["fix-git__a1", "fix-git__b2"], "0.0": ["fix-git__c3", "chess__d4"]}
        job = {
            "n_total_trials": 5,
            "stats": {"evals": {"agent__bench": {"reward_stats": {"reward": rewards}}}},
        }
        run = load_counts([write(tmp_path / "result.json", job)])
        assert run.trials == {"fix-git": 3, "chess": 1}
        assert run.passes["fix-git"] == 2
        assert run.errors == 1

    def test_junit_groups_pytest_repeat(self, tmp_path: Path) -> None:
        path = write(
            tmp_path / "run.xml",
            """<testsuites><testsuite>
            <testcase classname="t" name="test_p[a-b-1-2]"><failure/></testcase>
            <testcase classname="t" name="test_p[a-b-2-2]"/>
            <testcase classname="t" name="test_s[1-2]"/>
            <testcase classname="t" name="test_s[2-2]"/>
            <testcase classname="t" name="test_range[3-4]"/>
            <testcase classname="t" name="test_skip"><skipped/></testcase>
            <testcase classname="t" name="test_setup"><error/></testcase>
            </testsuite></testsuites>""",
        )
        run = load_counts([path])
        assert run.trials == {"t::test_p[a-b]": 2, "t::test_s": 2, "t::test_range[3-4]": 1}
        assert run.passes["t::test_p[a-b]"] == 1
        assert run.errors == 1

    def test_files_of_one_run_are_added(self, tmp_path: Path) -> None:
        one = write(tmp_path / "1.csv", "case,passed\na,true\nb,0\n")
        two = write(tmp_path / "2.csv", "case,passed\na,FAIL\n")
        run = load_counts([one, two])
        assert run.trials == {"a": 2, "b": 1}
        assert run.passes["a"] == 1

    @pytest.mark.parametrize(
        ("name", "content"),
        [
            ("a.json", "not json"),
            ("a.json", "[]"),
            ("a.json", '{"results": 3}'),
            ("a.xml", "<open>"),
            ("a.csv", "name,ok\n"),
            ("a.csv", "case,passed\na,maybe\n"),
            ("a.csv", "case,passed\n"),
        ],
    )
    def test_unreadable_file(self, tmp_path: Path, name: str, content: str) -> None:
        with pytest.raises(ResultsError):
            load_counts([write(tmp_path / name, content)])


@pytest.mark.parametrize(
    ("old", "new", "exit_code", "text"),
    [
        ("a,1\n" * 20, "a,1\n" * 19 + "a,0\n", 0, "No change beyond noise"),
        ("a,1\n" * 20, "a,0\n" * 20, 1, "Worse"),
        ("a,0\n" * 20, "a,1\n" * 20, 0, "Better"),
        ("a,1\n", "b,1\n", 2, "no test case in common"),
    ],
)
def test_command(tmp_path: Path, old: str, new: str, exit_code: int, text: str) -> None:
    before = write(tmp_path / "old.csv", "case,passed\n" + old)
    now = write(tmp_path / "new.csv", "case,passed\n" + new)
    result = CliRunner().invoke(main, ["compare", str(now), "-b", str(before)])
    assert result.exit_code == exit_code, result.output
    assert text in result.output
