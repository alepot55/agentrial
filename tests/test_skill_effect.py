"""Tests for the verdict on a skill and for reading its results."""

import itertools
import json
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from agentrial.cli import main
from agentrial.comparison import stratified_exact_test
from agentrial.importers import ResultsError
from agentrial.skill_effect import Effect, judge_skill, permutation_test, runs_needed
from agentrial.skill_results import SkillResults, SkillRun, load_skill_results


def make_results(*cases: tuple[list[float], list[float]]) -> SkillResults:
    return SkillResults(
        skill="with_skill",
        baseline="without_skill",
        cases={
            f"case {i}": ([SkillRun(s) for s in a], [SkillRun(s) for s in b])
            for i, (a, b) in enumerate(cases)
        },
    )


def write_run(folder: Path, passed: int, total: int, **timing: float) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    expectations = [{"text": f"check {i}", "passed": i < passed} for i in range(total)]
    summary = {"passed": passed, "failed": total - passed, "total": total}
    grading = {"expectations": expectations, "summary": summary}
    (folder / "grading.json").write_text(json.dumps(grading))
    if timing:
        (folder / "timing.json").write_text(json.dumps(timing))


def write_case(case: Path, without: list[int], with_: list[int], total: int = 5) -> None:
    for name, scores in (("without_skill", without), ("with_skill", with_)):
        for i, passed in enumerate(scores, 1):
            write_run(case / name / f"run-{i}", passed, total)


class TestPermutationTest:
    def test_counts_every_way_to_deal_the_runs(self) -> None:
        rng = np.random.default_rng(0)
        for _ in range(40):
            cases = [
                tuple((rng.integers(0, 8, rng.integers(1, 4)) / 7).tolist() for _ in range(2))
                for _ in range(rng.integers(1, 4))
            ]
            whole = [([round(s * 1000) for s in a], [round(s * 1000) for s in b]) for a, b in cases]
            expected = sum(sum(a + b) * len(b) / len(a + b) for a, b in whole)
            seen = abs(sum(sum(b) for _, b in whole) - expected)
            deals = itertools.product(
                *[[sum(c) for c in itertools.combinations(a + b, len(b))] for a, b in whole]
            )
            share = np.mean([abs(sum(d) - expected) >= seen - 1e-6 for d in deals])
            assert permutation_test(cases) == pytest.approx(share)

    def test_agrees_with_compare_on_passes_and_failures(self) -> None:
        counts = [(1, 5, 4, 5), (2, 5, 2, 5), (0, 5, 3, 5)]
        scores = [
            ([1.0] * a + [0.0] * (5 - a), [1.0] * b + [0.0] * (5 - b)) for a, _, b, _ in counts
        ]
        assert permutation_test(scores) == pytest.approx(stratified_exact_test(counts)[0])

    def test_no_difference_is_certain_to_be_chance(self) -> None:
        assert permutation_test([([0.5, 0.5], [0.5, 0.5])]) == 1.0

    def test_false_alarms_stay_below_alpha(self) -> None:
        # Assertions of one run stand or fall together, as they do in practice
        rng = np.random.default_rng(1)
        alarms = 0
        for _ in range(400):
            quality = rng.beta(0.5, 0.5, (6, 6))
            runs = rng.binomial(7, quality) / 7
            alarms += permutation_test([(r[:3].tolist(), r[3:].tolist()) for r in runs]) < 0.05
        assert alarms / 400 < 0.07


class TestVerdict:
    def test_helps(self) -> None:
        effect = judge_skill(make_results(*[([0.2, 0.4, 0.2], [0.8, 1.0, 0.8])] * 3))
        assert effect.effect is Effect.HELPS
        assert effect.runs_needed is None

    def test_hurts(self) -> None:
        effect = judge_skill(make_results(*[([0.8, 1.0, 0.8], [0.2, 0.4, 0.2])] * 3))
        assert effect.effect is Effect.HURTS

    def test_three_runs_of_one_case_are_never_enough(self) -> None:
        effect = judge_skill(make_results(([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])))
        assert effect.effect is Effect.UNSURE
        assert effect.runs_needed == 4

    def test_plan_reaches_its_power(self) -> None:
        rng = np.random.default_rng(2)
        cases = [([0.0, 0.0, 1.0], [0.0, 1.0, 1.0])] * 4
        runs = runs_needed(cases, 0.05)
        assert runs is not None
        found = [
            permutation_test(
                [(list(rng.choice(a, runs)), list(rng.choice(b, runs))) for a, b in cases]
            )
            < 0.05
            for _ in range(200)
        ]
        assert 0.7 < np.mean(found) < 0.95

    def test_no_plan_without_a_difference(self) -> None:
        assert runs_needed([([0.0, 1.0], [1.0, 0.0])], 0.05) is None

    def test_tokens_are_judged_too(self) -> None:
        results = make_results(*[([1.0] * 3, [1.0] * 3)] * 3)
        for without, with_ in results.cases.values():
            for i, run in enumerate(without):
                run.tokens = 1000 + i
            for i, run in enumerate(with_):
                run.tokens = 2000 + i
        effect = judge_skill(results)
        assert effect.tokens is not None and effect.tokens.p_value < 0.05
        assert effect.effect is Effect.UNSURE
        assert effect.seconds is None


class TestLoad:
    def test_reads_the_last_iteration(self, tmp_path: Path) -> None:
        write_case(tmp_path / "iteration-2" / "eval-1", [0], [1])
        write_case(tmp_path / "iteration-10" / "eval-1", [2], [4])
        results = load_skill_results(tmp_path)
        without, with_ = results.cases["eval-1"]
        assert (without[0].score, with_[0].score) == (0.4, 0.8)
        assert results.sources == [tmp_path / "iteration-10"]

    def test_reads_one_run_without_run_folders(self, tmp_path: Path) -> None:
        # The layout of agent-skills-eval
        for name, passed in (("with_skill", 3), ("without_skill", 1)):
            write_run(tmp_path / "sums" / name, passed, 4, duration_ms=2500, total_tokens=900)
        run = load_skill_results(tmp_path).cases["sums"][1][0]
        assert (run.score, run.seconds, run.tokens) == (0.75, 2.5, 900)

    def test_adds_several_paths_together(self, tmp_path: Path) -> None:
        for folder in ("a", "b"):
            write_case(tmp_path / folder / "eval-1", [1], [2])
        results = load_skill_results([tmp_path / "a", tmp_path / "b"])
        assert [len(side) for side in results.cases["eval-1"]] == [2, 2]

    def test_reads_a_benchmark_file(self, tmp_path: Path) -> None:
        runs = [
            {
                "eval_id": 1,
                "eval_name": "Ocean",
                "configuration": name,
                "run_number": 1,
                "result": {"pass_rate": 0.5, "passed": p, "total": 7, "tokens": 0},
            }
            for name, p in (("with_skill", 6), ("without_skill", 2))
        ]
        path = tmp_path / "benchmark.json"
        path.write_text(json.dumps({"runs": runs}))
        without, with_ = load_skill_results(path).cases["1: Ocean"]
        assert with_[0].score == pytest.approx(6 / 7)
        assert without[0].tokens is None  # a zero was not measured

    def test_a_run_that_was_not_graded_is_not_a_zero(self, tmp_path: Path) -> None:
        write_case(tmp_path / "eval-1", [5, 5], [5, 5])
        (tmp_path / "eval-1" / "with_skill" / "run-2" / "grading.json").write_text("{")
        results = load_skill_results(tmp_path)
        assert results.ungraded == 1
        assert [r.score for r in results.cases["eval-1"][1]] == [1.0]

    def test_a_case_with_one_side_is_left_out(self, tmp_path: Path) -> None:
        write_case(tmp_path / "eval-1", [1], [2])
        write_case(tmp_path / "eval-2", [], [2])
        results = load_skill_results(tmp_path)
        assert list(results.cases) == ["eval-1"]
        assert results.one_sided == ["eval-2"]

    def test_two_baselines_need_a_choice(self, tmp_path: Path) -> None:
        write_case(tmp_path / "eval-1", [1], [3])
        write_run(tmp_path / "eval-1" / "old_skill" / "run-1", 2, 5)
        with pytest.raises(ResultsError, match="Choose with --baseline"):
            load_skill_results(tmp_path)
        assert load_skill_results(tmp_path, "old_skill").cases["eval-1"][0][0].score == 0.4

    @pytest.mark.parametrize("content", ["[]", "{", '{"runs": []}', '{"runs": [1]}'])
    def test_other_files_are_refused(self, tmp_path: Path, content: str) -> None:
        path = tmp_path / "benchmark.json"
        path.write_text(content)
        with pytest.raises(ResultsError):
            load_skill_results(path)


class TestCommand:
    def run(self, *args: object) -> tuple[int, str]:
        result = CliRunner().invoke(main, ["skill", *map(str, args)])
        return result.exit_code, result.output

    def test_exit_codes(self, tmp_path: Path) -> None:
        for name, without, with_ in (
            ("helps", [1, 1, 2], [5, 4, 5]),
            ("hurts", [5, 4, 5], [1, 1, 2]),
            ("unsure", [3, 4, 3], [4, 3, 4]),
        ):
            for i in range(3):
                write_case(tmp_path / name / f"eval-{i}", without, with_)
        (tmp_path / "empty").mkdir()
        assert self.run(tmp_path / "helps", "--strict")[0] == 0
        assert self.run(tmp_path / "hurts")[0] == 1
        assert self.run(tmp_path / "unsure")[0] == 0
        assert self.run(tmp_path / "unsure", "--strict")[0] == 1
        assert self.run(tmp_path / "empty")[0] == 2

    def test_says_what_to_do_when_unsure(self, tmp_path: Path) -> None:
        for i in range(3):
            write_case(tmp_path / f"eval-{i}", [3, 4, 3], [4, 3, 4])
        output = self.run(tmp_path)[1]
        assert "Cannot tell yet" in output
        assert "runs of each case on each side" in output

    def test_names_the_assertions_that_never_change(self, tmp_path: Path) -> None:
        write_case(tmp_path / "eval-1", [1, 2, 2], [3, 3, 4])
        report = json.loads(self.run(tmp_path, "--json")[1])
        assert [a["text"] for a in report["idle_assertions"]] == ["check 0", "check 4"]
        assert report["verdict"] == "unsure"
