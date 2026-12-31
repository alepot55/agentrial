"""Tests for ``agentrial gate``."""

import json

import numpy as np
import pytest
from click.testing import CliRunner
from scipy import stats

from agentrial.cli import _in_order, main
from agentrial.gate import Decision, gate, looks
from agentrial.importers import RunCounts


def counts(passes: dict[str, int], trials: int = 1) -> RunCounts:
    run = RunCounts()
    for case, n in passes.items():
        run.passes[case], run.trials[case] = n, trials
    return run


def by_prefix(case: str) -> str:
    return case.split("/")[0]


def everything(cases: int) -> np.ndarray:
    return np.ones((1, cases), dtype=np.float32)


class TestDecision:
    """What it says, on results with a clear answer."""

    names = [f"{g}/{i}" for g in ("cancel", "refund") for i in range(10)]
    old = counts(dict.fromkeys(names, 8), trials=10)

    def run(self, cancel: int, refund: int) -> RunCounts:
        """One run that passes the first cases of each group."""
        n = {"cancel": cancel, "refund": refund}
        return counts({c: int(int(c.split("/")[1]) < n[by_prefix(c)]) for c in self.names})

    def test_finds_a_drop_hidden_in_a_flat_total(self):
        runs = [self.run(5, 10)] * 5
        assert gate(runs, self.old, budget=5).decision is Decision.NO_SIGN
        result = gate(runs, self.old, budget=5, group_of=by_prefix)
        assert result.decision is Decision.WORSE
        assert [g.name for g in result.groups if g.worse] == ["cancel"]
        assert result.groups[0].before == pytest.approx(0.8)

    def test_stops_at_the_first_run_of_a_clear_drop(self):
        result = gate([self.run(0, 0)] * 3, self.old, budget=10)
        assert (result.decision, result.runs) == (Decision.WORSE, 1)
        assert result.trials_now == 20

    def test_never_blocks_a_gain(self):
        result = gate([self.run(10, 10)] * 5, self.old, budget=10, group_of=by_prefix)
        assert result.decision is Decision.NO_SIGN
        assert not any(g.worse for g in result.groups)

    def test_does_not_let_go_before_half_of_the_runs(self):
        result = gate([self.run(9, 9)] * 4, self.old, budget=10)
        assert result.decision is Decision.RUN_AGAIN

    def test_the_last_run_always_decides(self):
        for cancel in range(11):
            result = gate([self.run(cancel, 8)] * 2, self.old, budget=2, group_of=by_prefix)
            assert result.decision is not Decision.RUN_AGAIN

    def test_a_later_run_changes_no_earlier_decision(self):
        runs = [self.run(6, 7), self.run(5, 8), self.run(6, 6), self.run(0, 10)]
        partial = [gate(runs[:k], self.old, 4, by_prefix) for k in range(1, 5)]
        first = next(r for r in partial if r.decision is Decision.WORSE)
        assert gate(runs, self.old, 4, by_prefix) == partial[-1]
        assert partial[-1].runs == first.runs

    def test_only_equal_results_say_nothing(self):
        old = counts({"a": 10, "b": 0}, trials=10)
        result = gate([counts({"a": 1, "b": 0})], old, budget=1)
        assert (result.decision, result.p_value) == (Decision.NO_SIGN, 1.0)

    def test_leaves_out_cases_missing_in_a_file(self):
        result = gate([counts({"a": 1, "new": 1})], counts({"a": 1, "b": 1}), budget=2)
        assert result.left_out == ["b", "new"]

    def test_refuses_what_it_cannot_judge(self):
        one = counts({"a": 1})
        with pytest.raises(ValueError, match="budget of 1"):
            gate([one, one], one, budget=1)
        with pytest.raises(ValueError, match="no test case"):
            gate([one], counts({"b": 1}), budget=1)
        with pytest.raises(ValueError, match="no run"):
            gate([], one, budget=1)


class TestShuffles:
    """The numbers behind the decision."""

    @pytest.mark.parametrize("trials", [1, 7])
    def test_one_case_is_fishers_test(self, trials):
        old, new = 9, max(0, trials - 5)
        look = next(looks(np.array([[old], [new]]), np.array([[10], [trials]]), everything(1), 1))
        exact = stats.hypergeom.cdf(new, 10 + trials, old + new, trials)
        assert look.p_value == pytest.approx(exact, abs=0.015)

    @pytest.mark.parametrize("trials", [1, 3])
    def test_blocks_a_change_that_does_nothing_as_often_as_it_says(self, trials):
        rng = np.random.default_rng(5)
        rates = np.array([1.0, 0.95, 0.9, 0.9, 0.8, 0.7, 0.5, 0.5, 0.3, 0.1] * 3)
        scopes = np.vstack([np.ones(30), np.arange(30) < 10, np.arange(30) >= 10]).astype("f4")
        n = np.full((6, 30), trials)
        n[0] = 8
        blocked = 0
        for _ in range(400):
            *_, last = looks(rng.binomial(n, rates), n, scopes, 5, alpha=0.1, shuffles=500)
            blocked += last.decision is Decision.WORSE
        # 40 expected at most. Beyond 57 comes by chance less than 1 time in 200
        assert 15 <= blocked <= 57

    def test_more_runs_may_be_planned_than_made(self):
        passes = np.array([[8] * 6, [0] * 6])
        n = np.array([[10] * 6, [1] * 6])
        p = [next(looks(passes, n, everything(6), budget)) for budget in (1, 10)]
        assert p[0].p_value == p[1].p_value
        assert p[0].decision is Decision.WORSE


class TestCommand:
    """The command line."""

    def write(self, folder, name, rows):
        path = folder / name
        path.write_text("case,group,passed\n" + "".join(f"{c},{g},{p}\n" for c, g, p in rows))
        return str(path)

    @pytest.fixture
    def files(self, tmp_path):
        cases = [(f"{g}-{i}", g) for g in ("cancel", "refund") for i in range(10)]
        old = self.write(tmp_path, "old.csv", [(*c, 1) for c in cases] * 5)
        bad = self.write(tmp_path, "bad.csv", [(*c, int(c[1] == "refund")) for c in cases])
        good = self.write(tmp_path, "good.csv", [(*c, 1) for c in cases])
        return old, bad, good

    def call(self, *args):
        return CliRunner().invoke(main, ["gate", *args])

    def test_exit_codes(self, files):
        old, bad, good = files
        assert self.call(bad, "-b", old, "--budget", "3").exit_code == 1
        assert self.call(good, "-b", old, "--budget", "3").exit_code == 3
        assert self.call(good, good, "-b", old, "--budget", "3").exit_code == 0
        assert self.call(good, good, "-b", old, "--budget", "1").exit_code == 2
        assert self.call(good, "-b", old, "--budget", "1", "--group-by", "(").exit_code == 2

    def test_says_which_group_got_worse(self, files):
        old, bad, _ = files
        output = self.call(bad, "-b", old, "--budget", "3").output
        assert "Worse, seen at run 1" in output
        assert "cancel 100.0% to 0.0% (-100.0 points)" in output

    def test_groups_from_the_names(self, files):
        old, bad, _ = files
        result = self.call(bad, "-b", old, "--budget", "3", "--group-by", r"^(\w+)-\d", "--json")
        data = json.loads(result.output)
        assert [g["name"] for g in data["groups"]] == [None, "cancel", "refund"]
        assert data["decision"] == "worse"

    def test_inspect_logs_by_metadata_with_errors_counted(self, tmp_path):
        def log(name, task, *samples):
            path = tmp_path / name
            data = [
                {
                    "id": f"{kind}-{i}",
                    "metadata": {"kind": kind},
                    "scores": {"match": {"value": value}},
                    "error": error,
                }
                for kind, value, error in samples
                for i in range(10)
            ]
            path.write_text(json.dumps({"eval": {"task": task}, "plan": {}, "samples": data}))
            return str(path)

        good = [("cancel", "C", None), ("refund", "C", None)]
        old = log("old.json", "shop", *good * 5)
        bad = log("bad.json", "shop2", *good, ("cancel", "I", None), ("refund", "C", "timeout"))
        args = (bad, "-b", old, "--budget", "3", "--group-field")
        output = self.call(*args, "kind").output
        assert "cancel 100.0% to 50.0%" in output
        assert "ended in an error: 0 before and 10 now" in output
        assert "tasks with different names" in output
        data = json.loads(self.call(*args, "kind", "--json").output)
        assert (data["errors_before"], data["errors_now"], data["other_task"]) == (0, 10, True)
        failed = json.loads(self.call(*args, "kind", "--json", "--errors-fail").output)
        assert [g["now"] for g in failed["groups"]] == [0.5, 0.5, 0.5]
        assert self.call(*args, "colour").exit_code == 2
        assert self.call(*args, "kind", "--group-by", "^c").exit_code == 2

    def test_order_of_the_runs(self):
        assert _in_order(("r-1.csv", "r-10.csv", "r-2.csv")) == ["r-1.csv", "r-2.csv", "r-10.csv"]
        assert _in_order(("b.csv", "a.csv")) == ["b.csv", "a.csv"]
