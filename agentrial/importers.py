"""Read pass and fail counts from result files, whatever tool wrote them.

Supported: agentrial reports, Inspect logs, promptfoo exports, the results of
a Harbor job (the runner of Terminal-Bench), JUnit XML (as pytest writes it)
and CSV files with a ``case`` and a ``passed`` column, and ``group`` if they like.
"""

from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

# Inspect writes these letters for correct, partial, incorrect and no answer
_INSPECT_LETTERS = {"C": 1.0, "P": 0.5, "I": 0.0, "N": 0.0}
_TRUE_WORDS = {"1", "true", "pass", "passed", "yes"}
_FALSE_WORDS = {"0", "false", "fail", "failed", "no"}


class ResultsError(ValueError):
    """The file cannot be read as the results of a run."""


@dataclass
class RunCounts:
    """Passes and trials of every test case of a run.

    Attributes:
        passes: Trials passed by each case.
        trials: Trials run for each case.
        errors: Trials that ended in an error of the tool and have no verdict.
        partial: Scores that were neither 0 nor 1.
        source: The tool that wrote the file.
        groups: The group of a case: the ``group`` column of a CSV, the suite
            when an agentrial report has several, or a field of the metadata.
        tasks: The Inspect tasks the logs are of.
    """

    passes: Counter[str] = field(default_factory=Counter)
    trials: Counter[str] = field(default_factory=Counter)
    errors: int = 0
    partial: int = 0
    source: str = ""
    groups: dict[str, str] = field(default_factory=dict)
    tasks: set[str] = field(default_factory=set)

    def add(self, case: str, passed: bool) -> None:
        """Count one trial."""
        self.trials[case] += 1
        self.passes[case] += passed

    def merge(self, other: RunCounts) -> None:
        """Add the trials of another file of the same run."""
        self.passes.update(other.passes)
        self.trials.update(other.trials)
        self.errors += other.errors
        self.partial += other.partial
        self.source = self.source or other.source
        self.groups.update(other.groups)
        self.tasks |= other.tasks


def load_counts(
    paths: Iterable[Path | str],
    scorer: str | None = None,
    pass_score: float = 1.0,
    group_field: str | None = None,
    errors_fail: bool = False,
) -> RunCounts:
    """Load one run from one or more files and add their trials together.

    Args:
        paths: Files of the same run.
        scorer: Which scorer to read, for Inspect logs with more than one.
        pass_score: Lowest numeric score that counts as a pass, for Inspect
            and Harbor.
        group_field: Field of the metadata that names the group of a case, for
            Inspect and promptfoo.
        errors_fail: Count a trial that ended in an error as failed, for
            Inspect and promptfoo. Otherwise it is left out.

    Returns:
        The counts of the run.

    Raises:
        ResultsError: If a file is not in a known format or has no trials.
    """
    run = RunCounts()
    options = _Options(scorer, pass_score, group_field, errors_fail)
    for path in paths:
        counts = _load_file(Path(path), options)
        if not counts.trials:
            raise ResultsError(f"{path}: no trial with a verdict")
        run.merge(counts)
    return run


@dataclass(frozen=True)
class _Options:
    """What to read in a file, as ``load_counts`` was asked."""

    scorer: str | None
    pass_score: float
    group_field: str | None
    errors_fail: bool

    def add_group(self, counts: RunCounts, case: str, metadata: dict[str, Any] | None) -> None:
        group = (metadata or {}).get(self.group_field) if self.group_field else None
        if group is not None:
            counts.groups[case] = str(group)

    def add_error(self, counts: RunCounts, case: str) -> None:
        counts.errors += 1
        if self.errors_fail:
            counts.add(case, False)


def _load_file(path: Path, options: _Options) -> RunCounts:
    suffix = path.suffix.lower()
    try:
        if suffix == ".eval":
            return _from_inspect(_read_inspect_archive(path), path, options)
        if suffix == ".xml":
            return _from_junit(ElementTree.parse(path).getroot())
        if suffix == ".csv":
            with open(path, newline="", encoding="utf-8-sig") as f:
                return _from_csv(csv.DictReader(f), path)
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError, ElementTree.ParseError) as e:
        raise ResultsError(f"{path}: {e}") from e

    if isinstance(data, dict):
        if "samples" in data and "eval" in data:
            return _from_inspect(data, path, options)
        if isinstance(data.get("results"), dict) and "results" in data["results"]:
            return _from_promptfoo(data["results"]["results"], options)
        if isinstance(data.get("results"), list) and "suite" in data:
            return _from_agentrial(data["results"])
        if "n_total_trials" in data and "stats" in data:
            return _from_harbor(data, path, options.pass_score)
        if "eval" in data and "plan" in data:
            raise ResultsError(f"{path}: this Inspect log has no samples")
    raise ResultsError(
        f"{path}: not an agentrial report, an Inspect log, a promptfoo export or a Harbor job"
    )


def _from_agentrial(results: list[dict[str, Any]]) -> RunCounts:
    counts = RunCounts(source="agentrial")
    for result in results:
        name = result["test_case"]["name"]
        for trial in result["trials"]:
            counts.add(name, trial["passed"])
        if "suite" in result:
            counts.groups[name] = result["suite"]
    return counts


def _read_inspect_archive(path: Path) -> dict[str, Any]:
    try:
        from inspect_ai.log import read_eval_log, read_eval_log_sample_summaries
    except ImportError as e:
        raise ResultsError(
            f"{path}: reading .eval files needs the inspect-ai package. Install it, or "
            f"convert the log with: inspect log dump {path.name} > log.json"
        ) from e

    # The summaries have the scores without the transcripts, which can be gigabytes
    samples = [
        {
            "id": sample.id,
            "error": sample.error,
            "metadata": sample.metadata,
            "scores": {name: {"value": s.value} for name, s in (sample.scores or {}).items()},
        }
        for sample in read_eval_log_sample_summaries(str(path))
    ]
    header = read_eval_log(str(path), header_only=True)
    return {"eval": {"task": header.eval.task}, "samples": samples}


def _from_inspect(log: dict[str, Any], path: Path, options: _Options) -> RunCounts:
    counts = RunCounts(source="Inspect")
    if task := (log.get("eval") or {}).get("task"):
        counts.tasks.add(task)
    samples = log["samples"] or []
    scorer = options.scorer

    names = sorted({name for s in samples for name in s.get("scores") or {}})
    if scorer is None and len(names) > 1:
        raise ResultsError(f"{path}: choose one of its scorers with --scorer: {', '.join(names)}")
    if scorer is not None and scorer not in names:
        raise ResultsError(f"{path}: no scorer {scorer!r}. It has: {', '.join(names) or 'none'}")
    name = scorer or (names[0] if names else "")

    for sample in samples:
        case = str(sample["id"])
        options.add_group(counts, case, sample.get("metadata"))
        score = (sample.get("scores") or {}).get(name)
        number = None if score is None else _inspect_number(score["value"], name, path)
        # A sample that broke, or that the scorer could not judge, has no verdict
        if number is None or sample.get("error"):
            options.add_error(counts, case)
            continue
        if number not in (0, 1):
            counts.partial += 1
        counts.add(case, number >= options.pass_score)
    return counts


def _inspect_number(value: Any, name: str, path: Path) -> float | None:
    """A score as Inspect's own metrics read it, or None if it is unscored."""
    if isinstance(value, str):
        word = value.lower()
        if value in _INSPECT_LETTERS:
            return _INSPECT_LETTERS[value]
        if word in ("yes", "true", "no", "false"):
            return float(word in ("yes", "true"))
        try:
            value = float(word)
        except ValueError:
            pass
    if value is None:
        return None
    if not isinstance(value, (int, float)):
        raise ResultsError(f"{path}: the score {value!r} of {name!r} is not a pass or a fail")
    return None if math.isnan(value) else float(value)


def _from_promptfoo(results: list[dict[str, Any]], options: _Options) -> RunCounts:
    counts = RunCounts(source="promptfoo")

    # testIdx grows with every repetition, so it does not identify a test. The
    # prompt and the provider are part of the name only when there is a choice:
    # otherwise the same tests on two models would have no name in common.
    def provider(result: dict[str, Any]) -> str:
        value = result.get("provider") or {}
        return str(value.get("label") or value.get("id") or "")

    providers = {provider(r) for r in results}
    prompts = {r.get("promptIdx") for r in results}

    for result in results:
        variables = result.get("vars") or {}
        parts = [
            (result.get("testCase") or {}).get("description") or "",
            ", ".join(f"{k}={v}" for k, v in sorted(variables.items())),
        ]
        if len(providers) > 1:
            parts.append(provider(result))
        if len(prompts) > 1:
            parts.append(f"prompt {result.get('promptIdx')}")
        case = " | ".join(p for p in parts if p) or "test"
        options.add_group(counts, case, (result.get("testCase") or {}).get("metadata"))
        # 2 is an error of the provider or of promptfoo, 1 a failed assertion
        if result.get("failureReason") == 2:
            options.add_error(counts, case)
            continue
        counts.add(case, bool(result["success"]))
    return counts


def _from_harbor(job: dict[str, Any], path: Path, pass_score: float) -> RunCounts:
    counts = RunCounts(source="Harbor")
    evals = job["stats"]["evals"]
    if len(evals) != 1:
        raise ResultsError(f"{path}: the job has {len(evals)} evals, it must have one")
    stats = next(iter(evals.values()))

    # Trials are listed under the reward they got, as task__suffix. Those that
    # crashed before the verifier have no reward and are only in the total.
    rewards = stats.get("reward_stats", {}).get("reward", {})
    listed = 0
    for reward, trials in rewards.items():
        for trial in trials:
            counts.add(trial.rsplit("__", 1)[0], float(reward) >= pass_score)
        listed += len(trials)
        if float(reward) not in (0, 1):
            counts.partial += len(trials)
    counts.errors = max(0, job["n_total_trials"] - listed)
    return counts


def _from_junit(root: ElementTree.Element) -> RunCounts:
    counts = RunCounts(source="JUnit")
    trials: list[tuple[str, bool]] = []
    for case in root.iter("testcase"):
        if case.find("skipped") is not None:
            continue
        if case.find("error") is not None:
            counts.errors += 1
            continue
        name = "::".join(p for p in (case.get("classname"), case.get("name")) if p)
        trials.append((name, case.find("failure") is None))

    repeated = _repeated_names(name for name, _ in trials)
    for name, passed in trials:
        counts.add(repeated.get(name, name), passed)
    return counts


def _repeated_names(names: Iterable[str]) -> dict[str, str]:
    """Map the names pytest-repeat gives to each repetition to a single name.

    It ends them with ``[2-10]``, or ``[param-2-10]``. A parameter may look the
    same, so the suffix goes only when all the repetitions are there.
    """
    found: defaultdict[tuple[str, int], dict[int, str]] = defaultdict(dict)
    for name in names:
        match = re.fullmatch(r"(.*)([\[-])(\d+)-(\d+)\]", name, re.DOTALL)
        if match:
            base = match[1] if match[2] == "[" else f"{match[1]}]"
            found[base, int(match[4])][int(match[3])] = name
    return {
        name: base
        for (base, total), repetitions in found.items()
        if set(repetitions) == set(range(1, total + 1))
        for name in repetitions.values()
    }


def _from_csv(rows: csv.DictReader[str], path: Path) -> RunCounts:
    counts = RunCounts(source="CSV")
    if not {"case", "passed"} <= set(rows.fieldnames or []):
        raise ResultsError(f"{path}: the CSV needs the columns case and passed")
    for line, row in enumerate(rows, 2):
        word = (row["passed"] or "").strip().lower()
        if word not in _TRUE_WORDS | _FALSE_WORDS:
            raise ResultsError(f"{path}, line {line}: passed is {word!r}, not true or false")
        counts.add(row["case"], word in _TRUE_WORDS)
        if row.get("group"):
            counts.groups[row["case"]] = row["group"]
    return counts
