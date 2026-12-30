"""Read the results of a skill tried with and without it.

The layout is the one of Anthropic's skill-creator, which agent-skills-eval
writes too: a ``benchmark.json``, or a folder for each test case that holds a
folder for each configuration (``with_skill``, ``without_skill``,
``new_skill``, ``old_skill``) with a ``grading.json`` for each run.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentrial.importers import ResultsError

SKILL_CONFIGURATIONS = ("with_skill", "new_skill")
BASELINE_CONFIGURATIONS = ("without_skill", "old_skill")
_CONFIGURATIONS = SKILL_CONFIGURATIONS + BASELINE_CONFIGURATIONS


@dataclass
class SkillRun:
    """One run of a test case.

    Attributes:
        score: Share of the assertions that passed.
        assertions: Whether each assertion passed, by its text.
        tokens: Tokens used, if recorded.
        seconds: Duration, if recorded.
    """

    score: float
    assertions: dict[str, bool] = field(default_factory=dict)
    tokens: float | None = None
    seconds: float | None = None


@dataclass
class SkillResults:
    """The runs of every test case, on the two sides.

    Attributes:
        skill: Name of the configuration under test.
        baseline: Name of the configuration it is compared with.
        cases: For each test case, the runs of the baseline and of the skill.
        one_sided: Cases left out because one side has no graded run.
        ungraded: Runs left out because they have no result.
        sources: The files or folders that were read.
    """

    skill: str
    baseline: str
    cases: dict[str, tuple[list[SkillRun], list[SkillRun]]]
    one_sided: list[str] = field(default_factory=list)
    ungraded: int = 0
    sources: list[Path] = field(default_factory=list)


# (test case, configuration, run or None if it has no result)
_Row = tuple[str, str, SkillRun | None]


def load_skill_results(
    paths: Path | str | Iterable[Path | str], baseline: str | None = None
) -> SkillResults:
    """Load a benchmark of a skill.

    Args:
        paths: A ``benchmark.json``, the folder of one iteration, or a workspace
            of several iterations, of which the last is read. The runs of
            several paths are added together.
        baseline: Configuration to compare with. Needed only if there are both
            ``without_skill`` and ``old_skill``.

    Returns:
        The runs of the test cases that both sides have.

    Raises:
        ResultsError: If there is nothing to compare.
    """
    paths = [Path(paths)] if isinstance(paths, str | Path) else [Path(p) for p in paths]
    rows: list[_Row] = []
    sources = []
    for given in paths:
        source, own_rows = _read(given)
        rows += own_rows
        sources.append(source)
    path = ", ".join(str(source) for source in sources)

    found = {configuration for _, configuration, run in rows if run}
    skill = _choose(path, found, SKILL_CONFIGURATIONS, None)
    against = _choose(path, found, BASELINE_CONFIGURATIONS, baseline)

    sides: dict[str, tuple[list[SkillRun], list[SkillRun]]] = {}
    ungraded = 0
    for case, configuration, run in rows:
        if configuration not in (skill, against):
            continue
        both = sides.setdefault(case, ([], []))
        if run is None:
            ungraded += 1
        else:
            both[configuration == skill].append(run)

    cases = {case: both for case, both in sides.items() if both[0] and both[1]}
    if not cases:
        raise ResultsError(f"{path}: no test case has runs of both {skill} and {against}")
    return SkillResults(
        skill=skill,
        baseline=against,
        cases=cases,
        one_sided=[case for case in sides if case not in cases],
        ungraded=ungraded,
        sources=sources,
    )


def _read(path: Path) -> tuple[Path, list[_Row]]:
    """Read one path. Returns the file or folder that was used, and its runs."""
    if path.is_dir():
        path = _last_iteration(path)
        rows = list(_from_folders(path / "runs" if (path / "runs").is_dir() else path))
        if not rows and (path / "benchmark.json").exists():
            path = path / "benchmark.json"
            rows = list(_from_benchmark(path))
    else:
        rows = list(_from_benchmark(path))
    if not rows:
        raise ResultsError(
            f"{path}: no run of a skill. The folder of the test cases is expected, "
            "each with with_skill and without_skill inside"
        )
    return path, rows


def _choose(path: str, found: set[str], known: tuple[str, ...], wanted: str | None) -> str:
    there = [name for name in known if name in found]
    if wanted:
        if wanted not in there:
            raise ResultsError(f"{path}: no graded run of {wanted}")
        return wanted
    if not there:
        raise ResultsError(f"{path}: no graded run of {' or '.join(known)}")
    if len(there) > 1:
        raise ResultsError(f"{path}: runs of both {' and '.join(there)}. Choose with --baseline")
    return there[0]


def _last_iteration(folder: Path) -> Path:
    numbered = [
        (int(match[1]), child)
        for child in folder.iterdir()
        if child.is_dir() and (match := re.fullmatch(r"iteration-(\d+)", child.name))
    ]
    return max(numbered)[1] if numbered else folder


def _from_folders(folder: Path) -> Iterator[_Row]:
    for case_dir in sorted(p for p in folder.iterdir() if p.is_dir()):
        case = _case_name(case_dir)
        for configuration in _CONFIGURATIONS:
            side = case_dir / configuration
            if not side.is_dir():
                continue
            run_dirs = sorted(p for p in side.glob("run-*") if p.is_dir()) or [side]
            for run_dir in run_dirs:
                yield case, configuration, _graded_run(run_dir)


def _case_name(case_dir: Path) -> str:
    metadata = _read_object(case_dir / "eval_metadata.json")
    name = metadata.get("eval_name")
    # Two cases can have the same name, two folders cannot
    return f"{case_dir.name}: {name}" if name and name != case_dir.name else case_dir.name


def _graded_run(run_dir: Path) -> SkillRun | None:
    grading = _read_object(run_dir / "grading.json")
    timing = _read_object(run_dir / "timing.json")
    own_timing = grading.get("timing")
    own_seconds = own_timing.get("total_duration_seconds") if isinstance(own_timing, dict) else None
    seconds = _positive(own_seconds) or _positive(timing.get("total_duration_seconds"))
    if seconds is None and (milliseconds := _positive(timing.get("duration_ms"))):
        seconds = milliseconds / 1000
    return _to_run(
        grading.get("summary"),
        # agentskills.io calls them assertion_results
        grading.get("expectations") or grading.get("assertion_results"),
        _positive(timing.get("total_tokens")),
        seconds,
    )


def _read_object(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _from_benchmark(path: Path) -> Iterator[_Row]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as e:
        raise ResultsError(f"{path}: {e}") from e
    runs = data.get("runs") if isinstance(data, dict) else None
    if not isinstance(runs, list):
        raise ResultsError(f"{path}: not a benchmark.json of skill-creator")
    for row in runs:
        if not isinstance(row, dict) or row.get("configuration") not in _CONFIGURATIONS:
            continue
        case = str(row.get("eval_id", ""))
        if name := row.get("eval_name"):
            case = f"{case}: {name}" if case and case != name else str(name)
        result = row.get("result")
        result = result if isinstance(result, dict) else {}
        yield (
            case,
            row["configuration"],
            _to_run(
                result,
                row.get("expectations"),
                _positive(result.get("tokens")),
                _positive(result.get("time_seconds")),
            ),
        )


def _to_run(
    summary: Any, assertions: Any, tokens: float | None, seconds: float | None
) -> SkillRun | None:
    """Build a run, or None if it was not graded."""
    passed_by_text = {
        str(a["text"]): a["passed"]
        for a in (assertions if isinstance(assertions, list) else [])
        if isinstance(a, dict) and "text" in a and isinstance(a.get("passed"), bool)
    }
    summary = summary if isinstance(summary, dict) else {}
    passed, total = _number(summary.get("passed")), _number(summary.get("total"))
    if passed is not None and total:
        score = passed / total
    elif passed_by_text:
        score = sum(passed_by_text.values()) / len(passed_by_text)
    elif total is None and (rate := _number(summary.get("pass_rate"))) is not None:
        score = rate
    else:
        return None
    if not 0 <= score <= 1:
        return None
    return SkillRun(score, passed_by_text, tokens, seconds)


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return None
    return float(value)


def _positive(value: Any) -> float | None:
    number = _number(value)
    return number if number and number > 0 else None
