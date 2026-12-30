"""Output of ``agentrial skill``."""

from typing import Any

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from agentrial.reporters.comparison_report import format_p
from agentrial.skill_effect import MAX_PLANNED_RUNS, Change, Effect, SkillEffect
from agentrial.skill_results import SkillResults

_VERDICTS = {
    Effect.HELPS: "[bold green]The skill helps[/bold green]",
    Effect.HURTS: "[bold red]The skill makes it worse[/bold red]",
    Effect.UNSURE: "[bold]Cannot tell yet[/bold]",
}


def skill_report_json(effect: SkillEffect, results: SkillResults) -> dict[str, Any]:
    """The verdict as data, for a script or an agent."""

    def change(c: Change | None) -> dict[str, float] | None:
        if c is None:
            return None
        return {"before": c.before, "after": c.after, "p_value": c.p_value}

    return {
        "verdict": effect.effect.value,
        "sources": [str(source) for source in results.sources],
        "skill": results.skill,
        "baseline": results.baseline,
        "score": change(effect.score),
        "tokens": change(effect.tokens),
        "seconds": change(effect.seconds),
        "alpha": effect.alpha,
        "runs_per_case_needed": effect.runs_needed,
        "cases": {
            case: {"before": [r.score for r in a], "after": [r.score for r in b]}
            for case, (a, b) in results.cases.items()
        },
        "idle_assertions": [{"case": c, "text": t} for c, t in effect.idle_assertions],
        "assertions": effect.assertions,
        "left_out": {"one_sided_cases": results.one_sided, "ungraded_runs": results.ungraded},
    }


def print_skill_effect(effect: SkillEffect, results: SkillResults, console: Console) -> None:
    """Print the verdict first, then what it rests on."""
    n_before = sum(len(a) for a, _ in results.cases.values())
    n_after = sum(len(b) for _, b in results.cases.values())
    count = len(results.cases)
    console.print(
        f"{count} test case{'' if count == 1 else 's'}, {n_before} runs of {results.baseline} "
        f"and {n_after} of {results.skill}",
        soft_wrap=True,
    )
    console.print(
        f"[dim]Read from {escape(', '.join(str(s) for s in results.sources))}[/dim]",
        soft_wrap=True,
    )
    if results.one_sided:
        names = ", ".join(results.one_sided)
        console.print(
            f"[yellow]Left out, with runs on one side only: {escape(names)}[/yellow]",
            soft_wrap=True,
        )
    if results.ungraded:
        console.print(f"[yellow]Left out, not graded: {results.ungraded} runs[/yellow]")

    score = effect.score
    console.print(
        f"\n{_VERDICTS[effect.effect]}: assertions passed {score.before:.0%} to {score.after:.0%} "
        f"({(score.after - score.before) * 100:+.0f} points, p {format_p(score.p_value)})",
        soft_wrap=True,
    )
    if effect.effect is Effect.UNSURE:
        console.print(_what_to_do(effect), soft_wrap=True)
    for name, cost in (("Tokens", effect.tokens), ("Time", effect.seconds)):
        if cost:
            console.print(_cost_line(name, cost, effect.alpha), soft_wrap=True)

    _print_cases(results, console)
    if effect.idle_assertions:
        console.print(
            f"\n{len(effect.idle_assertions)} of {effect.assertions} assertions gave the same "
            "result in every run, with and without the skill. They say nothing about it:",
            soft_wrap=True,
        )
        for case, text in effect.idle_assertions[:5]:
            console.print(f"  {escape(case)}: {escape(text)}", soft_wrap=True)
        if len(effect.idle_assertions) > 5:
            console.print(f"  [dim]and {len(effect.idle_assertions) - 5} more[/dim]")


def _what_to_do(effect: SkillEffect) -> str:
    often = (
        "A skill that does nothing moves the score this much, up or down, "
        f"{effect.score.p_value:.0%} of the time."
    )
    if effect.runs_needed:
        return (
            f"{often} If it is real, about {effect.runs_needed} runs of each case on each side "
            "would show it. More cases do the same."
        )
    if effect.score.after == effect.score.before:
        return f"{often} Harder cases can tell more than more runs."
    return (
        f"{often} A difference this small would take more than {MAX_PLANNED_RUNS} runs of each "
        "case. Harder cases can tell more."
    )


def _cost_line(name: str, cost: Change, alpha: float) -> str:
    percent = (cost.after / cost.before - 1) * 100
    note = "" if cost.p_value < alpha else ", within noise"
    unit = "s" if name == "Time" else ""
    return (
        f"{name} per run: {cost.before:,.0f}{unit} to {cost.after:,.0f}{unit} "
        f"({percent:+.0f}%, p {format_p(cost.p_value)}{note})"
    )


def _print_cases(results: SkillResults, console: Console) -> None:
    table = Table(show_header=True, header_style="bold")
    table.add_column("Test case", overflow="fold")
    table.add_column("Without" if results.baseline == "without_skill" else "Old", justify="right")
    table.add_column("With" if results.baseline == "without_skill" else "New", justify="right")
    for case, (before, after) in results.cases.items():
        table.add_row(
            escape(case),
            " ".join(f"{r.score:.0%}" for r in before),
            " ".join(f"{r.score:.0%}" for r in after),
        )
    console.print()
    console.print(table)
