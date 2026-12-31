"""Terminal output of ``agentrial compare``."""

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from agentrial.comparison import CaseChange, Comparison
from agentrial.importers import RunCounts

MAX_ROWS = 20


def format_p(p_value: float) -> str:
    """Format a p-value, which is never exactly zero."""
    return "<0.001" if p_value < 0.001 else f"{p_value:.3f}"


def print_run_comparison(
    comparison: Comparison, new: RunCounts, old: RunCounts, console: Console
) -> None:
    """Print the verdict first, then the cases that moved the most.

    Args:
        comparison: The comparison to print.
        new: The run that was judged.
        old: The run it was compared with.
        console: Where to print.
    """
    n_new = sum(c.counts[3] for c in comparison.cases)
    n_old = sum(c.counts[1] for c in comparison.cases)
    console.print(
        f"{len(comparison.cases)} test cases in both runs, {n_old} trials before "
        f"and {n_new} now"
    )
    _print_left_out(comparison, new, old, console)

    before = sum(c.counts[0] / c.counts[1] for c in comparison.cases) / len(comparison.cases)
    change = comparison.delta * 100
    significant = comparison.p_value < comparison.alpha
    if significant and comparison.worse:
        verdict = "[bold red]Worse[/bold red]"
    elif significant:
        verdict = "[bold green]Better[/bold green]"
    else:
        verdict = "[bold]No change beyond noise[/bold]"
    console.print(
        f"\n{verdict}: average pass rate {before:.1%} to {before + comparison.delta:.1%} "
        f"({change:+.1f} points, p {format_p(comparison.p_value)})",
        soft_wrap=True,
    )

    if not significant:
        if comparison.smallest_drop is None:
            console.print("These trials are too few to detect any drop.")
        else:
            console.print(
                "With these trials only a measured drop of about "
                f"{comparison.smallest_drop * 100:.1f} points or more counts. "
                "A smaller one can be real and stay unseen.",
                soft_wrap=True,
            )

    regressed = comparison.regressed_cases
    if regressed:
        console.print(f"[red]{len(regressed)} test cases got worse on their own.[/red]")

    _print_cases(comparison.cases, console)


def _print_left_out(
    comparison: Comparison, new: RunCounts, old: RunCounts, console: Console
) -> None:
    if comparison.added or comparison.removed:
        console.print(
            f"[yellow]Left out: {len(comparison.removed)} cases only in the old run, "
            f"{len(comparison.added)} only in the new one[/yellow]"
        )
    if new.errors or old.errors:
        console.print(
            f"[yellow]Trials that ended in an error: {old.errors} before and "
            f"{new.errors} now. They are left out, unless --errors-fail is given[/yellow]",
            soft_wrap=True,
        )
    if new.partial or old.partial:
        console.print(
            f"[yellow]{old.partial + new.partial} scores were neither 0 nor 1. "
            "--pass-score sets where a pass starts[/yellow]"
        )


def _print_cases(cases: list[CaseChange], console: Console) -> None:
    moved = sorted((c for c in cases if c.delta), key=lambda c: (c.p_value, c.delta))
    if not moved:
        return

    table = Table(show_header=True, header_style="bold")
    table.add_column("Test case", overflow="fold")
    table.add_column("Before", justify="right", no_wrap=True)
    table.add_column("Now", justify="right", no_wrap=True)
    table.add_column("p", justify="right", no_wrap=True)
    table.add_column("", no_wrap=True)
    for case in moved[:MAX_ROWS]:
        before, n_before, now, n_now = case.counts
        label = "[dim]unclear[/dim]"
        if case.significant:
            label = "[red]worse[/red]" if case.delta < 0 else "[green]better[/green]"
        table.add_row(
            escape(case.name),
            f"{before}/{n_before}",
            f"{now}/{n_now}",
            format_p(case.p_value),
            label,
        )
    console.print()
    console.print(table)
    if len(moved) > MAX_ROWS:
        console.print(f"[dim]and {len(moved) - MAX_ROWS} more that moved[/dim]")
