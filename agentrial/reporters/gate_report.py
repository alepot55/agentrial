"""Output of ``agentrial gate``."""

import json
from dataclasses import asdict

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from agentrial.gate import Decision, GateResult, GroupChange


def gate_report_json(result: GateResult) -> str:
    """The decision as JSON, with ``null`` as the name of all the cases together."""
    return json.dumps(asdict(result), indent=2)


def print_gate(result: GateResult, console: Console) -> None:
    """Print the decision first, then the groups.

    Args:
        result: The decision on the change.
        console: Where to print.
    """
    everything = result.groups[0]
    console.print(
        f"{everything.cases} test cases, {result.trials_before:,} trials before and "
        f"{result.trials_now:,} now, in {result.runs} of at most {result.budget} runs"
    )
    if result.left_out:
        console.print(
            f"[yellow]Left out: {len(result.left_out)} cases that some file does not have[/yellow]"
        )
    if result.errors_before or result.errors_now:
        console.print(
            f"[yellow]Trials that ended in an error: {result.errors_before} before and "
            f"{result.errors_now} now. They are left out, unless --errors-fail is given[/yellow]",
            soft_wrap=True,
        )
    if result.other_task:
        console.print("[yellow]The logs are of tasks with different names[/yellow]")

    if result.decision is Decision.WORSE:
        worse = [g for g in result.groups if g.worse]
        console.print(
            f"\n[bold red]Worse[/bold red], seen at run {result.runs}: "
            + "; ".join(_change(g) for g in worse),
            soft_wrap=True,
        )
        if result.runs < result.runs_given:
            extra = result.runs_given - result.runs
            later = "the run after it was" if extra == 1 else f"the {extra} runs after it were"
            console.print(f"It was already clear, so {later} not read.")
    elif result.decision is Decision.NO_SIGN:
        console.print(f"\n[bold green]No sign of a drop[/bold green]: {_change(everything)}")
        console.print(
            "You can stop here. A small drop can be real and stay unseen, above all in a "
            "group with few cases.",
            soft_wrap=True,
        )
    else:
        console.print(f"\n[bold]Run it again[/bold], not clear yet: {_change(everything)}")

    if len(result.groups) > 1:
        _print_groups(result.groups, console)


def _change(group: GroupChange) -> str:
    name = "all the cases" if group.name is None else escape(group.name)
    points = (group.now - group.before) * 100
    return f"{name} {group.before:.1%} to {group.now:.1%} ({points:+.1f} points)"


def _print_groups(groups: list[GroupChange], console: Console) -> None:
    table = Table(show_header=True, header_style="bold")
    table.add_column("Group", overflow="fold")
    for title in ("Cases", "Before", "Now", "Change"):
        table.add_column(title, justify="right", no_wrap=True)
    table.add_column("", no_wrap=True)
    for g in groups:
        table.add_row(
            "[bold]all[/bold]" if g.name is None else escape(g.name),
            str(g.cases),
            f"{g.before:.1%}",
            f"{g.now:.1%}",
            f"{(g.now - g.before) * 100:+.1f}",
            "[red]worse[/red]" if g.worse else "",
        )
    console.print()
    console.print(table)
