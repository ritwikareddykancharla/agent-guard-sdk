"""Primitive 4: Typer + Rich CLI (`agent-guard`).

Commands:
- `agent-guard report <traces.jsonl>`
- `agent-guard export-evals <traces.jsonl> --out eval_cases.jsonl`
- `agent-guard scan <text>`
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from agent_guard.guardrails import InjectionDetector, PIIScrubber
from agent_guard.profiler import export_eval_cases, load_spans, render_ascii_report, summarize_traces

app = typer.Typer(
    name="agent-guard",
    help="Drop-in guardrails, bottleneck profiler, and trace-to-eval CLI for Python LLM agents.",
    no_args_is_help=True,
)
console = Console()


@app.command("report")
def report_cmd(
    traces_path: Path = typer.Argument(..., exists=True, readable=True, help="Path to JSONL trace file."),
    plain: bool = typer.Option(False, "--plain", help="Emit plain ASCII waterfall report for CI logs."),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable summary JSON."),
) -> None:
    """Print per-step p50/p95 latency, token share, USD share, bottleneck flags, and guardrail blocks."""
    spans = load_spans(traces_path)
    summary = summarize_traces(spans)

    if json_out:
        typer.echo(json.dumps(summary, indent=2))
        return

    if plain:
        typer.echo(render_ascii_report(summary))
        return

    header = (
        f"[bold]Traces:[/bold] {summary['total_traces']}   "
        f"[bold]Spans:[/bold] {summary['total_spans']}   "
        f"[bold]Total Latency:[/bold] {summary['total_duration_ms']:.1f} ms   "
        f"[bold]Tokens:[/bold] {summary['total_tokens']:,}   "
        f"[bold]Spend:[/bold] ${summary['total_cost_usd']:.6f}\n"
        f"[bold]Overhead p50/p95:[/bold] {summary['overhead_p50_ms']:.3f} / {summary['overhead_p95_ms']:.3f} ms   "
        f"[bold]PII Redactions:[/bold] {summary['total_redactions']}   "
        f"[bold]Guardrail Blocks:[/bold] {summary['guardrail_blocks']}   "
        f"[bold]Budget Halts:[/bold] {summary['budget_breakers']}"
    )
    console.print(Panel(header, title="agent-guard profiler report", border_style="cyan"))

    table = Table(show_header=True, header_style="bold white")
    table.add_column("Step", style="bold")
    table.add_column("Calls", justify="right")
    table.add_column("p50 ms", justify="right")
    table.add_column("p95 ms", justify="right")
    table.add_column("Tok %", justify="right")
    table.add_column("USD %", justify="right")
    table.add_column("Flamegraph (Latency Share)")
    table.add_column("Flag")

    for row in summary["steps"]:
        bar_len = max(1, int(round(row["latency_share_pct"] / 5.0)))
        bar = "█" * min(20, bar_len)
        flag = ""
        if row["is_latency_bottleneck"] and row["is_cost_bottleneck"]:
            flag = "[bold red]BOTTLENECK (TIME+USD)[/bold red]"
        elif row["is_latency_bottleneck"]:
            flag = "[bold yellow]BOTTLENECK (TIME)[/bold yellow]"
        elif row["is_cost_bottleneck"]:
            flag = "[bold magenta]BOTTLENECK (USD)[/bold magenta]"
        elif row["blocks_or_errors"] > 0:
            flag = f"[red]{row['blocks_or_errors']} blocked[/red]"

        table.add_row(
            row["step"],
            str(row["calls"]),
            f"{row['p50_ms']:.1f}",
            f"{row['p95_ms']:.1f}",
            f"{row['token_share_pct']:.1f}%",
            f"{row['cost_share_pct']:.1f}%",
            f"[cyan]{bar:<20}[/cyan] {row['latency_share_pct']:.1f}%",
            flag,
        )

    console.print(table)


@app.command("export-evals")
def export_evals_cmd(
    traces_path: Path = typer.Argument(..., exists=True, readable=True, help="Path to JSONL trace file."),
    out: Path = typer.Option(Path("eval_cases.jsonl"), "--out", "-o", help="Output JSONL eval dataset path."),
    failures_only: bool = typer.Option(
        False,
        "--failures-only",
        help="Only export blocked/error/budget-exceeded spans (skip clean PII redactions).",
    ),
) -> None:
    """Convert failed, blocked, budget-exceeded, or redacted production traces into a Pytest JSONL dataset."""
    spans = load_spans(traces_path)
    cases = export_eval_cases(spans, out_path=out, include_redacted=not failures_only)
    typer.echo(f"Exported {len(cases)} eval cases to {out}")


@app.command("scan")
def scan_cmd(
    text: str = typer.Argument(..., help="Prompt or tool output text to scan for PII, secrets, and injections."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON result."),
) -> None:
    """Run local deterministic PII scrubbing and prompt-injection checks on a text string."""
    scrubber = PIIScrubber()
    detector = InjectionDetector()
    scrub = scrubber.scrub_text(text)
    injections = detector.scan_text(text)
    result = {
        "sanitized": scrub.sanitized,
        "redaction_count": scrub.redaction_count,
        "redaction_categories": scrub.categories,
        "injection_blocked": len(injections) > 0,
        "injection_rules": [f.rule_id for f in injections],
    }
    if as_json:
        typer.echo(json.dumps(result, indent=2))
        return
    typer.echo(f"Sanitized: {result['sanitized']}")
    typer.echo(f"Redactions: {result['redaction_count']} ({result['redaction_categories']})")
    typer.echo(f"Injection Blocked: {result['injection_blocked']} ({result['injection_rules']})")


def main(argv: Optional[list[str]] = None) -> None:
    app(args=argv)


if __name__ == "__main__":  # pragma: no cover
    app()
