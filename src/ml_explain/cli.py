"""Click CLI entry point for ml-explain."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import click
from rich.console import Console

from . import __version__

console = Console()


@click.group()
@click.version_option(version=__version__, prog_name="ml-explain")
def main() -> None:
    """ml-explain: Generate explainability reports for ML models."""


@main.command()
@click.option("--model", "-m", required=True, type=click.Path(exists=False),
              help="Path to a joblib/pickle model file.")
@click.option("--data", "-d", required=True, type=click.Path(exists=False),
              help="Path to a CSV data file.")
@click.option("--target", "-t", required=True, help="Target column name in the data.")
@click.option("--output-dir", "-o", default="./ml_explain_output",
              help="Directory to save the report.")
@click.option("--no-narrate", is_flag=True, default=False,
              help="Skip LLM narrative generation.")
def explain(
    model: str,
    data: str,
    target: str,
    output_dir: str,
    no_narrate: bool,
) -> None:
    """Generate a full explainability report for a model."""
    import joblib
    import pandas as pd

    from .report import generate_report

    # Validate model path
    model_path = Path(model)
    if not model_path.exists():
        console.print(f"[red]Error: Model file not found: {model}[/red]")
        sys.exit(1)

    # Validate data path
    data_path = Path(data)
    if not data_path.exists():
        console.print(f"[red]Error: Data file not found: {data}[/red]")
        sys.exit(1)

    # Load model
    console.print("[dim]Loading model...[/dim]")
    try:
        loaded_model = joblib.load(str(model_path))
    except Exception as exc:
        console.print(f"[red]Error loading model: {exc}[/red]")
        sys.exit(1)

    # Load data
    console.print("[dim]Loading data...[/dim]")
    try:
        df = pd.read_csv(str(data_path))
    except Exception as exc:
        console.print(f"[red]Error loading data: {exc}[/red]")
        sys.exit(1)

    if target not in df.columns:
        console.print(f"[red]Error: Target column '{target}' not found in data.[/red]")
        console.print(f"[dim]Available columns: {', '.join(df.columns)}[/dim]")
        sys.exit(1)

    X = df.drop(columns=[target])
    y = df[target]

    # Get API key
    api_key = os.environ.get("ANTHROPIC_API_KEY") if not no_narrate else None

    if not no_narrate and not api_key:
        console.print("[yellow]Warning: ANTHROPIC_API_KEY not set. "
                      "Narrative will use fallback mode.[/yellow]")

    # Generate report
    console.print("[dim]Generating explainability report...[/dim]")
    result = generate_report(
        model=loaded_model,
        X=X,
        y=y,
        api_key=api_key,
        output_dir=output_dir,
        no_narrate=no_narrate,
    )

    console.print(f"\n[green]Report saved to: {result.html_path}[/green]")
    if result.charts:
        console.print(f"[green]Charts generated: {len(result.charts)}[/green]")
    if result.narrative:
        console.print("[green]Narrative included in report.[/green]")


if __name__ == "__main__":
    main()
