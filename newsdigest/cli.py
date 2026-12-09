"""
WHAT: Command line entry point: `python -m newsdigest.cli run [--offline] [--until dedup]`.
INPUT:  command line options
OUTPUT: run summary printed to the terminal; debug/*.json files written by pipeline.py
WHY:    --offline swaps the network for saved fixtures, so the whole pipeline can be
        developed and demoed without HTTP or an API key.
"""

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer

from newsdigest.connectors.base import fixture_get_text, http_get_text
from newsdigest.models import RunStats
from newsdigest.pipeline import run_until_dedup

SUPPORTED_UNTIL = "dedup"  # later phases add the remaining stages

app = typer.Typer()


@app.callback()
def main() -> None:
    """News digest pipeline."""
    # With only one command, typer would hide it; a callback keeps `run` a subcommand.


def print_stats(stats: RunStats) -> None:
    for source_name, count in stats.articles_fetched.items():
        typer.echo(f"Fetched {source_name}: {count} articles")
    for source_name, error in stats.fetch_errors.items():
        typer.echo(f"Fetch error {source_name}: {error}")
    typer.echo(f"Duplicates merged: {stats.duplicates_merged}")
    typer.echo(f"Clusters: {stats.clusters}")


@app.command()
def run(
    offline: Annotated[
        bool, typer.Option("--offline/--online", help="Read saved fixtures, not the web.")
    ] = False,
    until: Annotated[str, typer.Option(help="Last stage to run.")] = SUPPORTED_UNTIL,
    debug_dir: Annotated[Path, typer.Option(help="Where stage outputs are written.")] = Path(
        "debug"
    ),
) -> None:
    """Fetch, clean and dedup the news sources."""
    if until != SUPPORTED_UNTIL:
        raise typer.BadParameter(
            f"only '{SUPPORTED_UNTIL}' is supported so far", param_hint="--until"
        )
    logging.basicConfig(level=logging.INFO)
    if offline:
        typer.echo("OFFLINE / FAKE LLM")
    get_text = fixture_get_text if offline else http_get_text
    stats = run_until_dedup(get_text, debug_dir, datetime.now(UTC))
    print_stats(stats)
    typer.echo(f"Debug files: {debug_dir}")


if __name__ == "__main__":
    app()
