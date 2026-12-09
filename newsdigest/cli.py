"""
WHAT: Command line entry point: `python -m newsdigest.cli run [--offline] [--until STAGE]`.
INPUT:  command line options
OUTPUT: run summary printed to the terminal; debug/*.json files written by pipeline.py
WHY:    --offline swaps the network and the LLM for saved fixtures and recorded answers, so
        the whole pipeline can be developed and demoed without HTTP or an API key.
"""

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer

from newsdigest import config
from newsdigest.config import Settings
from newsdigest.connectors.base import fixture_get_text, http_get_text
from newsdigest.fake_llm import offline_llm
from newsdigest.llm import MetaLLM
from newsdigest.models import RunStats
from newsdigest.pipeline import Stage, run_pipeline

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
    typer.echo(f"Extracted: {stats.items_extracted}")
    typer.echo(f"Irrelevant: {stats.irrelevant_dropped}")
    typer.echo(f"Needs review: {stats.needs_review}")
    typer.echo(f"Published: {stats.items_published}")
    typer.echo(f"LLM calls: {sum(stats.llm_calls.values())} (cache hits: {stats.llm_cache_hits})")
    tokens_in = sum(usage.input_tokens for usage in stats.llm_usage.values())
    tokens_out = sum(usage.output_tokens for usage in stats.llm_usage.values())
    typer.echo(f"Tokens in/out: {tokens_in} / {tokens_out}")


@app.command()
def run(
    offline: Annotated[
        bool, typer.Option("--offline/--online", help="Read saved fixtures, not the web.")
    ] = False,
    # Typer turns the Literal into a choice: an unknown stage is a usage error (exit 2).
    until: Annotated[Stage, typer.Option(help="Last stage to run.")] = "rank",
    debug_dir: Annotated[Path, typer.Option(help="Where stage outputs are written.")] = Path(
        "debug"
    ),
) -> None:
    """Fetch, clean, dedup, extract, ground and rank the news."""
    logging.basicConfig(level=logging.INFO)
    if offline:
        typer.echo("OFFLINE / FAKE LLM")
        result = run_pipeline(
            fixture_get_text, offline_llm(), debug_dir, config.OFFLINE_FETCHED_AT, until
        )
    else:
        settings = Settings()
        llm = MetaLLM(settings, settings.llm_model, config.LLM_CACHE_DIR)
        result = run_pipeline(http_get_text, llm, debug_dir, datetime.now(UTC), until)
    print_stats(result.stats)
    typer.echo(f"Debug files: {debug_dir}")


if __name__ == "__main__":
    app()
