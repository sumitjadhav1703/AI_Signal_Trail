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
from newsdigest.fake_llm import offline_llm, offline_verifier_llm
from newsdigest.llm import MetaLLM
from newsdigest.models import LLMUsage, RunStats
from newsdigest.pipeline import Stage, run_pipeline
from newsdigest.verify_llm import VERIFY_ROLE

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
    typer.echo(f"Verify flags added: {stats.verify_flags_added}")
    typer.echo(f"Verifier failures: {stats.verify_failures}")
    verify_calls = stats.llm_calls.get(VERIFY_ROLE, 0)
    if stats.verify_failures > 0 and stats.verify_failures == verify_calls:
        # A full outage fails open: every item keeps its Layer 1 status, so say it loudly.
        typer.echo("WARNING: every verifier call failed; items were not checked by Layer 2")
    typer.echo(f"Needs review: {stats.needs_review}")
    typer.echo(f"Published: {stats.items_published}")
    # Calls and tokens of both roles (extract + verify), then the verifier's share.
    typer.echo(f"LLM calls: {sum(stats.llm_calls.values())} (cache hits: {stats.llm_cache_hits})")
    tokens_in = sum(usage.input_tokens for usage in stats.llm_usage.values())
    tokens_out = sum(usage.output_tokens for usage in stats.llm_usage.values())
    typer.echo(f"Tokens in/out: {tokens_in} / {tokens_out}")
    verify_usage = stats.llm_usage.get(VERIFY_ROLE, LLMUsage())
    typer.echo(
        f"Verifier {stats.verifier_model}: {stats.llm_calls.get(VERIFY_ROLE, 0)} calls, "
        f"tokens in/out {verify_usage.input_tokens} / {verify_usage.output_tokens}"
    )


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
    """Fetch, clean, dedup, extract, ground, verify and rank the news."""
    logging.basicConfig(level=logging.INFO)
    if offline:
        typer.echo("OFFLINE / FAKE LLM")
        result = run_pipeline(
            fixture_get_text,
            offline_llm(),
            offline_verifier_llm(),
            debug_dir,
            config.OFFLINE_FETCHED_AT,
            until,
        )
    else:
        settings = Settings()
        llm = MetaLLM(settings, settings.llm_model, config.LLM_CACHE_DIR)
        verifier = MetaLLM(settings, settings.verifier_model, config.LLM_CACHE_DIR)
        result = run_pipeline(http_get_text, llm, verifier, debug_dir, datetime.now(UTC), until)
    print_stats(result.stats)
    typer.echo(f"Debug files: {debug_dir}")


if __name__ == "__main__":
    app()
