"""
WHAT: Command line entry point: `python -m newsdigest.cli run [--offline] [--until STAGE]`.
INPUT:  command line options
OUTPUT: run summary printed to the terminal; debug/*.json files written by pipeline.py;
        a full run also writes edition.md + edition.json and saves the edition to SQLite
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
from newsdigest.connectors.base import GetText, fixture_get_text, http_get_text
from newsdigest.fake_llm import FakeLLM, offline_llm, offline_verifier_llm
from newsdigest.llm import MetaLLM, StructuredLLM
from newsdigest.models import LLMUsage, RunStats, StoredEdition
from newsdigest.pipeline import Stage, run_pipeline
from newsdigest.publish import run_edition, write_edition_files
from newsdigest.stats import format_cost, total_usage
from newsdigest.storage import save_edition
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
    # Items, not calls: retries and cache hits make the call count differ from the item count.
    if stats.verify_failures > 0 and stats.verify_failures == stats.verify_attempted:
        # A full outage fails open: every item keeps its Layer 1 status, so say it loudly.
        typer.echo("WARNING: every verifier call failed; items were not checked by Layer 2")
    # Counted before the caps: rank keeps only some flagged items per section.
    typer.echo(f"Needs review (before rank): {stats.needs_review}")
    typer.echo(f"Published: {stats.items_published}")
    # Calls and tokens of both roles (extract + verify), then the verifier's share.
    typer.echo(f"LLM calls: {sum(stats.llm_calls.values())} (cache hits: {stats.llm_cache_hits})")
    usage = total_usage(stats)
    typer.echo(f"Tokens in/out: {usage.input_tokens} / {usage.output_tokens}")
    verify_usage = stats.llm_usage.get(VERIFY_ROLE, LLMUsage())
    typer.echo(
        f"Verifier {stats.verifier_model}: {verify_calls} calls, "
        f"tokens in/out {verify_usage.input_tokens} / {verify_usage.output_tokens}"
    )


def save_and_print_edition(stored: StoredEdition, out_dir: Path, db_path: Path) -> None:
    stats = stored.edition.run_stats
    print_stats(stats)
    typer.echo(f"Estimated cost USD: {format_cost(stats.estimated_cost_usd)}")
    typer.echo(f"Runtime seconds: {stats.runtime_seconds}")
    # A bad key or no network gives an empty edition: it must not replace a good one.
    if stats.items_published == 0:
        typer.echo("Run published nothing: no edition written or saved")
        raise typer.Exit(1)
    write_edition_files(stored, out_dir)
    save_edition(db_path, stored.edition, stored.markdown)
    typer.echo(
        f"Edition: {out_dir / 'edition.md'}, {out_dir / 'edition.json'} (saved to {db_path})"
    )


@app.command()
def run(
    offline: Annotated[
        bool, typer.Option("--offline/--online", help="Read saved fixtures, not the web.")
    ] = False,
    # Typer turns the Literal into a choice: an unknown stage is a usage error (exit 2).
    until: Annotated[Stage, typer.Option(help="Last stage to run.")] = "rank",
    debug_dir: Annotated[
        Path, typer.Option(help="Where stage outputs are written.")
    ] = config.DEBUG_DIR,
    out_dir: Annotated[
        Path, typer.Option(help="Where edition.md and edition.json are written.")
    ] = config.OUTPUT_DIR,
    db: Annotated[Path, typer.Option(help="SQLite file the edition is saved to.")] = config.DB_PATH,
) -> None:
    """Fetch, clean, dedup, extract, ground, verify and rank the news; publish the edition."""
    logging.basicConfig(level=logging.INFO)
    get_text: GetText
    llm: StructuredLLM
    verifier: StructuredLLM
    if offline:
        typer.echo("OFFLINE / FAKE LLM")
        get_text, fetched_at = fixture_get_text, config.OFFLINE_FETCHED_AT
        llm, verifier = offline_llm(), offline_verifier_llm()
    elif until == "dedup":
        # Dedup calls no LLM, so debugging fetch and clustering needs no API key.
        get_text, fetched_at = http_get_text, datetime.now(UTC)
        llm = verifier = FakeLLM({}, default=None, model="unused")
    else:
        settings = Settings()
        get_text, fetched_at = http_get_text, datetime.now(UTC)
        llm = MetaLLM(settings, settings.llm_model, config.LLM_CACHE_DIR)
        verifier = MetaLLM(settings, settings.verifier_model, config.LLM_CACHE_DIR)
    if until == "rank":
        stored = run_edition(
            get_text, llm, verifier, debug_dir, fetched_at, "offline" if offline else "live"
        )
        save_and_print_edition(stored, out_dir, db)
    else:
        # An early stop is for debugging a stage: no edition is written or saved.
        print_stats(run_pipeline(get_text, llm, verifier, debug_dir, fetched_at, until).stats)
    typer.echo(f"Debug files: {debug_dir}")


if __name__ == "__main__":
    app()
