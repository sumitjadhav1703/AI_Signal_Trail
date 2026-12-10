"""
WHAT: Run the whole pipeline once and turn the result into an edition (markdown + JSON).
INPUT:  offline flag and debug dir — from api.py; or ready-made getter + LLMs — from cli.py
OUTPUT: StoredEdition (not saved: the caller decides), edition.md + edition.json files
WHY:    the CLI and the API share one path from "run" to "edition", so both publish
        exactly the same thing with the same cost and runtime stats.
"""

import time
from datetime import UTC, datetime
from pathlib import Path

from newsdigest import config
from newsdigest.config import Settings
from newsdigest.connectors.base import GetText, fixture_get_text, http_get_text
from newsdigest.digest import build_edition, edition_to_json, render_markdown
from newsdigest.fake_llm import offline_llm, offline_verifier_llm
from newsdigest.llm import MetaLLM, StructuredLLM
from newsdigest.models import Mode, StoredEdition
from newsdigest.pipeline import run_pipeline
from newsdigest.stats import estimate_cost_usd, log_run_summary


def generate_edition(offline: bool, debug_dir: Path) -> StoredEdition:
    """Offline: fixtures + recorded answers at a frozen time. Live: the web + Meta models now."""
    if offline:
        return run_edition(
            fixture_get_text,
            offline_llm(),
            offline_verifier_llm(),
            debug_dir,
            config.OFFLINE_FETCHED_AT,
            "offline",
        )
    settings = Settings()
    # MetaLLM raises ValueError here when MODEL_API_KEY is empty, before any fetching.
    llm = MetaLLM(settings, settings.llm_model, config.LLM_CACHE_DIR)
    verifier = MetaLLM(settings, settings.verifier_model, config.LLM_CACHE_DIR)
    return run_edition(http_get_text, llm, verifier, debug_dir, datetime.now(UTC), "live")


def run_edition(
    get_text: GetText,
    llm: StructuredLLM,
    verifier: StructuredLLM,
    debug_dir: Path,
    fetched_at: datetime,
    mode: Mode,
) -> StoredEdition:
    """Run every stage, add cost + runtime, log the summary and render the edition."""
    started = time.monotonic()  # monotonic: a clock change during the run cannot break it
    result = run_pipeline(get_text, llm, verifier, debug_dir, fetched_at, until="rank")
    result.stats.estimated_cost_usd = estimate_cost_usd(result.stats)
    result.stats.runtime_seconds = round(time.monotonic() - started, config.RUNTIME_DECIMALS)
    log_run_summary(result.stats)
    # The edition is dated by the fetch time, so an offline edition is frozen in time too.
    edition = build_edition(result, fetched_at, mode)
    return StoredEdition(edition=edition, markdown=render_markdown(edition))


def write_edition_files(stored: StoredEdition, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "edition.md").write_text(stored.markdown, encoding="utf-8")
    (out_dir / "edition.json").write_text(edition_to_json(stored.edition), encoding="utf-8")
