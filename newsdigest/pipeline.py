"""
WHAT: Run the pipeline stages in order:
      fetch -> clean -> dedup -> extract -> ground -> verify -> rank.
INPUT:  GetText (fixture_get_text offline, http_get_text live), extractor and verifier
        StructuredLLMs (FakeLLM offline, MetaLLM live), debug dir, fetch time, the last stage
OUTPUT: PipelineResult (RunStats + ranked items) — printed by cli.py; debug/*.json per stage
WHY:    one plain linear function is easy to read and debug; each stage dumps its output
        so any published line can be traced back to its source article.
"""

import json
import logging
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from newsdigest import config
from newsdigest.cleaning import clean_article
from newsdigest.connectors import fetch_source
from newsdigest.connectors.base import GetText
from newsdigest.dedup import cluster_articles
from newsdigest.extract import extract_all
from newsdigest.grounding import ground_all
from newsdigest.llm import StructuredLLM
from newsdigest.models import (
    Article,
    ExtractedItem,
    IngestResult,
    PipelineResult,
    RunStats,
    Source,
    StoryCluster,
)
from newsdigest.rank import filter_and_rank
from newsdigest.verify_llm import verify_all

logger = logging.getLogger(__name__)

Stage = Literal["dedup", "extract", "ground", "verify", "rank"]  # the last stage a run executes

# The debug file each stage writes, in pipeline order.
STAGE_FILES = (
    "01_articles.json",
    "02_clusters.json",
    "03_extracted.json",
    "04_grounded.json",
    "04b_verified.json",
    "05_ranked.json",
)


def ingest(sources: list[Source], get_text: GetText, fetched_at: datetime) -> IngestResult:
    """Fetch and clean every source; a failing source is logged and skipped."""
    stats = RunStats()
    articles: list[Article] = []
    for source in sources:
        try:
            raw_articles = fetch_source(source, get_text, config.MAX_ARTICLES_PER_SOURCE)
        # Broad on purpose: this is the per-source boundary, and one dead source
        # (timeout, robots.txt, broken feed) must never kill the whole run.
        except Exception as error:
            logger.error("Fetching %s failed: %s", source.name, error)
            stats.fetch_errors[source.name] = str(error)
            continue
        if not raw_articles:
            # Usually a bot-check or error page served instead of the feed: make it visible.
            logger.error("Fetching %s returned 0 items", source.name)
            stats.fetch_errors[source.name] = "parsed 0 items"
            continue
        stats.articles_fetched[source.name] = len(raw_articles)
        # DATA: list[RawArticle] -> list[Article]; None means nothing to read, so it is dropped
        cleaned = [clean_article(raw, fetched_at) for raw in raw_articles]
        articles.extend(article for article in cleaned if article is not None)
    stats.articles_after_cleaning = len(articles)
    return IngestResult(articles=articles, stats=stats)


def write_debug_json(path: Path, items: Sequence[BaseModel]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # DATA: list of models -> JSON list (mode="json" turns datetimes into ISO strings)
    data = [item.model_dump(mode="json") for item in items]
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def clear_debug_json(debug_dir: Path) -> None:
    """Delete the stage files of an earlier run: a stale 05_ranked.json would look current."""
    # Only our own file names: --debug-dir may hold the user's files, JSON included.
    for name in STAGE_FILES:
        (debug_dir / name).unlink(missing_ok=True)


def run_pipeline(
    get_text: GetText,
    llm: StructuredLLM,
    verifier: StructuredLLM,
    debug_dir: Path,
    fetched_at: datetime,
    until: Stage = "rank",
) -> PipelineResult:
    """Run every stage up to `until`, writing one debug file per stage."""
    clear_debug_json(debug_dir)
    ingested = ingest(config.SOURCES, get_text, fetched_at)
    stats = ingested.stats
    write_debug_json(debug_dir / "01_articles.json", ingested.articles)

    clusters = dedup_articles(ingested.articles, stats)
    write_debug_json(debug_dir / "02_clusters.json", clusters)
    if until == "dedup":
        return PipelineResult(stats=stats, ranked=[])

    extracted = extract_all(clusters, llm, stats).items
    stats.irrelevant_dropped = sum(item.section == "irrelevant" for item in extracted)
    write_debug_json(debug_dir / "03_extracted.json", extracted)
    if until == "extract":
        return PipelineResult(stats=stats, ranked=[])

    clusters_by_id = {cluster.cluster_id: cluster for cluster in clusters}
    grounded = ground_all(extracted, clusters_by_id)
    stats.needs_review = count_needs_review(grounded)
    write_debug_json(debug_dir / "04_grounded.json", grounded)
    if until == "ground":
        return PipelineResult(stats=stats, ranked=[])

    verified = verify_all(grounded, clusters_by_id, verifier, stats)
    stats.needs_review = count_needs_review(verified)  # now with the Layer 2 flags
    write_debug_json(debug_dir / "04b_verified.json", verified)
    if until == "verify":
        return PipelineResult(stats=stats, ranked=[])

    # "now" = fetch time, not the wall clock, so offline runs give the same result every day.
    ranked = filter_and_rank(verified, clusters_by_id, fetched_at)
    stats.items_published = len(ranked)
    write_debug_json(debug_dir / "05_ranked.json", ranked)
    return PipelineResult(stats=stats, ranked=ranked)


def count_needs_review(items: list[ExtractedItem]) -> int:
    """Flagged items that could be published (irrelevant ones are dropped anyway)."""
    return sum(item.needs_review for item in items if item.section != "irrelevant")


def dedup_articles(articles: list[Article], stats: RunStats) -> list[StoryCluster]:
    """Group articles into story clusters and count what was merged."""
    result = cluster_articles(articles)
    stats.duplicates_merged = result.exact_duplicates_merged + result.similar_merged
    stats.clusters = len(result.clusters)
    logger.info("Dedup: %d articles -> %d clusters", len(articles), stats.clusters)
    return result.clusters
