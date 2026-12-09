"""
WHAT: Run the pipeline stages in order: fetch -> clean -> dedup (later: extract -> ... -> digest).
INPUT:  GetText (fixture_get_text offline, http_get_text live), debug dir, fetch time
OUTPUT: RunStats — printed by cli.py; debug/*.json files to inspect each stage
WHY:    one plain linear function is easy to read and debug; each stage dumps its output
        so any published line can be traced back to its source article.
"""

import json
import logging
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel

from newsdigest import config
from newsdigest.cleaning import clean_article
from newsdigest.connectors import fetch_source
from newsdigest.connectors.base import GetText
from newsdigest.dedup import cluster_articles
from newsdigest.models import Article, IngestResult, RunStats, Source

logger = logging.getLogger(__name__)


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


def run_until_dedup(get_text: GetText, debug_dir: Path, fetched_at: datetime) -> RunStats:
    ingested = ingest(config.SOURCES, get_text, fetched_at)
    write_debug_json(debug_dir / "01_articles.json", ingested.articles)

    dedup = cluster_articles(ingested.articles)
    write_debug_json(debug_dir / "02_clusters.json", dedup.clusters)

    stats = ingested.stats
    stats.duplicates_merged = dedup.exact_duplicates_merged + dedup.similar_merged
    stats.clusters = len(dedup.clusters)
    logger.info("Dedup: %d articles -> %d clusters", len(ingested.articles), stats.clusters)
    return stats
