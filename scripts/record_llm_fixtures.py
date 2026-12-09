"""
WHAT: Record REAL extraction answers for the offline fixture clusters (manual run, not pytest).
INPUT:  tests/fixtures/{crunchbase.xml, eu_startups.xml, hn_jobs.html} + MODEL_API_KEY from .env
OUTPUT: tests/fixtures/llm_responses.json — {primary article normalized URL: LLMExtraction JSON}
WHY:    `--offline` replays these through FakeLLM, so the offline demo shows real model output
        without network or key. Re-run after changing the prompt (PROMPT_VERSION).
"""

import json
import logging
from datetime import UTC, datetime

from newsdigest import config
from newsdigest.config import Settings
from newsdigest.connectors.base import fixture_get_text
from newsdigest.dedup import cluster_articles
from newsdigest.extract import extract_cluster
from newsdigest.llm import MetaLLM
from newsdigest.models import LLMExtraction, RunStats
from newsdigest.pipeline import ingest

# Same fetch time as the offline CLI, so the clusters match.
FIXTURE_FETCHED_AT = datetime(2026, 12, 10, 9, tzinfo=UTC)
OUTPUT = config.FIXTURES_DIR / "llm_responses.json"

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("record")


def main() -> None:
    settings = Settings()
    llm = MetaLLM(settings, settings.llm_model, config.LLM_CACHE_DIR)
    articles = ingest(config.SOURCES, fixture_get_text, FIXTURE_FETCHED_AT).articles
    stats = RunStats()
    responses: dict[str, str] = {}
    for cluster in cluster_articles(articles).clusters:
        item = extract_cluster(cluster, llm, stats)
        if item is None:
            continue
        # Key = primary article URL: it appears in the user prompt, so FakeLLM can match it.
        key = cluster.primary_article().normalized_url
        responses[key] = item.model_dump_json(include=set(LLMExtraction.model_fields))
    OUTPUT.write_text(json.dumps(responses, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log.info(
        "recorded %d answers -> %s | calls %s usage %s",
        len(responses),
        OUTPUT,
        stats.llm_calls,
        stats.llm_usage,
    )


if __name__ == "__main__":
    main()
