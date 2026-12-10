"""
WHAT: Ask the LLM to turn each story cluster into one ExtractedItem.
INPUT:  list[StoryCluster] — from dedup.py; a StructuredLLM (MetaLLM live, FakeLLM offline)
OUTPUT: ExtractResult (items + skipped cluster ids) — to grounding.py; counters in RunStats
WHY:    one retry fixes most invalid answers; after that the cluster is skipped, so one bad
        cluster or a down API never crashes the run.
"""

import logging

from newsdigest.llm import StructuredLLM
from newsdigest.llm_calls import ask_with_one_retry
from newsdigest.models import (
    ExtractedItem,
    ExtractResult,
    LLMExtraction,
    RunStats,
    StoryCluster,
)
from newsdigest.prompts import PROMPT_VERSION, SYSTEM_PROMPT, build_user_prompt

logger = logging.getLogger(__name__)

EXTRACT_ROLE = "extract"  # key in RunStats.llm_calls / llm_usage


def extract_all(clusters: list[StoryCluster], llm: StructuredLLM, stats: RunStats) -> ExtractResult:
    """Extract every cluster; failed clusters are listed, never raised."""
    stats.prompt_version = PROMPT_VERSION
    stats.extractor_model = llm.model
    items: list[ExtractedItem] = []
    failed_cluster_ids: list[str] = []
    for cluster in clusters:
        item = extract_cluster(cluster, llm, stats)
        if item is None:
            failed_cluster_ids.append(cluster.cluster_id)
        else:
            items.append(item)
    stats.extraction_failures += len(failed_cluster_ids)
    stats.items_extracted += len(items)
    return ExtractResult(items=items, failed_cluster_ids=failed_cluster_ids)


def extract_cluster(
    cluster: StoryCluster, llm: StructuredLLM, stats: RunStats
) -> ExtractedItem | None:
    """One cluster -> one item, or None (logged) when the LLM fails."""
    user = build_user_prompt(cluster)
    try:
        response = ask_with_one_retry(llm, SYSTEM_PROMPT, user, LLMExtraction, EXTRACT_ROLE, stats)
    except Exception as error:
        # Deliberately broad: this is the run boundary. A twice-invalid answer, a refusal, a
        # down API or anything else unexpected skips this one cluster instead of crashing the run.
        # Type and HTTP status only: an SDK error message can echo the API key.
        status = getattr(error, "status_code", None)
        logger.warning(
            "cluster %s skipped: %s (status %s)", cluster.cluster_id, type(error).__name__, status
        )
        return None
    # DATA: LLMExtraction -> ExtractedItem (+ cluster_id and article_ids for grounding)
    return ExtractedItem(
        **response.parsed.model_dump(),
        cluster_id=cluster.cluster_id,
        article_ids=[article.id for article in cluster.articles],
    )
