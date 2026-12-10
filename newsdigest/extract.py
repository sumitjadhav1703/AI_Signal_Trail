"""
WHAT: Ask the LLM to turn each story cluster into one ExtractedItem.
INPUT:  list[StoryCluster] — from dedup.py; a StructuredLLM (MetaLLM live, FakeLLM offline)
OUTPUT: ExtractResult (items + skipped cluster ids) — to grounding.py; counters in RunStats
WHY:    one retry fixes most invalid answers; after that the cluster is skipped, so one bad
        cluster or a down API never crashes the run.
"""

import logging

from openai import LengthFinishReasonError
from pydantic import ValidationError

from newsdigest.llm import LLMResponse, StructuredLLM
from newsdigest.models import (
    ExtractedItem,
    ExtractResult,
    LLMExtraction,
    LLMUsage,
    RunStats,
    StoryCluster,
)
from newsdigest.prompts import PROMPT_VERSION, SYSTEM_PROMPT, build_retry_prompt, build_user_prompt

logger = logging.getLogger(__name__)

EXTRACT_ROLE = "extract"  # key in RunStats.llm_calls / llm_usage


def extract_all(clusters: list[StoryCluster], llm: StructuredLLM, stats: RunStats) -> ExtractResult:
    """Extract every cluster; failed clusters are listed, never raised."""
    stats.prompt_version = PROMPT_VERSION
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
        response = ask_with_one_retry(llm, user, stats)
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


def ask_with_one_retry(
    llm: StructuredLLM, user: str, stats: RunStats
) -> LLMResponse[LLMExtraction]:
    try:
        return ask(llm, user, stats)
    except (ValidationError, LengthFinishReasonError) as error:
        # Only a bad answer is worth retrying, with the error so the model can fix it.
        # Other errors (API down, a refusal) propagate: retrying them now would fail again.
        logger.info("invalid answer, retrying once: %s", error)
        return ask(llm, build_retry_prompt(user, str(error)), stats)


def ask(llm: StructuredLLM, user: str, stats: RunStats) -> LLMResponse[LLMExtraction]:
    """One LLM attempt; counts real API calls and cache hits, sums usage of the answers."""
    try:
        response = llm.extract_structured(SYSTEM_PROMPT, user, LLMExtraction)
    except Exception:
        # A failed attempt (invalid answer, refusal, API error) was still a real API call.
        count_api_call(stats)
        raise
    if response.from_cache:
        stats.llm_cache_hits += 1
    else:
        count_api_call(stats)
    total = stats.llm_usage.get(EXTRACT_ROLE, LLMUsage())
    stats.llm_usage[EXTRACT_ROLE] = total.add(response.usage)
    return response


def count_api_call(stats: RunStats) -> None:
    stats.llm_calls[EXTRACT_ROLE] = stats.llm_calls.get(EXTRACT_ROLE, 0) + 1
