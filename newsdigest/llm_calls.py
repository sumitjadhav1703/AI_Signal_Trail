"""
WHAT: Ask the LLM for one structured answer, retry once if invalid, count calls and tokens.
INPUT:  a StructuredLLM, system + user prompt, a schema and a role name — from extract.py and
        verify_llm.py
OUTPUT: LLMResponse — back to the caller; call counts and token usage added to RunStats per role
WHY:    extraction and verification follow the same retry and counting rules, so they share
        this code instead of keeping two copies in step.
"""

import logging

from openai import LengthFinishReasonError
from pydantic import BaseModel, ValidationError

from newsdigest.llm import LLMResponse, StructuredLLM
from newsdigest.models import LLMUsage, RunStats
from newsdigest.prompts import build_retry_prompt

logger = logging.getLogger(__name__)


def ask_with_one_retry[T: BaseModel](
    llm: StructuredLLM, system: str, user: str, schema: type[T], role: str, stats: RunStats
) -> LLMResponse[T]:
    """Ask once; on an invalid answer ask once more with the error appended."""
    try:
        return ask(llm, system, user, schema, role, stats)
    except (ValidationError, LengthFinishReasonError) as error:
        # Only a bad answer is worth retrying, with the error so the model can fix it.
        # Other errors (API down, a refusal) propagate: retrying them now would fail again.
        logger.info("invalid %s answer, retrying once: %s", role, error)
        return ask(llm, system, build_retry_prompt(user, str(error)), schema, role, stats)


def ask[T: BaseModel](
    llm: StructuredLLM, system: str, user: str, schema: type[T], role: str, stats: RunStats
) -> LLMResponse[T]:
    """One LLM attempt; counts real API calls and cache hits, sums usage of the answers."""
    try:
        response = llm.extract_structured(system, user, schema)
    except Exception:
        # Counted as an attempted call: an invalid answer or refusal reached the API, but a
        # connection error may not have.
        count_api_call(stats, role)
        raise
    if response.from_cache:
        stats.llm_cache_hits += 1
    else:
        count_api_call(stats, role)
    total = stats.llm_usage.get(role, LLMUsage())
    stats.llm_usage[role] = total.add(response.usage)
    return response


def error_summary(error: Exception) -> str:
    """Error type and HTTP status for logs; never the message, because it can echo the API key."""
    status = getattr(error, "status_code", None)
    if status is None:
        return type(error).__name__
    return f"{type(error).__name__} (status {status})"


def count_api_call(stats: RunStats, role: str) -> None:
    stats.llm_calls[role] = stats.llm_calls.get(role, 0) + 1
