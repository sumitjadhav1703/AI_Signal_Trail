"""
WHAT: Run cost estimate, total token usage and the one-line run summary log.
INPUT:  RunStats — filled in by pipeline.py during a run
OUTPUT: cost in USD (float), summed LLMUsage, formatted cost text, one INFO log line —
        used by publish.py, digest.py and cli.py
WHY:    pure functions over RunStats, so the cost formula is tested without any LLM call.
"""

import logging
from functools import reduce

from newsdigest import config
from newsdigest.extract import EXTRACT_ROLE
from newsdigest.models import LLMUsage, RunStats
from newsdigest.verify_llm import VERIFY_ROLE

logger = logging.getLogger(__name__)


def role_cost_usd(model: str, usage: LLMUsage) -> float:
    """Cost of one role's tokens; an unpriced model (e.g. "fake-llm") costs 0."""
    price = config.PRICES_PER_MILLION.get(model)
    if price is None:
        logger.info("No price for model %r: its tokens are counted as free", model)
        return 0.0
    # OpenAI-style input_tokens already include the cached ones, so subtract them once.
    uncached = usage.input_tokens - usage.cached_input_tokens
    cost = (
        uncached * price["input"]
        + usage.cached_input_tokens * price["cached_input"]
        + usage.output_tokens * price["output"]
    )
    return cost / config.TOKENS_PER_PRICE_UNIT


def estimate_cost_usd(stats: RunStats) -> float:
    """Sum of each role's cost, priced with the model that role really used."""
    model_by_role = {EXTRACT_ROLE: stats.extractor_model, VERIFY_ROLE: stats.verifier_model}
    total = 0.0
    for role, usage in stats.llm_usage.items():
        total += role_cost_usd(model_by_role.get(role, ""), usage)
    return round(total, config.COST_DECIMALS)


def total_usage(stats: RunStats) -> LLMUsage:
    """Tokens of both roles (extract + verify) added together."""
    return reduce(LLMUsage.add, stats.llm_usage.values(), LLMUsage())


def format_cost(cost: float) -> str:
    """Plain decimal (no 1e-05 notation), same in edition.md, the CLI and the log."""
    return f"{cost:.{config.COST_DECIMALS}f}"


def log_run_summary(stats: RunStats) -> None:
    usage = total_usage(stats)
    logger.info(
        "Run done: fetched %d, merged %d, published %d, tokens in/out %d / %d, cost USD %s",
        sum(stats.articles_fetched.values()),
        stats.duplicates_merged,
        stats.items_published,
        usage.input_tokens,
        usage.output_tokens,
        format_cost(stats.estimated_cost_usd),
    )
