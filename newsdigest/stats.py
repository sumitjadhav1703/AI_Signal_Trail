"""
WHAT: Run cost estimate, total token usage and the one-line run summary log.
INPUT:  RunStats — filled in by pipeline.py during a run
OUTPUT: cost in USD (float), summed LLMUsage, formatted cost text, one INFO log line —
        used by publish.py, digest.py and cli.py
WHY:    pure functions over RunStats, so the cost formula is tested without any LLM call.
"""

import logging

from newsdigest import config
from newsdigest.extract import EXTRACT_ROLE
from newsdigest.models import LLMUsage, RunStats
from newsdigest.verify_llm import VERIFY_ROLE

logger = logging.getLogger(__name__)


def role_cost_usd(price: dict[str, float], usage: LLMUsage) -> float:
    """Cost of one role's tokens at one model's prices."""
    # OpenAI-style input_tokens already include the cached ones, so subtract them once.
    # max(..., 0): a provider that counts cached tokens apart would make this negative.
    uncached = max(usage.input_tokens - usage.cached_input_tokens, 0)
    cost = (
        uncached * price["input"]
        + usage.cached_input_tokens * price["cached_input"]
        + usage.output_tokens * price["output"]
    )
    return cost / config.TOKENS_PER_PRICE_UNIT


def estimate_cost_usd(stats: RunStats) -> float:
    """Sum of each role's cost, priced with the model that role really used.
    An unpriced model (e.g. "fake-llm") costs 0 and is named in one log line."""
    model_by_role = {EXTRACT_ROLE: stats.extractor_model, VERIFY_ROLE: stats.verifier_model}
    total = 0.0
    unpriced: list[str] = []
    for role, usage in stats.llm_usage.items():
        model = model_by_role.get(role, "")
        price = config.PRICES_PER_MILLION.get(model)
        if price is None:
            unpriced.append(model)
        else:
            total += role_cost_usd(price, usage)
    if unpriced:
        # dict.fromkeys drops repeats but keeps order: one model used twice is named once.
        names = ", ".join(repr(model) for model in dict.fromkeys(unpriced))
        logger.info("No price for model(s) %s: their tokens are counted as free", names)
    return round(total, config.COST_DECIMALS)


def total_usage(stats: RunStats) -> LLMUsage:
    """Tokens of both roles (extract + verify) added together."""
    total = LLMUsage()
    for usage in stats.llm_usage.values():
        total = total.add(usage)
    return total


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
