"""Tests for newsdigest/stats.py: run cost estimate and the one-line run summary log."""

import logging

import pytest

from newsdigest import config
from newsdigest.models import LLMUsage, RunStats
from newsdigest.stats import estimate_cost_usd, log_run_summary

EMBER = "muse-ember-1.1"
SPARK = "muse-spark-1.3-contributor"
MILLION = 1_000_000


def stats_with(
    extract: LLMUsage | None = None,
    verify: LLMUsage | None = None,
    extractor_model: str = EMBER,
    verifier_model: str = SPARK,
) -> RunStats:
    usage = {}
    if extract is not None:
        usage["extract"] = extract
    if verify is not None:
        usage["verify"] = verify
    return RunStats(llm_usage=usage, extractor_model=extractor_model, verifier_model=verifier_model)


def expected_cost(model: str, usage: LLMUsage) -> float:
    """The contract formula, written out: prompt tokens already include the cached ones."""
    price = config.PRICES_PER_MILLION[model]
    uncached = usage.input_tokens - usage.cached_input_tokens
    return (
        uncached * price["input"]
        + usage.cached_input_tokens * price["cached_input"]
        + usage.output_tokens * price["output"]
    ) / MILLION


EXTRACT_USAGE = LLMUsage(input_tokens=MILLION, cached_input_tokens=200_000, output_tokens=500_000)
VERIFY_USAGE = LLMUsage(
    input_tokens=2 * MILLION, cached_input_tokens=MILLION, output_tokens=100_000
)


def test_cost_prices_each_role_with_its_own_model() -> None:
    stats = stats_with(EXTRACT_USAGE, VERIFY_USAGE)
    expected = expected_cost(EMBER, EXTRACT_USAGE) + expected_cost(SPARK, VERIFY_USAGE)

    assert estimate_cost_usd(stats) == pytest.approx(round(expected, config.COST_DECIMALS))
    # With today's prices: 0.2314 (ember) + 0.122 (spark).
    assert estimate_cost_usd(stats) == pytest.approx(0.3534)


def test_cached_tokens_are_cheaper_than_uncached() -> None:
    all_cached = LLMUsage(input_tokens=MILLION, cached_input_tokens=MILLION)
    none_cached = LLMUsage(input_tokens=MILLION, cached_input_tokens=0)

    assert estimate_cost_usd(stats_with(all_cached)) == pytest.approx(
        config.PRICES_PER_MILLION[EMBER]["cached_input"]
    )
    assert estimate_cost_usd(stats_with(none_cached)) == pytest.approx(
        config.PRICES_PER_MILLION[EMBER]["input"]
    )


def test_swapped_models_change_the_cost() -> None:
    # Fails if the code prices "extract" with the verifier model or vice versa.
    right = estimate_cost_usd(stats_with(EXTRACT_USAGE, VERIFY_USAGE))
    swapped = estimate_cost_usd(
        stats_with(EXTRACT_USAGE, VERIFY_USAGE, extractor_model=SPARK, verifier_model=EMBER)
    )
    assert right != pytest.approx(swapped)


@pytest.mark.parametrize(
    ("extractor_model", "verifier_model", "expected"),
    [
        ("fake-llm", "fake-llm", 0.0),
        ("fake-llm", SPARK, round(expected_cost(SPARK, VERIFY_USAGE), config.COST_DECIMALS)),
        (EMBER, "", round(expected_cost(EMBER, EXTRACT_USAGE), config.COST_DECIMALS)),
    ],
)
def test_unknown_model_costs_nothing_for_that_role(
    extractor_model: str, verifier_model: str, expected: float
) -> None:
    stats = stats_with(EXTRACT_USAGE, VERIFY_USAGE, extractor_model, verifier_model)
    assert estimate_cost_usd(stats) == pytest.approx(expected)


@pytest.mark.parametrize(
    "stats",
    [
        RunStats(),  # nothing ran
        stats_with(LLMUsage(), LLMUsage()),  # only cache hits: all zeros
    ],
)
def test_no_usage_costs_nothing(stats: RunStats) -> None:
    assert estimate_cost_usd(stats) == 0.0


def test_cost_is_rounded_to_cost_decimals() -> None:
    usage = LLMUsage(input_tokens=12_345)  # 12345 * 0.07 / 1M = 0.00086415
    raw = expected_cost(EMBER, usage)

    cost = estimate_cost_usd(stats_with(usage))

    assert cost == round(raw, config.COST_DECIMALS)
    assert cost != raw
    assert config.COST_DECIMALS == 6


def test_log_run_summary_is_one_info_line_with_published_and_cost(
    caplog: pytest.LogCaptureFixture,
) -> None:
    stats = RunStats(
        articles_fetched={"Crunchbase News": 20},
        duplicates_merged=3,
        items_published=17,
        estimated_cost_usd=0.123456,
        llm_usage={"extract": EXTRACT_USAGE},
        extractor_model=EMBER,
        verifier_model=SPARK,
    )

    with caplog.at_level(logging.INFO):
        log_run_summary(stats)

    info = [record for record in caplog.records if record.levelno == logging.INFO]
    assert len(info) == 1
    message = info[0].getMessage()
    assert "17" in message
    assert "0.123456" in message


@pytest.mark.parametrize(
    ("extractor_model", "verifier_model"),
    [("fake-llm", "fake-llm"), ("fake-llm", "other-unpriced-model")],
)
def test_no_price_message_is_logged_once_per_run(
    caplog: pytest.LogCaptureFixture, extractor_model: str, verifier_model: str
) -> None:
    stats = stats_with(EXTRACT_USAGE, VERIFY_USAGE, extractor_model, verifier_model)

    with caplog.at_level(logging.INFO):
        estimate_cost_usd(stats)

    messages = [r.getMessage() for r in caplog.records if "No price" in r.getMessage()]
    assert len(messages) == 1, messages
    assert extractor_model in messages[0]
    assert verifier_model in messages[0]


def test_priced_models_log_no_price_message(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO):
        estimate_cost_usd(stats_with(EXTRACT_USAGE, VERIFY_USAGE))
    assert not any("No price" in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize("input_tokens", [0, 10])
def test_cost_is_never_negative_when_cached_exceeds_input(input_tokens: int) -> None:
    # A provider that reports cached tokens apart from (not inside) input_tokens.
    usage = LLMUsage(input_tokens=input_tokens, cached_input_tokens=MILLION)
    cost = estimate_cost_usd(stats_with(usage))
    assert cost >= 0
    assert cost == pytest.approx(config.PRICES_PER_MILLION[EMBER]["cached_input"])
