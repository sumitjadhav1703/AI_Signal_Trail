"""Tests for newsdigest/extract.py: one LLM call per cluster, one retry, never crash the run."""

import logging

import httpx
import openai
import pytest
from openai.types.chat import ChatCompletion

from newsdigest import llm_calls
from newsdigest.extract import extract_all, extract_cluster
from newsdigest.fake_llm import FakeLLM
from newsdigest.models import ExtractedItem, ExtractResult, LLMExtraction, LLMUsage, RunStats
from newsdigest.prompts import PROMPT_VERSION, SYSTEM_PROMPT, build_user_prompt
from tests.extract_helpers import (
    ScriptedLLM,
    acme_cluster,
    answer_json,
    kyutai_cluster,
    lambda_cluster,
)

VALID = answer_json()


def connection_error() -> openai.APIConnectionError:
    return openai.APIConnectionError(
        request=httpx.Request("POST", "https://api.meta.ai/v1/chat/completions")
    )


def length_error() -> openai.LengthFinishReasonError:
    return openai.LengthFinishReasonError(completion=ChatCompletion.model_construct(usage=None))


# ---------- extract_cluster ----------


def test_valid_answer_becomes_extracted_item() -> None:
    cluster = acme_cluster()
    llm = ScriptedLLM([VALID])
    item = extract_cluster(cluster, llm, RunStats())

    assert isinstance(item, ExtractedItem)
    assert item.cluster_id == cluster.cluster_id
    assert sorted(item.article_ids) == sorted(article.id for article in cluster.articles)
    assert item.company == "Acme Robotics"
    assert item.investors == ["Foo Ventures", "Bar Capital"]
    assert item.needs_review is False  # grounding decides that later
    assert llm.calls == [(SYSTEM_PROMPT, build_user_prompt(cluster), LLMExtraction)]


def test_irrelevant_answer_is_kept() -> None:
    # rank drops irrelevant items later; extract keeps them so they can be counted.
    answer = answer_json(
        section="irrelevant", irrelevant_reason="a weather report", company=None, amount=None
    )
    item = extract_cluster(acme_cluster(), ScriptedLLM([answer]), RunStats())
    assert item is not None
    assert item.section == "irrelevant"
    assert item.irrelevant_reason == "a weather report"


@pytest.mark.parametrize(
    ("first_answer", "error_text"),
    [
        (answer_json(source_urls=[]), "source_urls must not be empty"),
        (answer_json(confidence=7), "confidence must be between 0 and 1"),
        (answer_json(section="gossip"), "section"),
        ("not json at all", "Invalid JSON"),
        (length_error(), "length limit"),
    ],
)
def test_invalid_first_answer_is_retried_once_with_the_error(
    first_answer: str | Exception, error_text: str
) -> None:
    cluster = acme_cluster()
    llm = ScriptedLLM([first_answer, VALID])
    item = extract_cluster(cluster, llm, RunStats())

    assert item is not None
    assert item.cluster_id == cluster.cluster_id
    assert len(llm.calls) == 2
    first_user, retry_user = llm.calls[0][1], llm.calls[1][1]
    assert retry_user.startswith(first_user)
    assert error_text in retry_user
    assert llm.calls[1][0] == SYSTEM_PROMPT  # system prompt unchanged on retry


@pytest.mark.parametrize(
    "answers",
    [
        [answer_json(source_urls=[]), answer_json(confidence=7)],
        [length_error(), "not json"],
        [answer_json(evidence_quote="  "), length_error()],
    ],
)
def test_two_invalid_answers_skip_the_cluster(
    answers: list, caplog: pytest.LogCaptureFixture
) -> None:
    cluster = acme_cluster()
    llm = ScriptedLLM(answers)
    with caplog.at_level(logging.WARNING):
        item = extract_cluster(cluster, llm, RunStats())

    assert item is None
    assert len(llm.calls) == 2  # exactly one retry, no more
    assert any(
        r.levelno >= logging.WARNING and cluster.cluster_id in r.getMessage()
        for r in caplog.records
    )


@pytest.mark.parametrize("error", [RuntimeError("boom"), connection_error()])
def test_api_error_skips_cluster_without_retry(
    error: Exception, caplog: pytest.LogCaptureFixture
) -> None:
    cluster = acme_cluster()
    llm = ScriptedLLM([error, VALID])
    with caplog.at_level(logging.WARNING):
        item = extract_cluster(cluster, llm, RunStats())  # must not raise

    assert item is None
    assert len(llm.calls) == 1  # only bad answers are retried, not a down API
    assert any(
        r.levelno >= logging.WARNING and cluster.cluster_id in r.getMessage()
        for r in caplog.records
    )


def test_api_error_on_retry_skips_cluster() -> None:
    llm = ScriptedLLM([answer_json(source_urls=[]), connection_error()])
    assert extract_cluster(acme_cluster(), llm, RunStats()) is None
    assert len(llm.calls) == 2


# ---------- extract_all ----------


def test_extract_all_skips_failing_cluster_and_counts_stats() -> None:
    acme, kyutai, lam = acme_cluster(), kyutai_cluster(), lambda_cluster()
    # Keyed by primary URL, like the recorded offline answers (a needle must end its line).
    llm = FakeLLM(
        {
            acme.primary_article().normalized_url: VALID,
            kyutai.primary_article().normalized_url: answer_json(
                company="Kyutai", amount="€100 million", investors=["Zürich Partners"]
            ),
            lam.primary_article().normalized_url: answer_json(source_urls=[]),  # invalid twice
        },
        default=None,
    )
    stats = RunStats()
    result = extract_all([acme, kyutai, lam], llm, stats)

    assert isinstance(result, ExtractResult)
    assert [item.cluster_id for item in result.items] == [acme.cluster_id, kyutai.cluster_id]
    assert result.failed_cluster_ids == [lam.cluster_id]
    assert stats.llm_calls["extract"] == 4  # 1 + 1 + (1 + retry)
    assert stats.extraction_failures == 1
    assert stats.items_extracted == 2
    assert stats.llm_cache_hits == 0

    one_call = (
        FakeLLM({}, default=VALID).extract_structured(SYSTEM_PROMPT, "x", LLMExtraction).usage
    )
    assert stats.llm_usage["extract"] == LLMUsage(
        input_tokens=2 * one_call.input_tokens,
        cached_input_tokens=2 * one_call.cached_input_tokens,
        output_tokens=2 * one_call.output_tokens,
        reasoning_tokens=2 * one_call.reasoning_tokens,
    )


def test_extract_all_sums_usage_of_retries() -> None:
    usage = LLMUsage(
        input_tokens=1000, cached_input_tokens=200, output_tokens=300, reasoning_tokens=40
    )
    llm = ScriptedLLM([VALID, answer_json(confidence=7), VALID], usage=usage)
    stats = RunStats()
    result = extract_all([acme_cluster(), kyutai_cluster()], llm, stats)

    assert len(result.items) == 2
    assert result.failed_cluster_ids == []
    assert stats.llm_calls["extract"] == 3
    # The failed first try raised before returning usage, so 2 successful responses are summed.
    assert stats.llm_usage["extract"] == LLMUsage(
        input_tokens=2000, cached_input_tokens=400, output_tokens=600, reasoning_tokens=80
    )


def test_extract_all_counts_cache_hits() -> None:
    llm = ScriptedLLM([VALID, VALID], from_cache=True)
    stats = RunStats()
    result = extract_all([acme_cluster(), kyutai_cluster()], llm, stats)

    assert len(result.items) == 2
    assert stats.llm_cache_hits == 2
    assert stats.llm_calls.get("extract", 0) == 0  # a cache hit is not an API call
    assert stats.llm_usage["extract"] == LLMUsage()  # cache hits cost nothing


def test_extract_all_never_raises_when_api_is_down() -> None:
    llm = ScriptedLLM([connection_error(), RuntimeError("HTTP 503")])
    stats = RunStats()
    acme, kyutai = acme_cluster(), kyutai_cluster()
    result = extract_all([acme, kyutai], llm, stats)

    assert result.items == []
    assert result.failed_cluster_ids == [acme.cluster_id, kyutai.cluster_id]
    assert stats.extraction_failures == 2
    assert stats.items_extracted == 0


def test_extract_all_empty_input() -> None:
    llm = ScriptedLLM([])
    stats = RunStats()
    result = extract_all([], llm, stats)

    assert result == ExtractResult(items=[], failed_cluster_ids=[])
    assert llm.calls == []
    assert stats.llm_calls.get("extract", 0) == 0
    assert stats.extraction_failures == 0
    assert stats.items_extracted == 0


@pytest.mark.parametrize("clusters", [[], [acme_cluster()]])
def test_extract_all_records_prompt_version(clusters: list) -> None:
    stats = RunStats()
    extract_all(clusters, ScriptedLLM([VALID]), stats)
    assert stats.prompt_version == PROMPT_VERSION


@pytest.mark.parametrize("clusters", [[], [acme_cluster()]])
def test_extract_all_records_extractor_model(clusters: list) -> None:
    stats = RunStats()
    llm = FakeLLM({}, default=VALID, model="extractor-x")
    extract_all(clusters, llm, stats)
    assert stats.extractor_model == "extractor-x" == llm.model


def test_extract_cluster_requires_stats() -> None:
    with pytest.raises(TypeError):
        extract_cluster(acme_cluster(), ScriptedLLM([VALID]))  # type: ignore[call-arg]


def api_key_error() -> openai.AuthenticationError:
    request = httpx.Request("POST", "https://api.meta.ai/v1/chat/completions")
    return openai.AuthenticationError(
        "Incorrect API key provided: sk-secret-1234",
        response=httpx.Response(401, request=request),
        body=None,
    )


@pytest.mark.parametrize(
    ("error", "expected_in_log"),
    [
        (RuntimeError("upstream said: key sk-secret-1234 is invalid"), "RuntimeError"),
        (api_key_error(), "401"),
    ],
)
def test_api_error_log_has_type_and_status_but_not_the_message(
    error: Exception, expected_in_log: str, caplog: pytest.LogCaptureFixture
) -> None:
    cluster = acme_cluster()
    with caplog.at_level(logging.DEBUG):
        assert extract_cluster(cluster, ScriptedLLM([error]), RunStats()) is None

    assert cluster.cluster_id in caplog.text
    assert expected_in_log in caplog.text
    assert "sk-secret" not in caplog.text  # SDK error text can echo the key


def test_refusal_error_skips_cluster_without_retry() -> None:
    llm = ScriptedLLM([ValueError("model returned no parsed answer (refusal: no)"), VALID])
    assert extract_cluster(acme_cluster(), llm, RunStats()) is None
    assert len(llm.calls) == 1


# ---------- error_summary: one place for "never log the message, it can echo the key" ----------

FAKE_KEY = "sk-test-xyz"


class FakeAuthError(Exception):
    """Shaped like an SDK error: a status code, and a message that echoes the API key."""

    status_code = 401


@pytest.mark.parametrize(
    ("error", "expected_parts"),
    [
        (FakeAuthError(f"Incorrect API key provided: {FAKE_KEY}"), ["FakeAuthError", "401"]),
        (RuntimeError(f"failed with key {FAKE_KEY}"), ["RuntimeError"]),  # no status
    ],
)
def test_error_summary_has_type_and_status_never_the_message(
    error: Exception, expected_parts: list[str]
) -> None:
    summary = llm_calls.error_summary(error)
    for part in expected_parts:
        assert part in summary
    assert FAKE_KEY not in summary
    assert "Incorrect" not in summary and "failed with" not in summary
