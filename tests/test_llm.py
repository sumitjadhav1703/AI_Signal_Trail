"""Tests for newsdigest/llm.py (MetaLLM) and newsdigest/fake_llm.py (FakeLLM). Fully offline.

MetaLLM is never allowed to reach the network: every test swaps `llm.client` for a fake
object shaped like the OpenAI SDK client (client.chat.completions.parse(**kwargs)).
"""

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, ValidationError, create_model

from newsdigest import config
from newsdigest.config import Settings
from newsdigest.extract import extract_cluster
from newsdigest.fake_llm import FakeLLM, offline_llm, offline_verifier_llm
from newsdigest.llm import MetaLLM
from newsdigest.models import LLMExtraction, LLMUsage, RunStats
from tests.extract_helpers import acme_cluster, answer_json

SYSTEM = "You extract startup news. Missing facts are null."
USER = (
    "SOURCES:\n- https://news.crunchbase.com/robotics/acme-series-a\n\nAcme Robotics raised $25M."
)


def make_settings(**overrides: object) -> Settings:
    # _env_file=None: tests must never read the real .env (it holds the API key).
    return Settings(_env_file=None, model_api_key="test-key-not-real", **overrides)


def sdk_usage(
    prompt: int = 632, completion: int = 331, reasoning: int = 120, cached: int = 256
) -> SimpleNamespace:
    return SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        completion_tokens_details=SimpleNamespace(reasoning_tokens=reasoning),
        prompt_tokens_details=SimpleNamespace(cached_tokens=cached),
    )


class FakeCompletions:
    """Records the kwargs of every parse() call; returns an SDK-shaped response or raises."""

    def __init__(self, usage: SimpleNamespace, error: Exception | None = None) -> None:
        self.calls: list[dict] = []
        self.usage = usage
        self.error = error
        self.refusal: str | None = None  # set it to make the model refuse (parsed is None)

    def parse(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        parsed = LLMExtraction.model_validate_json(answer_json())
        if self.refusal is not None:
            parsed = None
        message = SimpleNamespace(parsed=parsed, refusal=self.refusal)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=self.usage
        )


def make_llm(
    cache_dir: Path,
    usage: SimpleNamespace | None = None,
    model: str = "muse-ember-1.1",
    **settings: object,
) -> tuple[MetaLLM, FakeCompletions]:
    llm = MetaLLM(make_settings(**settings), model=model, cache_dir=cache_dir)
    completions = FakeCompletions(usage or sdk_usage())
    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=completions))  # no network
    return llm, completions


# ---------- MetaLLM construction ----------


def test_empty_api_key_fails_fast(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="MODEL_API_KEY"):
        MetaLLM(Settings(_env_file=None), model="muse-ember-1.1", cache_dir=tmp_path)


def test_sdk_client_gets_the_real_key_not_the_masked_one(tmp_path: Path) -> None:
    # Settings keeps the key as SecretStr; the SDK needs the plain value, never "**********".
    llm = MetaLLM(make_settings(), model="muse-ember-1.1", cache_dir=tmp_path)
    assert llm.client.api_key == "test-key-not-real"


def test_model_attribute_is_the_given_model(tmp_path: Path) -> None:
    llm, _ = make_llm(tmp_path, model="muse-spark-1.3-contributor")
    assert llm.model == "muse-spark-1.3-contributor"


# ---------- MetaLLM call arguments ----------


def test_call_arguments(tmp_path: Path) -> None:
    llm, completions = make_llm(tmp_path, llm_reasoning_effort="low")
    llm.extract_structured(SYSTEM, USER, LLMExtraction)

    assert len(completions.calls) == 1
    kwargs = completions.calls[0]
    assert kwargs["model"] == "muse-ember-1.1"
    assert kwargs["temperature"] == config.LLM_TEMPERATURE == 0
    assert kwargs["reasoning_effort"] == "low"  # from settings, not hard-coded
    assert kwargs["max_completion_tokens"] == config.LLM_MAX_OUTPUT_TOKENS
    assert kwargs["response_format"] is LLMExtraction
    # Static system instructions first, variable article text last (prompt caching).
    assert kwargs["messages"] == [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": USER},
    ]


def test_temperature_comes_from_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "LLM_TEMPERATURE", 0.25, raising=False)
    llm, completions = make_llm(tmp_path)
    llm.extract_structured(SYSTEM, USER, LLMExtraction)
    assert completions.calls[0]["temperature"] == 0.25


def test_max_output_tokens_is_a_positive_config_constant() -> None:
    assert isinstance(config.LLM_MAX_OUTPUT_TOKENS, int)
    assert config.LLM_MAX_OUTPUT_TOKENS > 0


def test_returns_parsed_model(tmp_path: Path) -> None:
    llm, _ = make_llm(tmp_path)
    response = llm.extract_structured(SYSTEM, USER, LLMExtraction)
    assert isinstance(response.parsed, LLMExtraction)
    assert response.parsed.company == "Acme Robotics"
    assert response.from_cache is False


# ---------- MetaLLM usage mapping ----------


def test_usage_mapped_to_llm_usage(tmp_path: Path) -> None:
    llm, _ = make_llm(
        tmp_path, usage=sdk_usage(prompt=632, completion=331, reasoning=120, cached=256)
    )
    response = llm.extract_structured(SYSTEM, USER, LLMExtraction)
    assert response.usage == LLMUsage(
        input_tokens=632,
        cached_input_tokens=256,
        output_tokens=331,  # completion tokens already include reasoning tokens
        reasoning_tokens=120,
    )


def test_usage_missing_details_count_as_zero(tmp_path: Path) -> None:
    # The SDK sends None for the *_details objects when the provider omits them.
    usage = SimpleNamespace(
        prompt_tokens=50,
        completion_tokens=20,
        completion_tokens_details=None,
        prompt_tokens_details=None,
    )
    llm, _ = make_llm(tmp_path, usage=usage)
    response = llm.extract_structured(SYSTEM, USER, LLMExtraction)
    assert response.usage == LLMUsage(input_tokens=50, output_tokens=20)


# ---------- MetaLLM cache ----------


def test_second_identical_call_comes_from_cache(tmp_path: Path) -> None:
    llm, completions = make_llm(tmp_path)
    first = llm.extract_structured(SYSTEM, USER, LLMExtraction)
    second = llm.extract_structured(SYSTEM, USER, LLMExtraction)

    assert len(completions.calls) == 1  # the second call never hit the client
    assert second.from_cache is True
    assert second.usage == LLMUsage()  # a cache hit costs nothing
    assert second.parsed == first.parsed
    assert isinstance(second.parsed, LLMExtraction)


def test_cache_is_written_into_cache_dir(tmp_path: Path) -> None:
    llm, _ = make_llm(tmp_path)
    llm.extract_structured(SYSTEM, USER, LLMExtraction)
    assert any(tmp_path.iterdir())


def test_missing_cache_dir_is_created(tmp_path: Path) -> None:
    cache_dir = tmp_path / "llm_cache"
    llm, completions = make_llm(cache_dir)
    llm.extract_structured(SYSTEM, USER, LLMExtraction)
    llm.extract_structured(SYSTEM, USER, LLMExtraction)
    assert cache_dir.is_dir()
    assert len(completions.calls) == 1


def test_cache_survives_a_new_client(tmp_path: Path) -> None:
    # A JSON file on disk, so a second run reuses it.
    first_llm, _ = make_llm(tmp_path)
    first_llm.extract_structured(SYSTEM, USER, LLMExtraction)
    second_llm, completions = make_llm(tmp_path)
    response = second_llm.extract_structured(SYSTEM, USER, LLMExtraction)
    assert completions.calls == []
    assert response.from_cache is True


class OtherSchema(BaseModel):
    headline: str


@pytest.mark.parametrize(
    ("system", "user", "schema", "model"),
    [
        (SYSTEM, USER + " Series A", LLMExtraction, "muse-ember-1.1"),  # different user prompt
        (SYSTEM + " Be strict.", USER, LLMExtraction, "muse-ember-1.1"),  # different system prompt
        (SYSTEM, USER, OtherSchema, "muse-ember-1.1"),  # different schema
        (SYSTEM, USER, LLMExtraction, "muse-ember-1.0"),  # different model
    ],
)
def test_cache_misses_when_any_key_part_differs(
    tmp_path: Path, system: str, user: str, schema: type[BaseModel], model: str
) -> None:
    warm_llm, _ = make_llm(tmp_path)
    warm_llm.extract_structured(SYSTEM, USER, LLMExtraction)

    llm, completions = make_llm(tmp_path, model=model)
    response = llm.extract_structured(system, user, schema)
    assert len(completions.calls) == 1
    assert response.from_cache is False


def test_cache_key_changes_with_reasoning_effort(tmp_path: Path) -> None:
    warm_llm, _ = make_llm(tmp_path, llm_reasoning_effort="minimal")
    warm_llm.extract_structured(SYSTEM, USER, LLMExtraction)

    llm, completions = make_llm(tmp_path, llm_reasoning_effort="high")
    response = llm.extract_structured(SYSTEM, USER, LLMExtraction)
    assert len(completions.calls) == 1
    assert response.from_cache is False


def test_cache_key_changes_when_schema_fields_change(tmp_path: Path) -> None:
    # Same class name, different fields: an old cached answer must not be reused.
    old_schema = create_model("Answer", headline=(str, ...))
    new_schema = create_model("Answer", headline=(str, ...), company=(str | None, None))
    assert old_schema.__name__ == new_schema.__name__

    llm, completions = make_llm(tmp_path)
    llm.extract_structured(SYSTEM, USER, old_schema)
    response = llm.extract_structured(SYSTEM, USER, new_schema)
    assert len(completions.calls) == 2
    assert response.from_cache is False


BAD_CACHE_CONTENTS = [
    b"",  # empty file
    b'{"parsed": {"section": "fundr',  # truncated write (run killed mid-write)
    b'{"parsed": {"section": "fundraising"}, "usage": {}}',  # valid JSON, fails the schema
    b"[]",  # JSON, but not the cache shape
    b'{"usage": {}}',  # "parsed" key missing
    b"\xff\xfe not utf-8",
]


@pytest.mark.parametrize("bad_content", BAD_CACHE_CONTENTS)
def test_unreadable_cache_file_is_a_miss_and_is_rewritten(
    tmp_path: Path, bad_content: bytes
) -> None:
    llm, completions = make_llm(tmp_path)
    llm.extract_structured(SYSTEM, USER, LLMExtraction)
    [cache_file] = list(tmp_path.iterdir())
    cache_file.write_bytes(bad_content)

    response = llm.extract_structured(SYSTEM, USER, LLMExtraction)  # must not raise

    assert len(completions.calls) == 2  # the broken file did not count as a hit
    assert response.from_cache is False
    assert response.parsed.company == "Acme Robotics"
    rewritten = json.loads(cache_file.read_text(encoding="utf-8"))
    assert LLMExtraction.model_validate(rewritten["parsed"]) == response.parsed
    # The repaired file is a normal hit again.
    assert llm.extract_structured(SYSTEM, USER, LLMExtraction).from_cache is True
    assert len(completions.calls) == 2


def test_cache_file_holds_only_the_parsed_answer(tmp_path: Path) -> None:
    # Usage was written but never read: a cache hit costs nothing (LLMUsage()).
    llm, _ = make_llm(tmp_path)
    llm.extract_structured(SYSTEM, USER, LLMExtraction)
    [cache_file] = list(tmp_path.iterdir())
    assert list(json.loads(cache_file.read_text(encoding="utf-8"))) == ["parsed"]


def test_cache_write_error_still_returns_the_paid_answer(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cache_dir = tmp_path / "cache"
    llm, completions = make_llm(cache_dir)
    cache_dir.chmod(0o500)  # read-only: writing the cache file raises PermissionError (OSError)
    try:
        with caplog.at_level(logging.WARNING):
            response = llm.extract_structured(SYSTEM, USER, LLMExtraction)  # must not raise
    finally:
        cache_dir.chmod(0o700)

    assert len(completions.calls) == 1
    assert response.from_cache is False
    assert response.parsed.company == "Acme Robotics"
    assert any(record.levelno == logging.WARNING for record in caplog.records)
    assert list(cache_dir.iterdir()) == []  # no half-written temp file left behind


def test_refusal_raises_and_is_not_cached(tmp_path: Path) -> None:
    llm, completions = make_llm(tmp_path)
    completions.refusal = "I can't help with that."
    with pytest.raises(ValueError, match="refus"):
        llm.extract_structured(SYSTEM, USER, LLMExtraction)
    assert list(tmp_path.iterdir()) == []


def test_refusal_skips_the_cluster_in_extract(tmp_path: Path) -> None:
    llm, completions = make_llm(tmp_path)
    completions.refusal = "I can't help with that."
    assert extract_cluster(acme_cluster(), llm, RunStats()) is None
    assert len(completions.calls) == 1  # a refusal is not retried


def test_client_error_propagates_and_is_not_cached(tmp_path: Path) -> None:
    llm, completions = make_llm(tmp_path)
    completions.error = RuntimeError("HTTP 500")
    with pytest.raises(RuntimeError):
        llm.extract_structured(SYSTEM, USER, LLMExtraction)

    completions.error = None
    response = llm.extract_structured(SYSTEM, USER, LLMExtraction)
    assert len(completions.calls) == 2  # the failure left no cache entry behind
    assert response.from_cache is False


# ---------- FakeLLM ----------

ACME_ANSWER = answer_json(company="Acme Robotics")
KYUTAI_ANSWER = answer_json(company="Kyutai", amount="€100 million")
DEFAULT_ANSWER = answer_json(
    section="irrelevant", company=None, irrelevant_reason="not startup news"
)


def test_fake_llm_first_matching_needle_wins_in_dict_order() -> None:
    fake = FakeLLM({"Robotics": KYUTAI_ANSWER, "Acme": ACME_ANSWER}, default=None)
    response = fake.extract_structured(SYSTEM, "Acme\nRobotics\nraised $25M", LLMExtraction)
    assert response.parsed.company == "Kyutai"  # "Robotics" is listed first


@pytest.mark.parametrize(
    ("user", "company"),
    [
        ("STORY: Acme\nraised $25M", "Acme Robotics"),
        ("Kyutai lab in Zürich\nOffice: 東京\n", "Kyutai"),
        ("Weather report: rain tomorrow", None),  # no needle -> default (irrelevant)
    ],
)
def test_fake_llm_needle_or_default(user: str, company: str | None) -> None:
    fake = FakeLLM({"Acme": ACME_ANSWER, "東京": KYUTAI_ANSWER}, default=DEFAULT_ANSWER)
    response = fake.extract_structured(SYSTEM, user, LLMExtraction)
    assert isinstance(response.parsed, LLMExtraction)
    assert response.parsed.company == company


def test_fake_llm_no_match_and_no_default_raises_key_error() -> None:
    fake = FakeLLM({"Acme": ACME_ANSWER}, default=None)
    with pytest.raises(KeyError):
        fake.extract_structured(SYSTEM, "Kyutai secured €100M", LLMExtraction)


@pytest.mark.parametrize(
    "canned",
    [
        answer_json(source_urls=[]),  # schema rule broken
        answer_json(confidence=7),
        '{"section": "fundraising"}',  # fields missing
        "this is not json",
        "",
    ],
)
def test_fake_llm_invalid_canned_json_raises_validation_error(canned: str) -> None:
    fake = FakeLLM({}, default=canned)
    with pytest.raises(ValidationError):
        fake.extract_structured(SYSTEM, USER, LLMExtraction)


def test_fake_llm_records_user_prompts_in_order() -> None:
    fake = FakeLLM({}, default=ACME_ANSWER)
    fake.extract_structured(SYSTEM, "first", LLMExtraction)
    fake.extract_structured(SYSTEM, "second", LLMExtraction)
    assert fake.calls == ["first", "second"]


def test_fake_llm_reports_fake_usage_and_model() -> None:
    fake = FakeLLM({}, default=ACME_ANSWER)
    response = fake.extract_structured(SYSTEM, USER, LLMExtraction)
    assert fake.model == "fake-llm"
    assert response.from_cache is False
    # Non-zero so the stats code paths are exercised offline.
    assert response.usage.input_tokens > 0
    assert response.usage.output_tokens > 0
    assert FakeLLM({}, default=ACME_ANSWER, model="fake-verifier").model == "fake-verifier"


# A needle must end its line: replay keys are URLs on their own line ("STORY: <url>\n").
@pytest.mark.parametrize(
    ("user", "company"),
    [
        ("STORY: https://news.ycombinator.com/item?id=42\nSOURCES: HN", "Acme Robotics"),
        # Longer id with the same start: not the same story, so the default answers.
        ("STORY: https://news.ycombinator.com/item?id=4212\nSOURCES: HN", None),
    ],
)
def test_fake_llm_needle_is_not_a_prefix_match(user: str, company: str | None) -> None:
    fake = FakeLLM({"https://news.ycombinator.com/item?id=42": ACME_ANSWER}, default=DEFAULT_ANSWER)
    response = fake.extract_structured(SYSTEM, user, LLMExtraction)
    assert response.parsed.company == company


def test_offline_verifier_model_differs_from_offline_extractor() -> None:
    # The verifier must be a different model, offline too (CLAUDE.md).
    assert offline_verifier_llm().model == "fake-verifier"
    assert offline_verifier_llm().model != offline_llm().model
