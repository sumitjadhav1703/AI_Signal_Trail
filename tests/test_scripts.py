"""Tests for the hand-run scripts (scripts/record_llm_fixtures.py, scripts/smoke_llm.py).

Offline only: MetaLLM and the OpenAI client are replaced by fakes, output files go to tmp_path.
"""

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from openai import APIStatusError

from newsdigest import config
from newsdigest.fake_llm import FakeLLM, offline_llm, offline_verifier_llm
from scripts import record_llm_fixtures as record
from scripts import smoke_llm

FAKE_KEY = "sk-test-xyz"
OLD_CONTENT = '{"recorded": "before this run"}\n'


# ---------- record_llm_fixtures: never overwrite fixtures with a partial answer set ----------


def use_fake_metallm(monkeypatch: pytest.MonkeyPatch, fake: FakeLLM) -> None:
    monkeypatch.setattr(record, "MetaLLM", lambda settings, model, cache_dir: fake)


def partial_extractor() -> FakeLLM:
    """The recorded answers minus one story: that cluster's extraction fails."""
    answers = json.loads(config.OFFLINE_LLM_RESPONSES.read_text(encoding="utf-8"))
    first = next(iter(answers))
    return FakeLLM({key: value for key, value in answers.items() if key != first}, None)


@pytest.mark.parametrize(
    ("make_llm", "writes"),
    [(offline_llm, True), (partial_extractor, False)],
)
def test_record_extraction_refuses_to_write_after_a_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_llm, writes: bool
) -> None:
    use_fake_metallm(monkeypatch, make_llm())  # built before the path below is redirected
    out = tmp_path / "llm_responses.json"
    out.write_text(OLD_CONTENT, encoding="utf-8")
    monkeypatch.setattr(config, "OFFLINE_LLM_RESPONSES", out)
    settings = config.Settings()

    if writes:
        record.record_extraction(settings, record.fixture_clusters())
        assert out.read_text(encoding="utf-8") != OLD_CONTENT
    else:
        with pytest.raises(SystemExit):
            record.record_extraction(settings, record.fixture_clusters())
        assert out.read_text(encoding="utf-8") == OLD_CONTENT


@pytest.mark.parametrize(
    ("make_verifier", "writes"),
    [
        (offline_verifier_llm, True),
        (lambda: FakeLLM({}, None, model="fake-verifier"), False),  # every call fails
    ],
)
def test_record_verifier_refuses_to_write_after_a_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_verifier, writes: bool
) -> None:
    use_fake_metallm(monkeypatch, make_verifier())
    out = tmp_path / "verifier_responses.json"
    out.write_text(OLD_CONTENT, encoding="utf-8")
    monkeypatch.setattr(config, "OFFLINE_VERIFIER_RESPONSES", out)
    settings = config.Settings()

    if writes:
        # Items Layer 1 flagged are skipped by the verifier: a skip is not a failure.
        record.record_verifier(settings, record.fixture_clusters())
        assert out.read_text(encoding="utf-8") != OLD_CONTENT
    else:
        with pytest.raises(SystemExit):
            record.record_verifier(settings, record.fixture_clusters())
        assert out.read_text(encoding="utf-8") == OLD_CONTENT


# ---------- smoke_llm: shared settings, config constants, no key in the logs ----------


class FakeOpenAI:
    """Stands in for openai.OpenAI: records what the script asks, never touches the network."""

    instances: list["FakeOpenAI"] = []

    def __init__(self, list_error: Exception | None = None, **kwargs: object) -> None:
        self.kwargs = kwargs
        self.list_error = list_error
        self.parse_calls: list[dict[str, object]] = []
        self.models = SimpleNamespace(list=self.list_models)
        self.chat = SimpleNamespace(completions=SimpleNamespace(parse=self.parse))
        FakeOpenAI.instances.append(self)

    def list_models(self) -> list[SimpleNamespace]:
        if self.list_error is not None:
            raise self.list_error
        return [SimpleNamespace(id="model-a"), SimpleNamespace(id="model-b")]

    def parse(self, **kwargs: object) -> SimpleNamespace:
        self.parse_calls.append(kwargs)
        message = SimpleNamespace(parsed=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)


def unauthorized() -> APIStatusError:
    """A 401 whose message echoes the key, like some real API error bodies do."""
    request = httpx.Request("GET", "https://example.invalid/v1/models")
    response = httpx.Response(401, request=request)
    return APIStatusError(f"Incorrect API key provided: {FAKE_KEY}", response=response, body=None)


@pytest.fixture
def smoke_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL_API_KEY", FAKE_KEY)
    monkeypatch.setenv("LLM_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("LLM_MODEL", "model-a")
    monkeypatch.setenv("VERIFIER_MODEL", "model-b")
    FakeOpenAI.instances = []


def test_smoke_uses_the_shared_settings_class() -> None:
    # Its own Settings class duplicated config.Settings and kept the key as a plain str.
    assert getattr(smoke_llm, "Settings", config.Settings) is config.Settings


def test_smoke_uses_settings_models_and_the_config_token_cap(
    monkeypatch: pytest.MonkeyPatch, smoke_env: None
) -> None:
    monkeypatch.setattr(smoke_llm, "OpenAI", FakeOpenAI)

    smoke_llm.main()

    [client] = FakeOpenAI.instances
    assert client.kwargs["api_key"] == FAKE_KEY  # the secret value, not a SecretStr repr
    assert client.parse_calls
    assert {call["model"] for call in client.parse_calls} == {"model-a", "model-b"}
    for call in client.parse_calls:
        assert call["max_completion_tokens"] == config.LLM_MAX_OUTPUT_TOKENS


def test_smoke_models_list_error_is_logged_without_the_key(
    monkeypatch: pytest.MonkeyPatch,
    smoke_env: None,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        smoke_llm, "OpenAI", lambda **kwargs: FakeOpenAI(list_error=unauthorized(), **kwargs)
    )

    with caplog.at_level(logging.INFO):
        smoke_llm.main()  # no traceback: the error is caught and logged

    captured = capsys.readouterr()
    assert "401" in caplog.text
    assert FAKE_KEY not in caplog.text
    assert FAKE_KEY not in captured.out + captured.err
