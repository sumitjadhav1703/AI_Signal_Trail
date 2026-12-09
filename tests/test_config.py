"""Tests for newsdigest/config.py. Never reads the real .env (_env_file=None)."""

import pytest

from newsdigest.config import PRICES_PER_MILLION, SOURCES, Settings

ENV_VARS = ["LLM_BASE_URL", "MODEL_API_KEY", "LLM_MODEL", "LLM_REASONING_EFFORT", "VERIFIER_MODEL"]


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_settings_defaults(clean_env: pytest.MonkeyPatch) -> None:
    s = Settings(_env_file=None)
    assert s.llm_base_url == "https://api.meta.ai/v1"
    assert s.model_api_key == ""
    assert s.llm_model == "muse-ember-1.1"
    assert s.llm_reasoning_effort == "minimal"
    assert s.verifier_model == "muse-spark-1.3-contributor"


def test_settings_env_override(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("MODEL_API_KEY", "test-key")
    clean_env.setenv("LLM_MODEL", "muse-ember-1.0")
    s = Settings(_env_file=None)
    assert s.model_api_key == "test-key"
    assert s.llm_model == "muse-ember-1.0"


def test_sources_two_rss_one_html() -> None:
    by_kind = {(s.kind, s.url) for s in SOURCES}
    assert by_kind == {
        ("rss", "https://news.crunchbase.com/feed/"),
        ("rss", "https://www.eu-startups.com/feed/"),
        ("html", "https://news.ycombinator.com/jobs"),
    }
    assert len(SOURCES) == 3


@pytest.mark.parametrize("model", ["muse-ember-1.1", "muse-spark-1.3-contributor"])
def test_prices_per_million(model: str) -> None:
    prices = PRICES_PER_MILLION[model]
    assert set(prices) == {"input", "cached_input", "output"}
    assert all(v >= 0 for v in prices.values())
