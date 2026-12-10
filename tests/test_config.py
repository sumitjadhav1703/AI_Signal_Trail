"""Tests for newsdigest/config.py. Never reads the real .env (_env_file=None)."""

from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

from newsdigest import config
from newsdigest.config import PRICES_PER_MILLION, REPO_DIR, REQUIRED_FIELDS, SOURCES, Settings

# LLM env vars are removed for every test by the autouse fixture in conftest.py.


def test_settings_defaults() -> None:
    s = Settings(_env_file=None)
    assert s.llm_base_url == "https://api.meta.ai/v1"
    assert s.model_api_key.get_secret_value() == ""
    assert s.llm_model == "muse-ember-1.1"
    assert s.llm_reasoning_effort == "minimal"
    assert s.verifier_model == "muse-spark-1.3-contributor"


def test_settings_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "muse-ember-1.0")
    s = Settings(_env_file=None)
    assert s.model_api_key.get_secret_value() == "test-key"
    assert s.llm_model == "muse-ember-1.0"


def test_api_key_is_secret_and_hidden_from_repr() -> None:
    s = Settings(_env_file=None, model_api_key="sk-secret-1234")
    assert isinstance(s.model_api_key, SecretStr)
    assert "sk-secret-1234" not in repr(s)
    assert "sk-secret-1234" not in str(s.model_api_key)
    assert s.model_api_key.get_secret_value() == "sk-secret-1234"


def test_required_fields_talent_move_is_person_only() -> None:
    assert list(REQUIRED_FIELDS["talent_move"]) == ["person"]


def test_sources_two_rss_one_html() -> None:
    by_kind = {(s.kind, s.url) for s in SOURCES}
    assert by_kind == {
        ("rss", "https://news.crunchbase.com/feed/"),
        ("rss", "https://www.eu-startups.com/feed/"),
        ("html", "https://news.ycombinator.com/jobs"),
    }
    assert len(SOURCES) == 3


def test_verifier_must_differ_from_extractor() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_model="muse-ember-1.1", verifier_model="muse-ember-1.1")


@pytest.mark.parametrize("effort", ["minimal", "low", "medium", "high"])
def test_reasoning_effort_allowed(effort: str) -> None:
    assert Settings(_env_file=None, llm_reasoning_effort=effort).llm_reasoning_effort == effort


@pytest.mark.parametrize("effort", ["tiny", "", "MINIMAL"])
def test_reasoning_effort_rejected(effort: str) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_reasoning_effort=effort)


def test_prices_per_million_exact() -> None:
    assert PRICES_PER_MILLION == {
        "muse-ember-1.1": {"input": 0.07, "cached_input": 0.002, "output": 0.35},
        "muse-spark-1.3-contributor": {"input": 0.10, "cached_input": 0.002, "output": 0.20},
    }


def test_env_file_is_found_from_any_working_directory() -> None:
    # A relative ".env" would be looked up in the cwd, so uvicorn started elsewhere misses it.
    assert Path(Settings.model_config["env_file"]) == REPO_DIR / ".env"


def test_llm_temperature_is_zero() -> None:
    # temperature 0 for both models (CLAUDE.md); a named constant, not a literal in llm.py.
    assert config.LLM_TEMPERATURE == 0


def test_tracking_params_are_lowercase_names() -> None:
    # urls.py compares lowercased names, so every entry must be lowercase.
    assert config.TRACKING_PARAMS
    assert all(name == name.lower() for name in config.TRACKING_PARAMS)
