"""Tests for newsdigest/prompts.py: static system prompt first, cluster data (user prompt) last."""

import pytest

from newsdigest import config
from newsdigest.dedup import make_cluster
from newsdigest.prompts import PROMPT_VERSION, SYSTEM_PROMPT, build_retry_prompt, build_user_prompt
from tests.extract_helpers import KYUTAI_TEXT, acme_cluster, kyutai_cluster, make_article


def test_prompt_version_exists() -> None:
    assert isinstance(PROMPT_VERSION, str)
    assert PROMPT_VERSION.strip()


@pytest.mark.parametrize(
    "phrase",
    [
        "fundraising",
        "talent_move",
        "hiring",
        "spotlight",
        "irrelevant",
        "null",  # missing fact -> null
        "guess",  # never guess
        "verbatim",  # evidence_quote copied word for word
        "evidence_quote",
        "source_urls",
        "SOURCES",  # copy URLs only from the SOURCES list
        "confidence",
    ],
)
def test_system_prompt_states_the_rules(phrase: str) -> None:
    assert phrase.lower() in SYSTEM_PROMPT.lower()


def test_system_prompt_is_static_text() -> None:
    # A constant string (not built per cluster), so the provider can cache it.
    assert isinstance(SYSTEM_PROMPT, str)
    assert "Acme" not in SYSTEM_PROMPT
    assert "https://" not in SYSTEM_PROMPT


def test_config_text_budgets_exist() -> None:
    assert config.PRIMARY_TEXT_CHARS > config.OTHER_TEXT_CHARS > 0


def test_user_prompt_lists_every_normalized_url_under_sources() -> None:
    cluster = acme_cluster()
    prompt = build_user_prompt(cluster)
    assert "SOURCES" in prompt
    for url in cluster.source_urls():
        assert url in prompt
        assert prompt.index("SOURCES") < prompt.index(url)
    # The raw URL has a tracking param; the model must only see (and copy) normalized URLs.
    assert "utm_source" not in prompt


def test_user_prompt_has_titles_sources_and_dates() -> None:
    prompt = build_user_prompt(acme_cluster())
    for expected in [
        "Acme Robotics Raises $25M Series A",
        "Berlin's Acme Robotics lands $25M",
        "Crunchbase News",
        "EU-Startups",
        "2026-12-08",
        "2026-12-09",
    ]:
        assert expected in prompt


def test_user_prompt_keeps_unicode() -> None:
    prompt = build_user_prompt(kyutai_cluster())
    assert "€100 million" in prompt
    assert "Zürich" in prompt
    assert "東京" in prompt


def test_user_prompt_ends_with_article_text() -> None:
    # Variable part last: nothing (no instructions) after the article text.
    prompt = build_user_prompt(kyutai_cluster())
    assert prompt.rstrip().endswith(KYUTAI_TEXT)


def test_user_prompt_truncates_primary_and_other_texts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "PRIMARY_TEXT_CHARS", 40)
    monkeypatch.setattr(config, "OTHER_TEXT_CHARS", 15)
    cluster = make_cluster(
        [
            make_article("short", "Acme short note", "B" * 200, "https://a.com/short", day=9),
            make_article(
                "long",
                "Acme long story",
                "A" * 300,
                "https://b.com/long",
                source_name="EU-Startups",
            ),
        ]
    )
    cluster = cluster.model_copy(
        update={"primary_article_id": "short"}
    )  # primary is not the first or longest
    prompt = build_user_prompt(cluster)
    assert "B" * 40 in prompt
    assert "B" * 41 not in prompt
    assert "A" * 15 in prompt
    assert "A" * 16 not in prompt


def test_user_prompt_article_with_empty_text() -> None:
    cluster = make_cluster([make_article("e", "Acme hires a CFO", "", "https://a.com/cfo")])
    prompt = build_user_prompt(cluster)
    assert "Acme hires a CFO" in prompt
    assert "https://a.com/cfo" in prompt


def test_user_prompt_does_not_repeat_system_prompt() -> None:
    assert SYSTEM_PROMPT not in build_user_prompt(acme_cluster())


def test_retry_prompt_contains_user_prompt_and_error() -> None:
    user = build_user_prompt(acme_cluster())
    error = "1 validation error for LLMExtraction\nsource_urls\n  source_urls must not be empty"
    retry = build_retry_prompt(user, error)
    assert retry.startswith(user)
    assert error in retry
    assert "invalid" in retry.lower()
