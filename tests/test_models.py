"""Tests for newsdigest/models.py: the shapes of data passed between pipeline stages."""

import json
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from newsdigest.models import Article, ExtractedItem, LLMExtraction, StoryCluster

# One complete, valid answer exactly as the LLM would return it (all keys present).
VALID_LLM_JSON = {
    "section": "fundraising",
    "headline": "Acme raises $10M Series A",
    "summary": "Acme, a Berlin robotics startup, raised $10M led by Foo Ventures.",
    "company": "Acme",
    "round": "Series A",
    "amount": "$10M",
    "person": None,
    "previous_role": None,
    "new_role": None,
    "stage": None,
    "apply_or_source_url": None,
    "what_they_do": None,
    "why_it_matters": None,
    "irrelevant_reason": None,
    "investors": ["Foo Ventures"],
    "notable_roles": [],
    "source_urls": ["https://news.crunchbase.com/acme"],
    "evidence_quote": "Acme raised $10M in a Series A",
    "confidence": 0.9,
}


def llm_json(**overrides: object) -> str:
    """Valid LLM JSON with some fields replaced."""
    return json.dumps({**VALID_LLM_JSON, **overrides})


def make_article(article_id: str, url: str, normalized_url: str | None = None) -> Article:
    return Article(
        id=article_id,
        title="t",
        url=url,
        normalized_url=normalized_url or url,
        published_at=datetime(2026, 12, 1, tzinfo=UTC),
        published_at_is_fallback=False,
        source_name="Crunchbase News",
        clean_text="text",
    )


def test_valid_llm_json_parses() -> None:
    item = LLMExtraction.model_validate_json(llm_json())
    assert item.section == "fundraising"
    assert item.investors == ["Foo Ventures"]
    assert item.person is None


def test_null_optional_facts_accepted() -> None:
    item = LLMExtraction.model_validate_json(llm_json(company=None, round=None, amount=None))
    assert (item.company, item.round, item.amount) == (None, None, None)


@pytest.mark.parametrize(
    "overrides",
    [
        {"source_urls": []},  # no source -> cannot be grounded
        {"confidence": 1.5},
        {"confidence": -0.1},
        {"section": "gossip"},  # not one of the 5 sections
    ],
)
def test_bad_llm_values_rejected(overrides: dict) -> None:
    with pytest.raises(ValidationError):
        LLMExtraction.model_validate_json(llm_json(**overrides))


@pytest.mark.parametrize(
    "overrides",
    [
        {"headline": ""},
        {"headline": "   "},
        {"summary": ""},
        {"summary": " \n\t "},
        {"evidence_quote": ""},
        {"evidence_quote": "   "},
        {"source_urls": [""]},  # blank items dropped -> list empty
        {"source_urls": ["  ", "\t"]},
    ],
)
def test_blank_required_text_rejected(overrides: dict) -> None:
    with pytest.raises(ValidationError):
        LLMExtraction.model_validate_json(llm_json(**overrides))


OPTIONAL_FACTS = [
    "company",
    "round",
    "amount",
    "person",
    "previous_role",
    "new_role",
    "stage",
    "apply_or_source_url",
    "what_they_do",
    "why_it_matters",
    "irrelevant_reason",
]


@pytest.mark.parametrize("field", OPTIONAL_FACTS)
@pytest.mark.parametrize("blank", ["", "   ", "\n\t"])
def test_blank_optional_fact_becomes_none(field: str, blank: str) -> None:
    # A blank string would count as "found" in grounding; None means "not stated".
    item = LLMExtraction.model_validate_json(llm_json(**{field: blank}))
    assert getattr(item, field) is None


@pytest.mark.parametrize(
    ("overrides", "field", "expected"),
    [
        ({"company": "  Acme  "}, "company", "Acme"),
        ({"headline": " Acme raises $10M \n"}, "headline", "Acme raises $10M"),
        ({"evidence_quote": "  raised $10M "}, "evidence_quote", "raised $10M"),
        ({"investors": ["", " Foo "]}, "investors", ["Foo"]),
        ({"investors": ["  ", "\t"]}, "investors", []),
        ({"notable_roles": [" CTO", "", "Head of ML "]}, "notable_roles", ["CTO", "Head of ML"]),
        ({"source_urls": ["", " https://x.com/a "]}, "source_urls", ["https://x.com/a"]),
        ({"company": "Zürich Robotics 東京"}, "company", "Zürich Robotics 東京"),
    ],
)
def test_text_fields_stripped(overrides: dict, field: str, expected: object) -> None:
    item = LLMExtraction.model_validate_json(llm_json(**overrides))
    assert getattr(item, field) == expected


@pytest.mark.parametrize("missing", ["headline", "company", "investors", "confidence"])
def test_missing_field_rejected(missing: str) -> None:
    # No defaults: even optional facts must be sent (as null) so the schema marks all required.
    data = {k: v for k, v in VALID_LLM_JSON.items() if k != missing}
    with pytest.raises(ValidationError):
        LLMExtraction.model_validate(data)


@pytest.mark.parametrize("confidence", [0.0, 1.0])
def test_confidence_bounds_inclusive(confidence: float) -> None:
    item = LLMExtraction.model_validate_json(llm_json(confidence=confidence))
    assert item.confidence == confidence


def _all_keys(node: object) -> set[str]:
    """Every dict key anywhere inside a nested JSON schema."""
    if isinstance(node, dict):
        return set(node) | {k for v in node.values() for k in _all_keys(v)}
    if isinstance(node, list):
        return {k for v in node for k in _all_keys(v)}
    return set()


def test_schema_is_meta_strict_compatible() -> None:
    schema = LLMExtraction.model_json_schema()
    assert not {"oneOf", "minimum", "maximum"} & _all_keys(schema)
    assert set(schema["required"]) == set(VALID_LLM_JSON)


def test_extracted_item_defaults() -> None:
    item = ExtractedItem(**VALID_LLM_JSON, cluster_id="c1", article_ids=["a1"])
    assert item.needs_review is False
    assert item.grounding_score is None
    assert item.checks == {}
    # status is derived from needs_review in the digest, so it is not stored twice.
    assert "status" not in ExtractedItem.model_fields


def test_story_cluster_source_urls_dedup_keeps_order() -> None:
    cluster = StoryCluster(
        cluster_id="c1",
        articles=[
            make_article("a1", "https://b.com/x"),
            make_article("a2", "https://a.com/y"),
            make_article("a3", "https://b.com/x"),
        ],
        primary_article_id="a1",
    )
    assert cluster.source_urls() == ["https://b.com/x", "https://a.com/y"]


def test_story_cluster_source_urls_are_normalized() -> None:
    # Published links must not carry tracking params, so return normalized_url.
    cluster = StoryCluster(
        cluster_id="c1",
        articles=[
            make_article("a1", "https://x.com/p?utm_source=rss", "https://x.com/p"),
            make_article("a2", "https://x.com/p", "https://x.com/p"),
        ],
        primary_article_id="a1",
    )
    assert cluster.source_urls() == ["https://x.com/p"]


def test_article_naive_published_at_rejected() -> None:
    article = make_article("a1", "https://x.com/p").model_dump()
    article["published_at"] = datetime(2026, 12, 1)  # no tzinfo
    with pytest.raises(ValidationError):
        Article(**article)


def test_story_cluster_empty_articles_rejected() -> None:
    with pytest.raises(ValidationError):
        StoryCluster(cluster_id="c1", articles=[], primary_article_id="a1")
