"""Tests for newsdigest/grounding.py: Layer 1 code checks that catch LLM hallucinations.

Every story here is hand-written, so we know exactly which facts the source text contains.
"""

from datetime import UTC, datetime, timedelta

import pytest

from newsdigest import config
from newsdigest.grounding import (
    amount_in_text,
    cluster_text,
    ground_all,
    ground_item,
    normalize_for_match,
)
from newsdigest.models import Article, ExtractedItem, StoryCluster
from newsdigest.urls import normalize_url

BASE_TIME = datetime(2026, 12, 8, 12, 0, tzinfo=UTC)

CB_URL = "https://news.crunchbase.com/acme-robotics-series-a"
EU_URL = "https://www.eu-startups.com/acme-lands-20-million"
HN_URL = "https://news.ycombinator.com/item?id=4242"
INVENTED_URL = "https://invented.example.com/acme-story"


def make_article(
    article_id: str, title: str, text: str, url: str, source_name: str, hours_later: float = 0
) -> Article:
    return Article(
        id=article_id,
        title=title,
        url=url,
        normalized_url=normalize_url(url),
        published_at=BASE_TIME + timedelta(hours=hours_later),
        published_at_is_fallback=False,
        source_name=source_name,
        clean_text=text,
    )


# Source says $20 million. Curly quotes and an em dash, like real news text.
ACME_CB = make_article(
    "acme-cb",
    "Acme Robotics raises $20M Series A led by Foo Ventures",
    "Acme Robotics, a Berlin-based maker of warehouse robots, has raised $20 million in a "
    "Series A round led by Foo Ventures. Existing investor Bar Capital also joined the round. "
    "“We build robots that never sleep,” said CEO Jane Doe. "
    "The company — founded in 2021 — will hire 40 engineers.",
    CB_URL,
    "Crunchbase News",
)
# Second outlet: the only one that names Baz Partners.
ACME_EU = make_article(
    "acme-eu",
    "Berlin robot maker lands $20 million",
    "Berlin robot maker Acme Robotics closed a $20,000,000 Series A. "
    "Baz Partners and Foo Ventures took part, the company said.",
    EU_URL,
    "EU-Startups",
    hours_later=3,
)
ACME_CLUSTER = StoryCluster(
    cluster_id="acme", articles=[ACME_CB, ACME_EU], primary_article_id="acme-cb"
)

HN_JOB = make_article(
    "hn-1",
    "Acme Robotics (YC W24) is hiring a Senior Robotics Engineer",
    "Acme Robotics (YC W24) is hiring a Senior Robotics Engineer in Berlin. "
    "We are a seed-stage team building warehouse robots.",
    HN_URL,
    "HN Jobs",
)
HN_CLUSTER = StoryCluster(cluster_id="hn", articles=[HN_JOB], primary_article_id="hn-1")

# Straight quotes, odd spacing, a newline and upper case: must still match the curly source.
GOOD_QUOTE = '"We build robots that  never sleep,"\n said CEO JANE DOE.'


def make_item(cluster: StoryCluster = ACME_CLUSTER, **changes: object) -> ExtractedItem:
    """A correct fundraising item for ACME_CLUSTER; pass keyword args to break one field."""
    fields: dict[str, object] = {
        "section": "fundraising",
        "headline": "Acme Robotics raises $20M Series A",
        "summary": "Berlin warehouse-robot maker Acme Robotics raised a $20M Series A.",
        "company": "Acme Robotics",
        "round": "Series A",
        "amount": "$20M",
        "person": None,
        "previous_role": None,
        "new_role": None,
        "stage": None,
        "apply_or_source_url": None,
        "what_they_do": None,
        "why_it_matters": None,
        "irrelevant_reason": None,
        "investors": ["Foo Ventures", "Bar Capital"],
        "notable_roles": [],
        "source_urls": [CB_URL],
        "evidence_quote": GOOD_QUOTE,
        "confidence": 0.9,
        "cluster_id": cluster.cluster_id,
        "article_ids": [article.id for article in cluster.articles],
    }
    fields.update(changes)
    return ExtractedItem.model_validate(fields)


def make_hiring_item(**changes: object) -> ExtractedItem:
    fields: dict[str, object] = {
        "section": "hiring",
        "headline": "Acme Robotics is hiring a Senior Robotics Engineer",
        "summary": "Seed-stage Acme Robotics hires in Berlin.",
        "company": "Acme Robotics",
        "round": None,
        "amount": None,
        "investors": [],
        "stage": "seed-stage",
        "notable_roles": ["Senior Robotics Engineer"],
        "apply_or_source_url": HN_URL,
        "source_urls": [HN_URL],
        "evidence_quote": "is hiring a Senior Robotics Engineer in Berlin",
    }
    fields.update(changes)
    return make_item(cluster=HN_CLUSTER, **fields)


def grounded(item: ExtractedItem, cluster: StoryCluster = ACME_CLUSTER) -> ExtractedItem:
    """ground_item, asserting the item was not dropped (most tests expect it to survive)."""
    result = ground_item(item, cluster)
    assert result is not None
    assert result.checks.code is not None
    return result


# --- normalize_for_match ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("source", "llm"),
    [
        ("Acme Robotics", "ACME robotics"),
        ("“We build robots,” she said", '"We build robots," she said'),
        ("the company’s robots", "the company's robots"),
        ("‘quoted’", "'quoted'"),
        ("warehouse — robots", "warehouse - robots"),
        ("2021–2024", "2021-2024"),
        ("raised  $20\nmillion\tin", "raised $20 million in"),
        ("raised $20 million", "raised $20 million"),  # non-breaking space from HTML
        ("  padded text \n", "padded text"),
        ("ZÜRICH Robotik", "zürich robotik"),
    ],
)
def test_normalize_for_match_makes_variants_equal(source: str, llm: str) -> None:
    assert normalize_for_match(source) == normalize_for_match(llm)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("raised $20 million", "raised $25 million"),
        ("Series A", "Series B"),
        ("Acme Robotics", "Acme Robotic"),
    ],
)
def test_normalize_for_match_keeps_real_differences(a: str, b: str) -> None:
    assert normalize_for_match(a) != normalize_for_match(b)


def test_normalize_for_match_empty_string() -> None:
    assert normalize_for_match("") == ""


# --- cluster_text ----------------------------------------------------------------------


def test_cluster_text_contains_every_title_and_text() -> None:
    text = cluster_text(ACME_CLUSTER)
    for article in ACME_CLUSTER.articles:
        assert article.title in text
        assert article.clean_text in text


# --- amount_in_text --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("amount", "text"),
    [
        ("$25M", "Acme raised $25 million in a Series A."),
        ("$25 million", "The round totals $25,000,000."),
        ("$25,000,000", "Acme raised $25M."),
        ("€3.5M", "Trame secured €3.5 million in seed funding."),
        ("$1.1B", "The startup is now valued at $1.1 billion."),
        ("£1.2m", "It raised £1,200,000 from angels."),
        ("25 million", "Acme raised $25 million."),  # no symbol from LLM: compare number only
        ("$25M", "After a $10 million seed, Acme now raised $25 million."),
    ],
)
def test_amount_in_text_finds_same_amount_in_other_format(amount: str, text: str) -> None:
    assert amount_in_text(amount, text) is True


@pytest.mark.parametrize(
    ("amount", "text"),
    [
        ("$25M", "Acme raised $20 million."),  # hallucinated number
        ("$25M", "Acme raised €25 million."),  # currency matters
        ("$25M", "Acme raised $250 million."),
        ("$2.5M", "Acme raised $25 million."),
        ("$25M", "Acme raised $25 billion."),
        ("25 million", "Acme raised $20 million."),
        ("$25M", "Acme raised an undisclosed amount."),
        ("$25M", ""),
    ],
)
def test_amount_in_text_rejects_different_amount(amount: str, text: str) -> None:
    assert amount_in_text(amount, text) is False


# --- ground_item: happy path -----------------------------------------------------------


def test_correct_item_is_verified_with_full_score() -> None:
    result = grounded(make_item())
    code = result.checks.code
    assert result.needs_review is False
    assert result.grounding_score == 1.0
    assert code.grounding_score == 1.0
    assert code.evidence_found is True
    assert code.urls_removed == []
    assert code.facts_missing == []
    assert code.missing_required == []
    assert code.reasons == []
    # company, round, amount, 2 investors
    assert len(code.facts_checked) == 5
    assert "company: Acme Robotics" in code.facts_checked
    assert "investor: Bar Capital" in code.facts_checked


def test_ground_item_does_not_change_its_input() -> None:
    item = make_item(source_urls=[CB_URL, INVENTED_URL])
    ground_item(item, ACME_CLUSTER)
    assert item.source_urls == [CB_URL, INVENTED_URL]
    assert item.checks.code is None


def test_only_non_none_facts_are_checked() -> None:
    result = grounded(make_item(round=None, investors=[]))
    assert len(result.checks.code.facts_checked) == 2  # company + amount


# --- ground_item: hallucinations ---------------------------------------------------------


def test_hallucinated_amount_is_flagged() -> None:
    """Phase 2 'done when': source says $20 million, LLM says $25M."""
    result = grounded(make_item(amount="$25M"))
    code = result.checks.code
    assert result.needs_review is True
    assert "amount: $25M" in code.facts_missing
    assert code.grounding_score is not None and code.grounding_score < 1
    assert code.reasons != []


def test_one_wrong_fact_among_many_still_flags() -> None:
    # 6 facts, 5 found: a high score must not hide one invented fact.
    item = make_item(investors=["Foo Ventures", "Bar Capital", "Baz Partners"], amount="$25M")
    result = grounded(item)
    assert result.checks.code.grounding_score == pytest.approx(5 / 6)
    assert result.needs_review is True


def test_amount_in_other_currency_is_flagged() -> None:
    result = grounded(make_item(amount="€20M"))
    assert result.needs_review is True
    assert "amount: €20M" in result.checks.code.facts_missing


def test_invented_investor_is_flagged() -> None:
    result = grounded(make_item(investors=["Foo Ventures", "Evil Capital"]))
    code = result.checks.code
    assert result.needs_review is True
    assert "investor: Evil Capital" in code.facts_missing
    assert "investor: Foo Ventures" not in code.facts_missing


@pytest.mark.parametrize(
    ("field", "value", "fact"),
    [
        ("company", "Apex Robotics", "company: Apex Robotics"),
        ("round", "Series B", "round: Series B"),
        ("person", "John Smith", "person: John Smith"),
    ],
)
def test_invented_named_fact_is_flagged(field: str, value: str, fact: str) -> None:
    result = grounded(make_item(**{field: value}))
    assert result.needs_review is True
    assert fact in result.checks.code.facts_missing


def test_fact_found_only_in_second_article_counts() -> None:
    result = grounded(make_item(investors=["Baz Partners"]))
    assert result.checks.code.facts_missing == []
    assert result.needs_review is False


def test_fact_found_only_in_title_counts() -> None:
    cluster = StoryCluster(
        cluster_id="t",
        articles=[
            make_article(
                "t1",
                "Foo Ventures backs Acme Robotics",
                "A $20 million deal.",
                CB_URL,
                "Crunchbase News",
            )
        ],
        primary_article_id="t1",
    )
    item = make_item(
        cluster=cluster,
        round=None,
        investors=["Foo Ventures"],
        evidence_quote="A $20 million deal.",
    )
    assert grounded(item, cluster).checks.code.facts_missing == []


@pytest.mark.parametrize("company", ["ACME robotics", "acme ROBOTICS", "Acme  Robotics"])
def test_company_match_ignores_case_and_spacing(company: str) -> None:
    result = grounded(make_item(company=company))
    assert result.checks.code.facts_missing == []


def test_unicode_company_matches_case_insensitive() -> None:
    article = make_article(
        "z1",
        "ZÜRICH ROBOTIK AG RAISES $5M",
        "Zürich Robotik AG raised $5 million from local angels.",
        CB_URL,
        "Crunchbase News",
    )
    cluster = StoryCluster(cluster_id="z", articles=[article], primary_article_id="z1")
    item = make_item(
        cluster=cluster,
        company="zürich robotik ag",
        amount="$5M",
        round=None,
        investors=[],
        evidence_quote="raised $5 million from local angels",
    )
    result = grounded(item, cluster)
    assert result.checks.code.facts_missing == []
    assert result.needs_review is False


def test_facts_found_in_huge_text() -> None:
    filler = "Unrelated market commentary fills this paragraph. " * 4000  # ~200k chars
    article = make_article(
        "big",
        "Market wrap",
        filler + "Acme Robotics raised $20 million.",
        CB_URL,
        "Crunchbase News",
    )
    cluster = StoryCluster(cluster_id="big", articles=[article], primary_article_id="big")
    item = make_item(
        cluster=cluster,
        round=None,
        investors=[],
        evidence_quote="Acme Robotics raised $20 million.",
    )
    result = grounded(item, cluster)
    assert result.checks.code.facts_missing == []
    assert result.checks.code.evidence_found is True


# --- ground_item: source URLs ----------------------------------------------------------


def test_invented_url_is_removed_and_real_one_kept() -> None:
    result = grounded(make_item(source_urls=[CB_URL, INVENTED_URL]))
    assert result.source_urls == [CB_URL]
    assert result.checks.code.urls_removed == [INVENTED_URL]


@pytest.mark.parametrize(
    "llm_url",
    [
        CB_URL + "?utm_source=twitter&utm_medium=social",
        CB_URL + "/",
        "HTTPS://News.Crunchbase.com/acme-robotics-series-a",
        CB_URL + "#comments",
    ],
)
def test_url_variant_of_cluster_url_is_kept_normalized(llm_url: str) -> None:
    result = grounded(make_item(source_urls=[llm_url]))
    assert result.source_urls == [CB_URL]
    assert result.checks.code.urls_removed == []


def test_same_url_twice_is_published_once() -> None:
    result = grounded(make_item(source_urls=[CB_URL, CB_URL + "?utm_source=x", EU_URL]))
    assert result.source_urls == [CB_URL, EU_URL]


def test_only_invented_urls_drops_the_item() -> None:
    item = make_item(source_urls=[INVENTED_URL, "https://news.crunchbase.com/other-story"])
    assert ground_item(item, ACME_CLUSTER) is None


# --- ground_item: evidence quote -------------------------------------------------------


def test_paraphrased_quote_is_flagged() -> None:
    result = grounded(make_item(evidence_quote="Acme got $20 million to make warehouse robots."))
    assert result.checks.code.evidence_found is False
    assert result.needs_review is True
    assert result.checks.code.reasons != []


def test_quote_with_dash_and_curly_quote_variants_is_found() -> None:
    result = grounded(make_item(evidence_quote="The company - founded in 2021 - will hire"))
    assert result.checks.code.evidence_found is True


def test_quote_spanning_two_sources_is_not_found() -> None:
    # Last words of article 1 + first words of article 2: not a real sentence in any source.
    result = grounded(make_item(evidence_quote="will hire 40 engineers. Berlin robot maker"))
    assert result.checks.code.evidence_found is False


def test_too_short_quote_is_not_evidence() -> None:
    # "ac" is inside "Acme", but proves nothing. Quotes need MIN_QUOTE_CHARS characters.
    source = ACME_CB.clean_text
    too_short = source[: config.MIN_QUOTE_CHARS - 1]
    just_enough = source[: config.MIN_QUOTE_CHARS]
    assert grounded(make_item(evidence_quote="ac")).checks.code.evidence_found is False
    assert grounded(make_item(evidence_quote=too_short)).checks.code.evidence_found is False
    assert grounded(make_item(evidence_quote=just_enough)).checks.code.evidence_found is True


# --- ground_item: confidence, score None, required fields --------------------------------


def test_low_confidence_is_flagged_even_when_facts_found() -> None:
    result = grounded(make_item(confidence=config.MIN_CONFIDENCE - 0.01))
    assert result.checks.code.grounding_score == 1.0
    assert result.needs_review is True
    assert result.checks.code.reasons != []


def test_confidence_at_threshold_is_not_flagged() -> None:
    assert grounded(make_item(confidence=config.MIN_CONFIDENCE)).needs_review is False


def test_nothing_checked_gives_no_score_and_needs_review() -> None:
    item = make_hiring_item(company=None, stage=None)  # only notable_roles left
    result = grounded(item, HN_CLUSTER)
    assert result.checks.code.facts_checked == []
    assert result.checks.code.grounding_score is None
    assert result.grounding_score is None
    assert result.needs_review is True


ALL_FACTS = {
    "company": "Acme Robotics",
    "amount": "$20M",
    "person": "Jane Doe",
    "new_role": "CEO",
    "what_they_do": "warehouse robots",
}


@pytest.mark.parametrize(
    ("section", "missing_field"),
    [
        ("fundraising", "amount"),
        ("fundraising", "company"),
        ("talent_move", "person"),
        ("talent_move", "new_role"),
        ("hiring", "company"),
        ("spotlight", "company"),
        ("spotlight", "what_they_do"),
    ],
)
def test_missing_required_field_needs_review(section: str, missing_field: str) -> None:
    item = make_item(section=section, **{**ALL_FACTS, missing_field: None})
    result = grounded(item)
    assert result.checks.code.missing_required == [missing_field]
    assert result.needs_review is True


@pytest.mark.parametrize("section", ["fundraising", "talent_move", "hiring", "spotlight"])
def test_all_required_fields_present(section: str) -> None:
    result = grounded(make_item(section=section, **ALL_FACTS))
    assert result.checks.code.missing_required == []
    assert result.needs_review is False


# --- ground_item: hiring apply URL -----------------------------------------------------


def test_hiring_valid_apply_url_is_kept() -> None:
    result = grounded(make_hiring_item(), HN_CLUSTER)
    assert result.apply_or_source_url == HN_URL
    assert result.needs_review is False


@pytest.mark.parametrize(
    "bad_url", ["https://acme-robotics.example.com/careers", "not a url", "javascript:alert(1)"]
)
def test_hiring_invented_apply_url_is_replaced_by_primary_url(bad_url: str) -> None:
    result = grounded(make_hiring_item(apply_or_source_url=bad_url), HN_CLUSTER)
    assert result.apply_or_source_url == HN_URL
    assert result.checks.code.reasons != []


def test_hiring_apply_url_none_is_replaced_by_primary_url() -> None:
    result = grounded(make_hiring_item(apply_or_source_url=None), HN_CLUSTER)
    assert result.apply_or_source_url == HN_URL


# --- ground_item: irrelevant -----------------------------------------------------------


def test_irrelevant_item_is_returned_unchanged() -> None:
    item = make_item(
        section="irrelevant",
        irrelevant_reason="not about startups",
        amount="$999M",
        source_urls=[INVENTED_URL],  # even invented URLs: rank drops it anyway
    )
    result = ground_item(item, ACME_CLUSTER)
    assert result == item
    assert result.checks.code is None


# --- ground_all ------------------------------------------------------------------------


def test_ground_all_drops_none_and_keeps_order() -> None:
    items = [
        make_item(headline="first"),
        make_item(headline="dropped", source_urls=[INVENTED_URL]),
        make_item(headline="irrelevant", section="irrelevant", irrelevant_reason="off-topic"),
        make_hiring_item(headline="hiring"),
        make_item(headline="last", amount="$25M"),
    ]
    clusters = {"acme": ACME_CLUSTER, "hn": HN_CLUSTER}
    result = ground_all(items, clusters)
    assert [item.headline for item in result] == ["first", "irrelevant", "hiring", "last"]
    assert result[-1].needs_review is True


def test_ground_all_empty() -> None:
    assert ground_all([], {}) == []
