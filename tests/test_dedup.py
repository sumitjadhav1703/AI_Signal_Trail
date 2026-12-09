"""Tests for newsdigest/dedup.py: exact URL merge, pair similarity, and story clustering."""

import random
from datetime import UTC, datetime, timedelta

import pytest

from newsdigest import config
from newsdigest.dedup import cluster_articles, merge_exact_urls, shared_entities, similarity
from newsdigest.models import Article, DedupResult

BASE_TIME = datetime(2026, 12, 8, 12, 0, tzinfo=UTC)


def make_article(
    article_id: str,
    title: str,
    text: str,
    hours_later: float = 0,
    url: str | None = None,
    source_name: str = "Crunchbase News",
) -> Article:
    """A cleaned article; by default its URL is unique per id."""
    url = url or f"https://news.example.com/{article_id}"
    return Article(
        id=article_id,
        title=title,
        url=url,
        normalized_url=url,
        published_at=BASE_TIME + timedelta(hours=hours_later),
        published_at_is_fallback=False,
        source_name=source_name,
        clean_text=text,
    )


# --- Hand-written stories -------------------------------------------------------------

# 1. TRUE DUPLICATE: the same funding event from two outlets, worded differently.
ACME_FUNDING_CB = make_article(
    "acme-cb",
    "Acme Robotics raises $25M Series A led by Foo Ventures",
    "Acme Robotics, a Berlin-based maker of warehouse robots, has raised $25M in a Series A "
    "round led by Foo Ventures. Existing investor Bar Capital also joined the round. "
    "The company plans to use the money to grow its engineering team and open an office in Munich.",
    source_name="Crunchbase News",
)
ACME_FUNDING_EU = make_article(
    "acme-eu",
    "Foo Ventures leads $25 million round in robot maker Acme",
    "Berlin robot maker Acme Robotics has closed a $25 million Series A funding round. "
    "The round was led by Foo Ventures, with participation from Bar Capital. "
    "Acme Robotics builds autonomous robots for warehouses and will hire engineers in Munich.",
    hours_later=5,
    source_name="EU-Startups",
)

# 2. NEAR-MISS: same company, different event.
ACME_CFO = make_article(
    "acme-cfo",
    "Acme Robotics appoints new CFO Jane Doe",
    "Acme Robotics has appointed Jane Doe as its new chief financial officer. "
    "Doe previously led finance at Globex Corporation for six years. "
    "She will report to chief executive John Smith and oversee the company's expansion.",
    hours_later=8,
    source_name="EU-Startups",
)

# 3. UNRELATED: two other companies, different amounts.
ZETA_SEED = make_article(
    "zeta",
    "Zeta Health raises $8M seed to digitise clinic paperwork",
    "Zeta Health, a London startup that turns paper forms into digital patient records, "
    "has raised an $8M seed round from Northwind Partners. The company works with 40 clinics.",
    hours_later=2,
)
NORDLICHT = make_article(
    "nordlicht",
    "Nordlicht Energy secures €40 million for battery storage",
    "Oslo-based Nordlicht Energy has secured €40 million to build grid-scale battery storage "
    "parks in Norway. The investment comes from Polar Climate Fund and two pension funds.",
    hours_later=3,
)

ALL_STORIES = [ACME_FUNDING_CB, ACME_FUNDING_EU, ACME_CFO, ZETA_SEED, NORDLICHT]


def copy_of(article: Article, new_id: str, hours_later: float = 0) -> Article:
    """Same title and text, new id + URL: a syndicated copy of the story."""
    return make_article(new_id, article.title, article.clean_text, hours_later)


def memberships(result: DedupResult) -> list[set[str]]:
    """Each cluster as a set of article ids (easy to compare)."""
    return [{article.id for article in cluster.articles} for cluster in result.clusters]


def assert_counts_add_up(articles: list[Article], result: DedupResult) -> None:
    """Every input article is either merged away or in exactly one cluster."""
    clustered_ids = [article.id for cluster in result.clusters for article in cluster.articles]
    assert len(clustered_ids) == len(set(clustered_ids)), "an article sits in two clusters"
    merged = result.exact_duplicates_merged + result.similar_merged
    assert len(articles) - merged == len(result.clusters)


# --- merge_exact_urls -----------------------------------------------------------------


def test_merge_exact_urls_empty_list() -> None:
    assert merge_exact_urls([]) == []


def test_merge_exact_urls_keeps_distinct_urls() -> None:
    assert len(merge_exact_urls([ACME_FUNDING_CB, ZETA_SEED])) == 2


@pytest.mark.parametrize("copies", [2, 3])
def test_merge_exact_urls_keeps_the_longest_text(copies: int) -> None:
    url = "https://news.example.com/same"
    articles = [make_article(f"a{i}", "Same story", "x" * (10 + i), url=url) for i in range(copies)]
    random.Random(1).shuffle(articles)

    kept = merge_exact_urls(articles)

    assert [article.id for article in kept] == [f"a{copies - 1}"]


# --- shared_entities ------------------------------------------------------------------


def test_shared_entities_finds_same_company_name() -> None:
    found = shared_entities("Investors back Acme Robotics today.", "Acme Robotics hires staff.")
    assert any("acme" in entity.lower() for entity in found)


@pytest.mark.parametrize(
    ("a_text", "b_text"),
    [
        ("it raised $25M in total", "it raised $25M from investors"),
        ("it raised $25M in total", "it raised $25 million from investors"),
        ("it raised €3.5 million", "a round of €3.5 million"),
    ],
)
def test_shared_entities_finds_same_amount(a_text: str, b_text: str) -> None:
    assert shared_entities(a_text, b_text), "the same money amount should be shared"


@pytest.mark.parametrize(
    ("a_text", "b_text"),
    [
        ("", ""),
        ("The market grew fast.", "The weather was nice."),  # sentence-start word is not a name
        ("it raised $25M in total", "it raised $40M in total"),  # different amounts
        ("hello world", "goodbye moon"),
    ],
)
def test_shared_entities_nothing_meaningful_shared(a_text: str, b_text: str) -> None:
    assert shared_entities(a_text, b_text) == set()


# --- similarity -----------------------------------------------------------------------


def test_similarity_identical_article_is_one() -> None:
    assert similarity(ACME_FUNDING_CB, ACME_FUNDING_CB) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (ACME_FUNDING_CB, ACME_FUNDING_EU),
        (ACME_FUNDING_CB, ACME_CFO),
        (ZETA_SEED, NORDLICHT),
    ],
)
def test_similarity_is_symmetric_and_between_0_and_1(a: Article, b: Article) -> None:
    score = similarity(a, b)
    assert 0.0 <= score <= 1.0
    assert score == pytest.approx(similarity(b, a))


def test_similarity_ranks_duplicate_above_near_miss_above_unrelated() -> None:
    duplicate = similarity(ACME_FUNDING_CB, ACME_FUNDING_EU)
    near_miss = similarity(ACME_FUNDING_CB, ACME_CFO)
    unrelated = similarity(ACME_FUNDING_CB, NORDLICHT)
    assert duplicate > near_miss > unrelated


def test_similarity_threshold_separates_duplicate_from_near_miss() -> None:
    assert similarity(ACME_FUNDING_CB, ACME_FUNDING_EU) >= config.DEDUP_THRESHOLD
    assert similarity(ACME_FUNDING_CB, ACME_CFO) < config.DEDUP_THRESHOLD


def test_similarity_empty_title_and_text_does_not_crash() -> None:
    # An empty TF-IDF vocabulary must not raise.
    empty_a = make_article("e1", "", "")
    empty_b = make_article("e2", "", "")
    assert 0.0 <= similarity(empty_a, empty_b) <= 1.0


def test_similarity_handles_unicode() -> None:
    a = make_article(
        "u1",
        "Zürich café startup Grüezi raises €3.5 million",
        "Grüezi AG in Zürich raised €3.5 million.",
    )
    b = make_article(
        "u2",
        "Grüezi raises €3.5 million in Zürich",
        "The Zürich company Grüezi AG closed €3.5 million.",
    )
    assert similarity(a, b) >= config.DEDUP_THRESHOLD


def test_similarity_only_reads_the_start_of_long_texts() -> None:
    start = ACME_FUNDING_CB.clean_text.ljust(config.DEDUP_TEXT_CHARS, ".")
    a = make_article("long1", ACME_FUNDING_CB.title, start + " unrelated tail" * 10_000)
    b = make_article("long2", ACME_FUNDING_CB.title, start + " something else entirely" * 10_000)
    assert similarity(a, b) == pytest.approx(1.0)


# --- cluster_articles: the six story cases ---------------------------------------------


def test_cluster_empty_list() -> None:
    result = cluster_articles([])
    assert result.clusters == []
    assert result.exact_duplicates_merged == 0
    assert result.similar_merged == 0


def test_cluster_single_article() -> None:
    result = cluster_articles([ZETA_SEED])
    assert memberships(result) == [{"zeta"}]
    assert result.clusters[0].primary_article_id == "zeta"


def test_true_duplicate_becomes_one_cluster_with_two_sources() -> None:
    result = cluster_articles([ACME_FUNDING_CB, ACME_FUNDING_EU])

    assert len(result.clusters) == 1
    assert sorted(result.clusters[0].source_urls()) == sorted(
        [ACME_FUNDING_CB.url, ACME_FUNDING_EU.url]
    )
    assert result.similar_merged == 1


def test_near_miss_same_company_different_event_stays_separate() -> None:
    result = cluster_articles([ACME_FUNDING_CB, ACME_CFO])
    assert sorted(memberships(result), key=sorted) == [{"acme-cb"}, {"acme-cfo"}]


def test_unrelated_stories_stay_separate() -> None:
    result = cluster_articles([ZETA_SEED, NORDLICHT])
    assert len(result.clusters) == 2


def test_all_stories_together() -> None:
    result = cluster_articles(ALL_STORIES)

    assert sorted(memberships(result), key=sorted) == sorted(
        [{"acme-cb", "acme-eu"}, {"acme-cfo"}, {"zeta"}, {"nordlicht"}], key=sorted
    )
    assert_counts_add_up(ALL_STORIES, result)


@pytest.mark.parametrize(
    ("hours_apart", "expected_clusters"), [(24, 1), (71, 1), (73, 2), (240, 2)]
)
def test_time_window(hours_apart: float, expected_clusters: int) -> None:
    # Identical stories: only the 72h window can keep them apart.
    articles = [
        copy_of(ZETA_SEED, "zeta-first"),
        copy_of(ZETA_SEED, "zeta-later", hours_later=hours_apart),
    ]
    assert len(cluster_articles(articles).clusters) == expected_clusters


def test_max_cluster_size_stops_chaining(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "DEDUP_MAX_CLUSTER_SIZE", 2)
    articles = [copy_of(ZETA_SEED, f"zeta-{i}", hours_later=i) for i in range(3)]

    result = cluster_articles(articles)

    assert max(len(cluster.articles) for cluster in result.clusters) == 2
    assert_counts_add_up(articles, result)


def test_default_max_cluster_size_is_respected() -> None:
    articles = [
        copy_of(ZETA_SEED, f"zeta-{i}", hours_later=i)
        for i in range(config.DEDUP_MAX_CLUSTER_SIZE + 2)
    ]

    result = cluster_articles(articles)

    assert (
        max(len(cluster.articles) for cluster in result.clusters) == config.DEDUP_MAX_CLUSTER_SIZE
    )
    assert_counts_add_up(articles, result)


def test_exact_url_duplicate_is_merged_and_longer_text_kept() -> None:
    url = "https://news.example.com/acme"
    short = make_article("short", "Acme raises money", "Acme raised $25M.", url=url)
    long = make_article(
        "long", "Acme raises money", "Acme raised $25M. It builds warehouse robots.", url=url
    )

    result = cluster_articles([short, long])

    assert result.exact_duplicates_merged == 1
    assert memberships(result) == [{"long"}]


# --- cluster_articles: threshold, primary, determinism ----------------------------------


def test_threshold_zero_merges_everything_in_the_window(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "DEDUP_THRESHOLD", 0.0)
    articles = [ACME_CFO, ZETA_SEED, NORDLICHT]
    assert memberships(cluster_articles(articles)) == [{"acme-cfo", "zeta", "nordlicht"}]


def test_threshold_above_one_merges_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "DEDUP_THRESHOLD", 1.01)
    articles = [ZETA_SEED, copy_of(ZETA_SEED, "zeta-copy", hours_later=3)]

    result = cluster_articles(articles)

    assert len(result.clusters) == 2
    assert result.similar_merged == 0


def test_primary_article_has_longest_text() -> None:
    result = cluster_articles([ACME_FUNDING_CB, ACME_FUNDING_EU])
    longest = max([ACME_FUNDING_CB, ACME_FUNDING_EU], key=lambda article: len(article.clean_text))
    assert result.clusters[0].primary_article_id == longest.id


def test_cluster_ids_are_unique() -> None:
    ids = [cluster.cluster_id for cluster in cluster_articles(ALL_STORIES).clusters]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_output_does_not_depend_on_input_order(seed: int) -> None:
    shuffled = ALL_STORIES.copy()
    random.Random(seed).shuffle(shuffled)

    first = cluster_articles(ALL_STORIES)
    second = cluster_articles(shuffled)

    # Same ids, same members, same order.
    assert [c.cluster_id for c in first.clusters] == [c.cluster_id for c in second.clusters]
    assert memberships(first) == memberships(second)
