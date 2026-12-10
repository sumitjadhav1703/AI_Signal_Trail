"""Tests for newsdigest/dedup.py: exact URL merge, pair similarity, and story clustering."""

import random
from datetime import UTC, datetime, timedelta

import pytest

from newsdigest import config
from newsdigest.connectors.base import fixture_get_text
from newsdigest.dedup import (
    cluster_articles,
    merge_exact_urls,
    money_amounts,
    pair_score,
    shared_entities,
    text_cosines,
    title_subjects,
)
from newsdigest.models import Article, DedupResult
from newsdigest.pipeline import ingest

BASE_TIME = datetime(2026, 12, 8, 12, 0, tzinfo=UTC)


def similarity(a: Article, b: Article) -> float:
    """pair_score for two articles on their own (TF-IDF fitted on just these two)."""
    return pair_score(a, b, text_cosines([a, b])[0][1])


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
    source_name="Tech.eu",
)

ALL_STORIES = [ACME_FUNDING_CB, ACME_FUNDING_EU, ACME_CFO, ZETA_SEED, NORDLICHT]


def copy_of(article: Article, new_id: str, hours_later: float = 0) -> Article:
    """Same title and text, new id + URL + outlet: a syndicated copy of the story.

    The outlet is named after the id, because one outlet never runs the same story twice
    (articles from the same source are never similarity-merged).
    """
    return make_article(new_id, article.title, article.clean_text, hours_later, source_name=new_id)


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
    ("hours_apart", "expected_clusters"), [(24, 1), (71, 1), (72, 1), (73, 2), (240, 2)]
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


# --- Realistic cross-outlet pairs (wording as the real feeds write it) -------------------

# Crunchbase writes headlines in Title Case and amounts in dollars.
KYUTAI_CB = make_article(
    "kyutai-cb",
    "French AI Lab Kyutai Raises $110M Led By General Catalyst",
    "Kyutai, a Paris-based AI research lab, has raised $110 million in a funding round led by "
    "General Catalyst, the company told Crunchbase News. Lightspeed Venture Partners and "
    "Xavier Niel also participated. The startup, founded in 2023, builds open-source speech "
    "and language models and plans to use the new capital to hire researchers and expand its "
    "compute. Funding to European AI startups has surged this year, according to Crunchbase data.",
    source_name="Crunchbase News",
)
# EU-Startups writes sentence case and euros, with the dollar value in brackets.
KYUTAI_EU = make_article(
    "kyutai-eu",
    "Paris-based Kyutai raises €100 million (approx. $110 million) to scale open-source "
    "voice models",
    "Paris-based Kyutai, the open-science AI lab backed by Xavier Niel, has secured "
    "€100 million (approx. $110 million) in new funding. The round was led by General Catalyst "
    "with participation from Lightspeed. Kyutai develops open speech models such as Moshi and "
    "will use the funds to grow its research team.",
    hours_later=6,
    source_name="EU-Startups",
)
# Same event; one outlet writes the investor's full name, the other its nickname "a16z".
HELIX_CB = make_article(
    "helix-cb",
    "Biotech Startup Helix Raises $40M Series B Led By Andreessen Horowitz",
    "Helix Bio, a San Francisco startup using machine learning to design enzymes, has raised "
    "a $40 million Series B. Andreessen Horowitz led the round, with Khosla Ventures "
    "participating. The company has now raised $65 million in total. Chief executive "
    "Maria Chen said the money will fund clinical work.",
    source_name="Crunchbase News",
)
HELIX_OTHER = make_article(
    "helix-other",
    "a16z leads Helix Bio's $40M round to design enzymes with AI",
    "Enzyme-design startup Helix Bio said Tuesday it closed $40 million in fresh capital in a "
    "round led by a16z. Existing backer Khosla also joined. The San Francisco company, run by "
    "CEO Maria Chen, uses AI models to engineer proteins for drug makers.",
    hours_later=9,
    source_name="Sifted",
)
# EU-Startups template, same amount, two DIFFERENT companies: not the same story.
TRAME = make_article(
    "trame",
    "Trame Labs secures €3.6 million (approx. $4 million) to make AI-powered finance tools",
    "Paris-based Trame Labs has secured €3.6 million (approx. $4 million) in a Seed round led "
    "by Frst. The startup builds AI tools that automate month-end closing for finance teams.",
    source_name="EU-Startups",
)
BURGER_INDEX = make_article(
    "burger-index",
    "Burger Index secures €3.6 million (approx. $4 million) to unify restaurant data",
    "Madrid-based Burger Index has secured €3.6 million (approx. $4 million) in a Seed round "
    "led by Kfund. The startup merges sales and delivery data for restaurant chains.",
    hours_later=3,
    source_name="Tech.eu",
)


@pytest.mark.parametrize(
    ("a", "b"), [(KYUTAI_CB, KYUTAI_EU), (HELIX_CB, HELIX_OTHER)], ids=["kyutai", "helix"]
)
def test_realistic_cross_outlet_duplicate_is_one_cluster(a: Article, b: Article) -> None:
    result = cluster_articles([a, b])
    assert memberships(result) == [{a.id, b.id}]


def test_eu_startups_template_with_different_companies_stays_separate() -> None:
    result = cluster_articles([TRAME, BURGER_INDEX])
    assert len(result.clusters) == 2


def test_title_case_does_not_lower_similarity(monkeypatch: pytest.MonkeyPatch) -> None:
    # No entity boost, so a lower title score cannot hide behind the 1.0 cap.
    monkeypatch.setattr(config, "DEDUP_ENTITY_BOOST", 0.0)
    text = "the lab will use the money to hire researchers and expand its compute."
    title_case = make_article("t1", "French AI Lab Kyutai Raises Funding For Voice Models", text)
    sentence_case = make_article("t2", "French AI lab Kyutai raises funding for voice models", text)
    assert similarity(title_case, sentence_case) == pytest.approx(
        similarity(title_case, title_case)
    )


# --- Same source is never similarity-merged ----------------------------------------------


def test_same_source_similar_titles_stay_separate() -> None:
    acme = make_article(
        "hn-acme", "Acme (YC W25) Is Hiring Founding Engineers", "", source_name="HN Jobs"
    )
    bolt = make_article(
        "hn-bolt",
        "Bolt (YC W25) Is Hiring Founding Engineers",
        "",
        hours_later=2,
        source_name="HN Jobs",
    )
    assert len(cluster_articles([acme, bolt]).clusters) == 2


def test_same_source_exact_url_copy_is_still_merged() -> None:
    url = "https://news.ycombinator.com/item?id=1"
    first = make_article("hn-1", "Acme Is Hiring", "Acme Is Hiring", url=url, source_name="HN Jobs")
    second = make_article(
        "hn-2", "Acme Is Hiring", "Acme Is Hiring", url=url, source_name="HN Jobs"
    )

    result = cluster_articles([first, second])

    assert result.exact_duplicates_merged == 1
    assert len(result.clusters) == 1


# --- Complete-link: A~B and B~C must not pull A and C together ---------------------------

CHAIN_A = make_article(
    "chain-a",
    "Acme Robotics raises $25M Series A led by Foo Ventures",
    "Acme Robotics raised $25M led by Foo Ventures for warehouse robots in Munich.",
    source_name="Crunchbase News",
)
CHAIN_B = make_article(
    "chain-b",
    "Acme Robotics raises $25M Series A and names Jane Doe CFO",
    "Acme Robotics raised $25M led by Foo Ventures and named Jane Doe CFO of its Munich office.",
    hours_later=1,
    source_name="EU-Startups",
)
CHAIN_C = make_article(
    "chain-c",
    "Acme Robotics names Jane Doe CFO",
    "Acme Robotics named Jane Doe CFO; she will run the Munich office.",
    hours_later=2,
    source_name="Tech.eu",
)


def test_chain_scores_are_what_the_chain_test_assumes() -> None:
    # Guard: if these change, the chaining test below no longer tests chaining.
    assert similarity(CHAIN_A, CHAIN_B) >= config.DEDUP_THRESHOLD
    assert similarity(CHAIN_B, CHAIN_C) >= config.DEDUP_THRESHOLD
    assert similarity(CHAIN_A, CHAIN_C) < config.DEDUP_THRESHOLD


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_chaining_never_puts_a_and_c_together(seed: int) -> None:
    articles = [CHAIN_A, CHAIN_B, CHAIN_C]
    random.Random(seed).shuffle(articles)

    for members in memberships(cluster_articles(articles)):
        assert not {"chain-a", "chain-c"} <= members


# --- title_subjects: only words that can name the company count -------------------------


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Helix Raises $50M", {"helix"}),
        # Hyphenated words ("Nvidia-Backed", "Paris-based") describe, they never name the subject.
        ("Nvidia-Backed Lambda Raises $480M Series D", {"lambda"}),
        ("Paris-based Pigment secures €145 million", {"pigment"}),
    ],
)
def test_title_subjects_exact(title: str, expected: set[str]) -> None:
    assert title_subjects(title) == expected


def test_title_subjects_drops_title_case_filler_words() -> None:
    subjects = title_subjects("Robotics Startup Foo Lands $5M Seed Round")
    assert "foo" in subjects
    assert subjects.isdisjoint({"seed", "round", "lands"})


def test_company_suffixes_labs_and_industries_are_filler() -> None:
    # "Labs" / "Industries" end many company names; sharing one says nothing about the subject.
    assert {"labs", "industries"} <= config.DEDUP_TITLE_STOP_WORDS
    trame = title_subjects("Trame Labs secures €3.6 million")
    mistral = title_subjects("Mistral Labs raises €5 million")
    assert trame & mistral == set()


# --- Different companies whose titles share filler words must stay apart -----------------

# Both "Nvidia-backed" GPU clouds, different companies, amounts and rounds.
LAMBDA_CB = make_article(
    "lambda-cb",
    "Nvidia-Backed Lambda Raises $480M Series D",
    "Lambda, a GPU cloud provider backed by Nvidia, has raised $480 million in a Series D led by "
    "Andra Capital and SGW.",
    source_name="Crunchbase News",
)
NSCALE_EU = make_article(
    "nscale-eu",
    "Nvidia-backed Nscale raises $1.1 billion Series B to build AI data centres",
    "London-based Nscale, a GPU cloud provider backed by Nvidia, has raised $1.1 billion in a "
    "Series B led by Aker ASA.",
    hours_later=6,
    source_name="EU-Startups",
)
# Both "Seed Round" with the same lead investor, different companies.
FOO_CB = make_article(
    "foo-cb",
    "Robotics Startup Foo Lands $5M Seed Round",
    "Foo, a robotics startup, has raised a $5 million seed round led by Khosla Ventures.",
    source_name="Crunchbase News",
)
BAR_EU = make_article(
    "bar-eu",
    "Dutch startup Bar raises €5 million Seed round for robot arms",
    "Amsterdam-based Bar has raised €5 million in a seed round led by Khosla Ventures to build "
    "robot arms.",
    hours_later=4,
    source_name="EU-Startups",
)

DIFFERENT_COMPANY_PAIRS = pytest.mark.parametrize(
    ("a", "b"), [(LAMBDA_CB, NSCALE_EU), (FOO_CB, BAR_EU)], ids=["nvidia-backed", "seed-round"]
)
SAME_STORY_PAIRS = pytest.mark.parametrize(
    ("a", "b"), [(KYUTAI_CB, KYUTAI_EU), (HELIX_CB, HELIX_OTHER)], ids=["kyutai", "helix"]
)


@DIFFERENT_COMPANY_PAIRS
def test_different_companies_with_shared_title_words_stay_separate(a: Article, b: Article) -> None:
    assert len(cluster_articles([a, b]).clusters) == 2


# Production fits TF-IDF once over the whole run, so score the pairs inside a real run too.
FIXTURE_FETCHED_AT = datetime(2026, 12, 10, 9, 0, tzinfo=UTC)  # just after the newest fixture item


@pytest.fixture(scope="module")
def fixture_run_articles() -> list[Article]:
    """The ~40 articles of the saved offline feeds, cleaned (ingested once per module)."""
    articles = list(ingest(config.SOURCES, fixture_get_text, FIXTURE_FETCHED_AT).articles)
    assert len(articles) >= 30, "offline fixtures should give a realistic run"
    return articles


def cluster_members_of(result: DedupResult, article_id: str) -> set[str]:
    return next(members for members in memberships(result) if article_id in members)


@DIFFERENT_COMPANY_PAIRS
def test_different_companies_stay_separate_inside_a_realistic_run(
    fixture_run_articles: list[Article], a: Article, b: Article
) -> None:
    a_cluster = cluster_members_of(cluster_articles(fixture_run_articles + [a, b]), a.id)
    assert b.id not in a_cluster


@SAME_STORY_PAIRS
def test_same_story_still_merges_inside_a_realistic_run(
    fixture_run_articles: list[Article], a: Article, b: Article
) -> None:
    a_cluster = cluster_members_of(cluster_articles(fixture_run_articles + [a, b]), a.id)
    assert b.id in a_cluster


def test_chain_a_and_c_stay_apart_inside_a_realistic_run(
    fixture_run_articles: list[Article],
) -> None:
    """Regression: with one TF-IDF fit over a real run, A~C scored 0.702 and A, B, C merged."""
    result = cluster_articles(fixture_run_articles + [CHAIN_A, CHAIN_B, CHAIN_C])
    assert CHAIN_C.id not in cluster_members_of(result, CHAIN_A.id)


# --- audit fixes: money amounts and exact-URL ties ---------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("$25M", {"$25000000"}),
        ("($25M)", {"$25000000"}),  # a bracket before the symbol is fine
        # Units that were missing: trillion / tn, mn, mm / MM.
        ("$1.5 trillion", {"$1500000000000"}),
        ("$1.5tn", {"$1500000000000"}),
        ("$25mn", {"$25000000"}),
        ("$25MM", {"$25000000"}),
        ("$25mm", {"$25000000"}),
        # Other dollars are not "$": a letter right before the symbol means another currency.
        ("A$25M", set()),
        ("C$25M", set()),
        ("HK$25M", set()),
        ("US$25M", {"$25000000"}),  # US$ is the US dollar
        ("$30M–40M", set()),  # range with the unit on both ends
        ("$5B-6B", set()),
        # A range is not one amount: "$30–40 billion" must not become "$30".
        ("$30–40 billion", set()),
        ("$30-40 million", set()),
        ("€3–5M", set()),
    ],
)
def test_money_amounts(text: str, expected: set[str]) -> None:
    assert money_amounts(text) == expected


def same_url_copy(source_name: str, text: str) -> Article:
    """One URL seen twice: same id (it comes from the normalized URL), equal text length."""
    url = "https://news.example.com/same"
    return make_article("same-id", "Same story", text, url=url, source_name=source_name)


def test_merge_exact_urls_tie_does_not_depend_on_input_order() -> None:
    a = same_url_copy("Crunchbase News", "Acme raised $25M today.")
    b = same_url_copy("EU-Startups", "Acme raised $25M today!")
    assert len(a.clean_text) == len(b.clean_text)

    assert merge_exact_urls([a, b]) == merge_exact_urls([b, a])
