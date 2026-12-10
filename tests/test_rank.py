"""Tests for newsdigest/rank.py: drop what must not be published, then order the rest."""

from datetime import UTC, datetime, timedelta

import pytest

from newsdigest import config
from newsdigest.models import Article, ExtractedItem, RankedItem, StoryCluster
from newsdigest.rank import filter_and_rank

# Far from the real clock: a rank.py that reads datetime.now() instead of `now` fails the age tests.
NOW = datetime(2031, 6, 1, 12, 0, tzinfo=UTC)
SHORT_TEXT = "Acme Robotics raised $20 million in a Series A led by Foo Ventures."


def make_article(
    article_id: str,
    source_name: str,
    hours_ago: float,
    text: str = SHORT_TEXT,
    fallback: bool = False,
) -> Article:
    url = f"https://news.example.com/{article_id}"
    return Article(
        id=article_id,
        title=f"Story {article_id}",
        url=url,
        normalized_url=url,
        published_at=NOW - timedelta(hours=hours_ago),
        published_at_is_fallback=fallback,
        source_name=source_name,
        clean_text=text,
    )


def make_story(
    cluster_id: str,
    section: str = "fundraising",
    hours_ago: float = 1,
    sources: int = 1,
    score: float | None = 1.0,
    review: bool = False,
    text: str = SHORT_TEXT,
) -> tuple[ExtractedItem, StoryCluster]:
    """One grounded item and its cluster; `sources` articles, each from a different outlet."""
    articles = [
        make_article(f"{cluster_id}-{n}", f"Outlet {n}", hours_ago, text) for n in range(sources)
    ]
    cluster = StoryCluster(
        cluster_id=cluster_id, articles=articles, primary_article_id=articles[0].id
    )
    item = ExtractedItem(
        section=section,
        headline=f"Headline {cluster_id}",
        summary="Summary.",
        company="Acme Robotics",
        round="Series A",
        amount="$20M",
        person=None,
        previous_role=None,
        new_role=None,
        stage=None,
        apply_or_source_url=None,
        what_they_do="warehouse robots",
        why_it_matters=None,
        irrelevant_reason="off-topic" if section == "irrelevant" else None,
        investors=["Foo Ventures"],
        notable_roles=[],
        source_urls=cluster.source_urls(),
        evidence_quote="raised $20 million in a Series A",
        confidence=0.9,
        cluster_id=cluster_id,
        article_ids=[article.id for article in articles],
        needs_review=review,
        grounding_score=score,
    )
    return item, cluster


def rank(*stories: tuple[ExtractedItem, StoryCluster]) -> list[RankedItem]:
    items = [item for item, _ in stories]
    clusters = {cluster.cluster_id: cluster for _, cluster in stories}
    return filter_and_rank(items, clusters, NOW)


def ids(ranked: list[RankedItem]) -> list[str]:
    return [entry.item.cluster_id for entry in ranked]


# --- filtering -------------------------------------------------------------------------


def test_empty_input_gives_empty_list() -> None:
    assert filter_and_rank([], {}, NOW) == []


def test_irrelevant_item_is_dropped() -> None:
    assert ids(rank(make_story("off", section="irrelevant"), make_story("ok"))) == ["ok"]


@pytest.mark.parametrize(("hours_past_limit", "kept"), [(-1, True), (0, True), (1, False)])
def test_items_older_than_max_age_are_dropped(hours_past_limit: float, kept: bool) -> None:
    hours_ago = config.MAX_AGE_DAYS * 24 + hours_past_limit
    assert len(rank(make_story("s", hours_ago=hours_ago))) == (1 if kept else 0)


def test_age_uses_newest_article_of_cluster() -> None:
    item, _ = make_story("mixed")
    old = make_article("old", "Outlet A", hours_ago=config.MAX_AGE_DAYS * 24 + 50)
    new = make_article("new", "Outlet B", hours_ago=2)
    cluster = StoryCluster(cluster_id="mixed", articles=[old, new], primary_article_id="old")
    assert ids(filter_and_rank([item], {"mixed": cluster}, NOW)) == ["mixed"]


def test_item_with_empty_source_urls_is_dropped() -> None:
    item, cluster = make_story("empty")
    item = item.model_copy(update={"source_urls": []})  # model_copy skips validation
    assert rank((item, cluster)) == []


def test_future_dated_item_does_not_crash() -> None:
    # Clock skew between outlets: published "in the future" must still rank.
    assert ids(rank(make_story("future", hours_ago=-3))) == ["future"]


# --- spotlight only for rich stories -----------------------------------------------------


@pytest.mark.parametrize(
    ("sources", "text_chars", "kept"),
    [
        (1, 100, False),  # one short article: not rich
        (2, 100, True),  # two outlets
        (3, 100, True),
        (1, 5000, False),  # one long article is still a single source: not rich
    ],
)
def test_spotlight_needs_two_or_more_sources(sources: int, text_chars: int, kept: bool) -> None:
    story = make_story("spot", section="spotlight", sources=sources, text="x" * text_chars)
    assert len(rank(story)) == (1 if kept else 0)


def test_two_articles_from_one_outlet_are_not_rich() -> None:
    item, _ = make_story("spot", section="spotlight")
    articles = [make_article("s1", "Outlet A", 1), make_article("s2", "Outlet A", 2)]
    cluster = StoryCluster(cluster_id="spot", articles=articles, primary_article_id="s1")
    assert filter_and_rank([item], {"spot": cluster}, NOW) == []


@pytest.mark.parametrize("name", ["SPOTLIGHT_MIN_CHARS", "NEEDS_REVIEW_PENALTY"])
def test_removed_config_constants_are_gone(name: str) -> None:
    assert not hasattr(config, name)


def test_short_single_source_is_fine_for_other_sections() -> None:
    assert ids(rank(make_story("fund", section="fundraising", sources=1))) == ["fund"]


# --- scoring order ---------------------------------------------------------------------
# The better story gets id "b", the worse "a": the id tie-break alone would put "a" first.


@pytest.mark.parametrize(
    ("better", "worse"),
    [
        ({"hours_ago": 2}, {"hours_ago": 48}),
        ({"sources": 2}, {"sources": 1}),
        ({"score": 1.0}, {"score": 0.5}),
        ({"score": 0.5}, {"score": None}),
    ],
)
def test_better_story_ranks_first(better: dict, worse: dict) -> None:
    ranked = rank(make_story("a", **worse), make_story("b", **better))
    assert ids(ranked) == ["b", "a"]
    assert ranked[0].score > ranked[1].score


def test_needs_review_item_is_demoted_not_dropped() -> None:
    ranked = rank(make_story("flagged", review=True))
    assert ids(ranked) == ["flagged"]


def test_equal_stories_verified_before_flagged() -> None:
    # Id "a" would win the tie-break, so only needs_review can put "b" first.
    assert ids(rank(make_story("a", review=True), make_story("b"))) == ["b", "a"]


def test_flagged_item_ranks_after_every_verified_item() -> None:
    # The flagged story is fresher, has more outlets and a higher raw score: still last.
    ranked = rank(
        make_story("flagged", hours_ago=1, sources=3, review=True),
        make_story("old", hours_ago=100, score=0.5),
        make_story("hire", section="hiring", hours_ago=150, score=None),
    )
    assert ids(ranked) == ["old", "hire", "flagged"]
    assert ranked[-1].score > ranked[0].score


def test_scores_are_descending_within_verified_then_flagged() -> None:
    ranked = rank(
        make_story("a", section="talent_move", hours_ago=30, review=True),
        make_story("b", hours_ago=1, sources=3),
        make_story("c", section="hiring", hours_ago=10, score=0.5),
        make_story("d", section="talent_move", hours_ago=5),
        make_story("e", hours_ago=1, sources=3, review=True),
    )
    flags = [entry.item.needs_review for entry in ranked]
    assert flags == [False, False, False, True, True]
    for group in (ranked[:3], ranked[3:]):
        scores = [entry.score for entry in group]
        assert scores == sorted(scores, reverse=True)


def test_equal_scores_are_ordered_by_cluster_id() -> None:
    forward = rank(make_story("b"), make_story("a"), make_story("c"))
    backward = rank(make_story("c"), make_story("a"), make_story("b"))
    assert ids(forward) == ids(backward) == ["a", "b", "c"]


# --- caps ------------------------------------------------------------------------------


def test_per_section_cap_keeps_best_of_each_section(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "PER_SECTION_CAP", 2)
    funding = [make_story(f"f{hours}", hours_ago=hours) for hours in range(1, 6)]
    ranked = rank(*funding, make_story("hire", section="hiring", hours_ago=100))
    assert sorted(ids(ranked)) == ["f1", "f2", "hire"]


def test_cap_values() -> None:
    assert config.PER_SECTION_CAP == 8  # cap 5 hid stories while most slots were empty
    assert config.FLAGGED_PER_SECTION_CAP == 1


def test_section_keeps_its_best_flagged_item_after_the_verified_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, "PER_SECTION_CAP", 2)
    ranked = rank(
        make_story("flag1", hours_ago=1, sources=3, review=True),
        make_story("flag2", hours_ago=5, sources=3, review=True),  # worse: older
        make_story("ok1", hours_ago=100),
        make_story("ok2", hours_ago=120),
    )
    assert ids(ranked) == ["ok1", "ok2", "flag1"]


def test_full_section_of_verified_items_still_shows_one_flagged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, "TOP_N", 100)
    verified = [make_story(f"ok{n:02}", hours_ago=n) for n in range(config.PER_SECTION_CAP + 2)]
    ranked = rank(*verified, make_story("flag", hours_ago=1, sources=3, review=True))

    assert len(ranked) == config.PER_SECTION_CAP + config.FLAGGED_PER_SECTION_CAP
    assert ids(ranked)[-1] == "flag"
    assert [entry.item.needs_review for entry in ranked[:-1]] == [False] * config.PER_SECTION_CAP


def test_flagged_cap_is_per_section() -> None:
    ranked = rank(
        make_story("fund_flag", review=True),
        make_story("hire_flag", section="hiring", review=True),
        make_story("hire_flag2", section="hiring", hours_ago=10, review=True),
    )
    assert sorted(ids(ranked)) == ["fund_flag", "hire_flag"]


def test_top_n_caps_the_whole_edition(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "TOP_N", 3)
    monkeypatch.setattr(config, "PER_SECTION_CAP", 100)
    ranked = rank(*[make_story(f"f{hours}", hours_ago=hours) for hours in range(1, 7)])
    assert ids(ranked) == ["f1", "f2", "f3"]


# --- RankedItem contents ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("fallbacks", "estimate"),
    [([False], False), ([False, False], False), ([True], True), ([False, True], True)],
)
def test_date_is_an_estimate_when_any_article_date_is_a_fallback(
    fallbacks: list[bool], estimate: bool
) -> None:
    item, _ = make_story("est")
    articles = [
        make_article(f"e{n}", f"Outlet {n}", hours_ago=n + 1, fallback=fallback)
        for n, fallback in enumerate(fallbacks)
    ]
    cluster = StoryCluster(cluster_id="est", articles=articles, primary_article_id="e0")
    [ranked] = filter_and_rank([item], {"est": cluster}, NOW)
    assert ranked.published_at_is_estimate is estimate


def test_ranked_item_has_newest_date_and_unique_sources() -> None:
    item, _ = make_story("multi")
    articles = [
        make_article("m1", "Crunchbase News", hours_ago=30),
        make_article("m2", "EU-Startups", hours_ago=2),
        make_article("m3", "Crunchbase News", hours_ago=10),
    ]
    cluster = StoryCluster(cluster_id="multi", articles=articles, primary_article_id="m1")
    [ranked] = filter_and_rank([item], {"multi": cluster}, NOW)
    assert ranked.item == item
    assert ranked.published_at == NOW - timedelta(hours=2)
    assert sorted(ranked.source_names) == ["Crunchbase News", "EU-Startups"]
    assert isinstance(ranked.score, float)
