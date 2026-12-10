"""Tests for newsdigest/digest.py: ranked items -> Edition -> edition.md / edition.json."""

import json
import re
from datetime import UTC, datetime, timedelta, timezone

import pytest

from newsdigest import digest
from newsdigest.digest import (
    SECTION_KEYS,
    build_edition,
    edition_to_json,
    one_line,
    render_markdown,
    to_edition_item,
)
from newsdigest.grounding import ground_item
from newsdigest.models import (
    Edition,
    ExtractedItem,
    ItemChecks,
    PipelineResult,
    RankedItem,
    RunStats,
)
from tests.extract_helpers import VALID_ANSWER, acme_cluster
from tests.phase3_helpers import (
    CODE_REASON,
    GENERATED_AT,
    LLM_REASON,
    NOTE_ONLY_REASON,
    PUBLISHED_AT,
    make_checks,
    make_item,
    make_ranked,
)

SECTION_ORDER = ["## Fundraising", "## Talent moves", "## Hiring", "## Spotlight"]
PLACEHOLDER = "_No items in this edition._"
OFFLINE_BANNER = "> OFFLINE / FAKE LLM — replayed fixtures, not a live run."
FLAG_MARK = "⚠ needs review"


def flagged_ranked(cluster_id: str = "flagged") -> RankedItem:
    item = make_item(
        cluster_id,
        needs_review=True,
        headline="Flagged Co raises $9M",
        checks=make_checks([CODE_REASON], [LLM_REASON]),
    )
    return make_ranked(item)


def verified_ranked(cluster_id: str = "verified", **fields: object) -> RankedItem:
    defaults: dict[str, object] = {"headline": "Acme Robotics raises $25M"}
    return make_ranked(make_item(cluster_id, **{**defaults, **fields}))


def edition_of(ranked: list[RankedItem], mode: str = "offline", **stats: object) -> Edition:
    run_stats = RunStats(
        items_published=len(ranked),
        extractor_model="muse-ember-1.1",
        verifier_model="muse-spark-1.3-contributor",
        **stats,
    )
    return build_edition(PipelineResult(stats=run_stats, ranked=ranked), GENERATED_AT, mode)


def headline_lines(markdown: str) -> list[str]:
    return [line for line in markdown.splitlines() if line.startswith("### ")]


def section_body(markdown: str, heading: str) -> str:
    """Text between a section heading and the next `## ` heading (or the footer)."""
    start = markdown.index(heading) + len(heading)
    next_heading = markdown.find("\n## ", start)
    return markdown[start:] if next_heading == -1 else markdown[start:next_heading]


# --- to_edition_item -------------------------------------------------------------------------


@pytest.mark.parametrize(("needs_review", "status"), [(False, "verified"), (True, "needs_review")])
def test_status_comes_from_needs_review(needs_review: bool, status: str) -> None:
    ranked = make_ranked(make_item(needs_review=needs_review))
    assert to_edition_item(ranked).status == status


@pytest.mark.parametrize(
    ("section", "key"),
    [
        ("fundraising", "fundraising"),
        ("talent_move", "talent_moves"),
        ("hiring", "hiring"),
        ("spotlight", "spotlight"),
    ],
)
def test_section_enum_maps_to_edition_key(section: str, key: str) -> None:
    assert SECTION_KEYS[section] == key
    assert to_edition_item(make_ranked(make_item(section=section))).section == key


def test_fields_are_copied_and_apply_url_is_mapped() -> None:
    url = "https://news.ycombinator.com/item?id=1"
    ranked = make_ranked(make_item("hn1", section="hiring", apply_or_source_url=url))

    card = to_edition_item(ranked)

    assert card.id == "hn1"
    assert card.apply_url == url
    assert card.headline == VALID_ANSWER["headline"]
    assert card.company == "Acme Robotics"
    assert card.investors == ["Foo Ventures", "Bar Capital"]
    assert card.source_urls == VALID_ANSWER["source_urls"]
    assert card.source_names == ["Crunchbase News"]
    assert card.published_at == PUBLISHED_AT
    assert card.grounding_score == 1.0
    assert card.checks == ranked.item.checks


def test_flagged_item_lists_code_reasons_then_llm_reasons() -> None:
    assert to_edition_item(flagged_ranked()).review_reasons == [CODE_REASON, LLM_REASON]


def test_verified_item_has_no_review_reasons_even_with_a_note() -> None:
    # A replaced apply URL is a note in CodeCheck.reasons, but the item is not flagged.
    item = make_item(checks=make_checks([NOTE_ONLY_REASON], []))
    assert to_edition_item(make_ranked(item)).review_reasons == []


def test_flagged_item_without_checks_has_empty_reasons_not_a_crash() -> None:
    item = make_item(needs_review=True, checks=ItemChecks())  # code=None, llm=None
    card = to_edition_item(make_ranked(item))
    assert card.status == "needs_review"
    assert card.review_reasons == []


def test_real_grounding_flag_reaches_the_card() -> None:
    """Real flow: Layer 1 grounding catches an invented amount; the card says needs_review."""
    cluster = acme_cluster()
    invented = ExtractedItem.model_validate(
        {
            **VALID_ANSWER,
            "amount": "$99 million",
            "cluster_id": cluster.cluster_id,
            "article_ids": [a.id for a in cluster.articles],
        }
    )
    grounded = ground_item(invented, cluster)
    assert grounded is not None and grounded.needs_review
    assert grounded.checks.code is not None

    card = to_edition_item(make_ranked(grounded))

    assert card.status == "needs_review"
    assert card.review_reasons == grounded.checks.code.reasons
    assert card.review_reasons  # at least one human-readable reason


# --- build_edition ---------------------------------------------------------------------------


def test_empty_result_still_has_all_four_sections() -> None:
    edition = edition_of([])
    assert edition.sections.model_dump() == {
        "fundraising": [],
        "talent_moves": [],
        "hiring": [],
        "spotlight": [],
    }


def test_items_keep_rank_order_inside_their_section() -> None:
    ranked = [
        verified_ranked("f1"),
        verified_ranked("t1", section="talent_move", person="Jana Novak"),
        verified_ranked("f2"),
        verified_ranked("h1", section="hiring"),
        verified_ranked("f3"),
    ]

    edition = edition_of(ranked)

    assert [card.id for card in edition.sections.fundraising] == ["f1", "f2", "f3"]
    assert [card.id for card in edition.sections.talent_moves] == ["t1"]
    assert [card.id for card in edition.sections.hiring] == ["h1"]
    assert edition.sections.spotlight == []


@pytest.mark.parametrize("mode", ["offline", "live"])
def test_edition_id_mode_and_stats(mode: str) -> None:
    edition = edition_of([verified_ranked()], mode=mode, duplicates_merged=4)

    assert edition.edition_id == f"20261210T090000Z-{mode}"
    assert edition.mode == mode
    assert edition.generated_at == GENERATED_AT
    assert edition.run_stats.duplicates_merged == 4
    assert edition.run_stats.items_published == 1


def test_non_utc_generated_at_gives_a_utc_edition_id_and_date() -> None:
    india = timezone(timedelta(hours=5, minutes=30))
    local = datetime(2026, 12, 11, 2, 0, tzinfo=india)  # = 2026-12-10 20:30 UTC
    result = PipelineResult(stats=RunStats(), ranked=[])

    edition = build_edition(result, local, "live")

    assert edition.edition_id == "20261210T203000Z-live"
    assert edition.generated_at == datetime(2026, 12, 10, 20, 30, tzinfo=UTC)
    assert edition.generated_at.utcoffset() == timedelta(0)
    assert render_markdown(edition).startswith("# Startup News Digest — 2026-12-10")


# --- render_markdown -------------------------------------------------------------------------


def test_title_has_the_edition_date() -> None:
    markdown = render_markdown(edition_of([]))
    assert markdown.splitlines()[0] == "# Startup News Digest — 2026-12-10"


def test_sections_always_appear_once_and_in_order() -> None:
    # Ranked order is hiring first, but the edition order is fixed.
    ranked = [verified_ranked("h1", section="hiring"), verified_ranked("f1")]
    markdown = render_markdown(edition_of(ranked))

    positions = [markdown.index(heading) for heading in SECTION_ORDER]
    assert positions == sorted(positions)
    for heading in SECTION_ORDER:
        assert markdown.count(heading + "\n") == 1


def test_empty_sections_get_a_placeholder() -> None:
    markdown = render_markdown(edition_of([verified_ranked("f1")]))

    assert PLACEHOLDER not in section_body(markdown, "## Fundraising")
    for heading in ["## Talent moves", "## Hiring", "## Spotlight"]:
        assert PLACEHOLDER in section_body(markdown, heading)


def test_only_flagged_items_get_the_warning_mark() -> None:
    markdown = render_markdown(edition_of([verified_ranked(), flagged_ranked()]))

    assert headline_lines(markdown) == [
        "### Acme Robotics raises $25M",
        f"### Flagged Co raises $9M {FLAG_MARK}",
    ]


def test_needs_review_line_lists_reasons_only_for_flagged_items() -> None:
    flagged_md = render_markdown(edition_of([flagged_ranked()]))
    verified_md = render_markdown(edition_of([verified_ranked()]))

    assert f"_Needs review: {CODE_REASON}; {LLM_REASON}_" in flagged_md
    assert "Needs review:" not in verified_md
    assert FLAG_MARK not in verified_md


def test_flagged_item_without_reasons_renders_a_plain_needs_review_line() -> None:
    item = make_item(needs_review=True, checks=ItemChecks())
    lines = render_markdown(edition_of([make_ranked(item)])).splitlines()
    assert "_Needs review_" in lines
    assert not any("Needs review: " in line for line in lines)


def test_key_facts_show_only_stated_values() -> None:
    ranked = verified_ranked(round=None, investors=[], person=None)
    markdown = render_markdown(edition_of([ranked]))
    bullets = [line for line in markdown.splitlines() if line.startswith("- ")]

    assert any("$25 million" in line for line in bullets)
    assert any("Acme Robotics" in line for line in bullets)
    assert "None" not in markdown
    assert "null" not in markdown
    assert "[]" not in markdown
    assert not any(line.rstrip().endswith(":") for line in bullets)  # no empty "- Round:"


def test_investors_are_listed_when_present() -> None:
    markdown = render_markdown(edition_of([verified_ranked()]))
    bullets = [line for line in markdown.splitlines() if line.startswith("- ")]
    assert any("Foo Ventures" in line and "Bar Capital" in line for line in bullets)


def test_source_links_use_the_host_without_www() -> None:
    urls = ["https://www.eu-startups.com/2026/12/acme/", "https://news.crunchbase.com/acme"]
    markdown = render_markdown(edition_of([verified_ranked(source_urls=urls)]))
    sources = [line for line in markdown.splitlines() if line.startswith("Sources:")]

    assert sources == [
        "Sources: [eu-startups.com](<https://www.eu-startups.com/2026/12/acme/>), "
        "[news.crunchbase.com](<https://news.crunchbase.com/acme>)"
    ]


@pytest.mark.parametrize(
    ("url", "label"),
    [
        ("https://user:pw@WWW.Example.COM:8080/x", "example.com"),  # no login, port, www., caps
        ("https://News.Crunchbase.com/a", "news.crunchbase.com"),
    ],
)
def test_source_label_is_the_lowercase_hostname(url: str, label: str) -> None:
    markdown = render_markdown(edition_of([verified_ranked(source_urls=[url])]))
    assert f"Sources: [{label}](<{url}>)" in markdown.splitlines()


@pytest.mark.parametrize(
    "url", ["https://example.com/wiki/Acme_(company)", "https://example.com/a b"]
)
def test_url_with_parenthesis_or_space_stays_inside_angle_brackets(url: str) -> None:
    markdown = render_markdown(edition_of([verified_ranked(source_urls=[url])]))
    assert f"[example.com](<{url}>)" in markdown


def test_newlines_in_llm_text_cannot_inject_headings() -> None:
    ranked = verified_ranked(
        headline="Acme\n## Injected",
        summary="Line one.\n\n## Fake\nLine two.",
        company="Acme\n# Evil",
    )
    markdown = render_markdown(edition_of([ranked]))
    lines = markdown.splitlines()

    assert headline_lines(markdown) == ["### Acme ## Injected"]
    assert "Line one. ## Fake Line two." in lines
    assert "- Company: Acme # Evil" in lines
    assert [line for line in lines if line.startswith("## ")] == SECTION_ORDER
    assert not any(line.startswith("# ") for line in lines[1:])  # only the title


@pytest.mark.parametrize(("apply_is_a_source", "has_apply"), [(True, False), (False, True)])
def test_apply_bullet_only_when_it_differs_from_the_sources(
    apply_is_a_source: bool, has_apply: bool
) -> None:
    source = "https://news.ycombinator.com/item?id=1"
    apply = source if apply_is_a_source else "https://jobs.example.com/apply"
    ranked = verified_ranked(
        "hn1", section="hiring", source_urls=[source], apply_or_source_url=apply
    )
    lines = render_markdown(edition_of([ranked])).splitlines()
    assert any(line.startswith("- Apply:") for line in lines) is has_apply


@pytest.mark.parametrize(("estimate", "shown"), [(True, True), (False, False)])
def test_estimated_date_is_marked(estimate: bool, shown: bool) -> None:
    ranked = make_ranked(make_item(), estimate=estimate)

    card = to_edition_item(ranked)
    markdown = render_markdown(edition_of([ranked]))

    assert card.published_at_is_estimate is estimate
    assert ("(date estimated)" in markdown) is shown


@pytest.mark.parametrize(("mode", "has_banner"), [("offline", True), ("live", False)])
def test_offline_banner_only_in_offline_mode(mode: str, has_banner: bool) -> None:
    lines = render_markdown(edition_of([], mode=mode)).splitlines()
    assert (OFFLINE_BANNER in lines) is has_banner
    assert ("OFFLINE" in "\n".join(lines)) is has_banner


def footer_of(markdown: str) -> str:
    return markdown[markdown.rindex("\n---\n") :]


def test_footer_has_review_count_runtime_and_fetch_errors() -> None:
    edition = edition_of(
        [verified_ranked(), flagged_ranked()],
        runtime_seconds=12.3,
        fetch_errors={"HN Jobs": "ReadTimeout"},
    )
    footer = footer_of(render_markdown(edition))

    assert re.search(r"1 needs? review", footer, re.IGNORECASE), footer
    assert "runtime" in footer.lower()
    assert "12.3" in footer
    assert "HN Jobs" in footer


def test_footer_has_no_fetch_error_text_when_all_sources_worked() -> None:
    footer = footer_of(render_markdown(edition_of([verified_ranked()])))
    assert "fetch error" not in footer.lower()


def test_footer_has_cost_and_both_model_names() -> None:
    markdown = render_markdown(edition_of([verified_ranked()], estimated_cost_usd=0.012345))
    footer = markdown[markdown.index("## Spotlight") :]

    assert "0.012345" in footer
    assert "muse-ember-1.1" in footer
    assert "muse-spark-1.3-contributor" in footer


def test_unicode_survives_rendering() -> None:
    ranked = verified_ranked(headline="Zürich's 東京 Labs raises €100M", amount="€100 million")
    markdown = render_markdown(edition_of([ranked]))
    assert "### Zürich's 東京 Labs raises €100M" in markdown
    assert "€100 million" in markdown


def test_rendering_is_deterministic() -> None:
    ranked = [verified_ranked(), flagged_ranked()]
    assert render_markdown(edition_of(ranked)) == render_markdown(edition_of(ranked))


# --- edition_to_json -------------------------------------------------------------------------


def test_json_round_trips_with_stable_keys() -> None:
    edition = edition_of([verified_ranked(), flagged_ranked()], estimated_cost_usd=0.5)

    text = edition_to_json(edition)
    data = json.loads(text)

    assert Edition.model_validate_json(text) == edition
    assert set(data) == {"edition_id", "generated_at", "mode", "sections", "run_stats"}
    assert set(data["sections"]) == {"fundraising", "talent_moves", "hiring", "spotlight"}
    assert data["sections"]["fundraising"][1]["status"] == "needs_review"
    assert data["run_stats"]["estimated_cost_usd"] == 0.5


# --- audit fixes: markdown escaping and wording ----------------------------------------------

# A line that markdown would read as a heading, list item, quote or horizontal rule.
BLOCK_MARKER = re.compile(r"^(#{1,6}\s|[-*+]\s|>|\d+[.)]\s|-{3,}\s*$)")
LLM_TEXT_STARTS = ["# Big news", "- Acme raises", "> Acme said", "1. Acme raises", "---"]


@pytest.mark.parametrize("text", LLM_TEXT_STARTS)
def test_summary_starting_with_a_markdown_marker_stays_plain_text(text: str) -> None:
    markdown = render_markdown(edition_of([verified_ranked(headline="Acme", summary=text)]))
    lines = markdown.splitlines()
    summary_line = lines[lines.index("### Acme") + 2]  # heading, blank line, summary

    assert not BLOCK_MARKER.match(summary_line), summary_line
    assert summary_line.replace("\\", "") == text  # only escaped, nothing lost


@pytest.mark.parametrize("text", LLM_TEXT_STARTS)
def test_headline_starting_with_a_markdown_marker_stays_plain_text(text: str) -> None:
    markdown = render_markdown(edition_of([verified_ranked(headline=text)]))
    [heading] = headline_lines(markdown)
    title = heading.removeprefix("### ")

    assert not BLOCK_MARKER.match(title), heading
    assert title.replace("\\", "") == text


def test_url_with_angle_brackets_stays_one_valid_link() -> None:
    url = "https://example.com/a<b>c"
    markdown = render_markdown(edition_of([verified_ranked(source_urls=[url])]))
    [sources] = [line for line in markdown.splitlines() if line.startswith("Sources:")]

    # One <...> link whose target has no raw "<" or ">" left to end it early.
    assert re.fullmatch(r"Sources: \[example\.com\]\(<[^<>]+>\)", sources), sources
    assert "https://example.com/a%3Cb%3Ec" in sources


@pytest.mark.parametrize(("count", "words"), [(0, "0 stories"), (1, "1 story"), (2, "2 stories")])
def test_header_says_story_or_stories(count: int, words: str) -> None:
    ranked = [verified_ranked(f"f{n}") for n in range(count)]
    lines = render_markdown(edition_of(ranked)).splitlines()
    assert any(line.startswith(f"{words}: ") for line in lines), lines


def test_flagged_count_helper_is_inlined() -> None:
    # It had one caller; review_count_text counts the flagged cards itself.
    assert not hasattr(digest, "flagged_count")


def test_digest_and_seeded_eval_share_one_reasons_helper(monkeypatch: pytest.MonkeyPatch) -> None:
    """Digest and seeded_eval list "Layer 1 then Layer 2" reasons via ItemChecks.all_reasons()."""
    checks = make_checks([CODE_REASON], [LLM_REASON])
    assert checks.all_reasons() == [CODE_REASON, LLM_REASON]
    assert ItemChecks().all_reasons() == []

    monkeypatch.setattr(ItemChecks, "all_reasons", lambda self: ["from the shared helper"])
    assert to_edition_item(flagged_ranked()).review_reasons == ["from the shared helper"]


@pytest.mark.parametrize("start", ["```python", "~~~", "***", "<div>"])
def test_summary_starting_with_a_fence_rule_or_html_stays_plain_text(start: str) -> None:
    line = one_line(f"{start} Acme raises $5M")
    assert line.startswith("\\")
    assert line.replace("\\", "", 1) == f"{start} Acme raises $5M"
