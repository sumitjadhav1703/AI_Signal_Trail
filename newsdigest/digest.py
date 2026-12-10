"""
WHAT: Turn the ranked items of one run into an Edition and render it as markdown and JSON.
INPUT:  PipelineResult (stats + ranked items) — from pipeline.py via publish.py
OUTPUT: Edition, edition.md text, edition.json text — written by publish.py, stored by storage.py
WHY:    pure and deterministic (the caller passes the time), so the same run always gives
        the same files; status comes only from needs_review, so a flag can never be lost.
"""

from datetime import datetime
from urllib.parse import urlsplit

from newsdigest.models import (
    Edition,
    EditionItem,
    EditionKey,
    EditionSections,
    Mode,
    PipelineResult,
    RankedItem,
    RunStats,
)
from newsdigest.stats import format_cost, total_usage

SECTION_KEYS: dict[str, EditionKey] = {
    "fundraising": "fundraising",
    "talent_move": "talent_moves",
    "hiring": "hiring",
    "spotlight": "spotlight",
}

# Key facts shown under each card, per section: EditionItem field -> bullet label.
KEY_FACT_LABELS: dict[EditionKey, dict[str, str]] = {
    "fundraising": {
        "company": "Company",
        "round": "Round",
        "amount": "Amount",
        "investors": "Investors",
    },
    "talent_moves": {
        "person": "Person",
        "company": "Company",
        "previous_role": "Previous role",
        "new_role": "New role",
    },
    "hiring": {
        "company": "Company",
        "stage": "Stage",
        "notable_roles": "Roles",
        "apply_url": "Apply",
    },
    "spotlight": {
        "company": "Company",
        "stage": "Stage",
        "what_they_do": "What they do",
        "why_it_matters": "Why it matters",
    },
}

FLAG_MARK = "⚠ needs review"
EMPTY_SECTION = "_No items in this edition._"
OFFLINE_BANNER = "> OFFLINE / FAKE LLM — replayed fixtures, not a live run."


def review_reasons(ranked: RankedItem) -> list[str]:
    """Layer 1 reasons then Layer 2 reasons, only for flagged items (a note alone is no flag)."""
    item = ranked.item
    if not item.needs_review:
        return []
    reasons: list[str] = []
    if item.checks.code is not None:
        reasons.extend(item.checks.code.reasons)
    if item.checks.llm is not None:
        reasons.extend(item.checks.llm.reasons)
    return reasons


def to_edition_item(ranked: RankedItem) -> EditionItem:
    item = ranked.item
    # DATA: RankedItem (item + score + cluster facts) -> flat EditionItem card
    return EditionItem(
        id=item.cluster_id,
        section=SECTION_KEYS[item.section],
        status="needs_review" if item.needs_review else "verified",
        headline=item.headline,
        summary=item.summary,
        published_at=ranked.published_at,
        source_names=ranked.source_names,
        source_urls=item.source_urls,
        company=item.company,
        round=item.round,
        amount=item.amount,
        investors=item.investors,
        person=item.person,
        previous_role=item.previous_role,
        new_role=item.new_role,
        stage=item.stage,
        notable_roles=item.notable_roles,
        apply_url=item.apply_or_source_url,
        what_they_do=item.what_they_do,
        why_it_matters=item.why_it_matters,
        evidence_quote=item.evidence_quote,
        confidence=item.confidence,
        grounding_score=item.grounding_score,
        review_reasons=review_reasons(ranked),
        checks=item.checks,
    )


def cards_in(cards: list[EditionItem], key: EditionKey) -> list[EditionItem]:
    """Cards of one section; the list comprehension keeps their rank order."""
    return [card for card in cards if card.section == key]


def build_edition(result: PipelineResult, generated_at: datetime, mode: Mode) -> Edition:
    cards = [to_edition_item(ranked) for ranked in result.ranked]
    # DATA: one ranked list -> four section lists
    sections = EditionSections(
        fundraising=cards_in(cards, "fundraising"),
        talent_moves=cards_in(cards, "talent_moves"),
        hiring=cards_in(cards, "hiring"),
        spotlight=cards_in(cards, "spotlight"),
    )
    return Edition(
        edition_id=f"{generated_at:%Y%m%dT%H%M%SZ}-{mode}",
        generated_at=generated_at,
        mode=mode,
        sections=sections,
        run_stats=result.stats,
    )


def render_markdown(edition: Edition) -> str:
    sections = edition.sections
    parts = [
        render_header(edition),
        render_section("Fundraising", sections.fundraising),
        render_section("Talent moves", sections.talent_moves),
        render_section("Hiring", sections.hiring),
        render_section("Spotlight", sections.spotlight),
        render_footer(edition.run_stats),
    ]
    return "\n\n".join(parts) + "\n"


def render_header(edition: Edition) -> str:
    sections = edition.sections
    all_cards = sections.fundraising + sections.talent_moves + sections.hiring + sections.spotlight
    flagged = sum(card.status == "needs_review" for card in all_cards)
    lines = [f"# Startup News Digest — {edition.generated_at:%Y-%m-%d}"]
    if edition.mode == "offline":
        lines.append(OFFLINE_BANNER)
    lines.append(
        f"{len(all_cards)} stories: {len(sections.fundraising)} fundraising, "
        f"{len(sections.talent_moves)} talent moves, {len(sections.hiring)} hiring, "
        f"{len(sections.spotlight)} spotlight. {flagged} need review."
    )
    return "\n\n".join(lines)


def render_section(title: str, cards: list[EditionItem]) -> str:
    if not cards:
        return f"## {title}\n\n{EMPTY_SECTION}"
    return f"## {title}\n\n" + "\n\n".join(render_item(card) for card in cards)


def render_item(card: EditionItem) -> str:
    flagged = card.status == "needs_review"
    heading = f"### {card.headline} {FLAG_MARK}" if flagged else f"### {card.headline}"
    blocks = [heading, card.summary]
    facts = render_facts(card)
    if facts:
        blocks.append(facts)
    blocks.append(render_sources(card.source_urls))
    if flagged:
        blocks.append(f"_Needs review: {'; '.join(card.review_reasons)}_")
    return "\n\n".join(blocks)


def render_facts(card: EditionItem) -> str:
    """'- Label: value' bullets for this section's facts; None and empty lists are skipped."""
    labels = KEY_FACT_LABELS[card.section]
    # DATA: EditionItem -> {field: str | list[str] | None} for this section's fact fields
    values = card.model_dump(include=set(labels))
    bullets = []
    for field, label in labels.items():
        value = values[field]
        text = ", ".join(value) if isinstance(value, list) else value
        if text:
            bullets.append(f"- {label}: {text}")
    return "\n".join(bullets)


def render_sources(urls: list[str]) -> str:
    links = [f"[{urlsplit(url).netloc.removeprefix('www.')}]({url})" for url in urls]
    return "Sources: " + ", ".join(links)


def render_footer(stats: RunStats) -> str:
    usage = total_usage(stats)
    return (
        "---\n\n"
        f"Run stats: fetched {sum(stats.articles_fetched.values())}, "
        f"merged {stats.duplicates_merged}, published {stats.items_published}, "
        f"LLM calls {sum(stats.llm_calls.values())}, "
        f"tokens in/out {usage.input_tokens} / {usage.output_tokens}, "
        f"est. cost USD {format_cost(stats.estimated_cost_usd)}\n\n"
        f"Models: extractor {stats.extractor_model}, verifier {stats.verifier_model}"
    )


def edition_to_json(edition: Edition) -> str:
    return edition.model_dump_json(indent=2)
