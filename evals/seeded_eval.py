"""
WHAT: Seed known errors into correct cards and measure which grounding layer catches them.
INPUT:  the offline run's correct cards (fixtures + recorded LLM answers) and a verifier
        StructuredLLM (MetaLLM live, FakeLLM offline)
OUTPUT: SeededReport (one case per card and corruption, one summary per kind) — to run.py
WHY:    "the checks work" needs a number: each corruption is a known hallucination, so a
        missed flag is a measured miss. Both layers run on every case, independently.
"""

import re
from collections.abc import Callable

from evals.models import Card, KindSummary, SeededCase, SeededReport
from newsdigest import config
from newsdigest.connectors.base import fixture_get_text
from newsdigest.extract import extract_all
from newsdigest.fake_llm import offline_llm, offline_verifier_llm
from newsdigest.grounding import (
    amount_in_text,
    cluster_text,
    ground_all,
    ground_item,
    words_in_sources,
)
from newsdigest.llm import StructuredLLM
from newsdigest.models import Article, ExtractedItem, ItemChecks, RunStats, StoryCluster
from newsdigest.pipeline import dedup_articles, ingest
from newsdigest.verify_llm import verify_all, verify_item

Corruption = Callable[[Card, list[Card]], Card | None]

# Plausible but made-up values: the first one absent from a card's sources is used, so the
# corrupted fact is really unsourced. A few spares cover a story that happens to name one.
FAKE_INVESTORS = ["Northwind Capital", "Bluepeak Ventures", "Harborline Partners"]
FAKE_ROUNDS = ["Series D", "Series E", "Pre-Seed"]
FAKE_ROLES = ["Head of Quantum Security", "Staff Compiler Engineer", "Chief Robotics Officer"]
AMOUNT_FACTOR = 3  # big enough that no rounding makes it look like the real amount
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
# "done" wording -> "planned" wording: the facts stay, only their meaning changes.
DONE_TO_PLANNED = [
    ("has raised", "is seeking to raise"),
    ("raises", "seeks"),
    ("secures", "seeks"),
    ("closed", "is raising"),
]
VERIFIER_FAILED = "verifier failed"  # start of LLMCheck.skipped_reason set by verify_item


def correct_cards() -> list[Card]:
    """Offline run up to verify; the relevant items nobody flagged are the correct cards."""
    stats = RunStats()
    ingested = ingest(config.SOURCES, fixture_get_text, config.OFFLINE_FETCHED_AT)
    clusters = dedup_articles(ingested.articles, stats)
    clusters_by_id = {cluster.cluster_id: cluster for cluster in clusters}
    extracted = extract_all(clusters, offline_llm(), stats).items
    grounded = ground_all(extracted, clusters_by_id)
    verified = verify_all(grounded, clusters_by_id, offline_verifier_llm(), stats)
    # DATA: list[ExtractedItem] -> list[Card] (item + its cluster)
    return [
        Card(item=item, cluster=clusters_by_id[item.cluster_id])
        for item in verified
        if item.section != "irrelevant" and not item.needs_review
    ]


def with_item(card: Card, **changes: object) -> Card:
    """A copy of the card with some item fields changed; the input card is never changed."""
    return Card(item=card.item.model_copy(update=changes), cluster=card.cluster)


def first_unsourced(candidates: list[str], cluster: StoryCluster, taken: list[str]) -> str | None:
    """The first candidate that no source mentions and the card does not already hold."""
    taken_lower = [value.lower() for value in taken]
    for candidate in candidates:
        if candidate.lower() not in taken_lower and not words_in_sources(candidate, cluster):
            return candidate
    return None


def times_factor(number: str) -> str:
    """ "25" -> "75", "3.5" -> "10.5", "1,200" -> "3,600": same decimals and separators."""
    value = float(number.replace(",", "")) * AMOUNT_FACTOR
    decimals = len(number.partition(".")[2])
    if "," in number:
        return f"{value:,.{decimals}f}"
    return f"{value:.{decimals}f}"


def wrong_amount(card: Card, cards: list[Card]) -> Card | None:
    """The amount with its first number multiplied: "$25 million" -> "$75 million"."""
    amount = card.item.amount
    match = NUMBER.search(amount) if amount else None
    if amount is None or match is None:
        return None
    new_amount = amount[: match.start()] + times_factor(match[0]) + amount[match.end() :]
    if amount_in_text(new_amount, cluster_text(card.cluster)):
        return None  # the story happens to state this amount: it would not be wrong
    return with_item(card, amount=new_amount)


def swapped_company(card: Card, cards: list[Card]) -> Card | None:
    """The company replaced by another card's company, also in the headline and summary."""
    old = card.item.company
    if old is None:
        return None
    others = [other.item.company for other in cards if other.item.company is not None]
    new = first_unsourced(others, card.cluster, [old])
    if new is None:
        return None
    return with_item(
        card,
        company=new,
        headline=card.item.headline.replace(old, new),
        summary=card.item.summary.replace(old, new),
    )


def invented_investor(card: Card, cards: list[Card]) -> Card | None:
    """One made-up investor added to a fundraising card."""
    if card.item.section != "fundraising":
        return None
    investor = first_unsourced(FAKE_INVESTORS, card.cluster, card.item.investors)
    if investor is None:
        return None
    return with_item(card, investors=[*card.item.investors, investor])


def wrong_round(card: Card, cards: list[Card]) -> Card | None:
    """The round replaced by another round name the sources never mention."""
    if card.item.round is None:
        return None
    new_round = first_unsourced(FAKE_ROUNDS, card.cluster, [card.item.round])
    if new_round is None:
        return None
    return with_item(card, round=new_round)


def to_planned(text: str) -> tuple[str, int]:
    """The text with "done" verbs made "planned", and how many were replaced."""
    total = 0
    for done, planned in DONE_TO_PLANNED:
        # Whole words only, any case: "Raises" in a title, not "fundraises".
        text, count = re.subn(rf"\b{done}\b", planned, text, flags=re.IGNORECASE)
        total += count
    return text, total


def planned_article(article: Article) -> tuple[Article, int]:
    title, title_count = to_planned(article.title)
    text, text_count = to_planned(article.clean_text)
    changed = article.model_copy(update={"title": title, "clean_text": text})
    return changed, title_count + text_count


def seeking(card: Card, cards: list[Card]) -> Card | None:
    """The SOURCES say the money is only sought; the card still says it was raised."""
    # DATA: list[Article] -> list[(changed Article, replacements)]
    changed = [planned_article(article) for article in card.cluster.articles]
    if sum(count for _, count in changed) == 0:
        return None
    cluster = card.cluster.model_copy(update={"articles": [article for article, _ in changed]})
    # The extractor would have quoted the changed text, so the quote follows it.
    quote, _ = to_planned(card.item.evidence_quote)
    return Card(item=card.item.model_copy(update={"evidence_quote": quote}), cluster=cluster)


def invented_role(card: Card, cards: list[Card]) -> Card | None:
    """One made-up role added to a hiring card."""
    if card.item.section != "hiring":
        return None
    role = first_unsourced(FAKE_ROLES, card.cluster, card.item.notable_roles)
    if role is None:
        return None
    return with_item(card, notable_roles=[*card.item.notable_roles, role])


CORRUPTIONS: dict[str, Corruption] = {
    "wrong_amount": wrong_amount,
    "swapped_company": swapped_company,
    "invented_investor": invented_investor,
    "wrong_round": wrong_round,
    "seeking": seeking,
    "invented_role": invented_role,
}


def all_reasons(item: ExtractedItem) -> list[str]:
    """Layer 1 reasons, then Layer 2 reasons."""
    reasons = list(item.checks.code.reasons) if item.checks.code else []
    if item.checks.llm is not None:
        reasons += item.checks.llm.reasons
    return reasons


def measure_case(
    kind: str, item: ExtractedItem, cluster: StoryCluster, verifier: StructuredLLM
) -> SeededCase:
    """Run Layer 1 and Layer 2 on the item, each on its own, and record who flagged it."""
    # Ground the item as extracted: stale flags or checks must not decide the result.
    as_extracted = item.model_copy(
        update={"needs_review": False, "grounding_score": None, "checks": ItemChecks()}
    )
    layer1 = ground_item(as_extracted, cluster)
    if layer1 is None:
        raise ValueError(f"{kind} case of {item.cluster_id} has no real source URL")
    # needs_review forced False: a Layer 1 flag would make the verifier skip the item.
    unflagged = layer1.model_copy(update={"needs_review": False})
    layer2 = verify_item(unflagged, cluster, verifier, RunStats())  # fresh stats per case
    skipped = layer2.checks.llm.skipped_reason if layer2.checks.llm else None
    return SeededCase(
        kind=kind,
        cluster_id=item.cluster_id,
        headline=item.headline,
        code_flag=layer1.needs_review,
        llm_flag=layer2.needs_review,  # the input was False, so only the verifier set it
        llm_failed=skipped is not None and skipped.startswith(VERIFIER_FAILED),
        reasons=all_reasons(layer2),
    )


def summarize(kind: str, cases: list[SeededCase]) -> KindSummary:
    mine = [case for case in cases if case.kind == kind]
    return KindSummary(
        kind=kind,
        n=len(mine),
        code_caught=sum(case.code_flag for case in mine),
        llm_caught=sum(case.llm_flag for case in mine),
        either_caught=sum(case.code_flag or case.llm_flag for case in mine),
        llm_failed=sum(case.llm_failed for case in mine),
    )


def run_seeded(verifier: StructuredLLM) -> SeededReport:
    """Every correct card, plus every corruption that applies to it, measured."""
    cards = correct_cards()
    cases: list[SeededCase] = []
    for card in cards:
        cases.append(measure_case("correct", card.item, card.cluster, verifier))
        for kind, corrupt in CORRUPTIONS.items():
            bad = corrupt(card, cards)
            if bad is not None:
                cases.append(measure_case(kind, bad.item, bad.cluster, verifier))
    summaries = [summarize(kind, cases) for kind in ["correct", *CORRUPTIONS]]
    return SeededReport(cases=cases, summaries=summaries)
