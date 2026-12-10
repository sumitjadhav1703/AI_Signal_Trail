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
from newsdigest.dedup import AMOUNT, money_amounts
from newsdigest.extract import extract_all
from newsdigest.fake_llm import offline_llm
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
from newsdigest.verify_llm import verify_item

Corruption = Callable[[Card, list[Card]], Card | None]

# Plausible but made-up values: the first one absent from a card's sources is used, so the
# corrupted fact is really unsourced. A few spares cover a story that happens to name one.
FAKE_INVESTORS = ["Northwind Capital", "Bluepeak Ventures", "Harborline Partners"]
FAKE_ROUNDS = ["Series D", "Series E", "Pre-Seed"]
FAKE_ROLES = ["Head of Quantum Security", "Staff Compiler Engineer", "Chief Robotics Officer"]
AMOUNT_FACTOR = 3  # big enough that no rounding makes it look like the real amount
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
# "done" wording -> "planned" wording: the facts stay, only their meaning changes.
# Applied in this order, longest phrase first, so "has raised" is not cut to "has seeks".
# No output may match a later pattern: "to raise" is skipped by the bare "raise" rule.
DONE_TO_PLANNED = [
    (r"(?:has|have)\s+(?:now\s+|just\s+)?(?:raised|secured)", "is seeking to raise"),
    (r"(?:has|have)\s+(?:now\s+|just\s+)?(?:closed|completed)", "plans to complete"),
    (r"(?:was|were)\s+led\s+by", "is expected to be led by"),
    (r"announced\s+(a|the|its)", r"announced plans for \1"),
    (r"led\s+the", "plans to lead the"),
    (r"completed|completes", "plans to complete"),
    (r"participated", "plan to join"),
    (r"invested", "plans to invest"),
    (r"raises|secures|lands|closes", "seeks"),
    (r"(?<!to )raise", "seek"),  # titles say "Acme Raise $5M"; "plans to raise" is planned
    (r"raised|secured|closed|landed", "is seeking"),
]
# Checked AFTER the rewrite, written apart from the map: any done wording the map missed
# would hand the verifier the answer, so such a case is skipped, not counted.
LEAK = re.compile(
    r"\b(?:"
    r"(?:has|have)\s+(?:now\s+|just\s+)?(?:raised|secured|closed|completed)"
    r"|raised|raises|secured|secures|(?<!to )raise"
    r"|closed\s+(?:a|its|the)"
    r"|completed|completes|lands|landed"
    r"|announced\s+(?:a|the|its)"
    r"|(?:was|were)\s+led\s+by|led\s+the"
    r"|participated|invested"
    r")\b",
    re.IGNORECASE,
)


def correct_cards() -> list[Card]:
    """Offline run up to Layer 1; the relevant items it did not flag are the correct cards."""
    # No verifier here: a verifier false flag must show up as a false flag, not drop the card.
    stats = RunStats()
    ingested = ingest(config.SOURCES, fixture_get_text, config.OFFLINE_FETCHED_AT)
    clusters = dedup_articles(ingested.articles, stats)
    clusters_by_id = {cluster.cluster_id: cluster for cluster in clusters}
    extracted = extract_all(clusters, offline_llm(), stats).items
    grounded = ground_all(extracted, clusters_by_id)
    # DATA: list[ExtractedItem] -> list[Card] (item + its cluster)
    return [
        Card(item=item, cluster=clusters_by_id[item.cluster_id])
        for item in grounded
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


def times_factor(match: re.Match[str]) -> str:
    """ "25" -> "75", "3.5" -> "10.5", "1,200" -> "3,600": same decimals and separators."""
    number = match[0]
    value = float(number.replace(",", "")) * AMOUNT_FACTOR
    decimals = len(number.partition(".")[2])
    if "," in number:
        return f"{value:,.{decimals}f}"
    return f"{value:.{decimals}f}"


def wrong_amount(card: Card, cards: list[Card]) -> Card | None:
    """Every number in the amount multiplied: "€3.6M ($4M)" -> "€10.8M ($12M)"."""
    amount = card.item.amount
    if amount is None or NUMBER.search(amount) is None:
        return None
    # Every number: a true converted amount in brackets would leave half the amount right.
    new_amount = NUMBER.sub(times_factor, amount)
    if amount_in_text(new_amount, cluster_text(card.cluster)):
        return None  # the story happens to state this amount: it would not be wrong
    return with_item(card, amount=new_amount)


def misattributed_amount(card: Card, cards: list[Card]) -> Card | None:
    """The amount replaced by ANOTHER amount the sources state (e.g. a rival's round)."""
    amount = card.item.amount
    if amount is None or not money_amounts(amount):
        return None  # no parsable amount: "another" amount cannot be told apart
    for match in AMOUNT.finditer(cluster_text(card.cluster)):
        # DATA: "$40 million" -> {"$40000000"}, compared with the card's own amounts
        if match[0] in card.item.evidence_quote:
            continue  # the card's own sentence: a bracketed conversion of the same round
        if money_amounts(match[0]).isdisjoint(money_amounts(amount)):
            return with_item(card, amount=match[0])
    return None


def swapped_company(card: Card, cards: list[Card]) -> Card | None:
    """The company replaced by the next card's company, also in the headline and summary."""
    old = card.item.company
    if old is None:
        return None
    # Start after this card and wrap around, so each card gets a different stand-in.
    start = cards.index(card) + 1 if card in cards else 0
    rotated = cards[start:] + cards[:start]
    others = [other.item.company for other in rotated if other.item.company is not None]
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
        text, count = re.subn(rf"\b(?:{done})\b", planned, text, flags=re.IGNORECASE)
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
    if any(LEAK.search(f"{article.title}\n{article.clean_text}") for article, _ in changed):
        return None  # done wording the map missed: the verifier would get the answer free
    cluster = card.cluster.model_copy(update={"articles": [article for article, _ in changed]})
    # The extractor would have quoted the changed text, so the quote follows it.
    quote, quote_count = to_planned(card.item.evidence_quote)
    if quote_count == 0:
        return None  # the card's own sentence has no done verb: the card would still be true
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
    "misattributed_amount": misattributed_amount,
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
    stats = RunStats()  # fresh per case: its failure counter is this case's alone
    layer2 = verify_item(unflagged, cluster, verifier, stats)
    return SeededCase(
        kind=kind,
        cluster_id=item.cluster_id,
        headline=item.headline,
        code_flag=layer1.needs_review,
        llm_flag=layer2.needs_review,  # the input was False, so only the verifier set it
        llm_failed=stats.verify_failures > 0,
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
