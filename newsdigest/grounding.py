"""
WHAT: Layer 1 grounding: plain-code checks that every LLM claim comes from the source text.
INPUT:  ExtractedItem from extract.py + its StoryCluster from dedup.py
OUTPUT: ExtractedItem copy with real source URLs, needs_review, grounding_score and checks.code
        (or None when no real source URL is left) — to rank.py
WHY:    the LLM can invent URLs, amounts, names and quotes; a deterministic substring check
        catches that without trusting a second model. Flagged items are demoted, not dropped.
"""

import logging

from newsdigest import config
from newsdigest.dedup import money_amounts
from newsdigest.models import CodeCheck, ExtractedItem, StoryCluster
from newsdigest.urls import normalize_url

logger = logging.getLogger(__name__)

# Curly quotes and long dashes from news HTML -> the plain ones an LLM usually writes.
PLAIN_PUNCTUATION = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-"})


def normalize_for_match(text: str) -> str:
    """Lowercase, plain quotes and dashes, single spaces: so only real differences remain."""
    # split() with no argument also splits on newlines, tabs and non-breaking spaces.
    return " ".join(text.lower().translate(PLAIN_PUNCTUATION).split())


def cluster_text(cluster: StoryCluster) -> str:
    """Every title and text of the cluster in one string (used to find money amounts)."""
    # Blank lines between pieces, so the amount pattern never joins two of them.
    return "\n\n".join(f"{article.title}\n\n{article.clean_text}" for article in cluster.articles)


def source_texts(cluster: StoryCluster) -> list[str]:
    """Each title and each text on its own, normalized, so no match can span two of them."""
    # DATA: StoryCluster -> ["normalized title 1", "normalized text 1", "normalized title 2", ...]
    texts: list[str] = []
    for article in cluster.articles:
        texts += [normalize_for_match(article.title), normalize_for_match(article.clean_text)]
    return texts


def phrase_in_sources(phrase: str, cluster: StoryCluster) -> bool:
    needle = normalize_for_match(phrase)
    return any(needle in text for text in source_texts(cluster))


def amount_in_text(amount: str, text: str) -> bool:
    """True if the text states the same amount ("$25M" == "$25 million" == "$25,000,000")."""
    # DATA: "$25M" -> {"$25000000"} (dedup.money_amounts: currency symbol + whole number)
    llm_amounts = money_amounts(amount)
    source_amounts = money_amounts(text)
    if llm_amounts:
        return bool(llm_amounts & source_amounts)
    # No currency symbol from the LLM ("25 million"): add one so the same parser reads it,
    # then compare only the numbers (drop the 1-character symbol on both sides).
    llm_numbers = {value[1:] for value in money_amounts("$" + amount.strip())}
    source_numbers = {value[1:] for value in source_amounts}
    return bool(llm_numbers & source_numbers)


def cluster_url_or_none(url: str | None, cluster: StoryCluster) -> str | None:
    """The URL normalized if it is one of the cluster's URLs; None if invented, empty or broken."""
    if not url:
        return None
    try:
        normalized = normalize_url(url)
    except ValueError:  # urlsplit rejects some strings, e.g. "http://[broken"
        return None
    return normalized if normalized in cluster.source_urls() else None


def real_source_urls(llm_urls: list[str], cluster: StoryCluster) -> list[str]:
    """LLM source URLs that are cluster URLs: normalized, each once, in first-seen order."""
    # DATA: ["https://a.com/x/?utm_source=t", "https://invented.com"] -> ["https://a.com/x"]
    found = [cluster_url_or_none(url, cluster) for url in llm_urls]
    return list(dict.fromkeys(url for url in found if url is not None))


def invented_urls(llm_urls: list[str], cluster: StoryCluster) -> list[str]:
    return [url for url in llm_urls if cluster_url_or_none(url, cluster) is None]


def quote_found(quote: str, cluster: StoryCluster) -> bool:
    """The evidence quote is long enough and sits inside one title or text of the cluster."""
    if len(normalize_for_match(quote)) < config.MIN_QUOTE_CHARS:
        return False
    return phrase_in_sources(quote, cluster)


def facts_to_check(item: ExtractedItem) -> list[str]:
    """The item's key facts as "field: value" labels; facts the LLM left None are skipped."""
    named = {
        "company": item.company,
        "person": item.person,
        "round": item.round,
        "amount": item.amount,
    }
    # DATA: ExtractedItem -> ["company: Acme", "amount: $20M", "investor: Foo Ventures", ...]
    facts = [f"{field}: {value}" for field, value in named.items() if value is not None]
    facts += [f"investor: {investor}" for investor in item.investors]
    return facts


def fact_found(fact: str, cluster: StoryCluster) -> bool:
    field, value = fact.split(": ", 1)
    if field == "amount":
        return amount_in_text(value, cluster_text(cluster))
    return phrase_in_sources(value, cluster)


def grounding_score(facts_checked: list[str], facts_missing: list[str]) -> float | None:
    """Share of checked facts found in the sources; None when there was nothing to check."""
    if not facts_checked:
        return None
    return (len(facts_checked) - len(facts_missing)) / len(facts_checked)


def missing_required_fields(item: ExtractedItem) -> list[str]:
    required = config.REQUIRED_FIELDS.get(item.section, ())
    return [field for field in required if getattr(item, field) is None]


def review_reasons(check: CodeCheck, confidence: float) -> list[str]:
    """Why the item needs review; an empty list means it passed every check."""
    reasons: list[str] = []
    if not check.evidence_found:
        reasons.append("evidence quote not found word for word in any one source")
    if check.grounding_score is None:
        reasons.append("no key facts to check")
    elif check.grounding_score < config.GROUNDING_MIN_SCORE:
        reasons.append(f"facts not found in the sources: {', '.join(check.facts_missing)}")
    if confidence < config.MIN_CONFIDENCE:
        reasons.append(f"low LLM confidence: {confidence} < {config.MIN_CONFIDENCE}")
    if check.missing_required:
        reasons.append(f"missing required fields: {', '.join(check.missing_required)}")
    return reasons


def code_check(item: ExtractedItem, cluster: StoryCluster) -> CodeCheck:
    """Run the quote, fact and required-field checks and collect the reasons to review."""
    facts_checked = facts_to_check(item)
    facts_missing = [fact for fact in facts_checked if not fact_found(fact, cluster)]
    check = CodeCheck(
        urls_removed=invented_urls(item.source_urls, cluster),
        evidence_found=quote_found(item.evidence_quote, cluster),
        facts_checked=facts_checked,
        facts_missing=facts_missing,
        missing_required=missing_required_fields(item),
        grounding_score=grounding_score(facts_checked, facts_missing),
        reasons=[],
    )
    check.reasons = review_reasons(check, item.confidence)
    return check


def ground_item(item: ExtractedItem, cluster: StoryCluster) -> ExtractedItem | None:
    """A checked copy of the item (the input is never changed), or None if no real URL is left."""
    if item.section == "irrelevant":
        return item  # rank drops it, so checking it would be wasted work
    source_urls = real_source_urls(item.source_urls, cluster)
    if not source_urls:
        logger.info("cluster %s dropped: every source URL was invented", item.cluster_id)
        return None
    check = code_check(item, cluster)
    # Decided before the apply-URL note below: a repaired apply URL does not flag the item.
    needs_review = bool(check.reasons)
    apply_url = item.apply_or_source_url
    if item.section == "hiring":
        apply_url = cluster_url_or_none(item.apply_or_source_url, cluster)
        if apply_url is None:
            apply_url = cluster.primary_article().normalized_url
            check.reasons.append(
                f"apply URL {item.apply_or_source_url!r} is not a source URL: "
                "replaced by the primary article URL"
            )
    # DATA: ExtractedItem -> ExtractedItem copy (real URLs, needs_review, score, checks.code)
    return item.model_copy(
        update={
            "source_urls": source_urls,
            "apply_or_source_url": apply_url,
            "needs_review": needs_review,
            "grounding_score": check.grounding_score,
            "checks": item.checks.model_copy(update={"code": check}),
        }
    )


def ground_all(
    items: list[ExtractedItem], clusters_by_id: dict[str, StoryCluster]
) -> list[ExtractedItem]:
    """Ground every item, keeping order; items left without a real source URL are dropped."""
    grounded = [ground_item(item, clusters_by_id[item.cluster_id]) for item in items]
    return [item for item in grounded if item is not None]
