"""
WHAT: Layer 1 grounding: plain-code checks that every LLM claim comes from the source text.
INPUT:  ExtractedItem from extract.py + its StoryCluster from dedup.py
OUTPUT: ExtractedItem copy with real source URLs, needs_review, grounding_score and checks.code
        (or None when no real source URL is left) — to rank.py
WHY:    the LLM can invent URLs, amounts, names, roles and quotes; deterministic string checks
        catch that without trusting a second model. Flagged items are demoted, not dropped.
"""

import logging
import re
import unicodedata

from newsdigest import config
from newsdigest.dedup import AMOUNT, money_amounts
from newsdigest.models import CodeCheck, ExtractedItem, Fact, StoryCluster
from newsdigest.urls import normalize_url

logger = logging.getLogger(__name__)

# Curly quotes, other-language quotes and Unicode dashes from news HTML -> the plain ones an
# LLM usually writes. Soft hyphens and zero-width spaces are invisible, so they are dropped.
PLAIN_PUNCTUATION = str.maketrans(
    {
        "“": '"',
        "”": '"',
        "„": '"',
        "«": '"',
        "»": '"',
        "‘": "'",
        "’": "'",
        "–": "-",
        "—": "-",
        "\u2010": "-",  # hyphen
        "\u2011": "-",  # non-breaking hyphen
        "\u00ad": None,  # soft hyphen
        "\u200b": None,  # zero-width space
    }
)

# A currency sign followed by a number: every money mention, readable or not.
CURRENCY_BEFORE_NUMBER = re.compile(r"[$€£](?=\s?\d)")


def normalize_for_match(text: str) -> str:
    """Lowercase, plain quotes and dashes, single spaces: so only real differences remain."""
    # NFC: "u" + combining dots (one HTML source) and "ü" (another) become the same character.
    composed = unicodedata.normalize("NFC", text)
    # split() with no argument also splits on newlines, tabs and non-breaking spaces.
    return " ".join(composed.lower().translate(PLAIN_PUNCTUATION).split())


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


def words_in_text(value: str, text: str) -> bool:
    """The value appears as whole words in the text ("Ann" is not in "announced")."""
    needle = normalize_for_match(value)
    if len(needle) < config.MIN_FACT_CHARS:
        return False
    # (?<!\w) and (?!\w): no letter or digit right before or after the value.
    # Unlike \b, this also works when the value starts or ends with "(" or ".".
    pattern = re.compile(rf"(?<!\w){re.escape(needle)}(?!\w)")
    return pattern.search(normalize_for_match(text)) is not None


def words_in_sources(value: str, cluster: StoryCluster) -> bool:
    """The value appears as whole words in one title or text of the cluster."""
    return any(words_in_text(value, text) for text in source_texts(cluster))


def amount_in_text(amount: str, text: str) -> bool:
    """True if the text states every amount the LLM wrote ("$25M" == "$25 million")."""
    # DATA: "$25M" -> {"$25000000"} (dedup.money_amounts: currency symbol + whole number)
    llm_amounts = money_amounts(amount)
    # No currency symbol ("25 million") gives no amounts: the currency cannot be checked.
    # Every amount must be in the text, so an invented conversion "(€80M)" is caught.
    return bool(llm_amounts) and llm_amounts <= money_amounts(text)


def claim_in_text(claim: str, text: str) -> bool:
    """The text states the value of a Layer 1 claim ("amount: $25M", "company: Acme")."""
    # Claims are Fact labels "field: value" (models.Fact.label), so the value follows ": ".
    field, _, value = claim.partition(": ")
    if field == "amount":
        return amount_in_text(value, text)
    return words_in_text(value, text)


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


def facts_to_check(item: ExtractedItem) -> list[Fact]:
    """The item's key facts, one per list item; facts the LLM left None are skipped."""
    named = {
        "company": item.company,
        "person": item.person,
        "round": item.round,
        "amount": item.amount,
        "previous_role": item.previous_role,
        "new_role": item.new_role,
        "stage": item.stage,
    }
    # DATA: ExtractedItem -> [Fact(field="company", value="Acme"), Fact("investor", ...), ...]
    facts = [Fact(field=field, value=value) for field, value in named.items() if value is not None]
    facts += [Fact(field="investor", value=investor) for investor in item.investors]
    facts += [Fact(field="notable_role", value=role) for role in item.notable_roles]
    return facts


def fact_found(fact: Fact, cluster: StoryCluster) -> bool:
    if fact.field == "amount":
        return amount_in_text(fact.value, cluster_text(cluster))
    return words_in_sources(fact.value, cluster)


def invented_text_amounts(item: ExtractedItem, cluster: StoryCluster) -> list[str]:
    """Money amounts written in the headline or summary that no source states."""
    source_amounts = money_amounts(cluster_text(cluster))
    text = f"{item.headline}\n\n{item.summary}"
    written = list(AMOUNT.finditer(text))
    # DATA: "Acme raised $20M, now valued at $99M" -> ["$99M"] (as written, for the reason)
    invented = [match[0] for match in written if not money_amounts(match[0]) <= source_amounts]
    # Fail closed: a currency sign AMOUNT could not read ("A$900M", "$300–400 million") is
    # unverified, so it counts as invented. DATA: -> its word as written, e.g. "A$900M".
    read = {match.start(1) for match in written}
    invented += [
        text[sign.start() :].split()[0]
        for sign in CURRENCY_BEFORE_NUMBER.finditer(text)
        if sign.start() not in read
    ]
    return list(dict.fromkeys(invented))  # each once: headline and summary often repeat it


def grounding_score(facts_checked: list[str], facts_missing: list[str]) -> float | None:
    """Share of checked facts found in the sources; None when there was nothing to check."""
    if not facts_checked:
        return None
    return (len(facts_checked) - len(facts_missing)) / len(facts_checked)


def missing_required_fields(item: ExtractedItem) -> list[str]:
    required = config.REQUIRED_FIELDS.get(item.section, ())
    return [field for field in required if getattr(item, field) is None]


def review_reasons(check: CodeCheck, confidence: float, invented_amounts: list[str]) -> list[str]:
    """Why the item needs review; an empty list means it passed every check."""
    reasons: list[str] = []
    if not check.evidence_found:
        reasons.append("evidence quote not found word for word in any one source")
    if check.grounding_score is None:
        reasons.append("no key facts to check")
    elif check.grounding_score < config.GROUNDING_MIN_SCORE:
        reasons.append(f"facts not found in the sources: {', '.join(check.facts_missing)}")
    if invented_amounts:
        amounts = ", ".join(invented_amounts)
        reasons.append(f"amounts in headline/summary not in the sources: {amounts}")
    if confidence < config.MIN_CONFIDENCE:
        reasons.append(f"low LLM confidence: {confidence} < {config.MIN_CONFIDENCE}")
    if check.missing_required:
        reasons.append(f"missing required fields: {', '.join(check.missing_required)}")
    return reasons


def code_check(item: ExtractedItem, cluster: StoryCluster) -> CodeCheck:
    """Run the quote, fact and required-field checks and collect the reasons to review."""
    facts = facts_to_check(item)
    # DATA: list[Fact] -> list[str] labels ("company: Acme"), the form stored in CodeCheck
    facts_checked = [fact.label for fact in facts]
    facts_missing = [fact.label for fact in facts if not fact_found(fact, cluster)]
    check = CodeCheck(
        urls_removed=invented_urls(item.source_urls, cluster),
        evidence_found=quote_found(item.evidence_quote, cluster),
        facts_checked=facts_checked,
        facts_missing=facts_missing,
        missing_required=missing_required_fields(item),
        grounding_score=grounding_score(facts_checked, facts_missing),
        reasons=[],
    )
    check.reasons = review_reasons(check, item.confidence, invented_text_amounts(item, cluster))
    return check


def checked_apply_url(item: ExtractedItem, cluster: StoryCluster, check: CodeCheck) -> str | None:
    """Hiring: the apply URL if it is a source URL, else the primary article URL (noted).

    Other sections: None. An apply link means nothing there and could be invented or unsafe.
    """
    if item.section != "hiring":
        return None
    apply_url = cluster_url_or_none(item.apply_or_source_url, cluster)
    if apply_url is not None:
        return apply_url
    # A None apply URL was not invented: replace it without a note.
    if item.apply_or_source_url is not None:
        check.reasons.append(
            f"apply URL {item.apply_or_source_url!r} is not a source URL: "
            "replaced by the primary article URL"
        )
    return cluster.primary_article().normalized_url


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
    apply_url = checked_apply_url(item, cluster, check)
    # DATA: ExtractedItem -> ExtractedItem copy (real URLs, needs_review, score, checks.code)
    return item.model_copy(
        update={
            # Every real outlet of the story, so a merged card links all its sources; the LLM's
            # own list only served to catch invented URLs above.
            "source_urls": cluster.source_urls(),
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
