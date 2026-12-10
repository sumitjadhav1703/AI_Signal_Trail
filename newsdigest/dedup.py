"""
WHAT: Merge articles that report the same story into StoryClusters.
INPUT:  list[Article] — cleaned articles from cleaning.py (via pipeline.py)
OUTPUT: DedupResult — clusters handed to extraction, plus merge counts for run stats
WHY:    stage 1 merges exact (normalized) URL copies; stage 2 scores pairs from different
        sources inside a time window (title overlap + one TF-IDF fit per run + shared
        names/amounts/title subject) and groups them complete-link, so A~B~C never chains.
"""

import hashlib
import logging
import re
from datetime import timedelta
from itertools import combinations

from rapidfuzz import fuzz, utils
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from newsdigest import config
from newsdigest.models import Article, DedupResult, StoryCluster

logger = logging.getLogger(__name__)

# Two or more capitalized words in a row: "Acme Robotics", "Foo Ventures".
# Single words are skipped: too often a sentence start or a generic term ("The", "AI", "CEO").
NAME_RUN = re.compile(r"\b[A-Z]\w*(?:\s+[A-Z]\w*)+")
# A money amount: "$25M", "$25 million", "€3.5 million", "£1,200,000".
# "US$" is the US dollar; any other letter before the symbol ("A$", "C$", "HK$") is another
# currency, not "$". A range ("$30–40 billion", "$30M–40M") is not an amount: nothing to compare.
AMOUNT = re.compile(
    r"(?<![A-Za-z])(?:US)?([$€£])\s?(\d[\d,]*(?:\.\d+)?)"
    r"(?![\d.,]*\s?[A-Za-z]*\s?[-–]\s?[$€£]?\d)"
    r"\s?(trillion|billion|million|tn|bn|mn|mm|m|b|k)?\b",
    re.IGNORECASE,
)
AMOUNT_UNITS = {
    "k": 1_000,
    "m": 1_000_000,
    "mn": 1_000_000,
    "mm": 1_000_000,  # finance shorthand: "$25MM"
    "million": 1_000_000,
    "b": 1_000_000_000,
    "bn": 1_000_000_000,
    "billion": 1_000_000_000,
    "tn": 1_000_000_000_000,
    "trillion": 1_000_000_000_000,
}
RAPIDFUZZ_MAX_SCORE = 100  # rapidfuzz scores 0..100; pair_score works on 0..1
# One capitalized word of 3+ letters in a title: "Helix", "Kyutai" ("AI" is too short).
TITLE_WORD = re.compile(r"\b[A-Z]\w{2,}")


def text_length_key(article: Article) -> tuple[int, str, str, str]:
    """Sort key: longer text wins; ties go to id, then source, then text, so input order never
    matters (copies of one URL share an id)."""
    return (len(article.clean_text), article.id, article.source_name, article.clean_text)


def merge_exact_urls(articles: list[Article]) -> list[Article]:
    """One article per normalized URL: the copy with the longest text (most to read)."""
    kept: dict[str, Article] = {}
    for article in articles:
        current = kept.get(article.normalized_url)
        if current is None or text_length_key(article) > text_length_key(current):
            kept[article.normalized_url] = article
    return list(kept.values())


def capitalized_names(text: str) -> set[str]:
    return {name.lower() for name in NAME_RUN.findall(text)}


def money_amounts(text: str) -> set[str]:
    amounts = set()
    for currency, number, unit in AMOUNT.findall(text):
        value = float(number.replace(",", "")) * AMOUNT_UNITS.get(unit.lower(), 1)
        # DATA: "$25M" and "$25 million" -> "$25000000"
        amounts.add(f"{currency}{round(value)}")
    return amounts


def shared_entities(a_text: str, b_text: str) -> set[str]:
    """Names and money amounts that appear in both texts (lowercased / normalized)."""
    a_entities = capitalized_names(a_text) | money_amounts(a_text)
    b_entities = capitalized_names(b_text) | money_amounts(b_text)
    return a_entities & b_entities


def title_subjects(title: str) -> set[str]:
    """Capitalized title words that may name the company ("Helix"), lowercased, minus filler."""
    # "X-backed" / "X-based" name a backer or a place, not the company.
    unhyphenated = " ".join(token for token in title.split() if "-" not in token)
    words = {word.lower() for word in TITLE_WORD.findall(unhyphenated)}
    return words - config.DEDUP_TITLE_STOP_WORDS


def dedup_text(article: Article) -> str:
    # ". " so the title's last words and the text's first words never form one fake name.
    return f"{article.title}. {article.clean_text[: config.DEDUP_TEXT_CHARS]}"


def text_cosines(articles: list[Article]) -> list[list[float]]:
    """TF-IDF cosine of every article pair: cosines[i][j] compares articles i and j."""
    texts = [dedup_text(article) for article in articles]
    try:
        # ONE fit over the whole run: a word shared by few articles ("Kyutai") weighs more
        # than one in many ("funding"); stop words ("the", "has") would only add noise.
        vectors = TfidfVectorizer(stop_words="english").fit_transform(texts)
    except ValueError:
        # Empty vocabulary (no real words at all): nothing to compare.
        return [[0.0] * len(articles) for _ in articles]
    # DATA: sparse matrix (one row per article) -> n x n list of floats
    return cosine_similarity(vectors).tolist()


def pair_score(a: Article, b: Article, text_cosine: float) -> float:
    """0..1 score that two articles report the same story; text_cosine comes from text_cosines."""
    # default_process lowercases, so "Raises" and "raises" match.
    title_ratio = fuzz.token_set_ratio(a.title, b.title, processor=utils.default_process)
    title_score = title_ratio / RAPIDFUZZ_MAX_SCORE
    score = config.DEDUP_TITLE_WEIGHT * title_score + config.DEDUP_TEXT_WEIGHT * text_cosine
    # One shared name is weak (same company, other news); several names/amounts mean same event.
    shared_count = len(shared_entities(dedup_text(a), dedup_text(b)))
    score += min(shared_count * config.DEDUP_ENTITY_BOOST, config.DEDUP_MAX_ENTITY_BOOST)
    # Template headlines ("X secures €3.6 million") look alike; the company name tells them apart.
    if title_subjects(a.title) & title_subjects(b.title):
        score += config.DEDUP_SUBJECT_BOOST
    return min(score, 1.0)


def within_time_window(a: Article, b: Article) -> bool:
    return abs(a.published_at - b.published_at) <= timedelta(hours=config.DEDUP_TIME_WINDOW_HOURS)


def similar_pairs(articles: list[Article]) -> set[frozenset[str]]:
    """Id pairs that may be the same story: other source, inside the time window, score high."""
    cosines = text_cosines(articles)
    pairs: set[frozenset[str]] = set()
    for i, j in combinations(range(len(articles)), 2):
        a, b = articles[i], articles[j]
        # One outlet never runs the same story twice; HN job titles all look alike.
        if a.source_name == b.source_name or not within_time_window(a, b):
            continue
        if pair_score(a, b, cosines[i][j]) >= config.DEDUP_THRESHOLD:
            pairs.add(frozenset((a.id, b.id)))  # frozenset: {a, b} == {b, a}
    return pairs


def group_articles(articles: list[Article], pairs: set[frozenset[str]]) -> list[list[Article]]:
    """Complete-link grouping: two groups join only if EVERY cross pair is a similar pair."""
    groups: dict[str, list[Article]] = {article.id: [article] for article in articles}
    group_of: dict[str, str] = {article.id: article.id for article in articles}  # article -> group
    # shortcut: pairs are tried in time order, so the earlier pair wins, not the strongest;
    # sort pairs by score if real data shows wrong splits.
    for a, b in combinations(articles, 2):
        a_group, b_group = group_of[a.id], group_of[b.id]
        if a_group == b_group or frozenset((a.id, b.id)) not in pairs:
            continue
        # Complete-link stops chaining: A~B and B~C must not pull A and C together.
        cross_pairs = [frozenset((x.id, y.id)) for x in groups[a_group] for y in groups[b_group]]
        if not all(pair in pairs for pair in cross_pairs):
            continue
        if len(groups[a_group]) + len(groups[b_group]) > config.DEDUP_MAX_CLUSTER_SIZE:
            logger.info("Dedup: size cap refused merging %s into %s's group", b.id, a.id)
            continue
        # Move every article of b's group into a's group.
        for article in groups.pop(b_group):
            group_of[article.id] = a_group
            groups[a_group].append(article)
    return list(groups.values())


def make_cluster(articles: list[Article]) -> StoryCluster:
    # Hash of the sorted member ids: stable across runs only while the membership is identical.
    member_ids = "|".join(sorted(article.id for article in articles))
    cluster_id = hashlib.sha1(member_ids.encode("utf-8")).hexdigest()[: config.CLUSTER_ID_LENGTH]
    primary = max(articles, key=text_length_key)
    return StoryCluster(
        cluster_id=cluster_id,
        articles=sorted(articles, key=lambda article: (article.published_at, article.id)),
        primary_article_id=primary.id,
    )


def cluster_articles(articles: list[Article]) -> DedupResult:
    unique = merge_exact_urls(articles)
    # Sorted input makes the pair order, and so the clusters, independent of input order.
    unique.sort(key=lambda article: (article.published_at, article.id))
    # DATA: list[Article] -> list[list[Article]] (groups) -> list[StoryCluster]
    pairs = similar_pairs(unique)
    clusters = [make_cluster(group) for group in group_articles(unique, pairs)]
    clusters.sort(key=lambda cluster: (cluster.articles[0].published_at, cluster.cluster_id))
    return DedupResult(
        clusters=clusters,
        exact_duplicates_merged=len(articles) - len(unique),
        similar_merged=len(unique) - len(clusters),
    )
