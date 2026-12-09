"""
WHAT: Merge articles that report the same story into StoryClusters.
INPUT:  list[Article] — cleaned articles from cleaning.py (via pipeline.py)
OUTPUT: DedupResult — clusters handed to extraction, plus merge counts for run stats
WHY:    stage 1 merges exact (normalized) URL copies; stage 2 scores pairs inside a time
        window by title overlap + TF-IDF + shared names/amounts and links them single-link
        (union-find), with a max cluster size so chains cannot grow without limit.
"""

import hashlib
import re
from datetime import timedelta
from itertools import combinations

from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from newsdigest import config
from newsdigest.models import Article, DedupResult, StoryCluster

# Two or more capitalized words in a row: "Acme Robotics", "Foo Ventures".
# Single words are skipped: too often a sentence start or a generic term ("The", "AI", "CEO").
NAME_RUN = re.compile(r"\b[A-Z]\w*(?:\s+[A-Z]\w*)+")
# A money amount: "$25M", "$25 million", "€3.5 million", "£1,200,000".
AMOUNT = re.compile(
    r"([$€£])\s?(\d[\d,]*(?:\.\d+)?)\s?(million|billion|bn|m|b|k)?\b", re.IGNORECASE
)
AMOUNT_UNITS = {
    "k": 1_000,
    "m": 1_000_000,
    "million": 1_000_000,
    "b": 1_000_000_000,
    "bn": 1_000_000_000,
    "billion": 1_000_000_000,
}


def text_length_key(article: Article) -> tuple[int, str]:
    """Sort key: longer text wins; the id breaks ties so input order never matters."""
    return (len(article.clean_text), article.id)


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


def tfidf_cosine(a_text: str, b_text: str) -> float:
    try:
        vectors = TfidfVectorizer().fit_transform([a_text, b_text])
    except ValueError:
        return 0.0  # empty vocabulary (no words of 2+ letters): nothing to compare
    return float(cosine_similarity(vectors[0], vectors[1])[0][0])


def similarity(a: Article, b: Article) -> float:
    """0..1 score that two articles report the same story (symmetric)."""
    # ". " so the title's last words and the text's first words never form one fake name.
    a_text = f"{a.title}. {a.clean_text[: config.DEDUP_TEXT_CHARS]}"
    b_text = f"{b.title}. {b.clean_text[: config.DEDUP_TEXT_CHARS]}"
    title_score = fuzz.token_set_ratio(a.title, b.title) / 100  # DATA: 0..100 -> 0..1
    text_score = tfidf_cosine(a_text, b_text)
    # One shared name is weak (same company, other news); several names/amounts mean same event.
    shared_count = len(shared_entities(a_text, b_text))
    boost = min(shared_count * config.DEDUP_ENTITY_BOOST, config.DEDUP_MAX_ENTITY_BOOST)
    score = config.DEDUP_TITLE_WEIGHT * title_score + config.DEDUP_TEXT_WEIGHT * text_score
    return min(score + boost, 1.0)


def within_time_window(a: Article, b: Article) -> bool:
    return abs(a.published_at - b.published_at) <= timedelta(hours=config.DEDUP_TIME_WINDOW_HOURS)


def link_similar(articles: list[Article]) -> list[list[Article]]:
    """Single-link union-find (quick-find form): each similar pair joins its two groups."""
    groups: dict[str, list[Article]] = {article.id: [article] for article in articles}
    group_of: dict[str, str] = {article.id: article.id for article in articles}
    # shortcut: pairs are tried in time order, so when the size cap hits the earlier pair
    # wins, not the strongest; sort pairs by score if real data shows wrong splits.
    for a, b in combinations(articles, 2):
        a_group, b_group = group_of[a.id], group_of[b.id]
        if a_group == b_group or not within_time_window(a, b):
            continue
        if len(groups[a_group]) + len(groups[b_group]) > config.DEDUP_MAX_CLUSTER_SIZE:
            continue
        if similarity(a, b) < config.DEDUP_THRESHOLD:
            continue
        for article in groups.pop(b_group):
            group_of[article.id] = a_group
            groups[a_group].append(article)
    return list(groups.values())


def make_cluster(articles: list[Article]) -> StoryCluster:
    # Hash of the sorted member ids: the same story gets the same cluster id in every run.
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
    clusters = [make_cluster(group) for group in link_similar(unique)]
    clusters.sort(key=lambda cluster: (cluster.articles[0].published_at, cluster.cluster_id))
    return DedupResult(
        clusters=clusters,
        exact_duplicates_merged=len(articles) - len(unique),
        similar_merged=len(unique) - len(clusters),
    )
