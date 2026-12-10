"""
WHAT: Drop items that must not be published, score the rest and keep the best per section.
INPUT:  list[ExtractedItem] from grounding.py + clusters by id from dedup.py + the run time
OUTPUT: list[RankedItem], best first — to digest.py
WHY:    one plain score (recency + outlets + grounding + section) with weights in config.py;
        verified items always come before flagged ones; `now` is passed in, never read from
        the clock, so tests are repeatable.
"""

from collections import Counter
from datetime import datetime, timedelta

from newsdigest import config
from newsdigest.models import ExtractedItem, RankedItem, StoryCluster


def newest_published_at(cluster: StoryCluster) -> datetime:
    return max(article.published_at for article in cluster.articles)


def source_names(cluster: StoryCluster) -> list[str]:
    """Unique outlet names, first-seen order."""
    return list(dict.fromkeys(article.source_name for article in cluster.articles))


def is_rich(cluster: StoryCluster) -> bool:
    """Enough material for a spotlight: several different outlets cover the story."""
    return len(source_names(cluster)) >= config.SPOTLIGHT_MIN_SOURCES


def is_publishable(item: ExtractedItem, cluster: StoryCluster, now: datetime) -> bool:
    if item.section == "irrelevant" or not item.source_urls:
        return False
    if now - newest_published_at(cluster) > timedelta(days=config.MAX_AGE_DAYS):
        return False
    return item.section != "spotlight" or is_rich(cluster)


def score(item: ExtractedItem, cluster: StoryCluster, now: datetime) -> float:
    # max(..., 0): a future date (clock skew between outlets) must not beat a fresh story.
    age_hours = max((now - newest_published_at(cluster)) / timedelta(hours=1), 0)
    recency = 0.5 ** (age_hours / config.RECENCY_HALF_LIFE_HOURS)
    outlets = min(len(source_names(cluster)), config.MAX_SOURCES_COUNTED)
    return (
        config.W_RECENCY * recency
        + config.W_SOURCES * outlets / config.MAX_SOURCES_COUNTED
        + config.W_GROUNDING * (item.grounding_score or 0.0)
        + config.SECTION_WEIGHTS[item.section]
    )


def apply_caps(ranked: list[RankedItem]) -> list[RankedItem]:
    """Best first: at most PER_SECTION_CAP per section, then TOP_N overall."""
    kept: list[RankedItem] = []
    kept_per_section: Counter[str] = Counter()
    for entry in ranked:
        if kept_per_section[entry.item.section] < config.PER_SECTION_CAP:
            kept.append(entry)
            kept_per_section[entry.item.section] += 1
    return kept[: config.TOP_N]


def filter_and_rank(
    items: list[ExtractedItem], clusters_by_id: dict[str, StoryCluster], now: datetime
) -> list[RankedItem]:
    # DATA: list[ExtractedItem] -> list[RankedItem] (+ score, newest date, outlet names)
    ranked: list[RankedItem] = []
    for item in items:
        cluster = clusters_by_id[item.cluster_id]
        if not is_publishable(item, cluster, now):
            continue
        ranked.append(
            RankedItem(
                item=item,
                score=score(item, cluster, now),
                published_at=newest_published_at(cluster),
                source_names=source_names(cluster),
            )
        )
    # False sorts before True: every verified item comes before every flagged one, so a
    # flagged item can never take a verified item's place under the caps.
    # Ties broken by cluster id, so the order never depends on input order.
    ranked.sort(key=lambda entry: (entry.item.needs_review, -entry.score, entry.item.cluster_id))
    return apply_caps(ranked)
