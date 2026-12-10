"""
WHAT: Parse an RSS/Atom feed into RawArticle items.
INPUT:  str — feed XML from a GetText function; Source — which feed it is
OUTPUT: list[RawArticle] — handed to cleaning.clean_article
WHY:    feedparser handles broken XML and date formats; our sources put the full
        article in content:encoded, so no extra page fetch is needed.
"""

import calendar
import io
from datetime import UTC, datetime
from urllib.parse import urljoin

import feedparser

from newsdigest.models import RawArticle, Source


def entry_published_at(entry: feedparser.FeedParserDict) -> datetime | None:
    # feedparser gives the date as a UTC time.struct_time, or nothing if missing/unparseable.
    # Some Atom feeds only carry <updated>, so it is the fallback.
    parsed = entry.get("published_parsed") or entry.get("updated_parsed")
    if parsed is None:
        return None
    return datetime.fromtimestamp(calendar.timegm(parsed), tz=UTC)


def entry_html(entry: feedparser.FeedParserDict) -> str:
    """Full body from content:encoded if present, else the short summary."""
    if entry.get("content"):
        return str(entry.content[0].value)
    return str(entry.get("summary", ""))


def parse_feed(feed_text: str, source: Source, max_items: int) -> list[RawArticle]:
    # A file object, because feedparser treats a plain str as a URL or file path first.
    feed = feedparser.parse(io.BytesIO(feed_text.encode("utf-8")))
    # DATA: feed entries (dicts) -> RawArticle models; entries without a link are skipped
    articles = [
        RawArticle(
            title=entry.get("title", ""),
            # A relative <link>/2026/story</link> is resolved against the feed URL.
            url=urljoin(source.url, entry.link),
            published_at=entry_published_at(entry),
            source_name=source.name,
            raw_html=entry_html(entry),
        )
        for entry in feed.entries
        if entry.get("link")
    ]
    return articles[:max_items]
