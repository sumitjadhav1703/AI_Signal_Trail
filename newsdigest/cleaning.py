"""
WHAT: Turn a RawArticle into a clean Article (plain text, normalized URL, UTC date, id).
INPUT:  RawArticle — from a connector; datetime — when the run fetched it
OUTPUT: Article | None — handed to dedup; None when there is nothing to read
WHY:    every later stage (dedup, LLM, grounding) needs plain text and comparable
        dates, so all the messy-input handling lives in this one place.
"""

import hashlib
import html
import logging
from datetime import UTC, datetime

import trafilatura
from bs4 import BeautifulSoup

from newsdigest.config import ARTICLE_ID_LENGTH, FALLBACK_TITLE_CHARS
from newsdigest.models import Article, RawArticle
from newsdigest.urls import normalize_url

logger = logging.getLogger(__name__)


def collapse_whitespace(text: str) -> str:
    return " ".join(text.split())


def clean_text(raw_html: str) -> str:
    """Main text of an HTML snippet. Plain text (an HN title) passes through."""
    if not raw_html.strip():
        return ""
    if "<" not in raw_html:
        # No tags means plain text (an HN title); trafilatura would log "empty HTML tree".
        return collapse_whitespace(raw_html)
    # trafilatura drops boilerplate (nav, ads) but returns None on short or odd input.
    text = trafilatura.extract(raw_html)
    if not text:
        # BeautifulSoup's get_text skips <script> and <style> contents.
        text = BeautifulSoup(raw_html, "lxml").get_text(" ")
    # DATA: HTML string -> one-line plain text
    return collapse_whitespace(text)


def as_utc(published_at: datetime) -> datetime:
    if published_at.tzinfo is None:
        return published_at.replace(tzinfo=UTC)  # no offset given: assume UTC
    return published_at.astimezone(UTC)


def clean_article(raw: RawArticle, fetched_at: datetime) -> Article | None:
    title = collapse_whitespace(html.unescape(raw.title))
    text = clean_text(raw.raw_html) or title
    if not text:
        logger.info("Skipping article with no title and no text: %s", raw.url)
        return None
    if not title:
        title = text[:FALLBACK_TITLE_CHARS].strip()
    normalized_url = normalize_url(raw.url)
    # The id comes from the normalized URL, so the same story gets the same id in every run.
    article_id = hashlib.sha1(normalized_url.encode("utf-8")).hexdigest()[:ARTICLE_ID_LENGTH]
    return Article(
        id=article_id,
        title=title,
        url=raw.url,
        normalized_url=normalized_url,
        published_at=fetched_at if raw.published_at is None else as_utc(raw.published_at),
        published_at_is_fallback=raw.published_at is None,
        source_name=raw.source_name,
        clean_text=text,
    )
