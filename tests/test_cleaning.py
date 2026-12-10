"""Tests for newsdigest/cleaning.py: HTML -> clean text, and RawArticle -> Article (or None)."""

import logging
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from newsdigest.cleaning import clean_article, clean_text, is_web_url
from newsdigest.connectors.rss import parse_feed
from newsdigest.models import RawArticle, Source
from newsdigest.urls import normalize_url

FIXTURES = Path(__file__).parent / "fixtures"
FETCHED_AT = datetime(2026, 12, 10, 9, 0, tzinfo=UTC)
PARAGRAPH = (
    "Acme Robotics raised a 12 million dollar Series A led by Example Ventures to build "
    "warehouse robots that sort parcels faster than people can."
)
NOISY_HTML = f"""<html><head><style>body {{ color: red; }}</style>
<script>var trackingSecret = "SCRIPT_TEXT";</script></head>
<body><nav>Home | About | Login</nav>
<div class="ad">BUY NOW limited offer</div>
<article><p>{PARAGRAPH}</p></article></body></html>"""


def raw(
    title: str = "Acme raises $12M",
    url: str = "https://a.com/story",
    published_at: datetime | None = datetime(2026, 12, 9, 8, 0, tzinfo=UTC),
    raw_html: str = f"<p>{PARAGRAPH}</p>",
) -> RawArticle:
    return RawArticle(
        title=title, url=url, published_at=published_at, source_name="Test", raw_html=raw_html
    )


# ---------- clean_text ----------


def test_clean_text_keeps_paragraph_drops_script_and_tags() -> None:
    text = clean_text(NOISY_HTML)
    assert PARAGRAPH in text
    assert "SCRIPT_TEXT" not in text
    assert "color: red" not in text
    assert "<" not in text


@pytest.mark.parametrize("html", [NOISY_HTML, "<p>a   b\n\n\n\n c</p>", "  padded  "])
def test_clean_text_whitespace_collapsed(html: str) -> None:
    text = clean_text(html)
    assert "  " not in text
    assert text == text.strip()


@pytest.mark.parametrize(
    ("html", "expected"), [("", ""), ("   ", ""), ("Hello world", "Hello world")]
)
def test_clean_text_trivial_inputs(html: str, expected: str) -> None:
    assert clean_text(html) == expected  # plain text (HN title) passes through


def test_clean_text_real_crunchbase_item() -> None:
    feed = (FIXTURES / "crunchbase.xml").read_text(encoding="utf-8")
    source = Source(name="Crunchbase News", kind="rss", url="https://news.crunchbase.com/feed/")
    first = parse_feed(feed, source, max_items=1)[0]
    text = clean_text(first.raw_html)
    assert len(text) > 500
    assert "<p>" not in text
    assert "<span" not in text


# ---------- clean_article: url and id ----------


def test_clean_article_url_fields() -> None:
    url = "https://A.com/story/?utm_source=x"
    article = clean_article(raw(url=url), FETCHED_AT)
    assert article is not None
    assert article.url == url  # original kept for lineage
    assert article.normalized_url == normalize_url(url)


def test_clean_article_strips_spaces_around_url() -> None:
    article = clean_article(raw(url="  https://x.com/a  "), FETCHED_AT)
    assert article is not None
    assert article.url == "https://x.com/a"


def test_clean_article_id_is_short_and_deterministic() -> None:
    a = clean_article(raw(url="https://a.com/story"), FETCHED_AT)
    b = clean_article(raw(url="https://a.com/story/?utm_source=x#c"), FETCHED_AT)  # same story
    c = clean_article(raw(url="https://a.com/other"), FETCHED_AT)
    assert a is not None and b is not None and c is not None
    assert a.id == b.id
    assert a.id != c.id
    assert 0 < len(a.id) <= 16


# ---------- clean_article: dates ----------


def test_missing_date_falls_back_to_fetch_time() -> None:
    article = clean_article(raw(published_at=None), FETCHED_AT)
    assert article is not None
    assert article.published_at == FETCHED_AT
    assert article.published_at_is_fallback is True


def test_real_date_is_kept_and_not_flagged() -> None:
    when = datetime(2026, 12, 9, 8, 0, tzinfo=UTC)
    article = clean_article(raw(published_at=when), FETCHED_AT)
    assert article is not None
    assert article.published_at == when
    assert article.published_at_is_fallback is False


def test_naive_date_is_treated_as_utc() -> None:
    article = clean_article(raw(published_at=datetime(2026, 12, 8, 12, 2, 17)), FETCHED_AT)
    assert article is not None
    assert article.published_at == datetime(2026, 12, 8, 12, 2, 17, tzinfo=UTC)
    assert article.published_at.utcoffset() == timedelta(0)


def test_offset_date_keeps_same_instant() -> None:
    plus_two = datetime(2026, 12, 9, 14, 0, tzinfo=timezone(timedelta(hours=2)))
    article = clean_article(raw(published_at=plus_two), FETCHED_AT)
    assert article is not None
    assert article.published_at == datetime(2026, 12, 9, 12, 0, tzinfo=UTC)


# ---------- clean_article: title and text ----------


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("  Acme raises $12M  ", "Acme raises $12M"),
        ("Smith &amp; Co raises", "Smith & Co raises"),
        ("Zürich startup raises €5M 🚀", "Zürich startup raises €5M 🚀"),
    ],
)
def test_title_cleaned(title: str, expected: str) -> None:
    article = clean_article(raw(title=title), FETCHED_AT)
    assert article is not None
    assert article.title == expected


@pytest.mark.parametrize(
    ("title", "raw_html"),
    [("", ""), ("   ", "   "), ("", "<script>var x = 1;</script>"), ("", "<p> </p>")],
)
def test_empty_title_and_empty_text_returns_none(title: str, raw_html: str) -> None:
    assert clean_article(raw(title=title, raw_html=raw_html), FETCHED_AT) is None


def test_empty_title_taken_from_text() -> None:
    article = clean_article(raw(title="", raw_html=f"<p>{PARAGRAPH}</p>"), FETCHED_AT)
    assert article is not None
    assert 0 < len(article.title) <= 80
    assert article.title in article.clean_text


def test_hn_job_title_only_is_kept() -> None:
    title = "QuestDB (YC S20) Is Hiring a Core Database Engineer"
    article = clean_article(raw(title=title, raw_html=title), FETCHED_AT)
    assert article is not None
    assert article.title == title
    assert title in article.clean_text


def test_article_text_is_clean_and_source_kept() -> None:
    article = clean_article(raw(raw_html=NOISY_HTML), FETCHED_AT)
    assert article is not None
    assert PARAGRAPH in article.clean_text
    assert "SCRIPT_TEXT" not in article.clean_text
    assert article.source_name == "Test"


# ---------- clean_article: weird input does not crash ----------


@pytest.mark.parametrize(
    "raw_html",
    [
        b"<p>caf\xe9 \xff\xfe bad bytes</p>".decode("utf-8", errors="replace"),  # replacement chars
        "<p>Ã© mojibake, zero​width, RTL مرحبا, CJK 日本語, emoji 🚀</p>",
        "<p>unclosed <b>tags <i>everywhere",
        "<p>" + "Big story sentence. " * 20_000 + "</p>",  # ~400 KB
    ],
)
def test_weird_html_does_not_crash(raw_html: str) -> None:
    article = clean_article(raw(raw_html=raw_html), FETCHED_AT)
    assert article is not None
    assert article.clean_text.strip()
    assert "<" not in article.clean_text


def test_plain_text_input_logs_no_errors(caplog: pytest.LogCaptureFixture) -> None:
    """Regression: HN job titles are plain text; trafilatura logged 'empty HTML tree' errors."""
    with caplog.at_level(logging.WARNING):
        result = clean_text("QuestDB (YC S20) Is Hiring a Core Database Engineer")
    assert result == "QuestDB (YC S20) Is Hiring a Core Database Engineer"
    assert not [record for record in caplog.records if record.levelno >= logging.WARNING]


# ---------- review fixes ----------


def test_clean_text_keeps_list_items_of_real_crunchbase_item() -> None:
    # This story lists the funded companies in <li> items; trafilatura alone dropped them.
    feed = (FIXTURES / "crunchbase.xml").read_text(encoding="utf-8")
    source = Source(name="Crunchbase News", kind="rss", url="https://news.crunchbase.com/feed/")
    items = parse_feed(feed, source, max_items=100)
    [story] = [item for item in items if item.title.startswith("The Frontier Is Now Priced")]
    text = clean_text(story.raw_html)
    assert "Axiom" in text
    assert "Goodfire" in text


@pytest.mark.parametrize(
    "url",
    [
        "javascript:alert(1)",
        "mailto:a@b.com",
        "data:text/html,hi",
        "/relative/path",
        "ftp://x.com/a",
    ],
)
def test_unsafe_or_relative_url_returns_none(url: str) -> None:
    # Only http(s) links with a host may reach the digest as a source link.
    assert clean_article(raw(url=url), FETCHED_AT) is None


@pytest.mark.parametrize("url", ["http://a.com/story", "https://a.com/story"])
def test_http_and_https_urls_are_kept(url: str) -> None:
    assert clean_article(raw(url=url), FETCHED_AT) is not None


def test_future_date_is_clamped_to_fetch_time_and_flagged() -> None:
    article = clean_article(raw(published_at=FETCHED_AT + timedelta(days=30)), FETCHED_AT)
    assert article is not None
    assert article.published_at == FETCHED_AT
    assert article.published_at_is_fallback is True


def test_malformed_link_is_not_a_web_url_and_does_not_raise() -> None:
    # urlsplit raises ValueError("Invalid IPv6 URL") here; one bad feed link must not stop the run.
    assert is_web_url("http://[broken/b") is False


# ---------- audit fixes: entities in plain text, tags in titles ----------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Smith &amp; Co is hiring", "Smith & Co is hiring"),  # tag-less: entities still decoded
        ("Caf&eacute; Labs raises &euro;5M", "Café Labs raises €5M"),
        ("Q&amp;A startup", "Q&A startup"),
    ],
)
def test_clean_text_decodes_entities_in_plain_text(text: str, expected: str) -> None:
    assert clean_text(text) == expected


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("<b>Acme</b> raises $12M", "Acme raises $12M"),
        ("Acme raises <em>$12M</em> Series A", "Acme raises $12M Series A"),
    ],
)
def test_html_tags_in_title_are_removed(title: str, expected: str) -> None:
    article = clean_article(raw(title=title), FETCHED_AT)
    assert article is not None
    assert article.title == expected
