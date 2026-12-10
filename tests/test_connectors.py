"""Tests for the connectors: robots check, offline getter, RSS parser, HN Jobs parser, dispatch.

All offline: parsers get saved fixture text, fetch_source gets a fake get_text.
"""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from newsdigest.config import (
    HTTP_TIMEOUT_SECONDS,
    MAX_ARTICLES_PER_SOURCE,
    OFFLINE_FIXTURES,
    SOURCES,
    USER_AGENT,
)
from newsdigest.connectors import fetch_source
from newsdigest.connectors.base import fixture_get_text, robots_allows
from newsdigest.connectors.html_page import parse_hn_jobs
from newsdigest.connectors.rss import parse_feed
from newsdigest.models import Source

FIXTURES = Path(__file__).parent / "fixtures"
CRUNCHBASE = Source(name="Crunchbase News", kind="rss", url="https://news.crunchbase.com/feed/")
EU_STARTUPS = Source(name="EU-Startups", kind="rss", url="https://www.eu-startups.com/feed/")
HN_JOBS = Source(name="HN Jobs", kind="html", url="https://news.ycombinator.com/jobs")
UA = "newsdigest-test/0.1"


def read_fixture(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def rss_feed(item_xml: str) -> str:
    """A tiny RSS 2.0 document around one hand-written <item>."""
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<rss version="2.0" xmlns:content="http://purl.org/rss/1.0/modules/content/">'
        f"<channel><title>T</title><link>https://a.com/</link><item>{item_xml}</item></channel></rss>"
    )


# ---------- config constants ----------


def test_fetch_config_constants() -> None:
    assert MAX_ARTICLES_PER_SOURCE == 20
    assert isinstance(USER_AGENT, str) and USER_AGENT.strip()
    assert HTTP_TIMEOUT_SECONDS > 0


def test_every_source_has_an_offline_fixture() -> None:
    for source in SOURCES:
        assert Path(OFFLINE_FIXTURES[source.url]).name in {
            "crunchbase.xml",
            "eu_startups.xml",
            "hn_jobs.html",
        }


# ---------- robots_allows ----------

HN_ROBOTS = """User-Agent: *
Disallow: /x?
Disallow: /r?
Disallow: /vote?
Disallow: /reply?
Disallow: /submitted?
Disallow: /submitlink?
Disallow: /threads?
Crawl-delay: 30
"""
DENY_ALL = "User-agent: *\nDisallow: /\n"


@pytest.mark.parametrize(
    ("robots_txt", "url", "allowed"),
    [
        (HN_ROBOTS, "https://news.ycombinator.com/jobs", True),
        (HN_ROBOTS, "https://news.ycombinator.com/x?fnid=abc", False),
        (HN_ROBOTS, "https://news.ycombinator.com/vote?id=1&how=up", False),
        (DENY_ALL, "https://news.ycombinator.com/jobs", False),
        (DENY_ALL, "https://news.ycombinator.com/", False),
        ("", "https://news.ycombinator.com/jobs", True),  # no rules = allowed
    ],
)
def test_robots_allows(robots_txt: str, url: str, allowed: bool) -> None:
    assert robots_allows(robots_txt, url, UA) is allowed


# ---------- fixture_get_text ----------


def test_fixture_get_text_returns_saved_feed() -> None:
    text = fixture_get_text("https://news.crunchbase.com/feed/")
    assert text == read_fixture("crunchbase.xml")


def test_fixture_get_text_unknown_url_raises() -> None:
    with pytest.raises(KeyError):
        fixture_get_text("https://unknown.example.com/feed/")


# ---------- parse_feed (RSS) ----------


@pytest.mark.parametrize(
    ("fixture", "source"), [("crunchbase.xml", CRUNCHBASE), ("eu_startups.xml", EU_STARTUPS)]
)
def test_parse_feed_real_fixture(fixture: str, source: Source) -> None:
    items = parse_feed(read_fixture(fixture), source, max_items=20)
    assert len(items) == 10
    for item in items:
        assert item.title.strip()
        assert item.url.startswith("https://")
        assert item.published_at is not None and item.published_at.utcoffset() is not None
        assert len(item.raw_html) > 500  # full text from content:encoded, not the short summary
        assert item.source_name == source.name


def test_parse_feed_first_crunchbase_item_exact() -> None:
    first = parse_feed(read_fixture("crunchbase.xml"), CRUNCHBASE, max_items=20)[0]
    assert first.title.startswith("Along With Frontier Labs")
    assert first.url == (
        "https://news.crunchbase.com/venture/"
        "fastest-growing-startup-sectors-funding-frontier-labs-physical-ai-robotics-semiconductors-data/"
    )
    assert first.published_at == datetime(2026, 12, 9, 12, 0, 53, tzinfo=UTC)


@pytest.mark.parametrize("max_items", [0, 1, 3, 10, 100])
def test_parse_feed_caps_items(max_items: int) -> None:
    items = parse_feed(read_fixture("crunchbase.xml"), CRUNCHBASE, max_items=max_items)
    assert len(items) == min(max_items, 10)


@pytest.mark.parametrize(
    "bad_text",
    ["", "   ", "<<<not xml at all>>>", "<html><body>Hello</body></html>", "\x00\xff garbage"],
)
def test_parse_feed_malformed_returns_empty(bad_text: str) -> None:
    assert parse_feed(bad_text, CRUNCHBASE, max_items=20) == []


def test_parse_feed_item_without_date() -> None:
    feed = rss_feed(
        "<title>No date</title><link>https://a.com/1</link><description>x</description>"
    )
    [item] = parse_feed(feed, CRUNCHBASE, max_items=20)
    assert item.published_at is None


def test_parse_feed_unparseable_date() -> None:
    feed = rss_feed("<title>Bad</title><link>https://a.com/1</link><pubDate>not a date</pubDate>")
    [item] = parse_feed(feed, CRUNCHBASE, max_items=20)
    assert item.published_at is None


def test_parse_feed_converts_offset_to_utc() -> None:
    feed = rss_feed(
        "<title>T</title><link>https://a.com/1</link>"
        "<pubDate>Wed, 09 Dec 2026 14:00:53 +0200</pubDate>"
    )
    [item] = parse_feed(feed, CRUNCHBASE, max_items=20)
    assert item.published_at == datetime(2026, 12, 9, 12, 0, 53, tzinfo=UTC)
    assert item.published_at.utcoffset() is not None


def test_parse_feed_item_without_title() -> None:
    feed = rss_feed("<link>https://a.com/1</link><description>Body text here</description>")
    [item] = parse_feed(feed, CRUNCHBASE, max_items=20)
    assert item.title == ""


def test_parse_feed_falls_back_to_summary() -> None:
    feed = rss_feed(
        "<title>T</title><link>https://a.com/1</link><description>Only a summary</description>"
    )
    [item] = parse_feed(feed, CRUNCHBASE, max_items=20)
    assert "Only a summary" in item.raw_html


def test_parse_feed_prefers_content_encoded() -> None:
    feed = rss_feed(
        "<title>T</title><link>https://a.com/1</link><description>short</description>"
        "<content:encoded><![CDATA[<p>The full article body</p>]]></content:encoded>"
    )
    [item] = parse_feed(feed, CRUNCHBASE, max_items=20)
    assert "The full article body" in item.raw_html


def test_parse_feed_unicode_title() -> None:
    feed = rss_feed("<title>Zürich startup raises €5M 🚀 日本</title><link>https://a.com/1</link>")
    [item] = parse_feed(feed, CRUNCHBASE, max_items=20)
    assert item.title == "Zürich startup raises €5M 🚀 日本"


# ---------- parse_hn_jobs (HTML) ----------


@pytest.mark.parametrize(("max_items", "expected"), [(100, 30), (20, 20), (1, 1), (0, 0)])
def test_parse_hn_jobs_caps_items(max_items: int, expected: int) -> None:
    assert len(parse_hn_jobs(read_fixture("hn_jobs.html"), HN_JOBS, max_items)) == expected


def test_parse_hn_jobs_rows_are_complete() -> None:
    for item in parse_hn_jobs(read_fixture("hn_jobs.html"), HN_JOBS, max_items=100):
        assert item.title.strip()
        assert item.url.startswith(("http://", "https://"))
        assert item.published_at is not None and item.published_at.utcoffset() is not None
        assert item.raw_html == item.title  # listing has no body
        assert item.source_name == "HN Jobs"


def test_parse_hn_jobs_first_row_exact() -> None:
    first = parse_hn_jobs(read_fixture("hn_jobs.html"), HN_JOBS, max_items=100)[0]
    assert first.title == "QuestDB (YC S20) Is Hiring a Core Database Engineer"
    assert first.url == "https://questdb.com/careers/core-database-engineer/"
    assert first.published_at == datetime(2026, 12, 8, 12, 2, 17, tzinfo=UTC)


def test_parse_hn_jobs_relative_link_made_absolute() -> None:
    items = parse_hn_jobs(read_fixture("hn_jobs.html"), HN_JOBS, max_items=100)
    by_title = {item.title: item.url for item in items}
    assert by_title["Head of Software Engineering – NOX Metals"] == (
        "https://news.ycombinator.com/item?id=50654353"
    )


@pytest.mark.parametrize("html", ["", "<html><body><p>No jobs today</p></body></html>", "<<<"])
def test_parse_hn_jobs_empty_or_wrong_page(html: str) -> None:
    assert parse_hn_jobs(html, HN_JOBS, max_items=20) == []


# ---------- fetch_source (dispatch on source.kind) ----------


@pytest.mark.parametrize(
    ("source", "fixture", "expected"),
    [
        (CRUNCHBASE, "crunchbase.xml", 5),
        (EU_STARTUPS, "eu_startups.xml", 5),
        (HN_JOBS, "hn_jobs.html", 5),
    ],
)
def test_fetch_source_dispatches_by_kind(source: Source, fixture: str, expected: int) -> None:
    requested: list[str] = []

    def fake_get_text(url: str) -> str:
        requested.append(url)
        return read_fixture(fixture)

    items = fetch_source(source, fake_get_text, max_items=5)
    assert requested == [source.url]
    assert len(items) == expected
    assert all(item.source_name == source.name for item in items)


def test_fetch_source_getter_error_propagates() -> None:
    def broken_get_text(url: str) -> str:
        raise ConnectionError("network down")

    # The pipeline catches per source; fetch_source itself must not hide the error.
    with pytest.raises(ConnectionError):
        fetch_source(CRUNCHBASE, broken_get_text, max_items=5)


# ---------- review fixes: parser edge cases ----------


def hn_row(
    link_html: str, age_html: str = '<span class="age" title="2026-12-08T12:02:17"></span>'
) -> str:
    """One HN job: the title row plus the subtext row that holds the posting time."""
    return (
        f'<tr class="athing submission"><td class="title"><span class="titleline">{link_html}'
        f'</span></td></tr><tr><td class="subtext">{age_html}</td></tr>'
    )


def hn_page(*rows: str) -> str:
    return f"<html><body><table>{''.join(rows)}</table></body></html>"


@pytest.mark.parametrize("bad_link", ["<a>No href</a>", '<a href="">Empty href</a>'])
def test_parse_hn_jobs_skips_row_without_href(bad_link: str) -> None:
    page = hn_page(hn_row('<a href="https://acme.com/jobs">Acme Is Hiring</a>'), hn_row(bad_link))
    items = parse_hn_jobs(page, HN_JOBS, max_items=20)
    assert [item.url for item in items] == ["https://acme.com/jobs"]


def test_parse_hn_jobs_nested_tags_keep_a_space() -> None:
    page = hn_page(hn_row('<a href="https://co.com/jobs">Co<b>hiring</b></a>'))
    [item] = parse_hn_jobs(page, HN_JOBS, max_items=20)
    assert item.title == "Co hiring"


def test_parse_hn_jobs_row_without_age_has_no_date() -> None:
    page = hn_page(hn_row('<a href="https://acme.com/jobs">Acme Is Hiring</a>', age_html=""))
    [item] = parse_hn_jobs(page, HN_JOBS, max_items=20)
    assert item.published_at is None


ATOM_UPDATED_ONLY = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"><title>T</title>
<entry><title>A</title><link href="https://a.com/1"/><id>1</id>
<updated>2026-12-09T14:00:53+02:00</updated></entry></feed>"""
RSS_UPDATED_ONLY = rss_feed(
    "<title>A</title><link>https://a.com/1</link>"
    '<atom:updated xmlns:atom="http://www.w3.org/2005/Atom">2026-12-09T14:00:53+02:00</atom:updated>'
)


@pytest.mark.parametrize("feed", [ATOM_UPDATED_ONLY, RSS_UPDATED_ONLY], ids=["atom", "rss"])
def test_parse_feed_uses_updated_when_published_missing(feed: str) -> None:
    [item] = parse_feed(feed, CRUNCHBASE, max_items=20)
    assert item.published_at == datetime(2026, 12, 9, 12, 0, 53, tzinfo=UTC)
    assert item.published_at.utcoffset() is not None


# ---------- audit fixes ----------


def test_parse_feed_relative_link_is_made_absolute() -> None:
    # A feed may write <link>/path</link>; cleaning would drop it as a non-web URL.
    feed = rss_feed("<title>Acme raises</title><link>/2026/acme-raises</link>")
    [item] = parse_feed(feed, CRUNCHBASE, max_items=20)
    assert item.url == "https://news.crunchbase.com/2026/acme-raises"


def test_parse_feed_absolute_link_is_unchanged() -> None:
    feed = rss_feed("<title>Acme raises</title><link>https://other.com/acme</link>")
    [item] = parse_feed(feed, CRUNCHBASE, max_items=20)
    assert item.url == "https://other.com/acme"


@pytest.mark.parametrize(
    ("age_title", "expected"),
    [
        # Live HN writes "ISO-time unix-seconds": only the part before the space is the date.
        ("2026-12-08T12:02:17 1765195337", datetime(2026, 12, 8, 12, 2, 17, tzinfo=UTC)),
        # A real offset is converted to UTC, not overwritten (14:02 at +02:00 is 12:02 UTC).
        ("2026-12-08T14:02:17+02:00", datetime(2026, 12, 8, 12, 2, 17, tzinfo=UTC)),
        ("2026-12-08T12:02:17", datetime(2026, 12, 8, 12, 2, 17, tzinfo=UTC)),  # naive = UTC
        ("not a date", None),
        ("", None),
    ],
)
def test_parse_hn_jobs_age_title_formats(age_title: str, expected: datetime | None) -> None:
    age = f'<span class="age" title="{age_title}"></span>'
    page = hn_page(hn_row('<a href="https://acme.com/jobs">Acme Is Hiring</a>', age_html=age))
    [item] = parse_hn_jobs(page, HN_JOBS, max_items=20)
    assert item.published_at == expected
