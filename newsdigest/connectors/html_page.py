"""
WHAT: Parse the Hacker News Jobs listing page into RawArticle items.
INPUT:  str — jobs page HTML from a GetText function; Source — the HN Jobs source
OUTPUT: list[RawArticle] — handed to cleaning.clean_article
WHY:    the page has no feed; each job is a <tr class="athing"> row with the posting
        time in the next row. The listing has no body, so the title is the text.
"""

from datetime import UTC, datetime
from urllib.parse import urljoin

from bs4 import BeautifulSoup, Tag

from newsdigest.models import RawArticle, Source


def row_posted_at(row: Tag) -> datetime | None:
    """Posting time from the next row: <span class="age" title="2026-12-08T12:02:17 1765195337">."""
    subtext_row = row.find_next_sibling("tr")
    age = subtext_row.select_one("span.age") if subtext_row else None
    if age is None:
        return None
    # DATA: "2026-12-08T12:02:17 1765195337" -> "2026-12-08T12:02:17" (the unix seconds are dropped)
    iso_time = str(age.get("title", "")).partition(" ")[0]
    try:
        posted_at = datetime.fromisoformat(iso_time)
    except ValueError:
        return None
    if posted_at.tzinfo is None:
        return posted_at.replace(tzinfo=UTC)  # HN prints UTC without an offset
    return posted_at.astimezone(UTC)


def parse_hn_jobs(html: str, source: Source, max_items: int) -> list[RawArticle]:
    soup = BeautifulSoup(html, "lxml")
    articles = []
    for row in soup.select("tr.athing"):
        link = row.select_one("span.titleline > a")
        href = str(link.get("href", "")) if link else ""
        if link is None or not href:
            continue  # without a link, urljoin would turn the row into the listing URL
        # " " keeps a space between nested tags: "Co<b>hiring</b>" -> "Co hiring"
        title = link.get_text(" ", strip=True)
        # DATA: HN-internal posts use relative links ("item?id=1") -> absolute URL
        url = urljoin(source.url, href)
        articles.append(
            RawArticle(
                title=title,
                url=url,
                published_at=row_posted_at(row),
                source_name=source.name,
                raw_html=title,
            )
        )
    return articles[:max_items]
