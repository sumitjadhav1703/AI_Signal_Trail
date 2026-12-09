"""
WHAT: Fetch one source and parse it with the parser for its kind.
INPUT:  Source + GetText (fixture_get_text offline, http_get_text live)
OUTPUT: list[RawArticle] — handed to cleaning
WHY:    the pipeline calls one function per source; errors are not caught here,
        so the pipeline can log and skip just the failing source.
"""

from newsdigest.connectors.base import GetText
from newsdigest.connectors.html_page import parse_hn_jobs
from newsdigest.connectors.rss import parse_feed
from newsdigest.models import RawArticle, Source


def fetch_source(source: Source, get_text: GetText, max_items: int) -> list[RawArticle]:
    text = get_text(source.url)
    if source.kind == "rss":
        return parse_feed(text, source, max_items)
    return parse_hn_jobs(text, source, max_items)
