"""
WHAT: The two text getters connectors use (saved fixtures or live HTTP) and the robots.txt check.
INPUT:  str — a source or robots.txt URL
OUTPUT: str — page/feed text, handed to the RSS or HTML parser
WHY:    parsers take plain text, so tests and --offline swap the network for files
        just by passing a different GetText function.
"""

from collections.abc import Callable
from pathlib import Path
from urllib.parse import urljoin
from urllib.robotparser import RobotFileParser

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_fixed

from newsdigest.config import (
    HTTP_ATTEMPTS,
    HTTP_RETRY_WAIT_SECONDS,
    HTTP_TIMEOUT_SECONDS,
    OFFLINE_FIXTURES,
    USER_AGENT,
)

GetText = Callable[[str], str]


class RobotsDisallowedError(Exception):
    """robots.txt forbids fetching this URL."""


def robots_allows(robots_txt: str, url: str, user_agent: str) -> bool:
    parser = RobotFileParser()
    # A UTF-8 byte order mark would glue onto "User-agent" and hide the first rule.
    parser.parse(robots_txt.removeprefix("\ufeff").splitlines())
    return parser.can_fetch(user_agent, url)


def fixture_get_text(url: str) -> str:
    """Offline getter: an unknown URL raises KeyError, so a missing fixture is loud."""
    return Path(OFFLINE_FIXTURES[url]).read_text(encoding="utf-8")


# Retry only network failures (timeouts, dropped connections); an HTTP 404 will not fix itself.
@retry(
    stop=stop_after_attempt(HTTP_ATTEMPTS),
    wait=wait_fixed(HTTP_RETRY_WAIT_SECONDS),
    retry=retry_if_exception_type(httpx.TransportError),
    reraise=True,
)
def download(url: str) -> str:
    response = httpx.get(
        url,
        headers={"User-Agent": USER_AGENT},
        timeout=HTTP_TIMEOUT_SECONDS,
        follow_redirects=True,
    )
    response.raise_for_status()
    return response.text


def fetch_robots_txt(url: str) -> str:
    """robots.txt of the URL's host. Missing (4xx) means no rules; 401/403/5xx raise."""
    try:
        return download(urljoin(url, "/robots.txt"))
    except httpx.HTTPStatusError as error:
        status = error.response.status_code
        if error.response.is_client_error and status not in (
            httpx.codes.UNAUTHORIZED,
            httpx.codes.FORBIDDEN,
        ):
            return ""
        raise


def http_get_text(url: str) -> str:
    """Live getter: checks robots.txt first, then downloads the page."""
    if not robots_allows(fetch_robots_txt(url), url, USER_AGENT):
        raise RobotsDisallowedError(f"robots.txt disallows {url}")
    return download(url)
