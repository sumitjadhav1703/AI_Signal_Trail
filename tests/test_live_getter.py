"""Tests for the live getter in newsdigest/connectors/base.py, with httpx.get faked (no network).

Each fake response is a real httpx.Response, so raise_for_status() behaves as it does live.
"""

from collections.abc import Callable

import httpx
import pytest
from tenacity import wait_none

from newsdigest.config import HTTP_ATTEMPTS, HTTP_TIMEOUT_SECONDS, USER_AGENT
from newsdigest.connectors import base
from newsdigest.connectors.base import RobotsDisallowedError, download, http_get_text

PAGE_URL = "https://news.example.com/feed/"
ROBOTS_URL = "https://news.example.com/robots.txt"


def response(status: int, text: str = "", url: str = PAGE_URL) -> httpx.Response:
    return httpx.Response(status, text=text, request=httpx.Request("GET", url))


class FakeHttp:
    """Stands in for httpx.get: answers per URL and records every call."""

    def __init__(self, answers: dict[str, httpx.Response | Exception]) -> None:
        self.answers = answers
        self.calls: list[dict] = []

    def get(self, url: str, **kwargs: object) -> httpx.Response:
        self.calls.append({"url": url, **kwargs})
        answer = self.answers[url]
        if isinstance(answer, Exception):
            raise answer
        return answer

    def urls(self) -> list[str]:
        return [call["url"] for call in self.calls]


@pytest.fixture
def fake_http(monkeypatch: pytest.MonkeyPatch) -> Callable[[dict], FakeHttp]:
    # Retries must not sleep in tests.
    monkeypatch.setattr(download.retry, "wait", wait_none())

    def install(answers: dict[str, httpx.Response | Exception]) -> FakeHttp:
        fake = FakeHttp(answers)
        monkeypatch.setattr(base.httpx, "get", fake.get)
        return fake

    return install


def test_download_sends_user_agent_and_timeout(fake_http: Callable[[dict], FakeHttp]) -> None:
    fake = fake_http({PAGE_URL: response(200, "<rss/>")})

    assert download(PAGE_URL) == "<rss/>"

    [call] = fake.calls
    assert call["headers"]["User-Agent"] == USER_AGENT
    assert call["timeout"] == HTTP_TIMEOUT_SECONDS


def test_download_retries_timeouts_then_raises(fake_http: Callable[[dict], FakeHttp]) -> None:
    fake = fake_http({PAGE_URL: httpx.ConnectTimeout("too slow")})

    with pytest.raises(httpx.ConnectTimeout):
        download(PAGE_URL)

    assert len(fake.calls) == HTTP_ATTEMPTS


@pytest.mark.parametrize("status", [404, 503])
def test_download_http_error_is_not_retried(
    fake_http: Callable[[dict], FakeHttp], status: int
) -> None:
    fake = fake_http({PAGE_URL: response(status)})

    with pytest.raises(httpx.HTTPStatusError):
        download(PAGE_URL)

    assert len(fake.calls) == 1


def test_missing_robots_txt_allows_the_page(fake_http: Callable[[dict], FakeHttp]) -> None:
    fake = fake_http({ROBOTS_URL: response(404, url=ROBOTS_URL), PAGE_URL: response(200, "<rss/>")})

    assert http_get_text(PAGE_URL) == "<rss/>"
    assert fake.urls() == [ROBOTS_URL, PAGE_URL]


def test_forbidden_robots_txt_raises_and_page_not_fetched(
    fake_http: Callable[[dict], FakeHttp],
) -> None:
    fake = fake_http({ROBOTS_URL: response(403, url=ROBOTS_URL), PAGE_URL: response(200, "<rss/>")})

    with pytest.raises(httpx.HTTPStatusError):
        http_get_text(PAGE_URL)

    assert PAGE_URL not in fake.urls()


def test_robots_disallow_raises_and_page_not_fetched(
    fake_http: Callable[[dict], FakeHttp],
) -> None:
    robots = "User-agent: *\nDisallow: /feed/\n"
    fake = fake_http(
        {ROBOTS_URL: response(200, robots, url=ROBOTS_URL), PAGE_URL: response(200, "<rss/>")}
    )

    with pytest.raises(RobotsDisallowedError):
        http_get_text(PAGE_URL)

    assert fake.urls() == [ROBOTS_URL]


# ---------- audit fixes: robots.txt edge cases ----------


@pytest.mark.parametrize("status", [401, 500, 503])
def test_robots_txt_auth_or_server_error_raises_and_page_not_fetched(
    fake_http: Callable[[dict], FakeHttp], status: int
) -> None:
    # Unknown rules: fetching anyway could break them, so the source fails instead.
    fake = fake_http(
        {ROBOTS_URL: response(status, url=ROBOTS_URL), PAGE_URL: response(200, "<rss/>")}
    )

    with pytest.raises(httpx.HTTPStatusError):
        http_get_text(PAGE_URL)

    assert PAGE_URL not in fake.urls()


def test_robots_txt_429_counts_as_no_rules(fake_http: Callable[[dict], FakeHttp]) -> None:
    # Pinned: any 4xx except 401/403 means "no robots.txt", so the page is fetched.
    fake = fake_http({ROBOTS_URL: response(429, url=ROBOTS_URL), PAGE_URL: response(200, "<rss/>")})

    assert http_get_text(PAGE_URL) == "<rss/>"
    assert fake.urls() == [ROBOTS_URL, PAGE_URL]


def test_robots_txt_with_utf8_bom_is_still_obeyed(fake_http: Callable[[dict], FakeHttp]) -> None:
    # A BOM before "User-agent" hid the first rule, so a disallowed page was fetched.
    robots = "﻿User-agent: *\nDisallow: /feed/\n"
    fake = fake_http(
        {ROBOTS_URL: response(200, robots, url=ROBOTS_URL), PAGE_URL: response(200, "<rss/>")}
    )

    with pytest.raises(RobotsDisallowedError):
        http_get_text(PAGE_URL)

    assert fake.urls() == [ROBOTS_URL]
