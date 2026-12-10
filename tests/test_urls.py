"""Tests for newsdigest/urls.py: normalize_url is pure, so plain input -> output cases."""

import pytest

from newsdigest import config
from newsdigest.urls import normalize_url

CASES = [
    # (input, expected)
    # scheme + host lowercased, path case kept
    ("HTTPS://News.Example.COM/Story", "https://news.example.com/Story"),
    ("https://a.com/story#comments", "https://a.com/story"),  # fragment dropped
    ("http://a.com:80/story", "http://a.com/story"),  # default http port
    ("https://a.com:443/story", "https://a.com/story"),  # default https port
    ("https://a.com:8443/story", "https://a.com:8443/story"),  # non-default port kept
    ("https://a.com/story?utm_source=x&utm_medium=y&utm_campaign=z", "https://a.com/story"),
    ("https://a.com/story?utm_anything_new=1&id=5", "https://a.com/story?id=5"),  # any utm_*
    ("https://a.com/story?fbclid=abc", "https://a.com/story"),
    ("https://a.com/story?gclid=abc", "https://a.com/story"),
    ("https://a.com/story?mc_cid=1&mc_eid=2", "https://a.com/story"),
    ("https://a.com/story?ref=hn&ref_src=twsrc", "https://a.com/story"),
    ("https://a.com/story?source=rss&page=2", "https://a.com/story?page=2"),
    # look-alike names are not tracking params
    ("https://a.com/story?refresh=1&sources=x", "https://a.com/story?refresh=1&sources=x"),
    ("https://a.com/story?b=2&a=1", "https://a.com/story?a=1&b=2"),  # params sorted
    ("https://a.com/story?a=&b=1", "https://a.com/story?a=&b=1"),  # empty value kept
    ("https://a.com/story/", "https://a.com/story"),  # trailing slash removed
    ("https://a.com/", "https://a.com"),  # root slash removed too
    ("https://a.com", "https://a.com"),
    ("https://a.com/café/zürich/", "https://a.com/café/zürich"),  # unicode path survives
    ("https://a.com/story?utm_source=x#top", "https://a.com/story"),  # several rules at once
    # Audit fixes: the query is kept as written (no "=" added, no re-encoding), only sorted.
    ("https://a.com/item?123", "https://a.com/item?123"),  # bare key: no "=" added
    ("https://a.com/s?q=a%20b", "https://a.com/s?q=a%20b"),  # %20 not rewritten to +
    ("https://a.com/s?q=a+b", "https://a.com/s?q=a+b"),
    ("https://a.com/s?q=café", "https://a.com/s?q=café"),  # unicode not percent-encoded
    ("https://a.com/s?b=2&utm_source=x&a=1", "https://a.com/s?a=1&b=2"),
    # Tracking params are found in any case.
    ("https://a.com/s?UTM_SOURCE=x&id=1", "https://a.com/s?id=1"),
    ("https://a.com/s?FBCLID=abc&Ref=hn", "https://a.com/s"),
    (
        "https://news.crunchbase.com/venture/some-story",
        "https://news.crunchbase.com/venture/some-story",
    ),  # already normal: unchanged
]


@pytest.mark.parametrize(("url", "expected"), CASES)
def test_normalize_url(url: str, expected: str) -> None:
    assert normalize_url(url) == expected


@pytest.mark.parametrize("url", [url for url, _ in CASES])
def test_normalize_url_is_idempotent(url: str) -> None:
    once = normalize_url(url)
    assert normalize_url(once) == once


def test_root_with_and_without_slash_match() -> None:
    assert normalize_url("https://a.com/") == normalize_url("https://a.com")


def test_tracking_params_live_in_config_and_are_all_stripped() -> None:
    assert {"fbclid", "gclid", "ref", "source"} <= config.TRACKING_PARAMS
    for name in sorted(config.TRACKING_PARAMS):
        assert normalize_url(f"https://a.com/s?{name}=x&id=1") == "https://a.com/s?id=1", name
