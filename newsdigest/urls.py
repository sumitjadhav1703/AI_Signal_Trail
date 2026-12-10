"""
WHAT: Turn a URL into one canonical form so the same story URL always compares equal.
INPUT:  str — article URL from a connector (via cleaning.py)
OUTPUT: str — normalized URL, stored on Article and used by dedup and grounding
WHY:    feeds add tracking params, ports and slashes that differ per link; stripping them
        lets exact-URL duplicates merge before any fuzzy matching.
"""

from urllib.parse import urlsplit, urlunsplit

from newsdigest.config import TRACKING_PARAMS

DEFAULT_PORTS = {"http": "80", "https": "443"}


def is_tracking_param(pair: str) -> bool:
    # Lowercased so "UTM_SOURCE=x" and "FBCLID=abc" are stripped too.
    name = pair.split("=", 1)[0].lower()
    return name.startswith("utm_") or name in TRACKING_PARAMS


def normalize_url(url: str) -> str:
    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower()
    host = parts.netloc.lower()
    default_port = DEFAULT_PORTS.get(scheme)
    if default_port:
        host = host.removesuffix(f":{default_port}")
    # DATA: "b=2&utm_source=x&a=1" -> ["a=1", "b=2"] -> "a=1&b=2"
    # Raw pairs, not parsed and re-encoded: "?123" and "%20" must stay exactly as written.
    pairs = [pair for pair in parts.query.split("&") if pair]
    kept_pairs = sorted(pair for pair in pairs if not is_tracking_param(pair))
    path = parts.path.rstrip("/")
    # The empty last field drops the #fragment.
    return urlunsplit((scheme, host, path, "&".join(kept_pairs), ""))
