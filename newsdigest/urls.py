"""
WHAT: Turn a URL into one canonical form so the same story URL always compares equal.
INPUT:  str — article URL from a connector (via cleaning.py)
OUTPUT: str — normalized URL, stored on Article and used by dedup and grounding
WHY:    feeds add tracking params, ports and slashes that differ per link; stripping them
        lets exact-URL duplicates merge before any fuzzy matching.
"""

from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

TRACKING_PARAMS = frozenset({"fbclid", "gclid", "mc_cid", "mc_eid", "ref", "ref_src", "source"})
DEFAULT_PORTS = {"http": "80", "https": "443"}


def is_tracking_param(name: str) -> bool:
    return name.startswith("utm_") or name in TRACKING_PARAMS


def normalize_url(url: str) -> str:
    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower()
    host = parts.netloc.lower()
    default_port = DEFAULT_PORTS.get(scheme)
    if default_port:
        host = host.removesuffix(f":{default_port}")
    # DATA: "b=2&utm_source=x&a=1" -> [("a", "1"), ("b", "2")] -> "a=1&b=2"
    params = parse_qsl(parts.query, keep_blank_values=True)
    kept_params = sorted((name, value) for name, value in params if not is_tracking_param(name))
    path = parts.path.rstrip("/")
    # The empty last field drops the #fragment.
    return urlunsplit((scheme, host, path, urlencode(kept_params), ""))
