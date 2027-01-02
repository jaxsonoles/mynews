"""URL canonicalisation and title normalisation. Pure functions."""
import hashlib
import html
import re
import unicodedata
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

_TRACKING_PREFIXES = ("utm_", "pk_", "mtm_")
_TRACKING_NAMES = frozenset({
    "fbclid", "gclid", "dclid", "msclkid", "yclid", "igshid", "mc_cid", "mc_eid",
    "ref", "ref_src", "ref_url", "cmpid", "ocid", "smid", "ito", "at_medium",
    "at_campaign", "at_custom1", "at_custom2", "at_custom3", "at_custom4",
    "guccounter", "guce_referrer", "guce_referrer_sig", "share", "sh", "si",
})
_ARXIV = re.compile(
    r"^/(?:abs|pdf)/(\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?(?:\.pdf)?$")
_TAG = re.compile(r"<[^>]*>")
_SPACE = re.compile(r"\s+")
_WORD = re.compile(r"\w+")


def _is_tracking(name: str) -> bool:
    n = name.lower()
    return n in _TRACKING_NAMES or n.startswith(_TRACKING_PREFIXES)


def canonical_url(url: str) -> str:
    """Map URLs that point at the same page to one string.

    Used only for matching; the original URL is what gets linked. Idempotent:
    canonical_url(canonical_url(u)) == canonical_url(u). Anything that is not a
    parseable http(s) URL is returned stripped and otherwise untouched.
    """
    raw = url.strip()
    try:
        parts = urlsplit(raw)
        port = parts.port
        host = parts.hostname
    except ValueError:
        return raw
    if parts.scheme.lower() not in ("http", "https") or not host:
        return raw
    host = host.lower().rstrip(".")
    while host.startswith("www."):
        host = host[4:]
    if not host:
        return raw

    path = re.sub(r"/{2,}", "/", parts.path).rstrip("/")
    pairs = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
             if not _is_tracking(k)]

    if host in ("arxiv.org", "export.arxiv.org"):
        m = _ARXIV.match(path)
        if m:
            return f"https://arxiv.org/abs/{m.group(1)}"
    if host == "youtu.be" and path.count("/") == 1 and len(path) > 1:
        host, pairs, path = "youtube.com", [("v", path[1:])], "/watch"
    if host in ("youtube.com", "m.youtube.com") and path == "/watch":
        host = "youtube.com"
        pairs = [(k, v) for k, v in pairs if k == "v"]

    netloc = f"[{host}]" if ":" in host else host
    if port not in (None, 80, 443):
        netloc = f"{netloc}:{port}"
    try:
        out = urlunsplit(("https", netloc, path, urlencode(sorted(pairs)), ""))
        urlsplit(out)
    except (ValueError, UnicodeError):
        return raw
    return out


def is_web_url(url: object) -> bool:
    """True for http(s) links only. Feeds can carry javascript: and data: URLs."""
    if not isinstance(url, str):
        return False
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return False
    return parts.scheme.lower() in ("http", "https") and bool(parts.hostname)


def domain_of(url: str) -> str:
    try:
        host = urlsplit(url).hostname or ""
    except ValueError:
        return ""
    host = host.lower()
    while host.startswith("www."):
        host = host[4:]
    return host


def clean_text(s: str | None, limit: int | None = None) -> str:
    """Strip markup and collapse whitespace. Output is plain text, never HTML."""
    if not s:
        return ""
    # A "<" after the last ">" opens no tag. Looking for its end at each one took minutes
    # on a page with a million of them, with the whole process waiting.
    end = s.rfind(">") + 1
    out = _SPACE.sub(" ", html.unescape(_TAG.sub(" ", s[:end]) + s[end:])).strip()
    if limit is not None and len(out) > limit:
        out = out[:limit].rstrip() + "…"
    return out


def tokens(title: str) -> list[str]:
    return _WORD.findall(unicodedata.normalize("NFKC", title).casefold())


def title_key(title: str) -> str:
    """Hash of the title with case, punctuation and spacing removed."""
    return hashlib.blake2b(" ".join(tokens(title)).encode(), digest_size=12).hexdigest()

