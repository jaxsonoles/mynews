"""Source registry and parsers: response body -> RawItems.

Bodies are written by strangers. A parser skips entries it cannot read and raises
ParseError only when the whole body is unusable; it never raises anything else.
"""
import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

import feedparser
import yaml

from . import tuning
from .text import clean_text


class ParseError(Exception):
    pass


@dataclass(frozen=True)
class Source:
    id: str
    lane: str
    kind: str
    url: str
    every: int
    parser: str = ""
    match: str = ""
    cluster: str = "embed"      # "exact": one-of-a-kind items, never merged by similarity
    enabled: bool = True


@dataclass
class RawItem:
    ext_id: str
    url: str
    title: str
    summary: str = ""
    author: str = ""
    published_at: datetime | None = None
    domain: str = ""            # set when the URL's host is not the publisher
    extra: dict[str, Any] = field(default_factory=dict)


def load_sources(path: Path) -> list[Source]:
    rows = yaml.safe_load(path.read_text()) or []
    return [Source(**row) for row in rows]


# --- helpers ---------------------------------------------------------------

def _dt(value: Any) -> datetime | None:
    """Best-effort timestamp from epoch seconds, ISO strings or struct_time."""
    try:
        if value is None or isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            return datetime.fromtimestamp(value, UTC)
        if isinstance(value, str):
            d = datetime.fromisoformat(value.strip())
            return d if d.tzinfo else d.replace(tzinfo=UTC)
        return datetime(*value[:6], tzinfo=UTC)
    except (ValueError, TypeError, OverflowError, OSError):
        return None


def _s(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _json(body: bytes) -> Any:
    try:
        return json.loads(body)
    except (ValueError, UnicodeDecodeError) as e:
        raise ParseError(f"invalid JSON: {e}") from None


def _rows(data: Any, key: str | None = None) -> list[dict]:
    if key is not None:
        data = data.get(key) if isinstance(data, dict) else None
    if not isinstance(data, list):
        raise ParseError("unexpected JSON shape")
    return [r for r in data if isinstance(r, dict)]


# --- parsers ---------------------------------------------------------------

_HREF = re.compile(r'''href=["\'](https?://[^"\']+)["\']''', re.I)

def parse_feed(src: Source, body: bytes) -> list[RawItem]:
    feed = feedparser.parse(body)
    if feed.bozo and not feed.entries:
        raise ParseError(f"unreadable feed: {feed.get('bozo_exception')}")
    google_news = "news.google.com" in src.url
    techmeme = "techmeme.com" in src.url
    out = []
    for e in feed.entries:
        url, title = _s(e.get("link")), clean_text(_s(e.get("title")))
        if techmeme:
            # Techmeme links to its own page; the article it is about is the first
            # outside link in the description. Without it the story cannot be read
            # in the app or matched to the same article from another source.
            outside = next((u for u in _HREF.findall(_s(e.get("summary")))
                            if "techmeme.com" not in u), "")
            url = outside or url
        if not url or not title:
            continue
        summary, domain = clean_text(_s(e.get("summary")), tuning.SUMMARY_MAX_CHARS), ""
        if google_news:
            # Links are news.google.com redirects; the publisher is in <source>.
            publisher = e.get("source") or {}
            name = clean_text(_s(publisher.get("title")))
            if name and title.endswith(f" - {name}"):
                title = title[: -len(name) - 3].rstrip()
            host = re.sub(r"^https?://(www\.)?", "", _s(publisher.get("href"))).strip("/")
            domain, summary = host.lower(), ""
        out.append(RawItem(
            ext_id=_s(e.get("id")) or url, url=url, title=title, summary=summary,
            author=clean_text(_s(e.get("author")), 120), domain=domain,
            published_at=_dt(e.get("published_parsed") or e.get("updated_parsed")),
        ))
    return out


def parse_hn_algolia(src: Source, body: bytes) -> list[RawItem]:
    out = []
    for h in _rows(_json(body), "hits"):
        oid, title = str(h.get("objectID") or ""), clean_text(_s(h.get("title")))
        if not oid or not title:
            continue
        discuss = f"https://news.ycombinator.com/item?id={oid}"
        out.append(RawItem(
            ext_id=oid, url=_s(h.get("url")) or discuss, title=title,
            summary=clean_text(_s(h.get("story_text")), tuning.SUMMARY_MAX_CHARS),
            author=_s(h.get("author")), published_at=_dt(h.get("created_at_i")),
            extra={"points": h.get("points"), "comments": h.get("num_comments"),
                   "discussion": discuss},
        ))
    return out


def parse_lobsters(src: Source, body: bytes) -> list[RawItem]:
    out = []
    for r in _rows(_json(body)):
        sid, title = _s(r.get("short_id")), clean_text(_s(r.get("title")))
        discuss = _s(r.get("comments_url"))
        url = _s(r.get("url")) or discuss
        if not sid or not title or not url:
            continue
        out.append(RawItem(
            ext_id=sid, url=url, title=title,
            published_at=_dt(r.get("created_at")),
            extra={"points": r.get("score"), "comments": r.get("comment_count"),
                   "discussion": discuss, "tags": r.get("tags")},
        ))
    return out


def parse_hf_daily_papers(src: Source, body: bytes) -> list[RawItem]:
    out = []
    for r in _rows(_json(body)):
        p = r.get("paper") if isinstance(r.get("paper"), dict) else {}
        pid, title = _s(p.get("id")), clean_text(_s(p.get("title")) or _s(r.get("title")))
        if not pid or not title:
            continue
        out.append(RawItem(
            ext_id=pid, url=f"https://arxiv.org/abs/{pid}", title=title,
            summary=clean_text(_s(p.get("summary")), tuning.SUMMARY_MAX_CHARS),
            published_at=_dt(r.get("publishedAt") or p.get("publishedAt")),
            extra={"upvotes": p.get("upvotes"), "hf_page": f"https://huggingface.co/papers/{pid}"},
        ))
    return out


def parse_hf_models(src: Source, body: bytes) -> list[RawItem]:
    out = []
    for r in _rows(_json(body)):
        mid = _s(r.get("id")) or _s(r.get("modelId"))
        if not mid:
            continue
        task = _s(r.get("pipeline_tag"))
        out.append(RawItem(
            ext_id=mid, url=f"https://huggingface.co/{mid}",
            title=f"{mid}: trending model on Hugging Face" + (f" ({task})" if task else ""),
            published_at=_dt(r.get("createdAt")),
            extra={"likes": r.get("likes"), "downloads": r.get("downloads")},
        ))
    return out


def parse_federal_register(src: Source, body: bytes) -> list[RawItem]:
    out = []
    for r in _rows(_json(body), "results"):
        num, title = _s(r.get("document_number")), clean_text(_s(r.get("title")))
        url = _s(r.get("html_url"))
        if not num or not title or not url:
            continue
        out.append(RawItem(
            ext_id=num, url=url, title=title,
            summary=clean_text(_s(r.get("abstract")), tuning.SUMMARY_MAX_CHARS),
            published_at=_dt(r.get("publication_date")), extra={"type": r.get("type")},
        ))
    return out


def parse_devpost(src: Source, body: bytes) -> list[RawItem]:
    out = []
    for r in _rows(_json(body), "hackathons"):
        hid, title, url = str(r.get("id") or ""), clean_text(_s(r.get("title"))), _s(r.get("url"))
        if not hid or not title or not url:
            continue
        themes = ", ".join(_s(t.get("name")) for t in r.get("themes") or [] if isinstance(t, dict))
        out.append(RawItem(
            ext_id=hid, url=url, title=f"Hackathon: {title}",
            summary=clean_text(f"{_s(r.get('submission_period_dates'))}. Themes: {themes}. "
                               f"Prizes: {_s(r.get('prize_amount'))}", tuning.SUMMARY_MAX_CHARS),
        ))
    return out


def parse_openrouter(src: Source, body: bytes) -> list[RawItem]:
    """The full model list; the age cut in ingest keeps only newly listed models."""
    out = []
    for r in _rows(_json(body), "data"):
        mid, name = _s(r.get("id")), clean_text(_s(r.get("name")))
        created = _dt(r.get("created"))
        if not mid or not name or created is None:
            continue
        out.append(RawItem(
            ext_id=mid, url=f"https://openrouter.ai/{mid}", title=f"New model listed: {name}",
            summary=clean_text(_s(r.get("description")), tuning.SUMMARY_MAX_CHARS),
            published_at=created, extra={"pricing": r.get("pricing")},
        ))
    return out


_SITEMAP_URL = re.compile(rb"<url>(.*?)</url>", re.S)
_LOC = re.compile(rb"<loc>\s*(.*?)\s*</loc>", re.S)
_LASTMOD = re.compile(rb"<lastmod>\s*(.*?)\s*</lastmod>", re.S)


def parse_sitemap(src: Source, body: bytes) -> list[RawItem]:
    """Pages matching `match`, dated by <lastmod>. Titles are resolved at ingest."""
    try:
        want = re.compile(src.match) if src.match else None
    except re.error as e:
        raise ParseError(f"bad match pattern: {e}") from None
    out = []
    for block in _SITEMAP_URL.findall(body):
        loc, mod = _LOC.search(block), _LASTMOD.search(block)
        if not loc or not mod:
            continue
        url = loc.group(1).decode("utf-8", "replace")
        if want and not want.search(url):
            continue
        slug = url.rstrip("/").rsplit("/", 1)[-1]
        if not slug:
            continue
        out.append(RawItem(
            ext_id=url, url=url, title=slug.replace("-", " ").strip().capitalize(),
            published_at=_dt(mod.group(1).decode("ascii", "replace")),
            extra={"resolve_title": True},
        ))
    return out


PARSERS: dict[str, Callable[[Source, bytes], list[RawItem]]] = {
    "feed": parse_feed,
    "sitemap": parse_sitemap,
    "hn_algolia": parse_hn_algolia,
    "lobsters": parse_lobsters,
    "hf_daily_papers": parse_hf_daily_papers,
    "hf_models": parse_hf_models,
    "federal_register": parse_federal_register,
    "devpost": parse_devpost,
    "openrouter": parse_openrouter,
}


def parse(src: Source, body: bytes) -> list[RawItem]:
    fn = PARSERS.get(src.parser or src.kind)
    if fn is None:
        raise ParseError(f"no parser for {src.parser or src.kind!r}")
    try:
        return fn(src, body)
    except ParseError:
        raise
    except Exception as e:  # a parser bug must not take the worker down
        raise ParseError(f"{type(e).__name__}: {e}") from None
