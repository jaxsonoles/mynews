"""Read an article inside the app, in one consistent layout.

The article is fetched from its publisher when the reader opens it (or just ahead of
time for the stories on Top), reduced to plain blocks of text, and cached for their
own reading. Three limits are deliberate:

- It reads only what the publisher serves to anyone: no logins, no paywall
  workarounds. A page that yields only a teaser is reported as partial.
- The text is for one reader on the tailnet. It is never republished, and the
  cache is dropped after a month unless the story was saved.
- Output is plain text blocks. No markup from the page is kept, so nothing fetched
  can run or restyle anything in the app.
"""
import asyncio
import json
import sqlite3
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timedelta

warnings.filterwarnings("ignore", message="SOCKS support in urllib3")  # optional extra we do not use
import trafilatura  # noqa: E402

from . import trust, tuning  # noqa: E402
from .fetch import Fetcher  # noqa: E402
from .text import clean_text, domain_of, is_web_url  # noqa: E402
from .timeutil import iso  # noqa: E402

MAX_BLOCKS = 400
MAX_CHARS = 80_000
FULL_WORDS = 150       # fewer than this is a teaser, a stub or a paywall
RETRY_UNAVAILABLE_HOURS = 2
# Links that are redirects or wrappers, not the article itself.
UNREADABLE_HOSTS = ("news.google.com", "news.ycombinator.com", "youtube.com", "youtu.be", "x.com",
                    "twitter.com")


@dataclass
class Article:
    status: str                      # ok | partial | empty | unavailable | error
    title: str = ""
    byline: str = ""
    blocks: list[dict] = field(default_factory=list)   # {"t": "p"|"h"|"li"|"q", "x": text}
    words: int = 0


def to_blocks(markdown: str) -> list[dict]:
    """Turn extracted text into typed blocks. Only four kinds exist, all plain text."""
    blocks: list[dict] = []
    size = 0
    for raw in markdown.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            kind, text = "h", line.lstrip("#").strip()
        elif line.startswith(("- ", "* ", "• ")):
            kind, text = "li", line[2:].strip()
        elif line.startswith(">"):
            kind, text = "q", line.lstrip("> ").strip()
        else:
            kind, text = "p", line
        text = clean_text(text.replace("**", "").replace("__", ""))
        if not text:
            continue
        if not blocks and kind != "p" and len(text.split()) < 4 and kind != "h":
            continue  # page furniture before the article starts: "Published", "Share", "Listen"
        size += len(text)
        if len(blocks) >= MAX_BLOCKS or size > MAX_CHARS:
            break
        blocks.append({"t": kind, "x": text})
    return blocks


def extract(html: bytes | str, url: str = "") -> Article:
    """Pull the readable article out of a page. Never raises.

    Parsing cost grows with the size of the page, and a page built to be slow took
    minutes, so an oversized page is refused before it is parsed.
    """
    tags = html.count(b"<" if isinstance(html, bytes) else "<")
    if len(html) > tuning.READER_MAX_HTML_BYTES or tags > tuning.READER_MAX_TAGS:
        return Article("error")
    try:
        text = trafilatura.extract(html, url=url or None, output_format="markdown",
                                   include_comments=False, include_tables=False, include_images=False,
                                   include_links=False, favor_precision=True) or ""
        meta = trafilatura.extract_metadata(html) if text else None
    except Exception:  # a parser crash on a hostile page is an unreadable page, nothing more
        return Article("error")
    blocks = to_blocks(text)
    words = sum(len(b["x"].split()) for b in blocks)
    status = "ok" if words >= FULL_WORDS else "partial" if words >= 40 else "empty"
    return Article(status, clean_text(getattr(meta, "title", "") or "", 300),
                   clean_text(getattr(meta, "author", "") or "", 160), blocks, words)


def readable(url: str) -> bool:
    host = domain_of(url)
    return is_web_url(url) and not any(host == h or host.endswith("." + h) for h in UNREADABLE_HOSTS)


def candidates(conn: sqlite3.Connection, story_id: int) -> list[sqlite3.Row]:
    """A story's items that can be read, most trusted outlet first, one per outlet."""
    rows = conn.execute("SELECT id, url, domain, title, published_at FROM items WHERE story_id = ? "
                        "ORDER BY id", (story_id,)).fetchall()
    rows = [r for r in rows if readable(r["url"])]
    rows.sort(key=lambda r: -trust.trust(r["domain"]))
    seen, out = set(), []
    for r in rows:
        if r["domain"] not in seen:
            seen.add(r["domain"])
            out.append(r)
    return out


def cached(conn: sqlite3.Connection, item_id: int, now: datetime | None = None) -> Article | None:
    r = conn.execute("SELECT status, title, byline, blocks, words, fetched_at FROM articles "
                     "WHERE item_id = ?", (item_id,)).fetchone()
    if r is None:
        return None
    if r["status"] == "unavailable" and now is not None \
            and r["fetched_at"] < iso(now - timedelta(hours=RETRY_UNAVAILABLE_HOURS)):
        return None  # a failed fetch is remembered for a while, not forever
    try:
        blocks = json.loads(r["blocks"])
    except ValueError:
        blocks = []
    return Article(r["status"], r["title"], r["byline"], blocks if isinstance(blocks, list) else [], r["words"])


async def load(conn: sqlite3.Connection, fetcher: Fetcher, item: sqlite3.Row, now: datetime) -> Article:
    """The article for one item: from the cache, or fetched once and cached."""
    hit = cached(conn, item["id"], now)
    if hit is not None:
        return hit
    # Article links come from feeds: only public addresses, a short deadline, and the
    # parsing off the event loop so one heavy page cannot stall the app.
    res = await fetcher.get(item["url"], public_only=True, deadline=tuning.READER_FETCH_SECONDS)
    art = await asyncio.to_thread(extract, res.body, item["url"]) if res.body is not None \
        else Article("unavailable")
    conn.execute(
        "INSERT OR REPLACE INTO articles (item_id, url, status, title, byline, blocks, words, fetched_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (item["id"], item["url"], art.status, art.title, art.byline, json.dumps(art.blocks), art.words, iso(now)))
    conn.commit()
    return art


async def read_story(conn: sqlite3.Connection, fetcher: Fetcher, story_id: int, now: datetime,
                     item_id: int | None = None, tries: int = 3) -> tuple[sqlite3.Row | None, Article, list]:
    """The best readable version of a story: (item used, article, every readable outlet).

    Outlets are tried in order of trust until one yields a full article; a teaser is
    kept only as a fallback. With `item_id` exactly that outlet is read.
    """
    options = candidates(conn, story_id)
    order = [o for o in options if o["id"] == item_id] if item_id is not None else options[:tries]
    best: tuple[sqlite3.Row | None, Article] = (None, Article("unavailable"))
    for item in order:
        art = await load(conn, fetcher, item, now)
        if art.status == "ok":
            return item, art, options
        if art.words > best[1].words or best[0] is None:
            best = (item, art)
    return best[0], best[1], options


async def prefetch(conn: sqlite3.Connection, fetcher: Fetcher, story_ids: list[int], now: datetime,
                   limit: int = tuning.READER_PREFETCH_PER_TICK) -> int:
    """Fetch ahead for stories about to be shown, so opening one is instant."""
    done = 0
    for story_id in story_ids:
        if done >= limit:
            break
        options = candidates(conn, story_id)
        if not options or cached(conn, options[0]["id"], now) is not None:
            continue
        await load(conn, fetcher, options[0], now)
        done += 1
    return done


def forget(conn: sqlite3.Connection, now: datetime) -> int:
    """Drop cached articles past their keep time, except for saved stories."""
    old = iso(now - timedelta(days=tuning.ARTICLE_RETENTION_DAYS))
    return conn.execute(
        "DELETE FROM articles WHERE fetched_at < ? AND item_id NOT IN ("
        "SELECT i.id FROM items i JOIN saved s ON s.story_id = i.story_id)", (old,)).rowcount
