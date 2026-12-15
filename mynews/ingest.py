"""RawItems -> items and stories.

Order of matching for a new item: same canonical URL, then same normalised title,
then nearest story by embedding. An exact match leaves the story's vector sum
alone: a duplicate says nothing new about what the story is.
"""
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from . import tuning
from .cluster import ActiveStories, pack, unpack
from .embed import Embedder
from .sources import RawItem, Source
from .text import canonical_url, domain_of, title_key, tokens
from .timeutil import iso, parse


@dataclass
class IngestResult:
    new_items: int = 0
    new_stories: int = 0
    updated: int = 0
    skipped: int = 0


@dataclass
class _Candidate:
    raw: RawItem
    title: str
    toks: list[str]
    canonical: str
    key: str
    published: datetime
    story_id: int | None = None
    vec: np.ndarray | None = None

    @property
    def matchable_title(self) -> bool:
        return len(self.toks) >= tuning.TITLE_KEY_MIN_TOKENS


def load_active(conn: sqlite3.Connection, now: datetime) -> ActiveStories:
    cutoff = iso(now - timedelta(hours=tuning.CLUSTER_ACTIVE_HOURS))
    active = ActiveStories()
    for r in conn.execute(
            "SELECT id, vec_sum, n_vec, last_item_at FROM stories "
            "WHERE last_item_at >= ? AND n_vec > 0", (cutoff,)):
        active.add(r["id"], unpack(r["vec_sum"]), r["n_vec"], parse(r["last_item_at"]).timestamp())
    return active


def is_known(conn: sqlite3.Connection, source_id: str, ext_id: str) -> bool:
    return conn.execute("SELECT 1 FROM items WHERE source_id = ? AND ext_id = ?",
                        (source_id, ext_id)).fetchone() is not None


def _exact_match(conn: sqlite3.Connection, c: _Candidate, now: datetime) -> int | None:
    url_cutoff = iso(now - timedelta(days=tuning.URL_MATCH_DAYS))
    r = conn.execute("SELECT story_id FROM items WHERE canonical_url = ? AND fetched_at >= ? "
                     "ORDER BY id LIMIT 1", (c.canonical, url_cutoff)).fetchone()
    if r is None and c.matchable_title:
        title_cutoff = iso(now - timedelta(hours=tuning.CLUSTER_ACTIVE_HOURS))
        r = conn.execute("SELECT story_id FROM items WHERE title_key = ? AND fetched_at >= ? "
                         "ORDER BY id LIMIT 1", (c.key, title_cutoff)).fetchone()
    return r["story_id"] if r else None


def _refresh_story(conn: sqlite3.Connection, story_id: int, published: str,
                   vec: np.ndarray | None) -> None:
    if vec is not None:
        old = conn.execute("SELECT vec_sum FROM stories WHERE id = ?", (story_id,)).fetchone()[0]
        conn.execute("UPDATE stories SET vec_sum = ?, n_vec = n_vec + 1 WHERE id = ?",
                     (pack(unpack(old) + vec) if old else pack(vec), story_id))
    conn.execute(
        "UPDATE stories SET last_item_at = max(last_item_at, :pub), "
        "n_items = (SELECT count(*) FROM items WHERE story_id = :id), "
        "n_domains = (SELECT count(DISTINCT domain) FROM items WHERE story_id = :id) "
        "WHERE id = :id", {"id": story_id, "pub": published})


def ingest(conn: sqlite3.Connection, src: Source, raw: list[RawItem], now: datetime,
           embedder: Embedder, active: ActiveStories) -> IngestResult:
    """Insert unseen items from one source and attach each to a story. Commits once."""
    res = IngestResult()
    oldest = now - timedelta(days=tuning.MAX_ITEM_AGE_DAYS)
    fetched = iso(now)

    candidates: list[_Candidate] = []
    seen: set[str] = set()
    for it in raw:
        title = it.title.strip()
        published = min(it.published_at or now, now)
        if not title or not it.url or not it.ext_id or it.ext_id in seen or published < oldest:
            res.skipped += 1
            continue
        seen.add(it.ext_id)
        if is_known(conn, src.id, it.ext_id):
            # Seen before: refresh counters such as points and comments.
            conn.execute("UPDATE items SET extra = ? WHERE source_id = ? AND ext_id = ?",
                         (json.dumps(it.extra, default=str), src.id, it.ext_id))
            res.updated += 1
            continue
        c = _Candidate(it, title, tokens(title), canonical_url(it.url), title_key(title), published)
        c.story_id = _exact_match(conn, c, now)
        candidates.append(c)

    to_embed = [c for c in candidates if c.story_id is None]
    for c, vec in zip(to_embed, embedder.embed([c.title for c in to_embed])):
        c.vec = vec

    # Items in one batch can duplicate each other, not only what is already stored.
    by_similarity = src.cluster != "exact"
    batch_url: dict[str, int] = {}
    batch_title: dict[str, int] = {}
    for c in candidates:
        pub_iso, ts = iso(c.published), c.published.timestamp()
        if c.story_id is None:
            c.story_id = batch_url.get(c.canonical)
        if c.story_id is None and c.matchable_title:
            c.story_id = batch_title.get(c.key)
        exact = c.story_id is not None
        if not exact and by_similarity:
            c.story_id = active.match(c.vec, ts)

        # The story's vector sum takes only similarity-clustered, non-duplicate items.
        joins_sum = by_similarity and not exact
        if c.story_id is None:
            c.story_id = conn.execute(
                "INSERT INTO stories (title, lane, sort_ts, first_seen_at, last_item_at) "
                "VALUES (?, ?, ?, ?, ?)", (c.title, src.lane, pub_iso, fetched, pub_iso)).lastrowid
            if joins_sum:
                active.add(c.story_id, c.vec, 1, ts)
            res.new_stories += 1
        elif joins_sum:
            active.update(c.story_id, c.vec, ts)

        conn.execute(
            "INSERT INTO items (source_id, ext_id, story_id, url, canonical_url, domain, title, "
            "title_key, summary, author, published_at, fetched_at, extra, vec) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (src.id, c.raw.ext_id, c.story_id, c.raw.url, c.canonical,
             c.raw.domain or domain_of(c.canonical), c.title, c.key, c.raw.summary, c.raw.author,
             pub_iso, fetched, json.dumps(c.raw.extra, default=str),
             pack(c.vec) if c.vec is not None else None))
        _refresh_story(conn, c.story_id, pub_iso, c.vec if joins_sum else None)
        batch_url.setdefault(c.canonical, c.story_id)
        if c.matchable_title:
            batch_title.setdefault(c.key, c.story_id)
        res.new_items += 1

    conn.execute("UPDATE sources SET items_total = items_total + ? WHERE id = ?",
                 (res.new_items, src.id))
    conn.commit()
    return res
