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
from .text import canonical_url, domain_of, is_web_url, title_key, tokens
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


_ACTIVE_ROW = ("SELECT id, vec_sum, n_vec, last_item_at, (SELECT group_concat(DISTINCT source_id) "
               "FROM items WHERE story_id = stories.id) AS sources FROM stories ")


def _add_row(active: ActiveStories, r: sqlite3.Row) -> None:
    if len(r["vec_sum"]) != tuning.EMBED_DIM * 4:
        return  # left over from another embedding model: not comparable, so not a candidate
    active.add(r["id"], unpack(r["vec_sum"]), r["n_vec"], parse(r["last_item_at"]).timestamp(),
               set((r["sources"] or "").split(",")) - {""})


def _revive(conn: sqlite3.Connection, active: ActiveStories, story_id: int) -> None:
    r = conn.execute(_ACTIVE_ROW + "WHERE id = ? AND n_vec > 0 AND merged_into IS NULL", (story_id,)).fetchone()
    if r:
        _add_row(active, r)


def load_active(conn: sqlite3.Connection, now: datetime) -> ActiveStories:
    cutoff = iso(now - timedelta(hours=tuning.CLUSTER_ACTIVE_HOURS))
    active = ActiveStories()
    # Sorted here, not in SQL: ORDER BY id makes SQLite walk the whole table by rowid
    # instead of using the index on last_item_at.
    rows = conn.execute(_ACTIVE_ROW + "WHERE last_item_at >= ? AND n_vec > 0 AND merged_into IS NULL",
                        (cutoff,)).fetchall()
    for r in sorted(rows, key=lambda r: r["id"]):
        _add_row(active, r)
    return active


def is_known(conn: sqlite3.Connection, source_id: str, ext_id: str) -> bool:
    return conn.execute("SELECT 1 FROM items WHERE source_id = ? AND ext_id = ?",
                        (source_id, ext_id)).fetchone() is not None


def _exact_match(conn: sqlite3.Connection, src: Source, c: _Candidate, now: datetime) -> int | None:
    """The story of an item with the same page or the same headline, if there is one.

    The URL match looks only at *other* sources. Canonical URLs drop the fragment, and
    a feed whose entries differ only by fragment (release notes on one page) would
    otherwise collapse into a single story that never surfaces again.
    """
    url_cutoff = iso(now - timedelta(days=tuning.URL_MATCH_DAYS))
    r = conn.execute("SELECT story_id FROM items WHERE canonical_url = ? AND source_id != ? "
                     "AND fetched_at >= ? ORDER BY id LIMIT 1",
                     (c.canonical, src.id, url_cutoff)).fetchone()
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


def _web_extra(extra: dict) -> str:
    """Item extras as JSON, with any link that is not http(s) removed."""
    clean = {k: v for k, v in extra.items()
             if not (k in ("discussion", "hf_page") and not (isinstance(v, str) and is_web_url(v)))}
    return json.dumps(clean, default=str)


def ingest(conn: sqlite3.Connection, src: Source, raw: list[RawItem], now: datetime,
           embedder: Embedder, active: ActiveStories) -> IngestResult:
    """Insert unseen items from one source and attach each to a story. Commits once.

    Reads and embedding come first and writes last, so the write lock is held only
    for the inserts: the API's saves never wait on the embedding model.
    """
    res = IngestResult()
    oldest = now - timedelta(days=tuning.MAX_ITEM_AGE_DAYS)
    # Same cutoff as load_active, to the second, so the index never holds a story a
    # reload would leave out.
    active_cutoff = parse(iso(now - timedelta(hours=tuning.CLUSTER_ACTIVE_HOURS)))
    fetched = iso(now)

    candidates: list[_Candidate] = []
    refresh: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    for it in raw:
        title = it.title.strip()
        published = min(it.published_at or now, now)
        if (not title or not it.ext_id or it.ext_id in seen or published < oldest
                or not is_web_url(it.url)):
            res.skipped += 1
            continue
        seen.add(it.ext_id)
        if is_known(conn, src.id, it.ext_id):
            # Seen before: refresh counters such as points and comments.
            refresh.append((_web_extra(it.extra), src.id, it.ext_id))
            res.updated += 1
            continue
        if len(candidates) >= tuning.MAX_NEW_ITEMS_PER_RUN:
            res.skipped += 1  # a flooding feed is taken in over several runs
            continue
        c = _Candidate(it, title, tokens(title), canonical_url(it.url), title_key(title), published)
        c.story_id = _exact_match(conn, src, c, now)
        candidates.append(c)

    to_embed = [c for c in candidates if c.story_id is None]
    vecs = embedder.embed([c.title for c in to_embed])
    if len(vecs) != len(to_embed):
        raise ValueError(f"embedder returned {len(vecs)} vectors for {len(to_embed)} titles")
    for c, vec in zip(to_embed, vecs):
        c.vec = vec

    conn.executemany("UPDATE items SET extra = ? WHERE source_id = ? AND ext_id = ?", refresh)
    by_similarity = src.cluster != "exact"
    batch_title: dict[str, int] = {}  # two entries of one feed can carry the same headline
    for c in candidates:
        pub_iso, ts = iso(c.published), c.published.timestamp()
        if c.story_id is None and c.matchable_title:
            c.story_id = batch_title.get(c.key)
        exact = c.story_id is not None
        close = None
        if not exact and by_similarity:
            c.story_id = active.match(c.vec, ts, src.id)
            if c.story_id is None:
                close = active.near(c.vec, ts, src.id)

        # The story's vector sum takes only similarity-clustered, non-duplicate items.
        joins_sum = by_similarity and not exact
        if c.story_id is None:
            # sort_ts is when the story first reached us, so Recent is a true arrival
            # stream: a new story always lands on top, whatever its publish date.
            c.story_id = conn.execute(
                "INSERT INTO stories (title, lane, sort_ts, first_seen_at, last_item_at) "
                "VALUES (?, ?, ?, ?, ?)", (c.title, src.lane, fetched, fetched, pub_iso)).lastrowid
            if joins_sum and c.published >= active_cutoff:
                active.add(c.story_id, c.vec, 1, ts, src.id)
            if close is not None:
                # Close, but not close enough to merge unseen: the model decides later.
                conn.execute("INSERT OR IGNORE INTO merge_candidates (story_id, other_id, score, "
                             "created_at) VALUES (?, ?, ?, ?)", (c.story_id, close[0], close[1], fetched))
            res.new_stories += 1
        elif joins_sum:
            active.update(c.story_id, c.vec, ts, src.id)
        else:
            active.touch(c.story_id, ts, src.id)

        conn.execute(
            "INSERT INTO items (source_id, ext_id, story_id, url, canonical_url, domain, title, "
            "title_key, summary, author, published_at, fetched_at, extra, vec) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (src.id, c.raw.ext_id, c.story_id, c.raw.url, c.canonical,
             c.raw.domain or domain_of(c.canonical), c.title, c.key, c.raw.summary, c.raw.author,
             pub_iso, fetched, _web_extra(c.raw.extra),
             pack(c.vec) if c.vec is not None else None))
        _refresh_story(conn, c.story_id, pub_iso, c.vec if joins_sum else None)
        if exact and c.story_id not in active and c.published >= active_cutoff:
            _revive(conn, active, c.story_id)  # a fresh duplicate brought an old story back
        if c.matchable_title:
            batch_title.setdefault(c.key, c.story_id)
        res.new_items += 1

    conn.execute("UPDATE sources SET items_total = items_total + ? WHERE id = ?",
                 (res.new_items, src.id))
    conn.commit()
    return res
