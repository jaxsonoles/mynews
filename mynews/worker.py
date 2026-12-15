"""The polling loop: due sources -> fetch -> parse -> ingest. One failing source never stops a run."""
import asyncio
import logging
import sqlite3
from datetime import datetime, timedelta

import httpx

from . import tuning
from .config import Config
from .db import open_db
from .embed import Embedder, FastEmbedder
from .fetch import Fetcher, FetchResult, next_due
from .ingest import ingest, is_known, load_active
from .sources import ParseError, RawItem, Source, load_sources, parse
from .timeutil import iso, now as utcnow

log = logging.getLogger("mynews.worker")


def sync_sources(conn: sqlite3.Connection, sources: list[Source]) -> None:
    """Make the table match sources.yaml, keeping each source's fetch state."""
    for s in sources:
        conn.execute(
            "INSERT INTO sources (id, lane, kind, parser, url, every_min, enabled) "
            "VALUES (:id, :lane, :kind, :parser, :url, :every, :enabled) "
            "ON CONFLICT (id) DO UPDATE SET lane = :lane, kind = :kind, parser = :parser, "
            "url = :url, every_min = :every, enabled = :enabled",
            {"id": s.id, "lane": s.lane, "kind": s.kind, "parser": s.parser, "url": s.url,
             "every": s.every, "enabled": int(s.enabled)})
    ids = [s.id for s in sources]
    conn.execute(f"UPDATE sources SET enabled = 0 WHERE id NOT IN ({','.join('?' * len(ids))})", ids)
    conn.commit()


def due_sources(conn: sqlite3.Connection, sources: list[Source], now: datetime) -> list[Source]:
    due = {r["id"] for r in conn.execute(
        "SELECT id FROM sources WHERE enabled = 1 AND (next_due_at IS NULL OR next_due_at <= ?)",
        (iso(now),))}
    return [s for s in sources if s.enabled and s.id in due]


def record(conn: sqlite3.Connection, src: Source, res: FetchResult, status: str,
           now: datetime) -> None:
    ok = status in ("ok", "not modified")
    row = conn.execute("SELECT fail_count FROM sources WHERE id = ?", (src.id,)).fetchone()
    fails = 0 if ok else row["fail_count"] + 1
    conn.execute(
        "UPDATE sources SET last_fetch_at = :now, last_status = :status, fail_count = :fails, "
        "next_due_at = :due, last_ok_at = CASE WHEN :ok THEN :now ELSE last_ok_at END, "
        "etag = CASE WHEN :ok THEN :etag ELSE etag END, "
        "last_modified = CASE WHEN :ok THEN :lm ELSE last_modified END WHERE id = :id",
        {"id": src.id, "now": iso(now), "status": status, "fails": fails, "ok": int(ok),
         "due": iso(next_due(now, src.every, fails)), "etag": res.etag, "lm": res.last_modified})
    conn.commit()


async def resolve_titles(conn: sqlite3.Connection, fetcher: Fetcher, src: Source,
                         items: list[RawItem], now: datetime) -> list[RawItem]:
    """Fetch real titles for new URL-only items; keep at most a few per run."""
    oldest = now - timedelta(days=tuning.MAX_ITEM_AGE_DAYS)
    out, budget = [], tuning.RESOLVE_TITLES_PER_RUN
    for it in items:
        if not it.extra.get("resolve_title"):
            out.append(it)
            continue
        if is_known(conn, src.id, it.ext_id) or (it.published_at and it.published_at < oldest):
            continue
        if budget == 0:
            continue  # picked up on a later run
        budget -= 1
        title = await fetcher.page_title(it.url)
        if title:
            it.title = title
        it.extra.pop("resolve_title", None)
        out.append(it)
    return out


async def run_once(conn: sqlite3.Connection, sources: list[Source], fetcher: Fetcher,
                   embedder: Embedder, now: datetime | None = None) -> dict[str, str]:
    """Poll every due source once. Returns {source id: status}."""
    now = now or utcnow()
    due = due_sources(conn, sources, now)
    if not due:
        return {}
    state = {r["id"]: r for r in conn.execute("SELECT id, etag, last_modified FROM sources")}
    sem = asyncio.Semaphore(tuning.FETCH_CONCURRENCY)

    async def fetch(src: Source) -> FetchResult:
        async with sem:
            try:
                return await fetcher.get(src.url, state[src.id]["etag"],
                                         state[src.id]["last_modified"])
            except Exception as e:
                return FetchResult(f"{type(e).__name__}: {e}"[:120])

    results = await asyncio.gather(*(fetch(s) for s in due))
    active = load_active(conn, now)
    statuses = {}
    for src, res in zip(due, results):
        status = res.status
        if res.body is not None:
            try:
                items = await resolve_titles(conn, fetcher, src, parse(src, res.body), now)
                out = ingest(conn, src, items, now, embedder, active)
                if out.new_items:
                    log.info("%s: %d new items, %d new stories", src.id, out.new_items,
                             out.new_stories)
            except ParseError as e:
                status = f"parse error: {e}"[:120]
            except Exception as e:
                conn.rollback()
                log.exception("%s: ingest failed", src.id)
                status = f"ingest error: {type(e).__name__}"
        record(conn, src, res, status, now)
        statuses[src.id] = status
    return statuses


async def run_forever(cfg: Config) -> None:
    conn = open_db(cfg.db_path)
    sources = load_sources(cfg.sources_path)
    sync_sources(conn, sources)
    embedder = FastEmbedder(cfg.model_cache)
    async with httpx.AsyncClient(headers={"User-Agent": cfg.user_agent}, timeout=25,
                                 follow_redirects=True) as client:
        fetcher = Fetcher(client)
        log.info("worker started: %d sources enabled", sum(s.enabled for s in sources))
        while True:
            try:
                statuses = await run_once(conn, sources, fetcher, embedder)
                bad = {k: v for k, v in statuses.items() if v not in ("ok", "not modified")}
                if bad:
                    log.warning("failed sources: %s", bad)
            except Exception:
                log.exception("cycle failed")
            await asyncio.sleep(tuning.WORKER_TICK_SECONDS)
