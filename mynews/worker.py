"""The polling loop: due sources -> fetch -> parse -> ingest. One failing source never stops a run."""
import asyncio
import logging
import sqlite3
from datetime import datetime, timedelta

import httpx

from . import brain, explain, ideas, learn, merge, notify, novelty, profile, ranker, reader, triage, tuning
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
                         items: list[RawItem], now: datetime) -> tuple[list[RawItem], bool]:
    """Fetch real titles for new URL-only items, a few per run.

    Returns (items to ingest, deferred). `deferred` means some new pages were left
    for a later run, so the caller must not store this response's validators: a 304
    next time would hide them for good.
    """
    oldest = now - timedelta(days=tuning.MAX_ITEM_AGE_DAYS)
    out, budget, deferred = [], tuning.RESOLVE_TITLES_PER_RUN, False
    for it in items:
        if not it.extra.get("resolve_title"):
            out.append(it)
            continue
        if is_known(conn, src.id, it.ext_id) or (it.published_at and it.published_at < oldest):
            continue
        if budget == 0:
            deferred = True
            continue
        budget -= 1
        title = await fetcher.page_title(it.url)
        if title:
            it.title = title
        it.extra.pop("resolve_title", None)
        out.append(it)
    return out, deferred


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
                items, deferred = await resolve_titles(conn, fetcher, src, parse(src, res.body), now)
                if deferred:
                    res.etag = res.last_modified = None
                out = ingest(conn, src, items, now, embedder, active)
                if out.new_items:
                    log.info("%s: %d new items, %d new stories", src.id, out.new_items,
                             out.new_stories)
            except ParseError as e:
                status = f"parse error: {e}"[:120]
            except Exception as e:
                conn.rollback()
                # The index may now hold stories the rollback removed; SQLite will hand
                # their ids to the next new story. Rebuild it from what is really stored.
                active = load_active(conn, now)
                log.exception("%s: ingest failed", src.id)
                status = f"ingest error: {type(e).__name__}"
        record(conn, src, res, status, now)
        statuses[src.id] = status
    return statuses


def prune(conn: sqlite3.Connection, now: datetime) -> int:
    """Once a day, drop what is no longer used: item vectors past the ranking horizon
    and the payloads of finished model jobs. Stories, items and the ledger stay."""
    day = iso(now)[:10]
    done = conn.execute("SELECT value FROM kv WHERE key = 'pruned_on'").fetchone()
    if done and done[0] == day:
        return 0
    old = iso(now - timedelta(days=tuning.VECTOR_RETENTION_DAYS))
    # Stories the reader reacted to keep their vectors: the personal model learns from them.
    n = conn.execute(
        "UPDATE items SET vec = NULL WHERE vec IS NOT NULL AND fetched_at < ? AND story_id NOT IN ("
        "SELECT id FROM stories WHERE vote != 0 OR dismissed = 1 UNION SELECT story_id FROM saved "
        f"UNION SELECT story_id FROM events WHERE story_id IS NOT NULL AND {ranker.ENGAGED})",
        (old,)).rowcount
    reader.forget(conn, now)
    notify.forget(conn, now)
    conn.execute("UPDATE llm_jobs SET payload = '{}' WHERE status != 'queued' AND created_at < ?", (old,))
    conn.execute("DELETE FROM merge_candidates WHERE status != 'pending' AND created_at < ?", (old,))
    conn.execute("INSERT INTO kv (key, value) VALUES ('pruned_on', ?) "
                 "ON CONFLICT (key) DO UPDATE SET value = excluded.value", (day,))
    conn.commit()
    return n


def handlers(embedder: Embedder) -> dict[str, brain.Handler]:
    return {"triage": triage.Triage(), "merge": merge.Judge(), "mute_check": triage.MuteCheck(),
            "baseline": ideas.Baseline(embedder), "ideate": ideas.Ideate(embedder),
            "obvious_check": ideas.ObviousCheck(), "brief": learn.Brief(),
            "judge_ideas": ideas.Judge(),
            "profile_review": profile.Review(), "rate_concepts": learn.Rate()}


_ranked = {"at": None, "newest_item": -1}


def rank_if_due(conn: sqlite3.Connection, now: datetime, force: bool = False) -> int:
    """Rescore stories when something changed, or every few minutes for time decay.

    Ranking rewrites a row per recent story. Doing that on every 30-second pass was
    about 2 GB of disk writes a day for scores that had barely moved. The API raises
    the `rank_dirty` flag when the reader votes, hides, saves or edits the profile.
    """
    newest = conn.execute("SELECT coalesce(max(id), 0) FROM items").fetchone()[0]
    dirty = conn.execute("SELECT 1 FROM kv WHERE key = 'rank_dirty'").fetchone() is not None
    since = (now - _ranked["at"]).total_seconds() if _ranked["at"] else None
    changed = dirty or newest != _ranked["newest_item"]
    due = (force or since is None or since < 0            # first pass, or the clock stepped back
           or since >= tuning.RANK_MAX_GAP_SECONDS
           or (changed and since >= tuning.RANK_MIN_GAP_SECONDS))
    if not due:
        return 0
    raised = conn.execute("SELECT value FROM kv WHERE key = 'rank_dirty'").fetchone()
    scored = ranker.tick(conn, now)
    # Cleared only after the pass succeeded, and only if nobody raised it again meanwhile:
    # a vote that lands during the pass still gets its own re-rank.
    if raised:
        conn.execute("DELETE FROM kv WHERE key = 'rank_dirty' AND value = ?", (raised[0],))
    conn.commit()
    _ranked.update(at=now, newest_item=newest)
    return scored


async def maintain(conn: sqlite3.Connection, fetcher: Fetcher, embedder: Embedder,
                   now: datetime | None = None, caller: brain.Caller = brain.call,
                   sender: notify.Sender | None = None) -> None:
    """Everything after polling: score stories, fetch explainers and articles ahead, plan
    model work, send notifications, and spend at most one model call. Each step is
    independent; a failure in one must not skip the rest."""
    now = now or utcnow()

    async def step(name: str, fn):
        try:
            result = fn()
            return await result if asyncio.iscoroutine(result) else result
        except Exception:
            conn.rollback()
            log.exception("%s step failed", name)
            return None
        finally:
            # SQLite has one write lock. A step that wrote and returned without committing
            # would keep it through the sleep that follows, and every tap in the app (save,
            # vote, dismiss) would wait behind the worker. No step may leave one open.
            if conn.in_transaction:
                conn.commit()

    edited = await step("profile", lambda: profile.embed_pending(conn, embedder))
    await step("rank", lambda: rank_if_due(conn, now, force=bool(edited)))
    await step("explain", lambda: explain.resolve(conn, fetcher, now))
    await step("read ahead", lambda: reader.prefetch(
        conn, fetcher, ranker.big(conn, now) + [i for i, _ in ranker.top(conn, now)], now))
    await step("prior art", lambda: novelty.search_next(conn, fetcher, now))
    for name, plan in (("triage", triage.plan), ("merges", merge.plan),
                       ("mute checks", triage.plan_mute_check), ("idea baseline", ideas.plan_baseline),
                       ("ideas", ideas.plan_generation), ("obvious check", ideas.plan_obvious_check),
                       ("judging", ideas.plan_judging), ("brief", learn.plan_brief),
                       ("profile review", profile.plan_review), ("concept ratings", learn.plan_rating)):
        await step(f"plan {name}", lambda plan=plan: plan(conn, now))
    await step("prune", lambda: prune(conn, now))
    # Before the model call, which can take minutes: a notification should not wait on it.
    await step("plan notifications", lambda: notify.plan(conn, now))
    if sender is not None:
        sent = await step("notify", lambda: notify.deliver(conn, fetcher, sender, now))
        if sent:
            log.info("notification: %s", sent)
    # The CLI call blocks for seconds (minutes for the idea judge); keep it off the event loop.
    done = await step("model", lambda: asyncio.to_thread(
        brain.run_next, conn, handlers(embedder), now, caller))
    if done:
        log.info("model job: %s", done)


async def run_forever(cfg: Config) -> None:
    conn = open_db(cfg.db_path)
    sources = load_sources(cfg.sources_path)
    sync_sources(conn, sources)
    was = conn.execute("SELECT value FROM kv WHERE key = 'embed_model'").fetchone()
    if was and was[0] != tuning.EMBED_MODEL:
        # Old vectors cannot be compared with new ones. The profile is re-embedded now;
        # stories keep their old vectors and drop out of matching and ranking as they age.
        log.warning("embedding model changed from %s to %s: re-embedding the profile; "
                    "recalibrate with spikes/calibrate_cluster.py", was[0], tuning.EMBED_MODEL)
        conn.execute("UPDATE profile_entries SET vec = NULL")
    conn.execute("INSERT INTO kv (key, value) VALUES ('embed_model', ?) ON CONFLICT (key) "
                 "DO UPDATE SET value = excluded.value", (tuning.EMBED_MODEL,))
    conn.commit()
    interrupted = brain.recover(conn, utcnow())
    if interrupted:
        log.warning("%d model job(s) were interrupted by the last shutdown", interrupted)
    if profile.seed(conn, cfg.profile_seed, utcnow()):
        log.info("profile seeded from %s", cfg.profile_seed)
    embedder = FastEmbedder(cfg.model_cache)
    sender = notify.try_sender(cfg.push_key, cfg.push_contact)
    if notify.recover(conn):
        log.warning("a notification cut off by the last shutdown will be sent again")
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
            await maintain(conn, fetcher, embedder, sender=sender)
            await asyncio.sleep(tuning.WORKER_TICK_SECONDS)
