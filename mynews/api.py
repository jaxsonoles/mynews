"""HTTP API and static frontend. No model calls. Its only outbound request is the
reader fetching an article that was opened (mynews/reader.py)."""
import asyncio
import ipaddress
import json
import time
from contextlib import asynccontextmanager
import re
import sqlite3
from pathlib import Path
from typing import Iterator
from urllib.parse import quote_plus, urlsplit

import httpx
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import brain, explain, ideas, learn, merge, notify, profile, ranker, reader, trust, tuning
from .config import Config, load
from .db import connect, open_db
from .fetch import Fetcher
from .timeutil import iso, now as utcnow

LANES = ("ai", "labs", "analysis", "papers", "code", "world", "ideas")
ITEMS_PER_STORY = 6
_CURSOR = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)\|(\d+)$")
_FTS_WORD = re.compile(r"\w+")
# Dismissed stories are gone. A story the model confirmed as a muted topic shows only
# when its impact is overriding; a mere suspect stays visible here.
VISIBLE = ("merged_into IS NULL AND dismissed = 0 "
           f"AND (muted < 2 OR coalesce(impact, 0) >= {tuning.IMPACT_OVERRIDE})")
STREAM_SECONDS = 300


class VoteIn(BaseModel):
    value: int = Field(ge=-1, le=1)


class ProfileIn(BaseModel):
    kind: str = Field(pattern="^(" + "|".join(profile.KINDS) + ")$")
    text: str = Field(min_length=1, max_length=profile.MAX_TEXT)
    weight: float = Field(default=1.0, ge=0.0, le=2.0)


class ProfilePatch(BaseModel):
    text: str | None = Field(default=None, min_length=1, max_length=profile.MAX_TEXT)
    weight: float | None = Field(default=None, ge=0.0, le=2.0)
    status: str | None = Field(default=None, pattern="^(active|dismissed)$")


class IdeaPatch(BaseModel):
    status: str = Field(pattern="^(" + "|".join(ideas.STATUSES) + ")$")
    reason: str = Field(default="", max_length=300)


class IdeaIn(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    what: str = Field(min_length=1, max_length=600)
    who: str = Field(default="", max_length=200)
    problem: str = Field(default="", max_length=400)


class LearnedIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    learned: bool


class EventIn(BaseModel):
    kind: str = Field(pattern=r"^(open|video|read)$")
    story_id: int
    surface: str = Field(default="", max_length=20)
    position: int | None = Field(default=None, ge=0)
    seconds: int | None = Field(default=None, ge=0, le=86_400)   # for "read": time spent in the reader


class PushKeys(BaseModel):
    p256dh: str = Field(max_length=200)
    auth: str = Field(max_length=200)


class PushSubscriptionIn(BaseModel):
    """What the browser's PushSubscription.toJSON() gives."""
    endpoint: str = Field(max_length=1000)
    keys: PushKeys


class PushEndpoint(BaseModel):
    endpoint: str = Field(max_length=1000)


class NotifyPrefsIn(BaseModel):
    kinds: dict[str, bool]
    quiet_start: int = Field(ge=0, le=23)
    quiet_end: int = Field(ge=0, le=23)
    tz: str = Field(max_length=64)


def encode_cursor(sort_ts: str, story_id: int) -> str:
    return f"{sort_ts}|{story_id}"


def decode_cursor(cursor: str) -> tuple[str, int]:
    m = _CURSOR.match(cursor)
    if not m:
        raise HTTPException(400, "bad cursor")
    return m.group(1), int(m.group(2))


def fts_query(q: str) -> str:
    """Turn free text into a safe FTS5 query: every word, quoted, all required."""
    return " ".join(f'"{w}"' for w in _FTS_WORD.findall(q)[:12])


def recent_page(conn: sqlite3.Connection, lane: str | None, before: tuple[str, int] | None,
                limit: int) -> list[sqlite3.Row]:
    """Newest-first keyset page: stable under inserts, no offset drift."""
    where, args = [VISIBLE], []
    if lane:
        where.append("lane = ?")
        args.append(lane)
    if before:
        where.append("(sort_ts, id) < (?, ?)")
        args.extend(before)
    sql = ("SELECT s.*, (SELECT 1 FROM saved WHERE story_id = s.id) AS saved FROM stories s "
           + f"WHERE {' AND '.join(where)} ORDER BY sort_ts DESC, id DESC LIMIT ?")
    return conn.execute(sql, (*args, limit)).fetchall()


def story_json(conn: sqlite3.Connection, s: sqlite3.Row, slot: str | None = None) -> dict:
    rows = conn.execute(
        "SELECT source_id, url, domain, title, summary, published_at, extra FROM items "
        "WHERE story_id = ? ORDER BY id", (s["id"],)).fetchall()
    # The most trusted outlet leads: its headline is the story's headline and its link
    # is the one the headline opens. Ties go to whoever reported first.
    rows.sort(key=lambda r: -trust.trust(r["domain"]))
    lead = rows[0] if rows else None
    domains = {r["domain"] for r in rows}
    match = None
    if s["match_entry"] is not None:
        entry = conn.execute("SELECT text FROM profile_entries WHERE id = ?", (s["match_entry"],)).fetchone()
        match = entry["text"] if entry else None
    return {
        "id": s["id"], "title": lead["title"] if lead else s["title"], "lane": s["lane"],
        "sort_ts": s["sort_ts"], "published_at": lead["published_at"] if lead else s["sort_ts"],
        "last_item_at": s["last_item_at"], "n_items": s["n_items"], "n_domains": s["n_domains"],
        "saved": bool(s["saved"]), "vote": s["vote"],
        "summary": s["brief"] or next((r["summary"] for r in rows if r["summary"]), ""),
        "summarised": bool(s["brief"]), "why": s["why"] or "",
        "signals": brain.json_list(s["signals"]), "significance": s["significance"],
        "concepts": explain.cards(conn, [c for c in brain.json_list(s["concepts"]) if isinstance(c, str)]),
        "reliability": trust.label(domains),
        "relevance": s["relevance"], "impact": s["impact"], "match": match, "slot": slot,
        "video_url": "https://www.youtube.com/results?search_query=" + quote_plus(s["title"]),
        "items": [{"source": r["source_id"], "url": r["url"], "domain": r["domain"],
                   "title": r["title"], "published_at": r["published_at"],
                   "extra": json.loads(r["extra"])} for r in rows[:ITEMS_PER_STORY]],
    }


STORY = "SELECT s.*, (SELECT 1 FROM saved WHERE story_id = s.id) AS saved FROM stories s "


def thread_json(conn: sqlite3.Connection, s: sqlite3.Row) -> dict:
    """How widely a big story is covered, and the other stories about the same thing."""
    ids = [i for i in brain.json_list(s["thread"]) if isinstance(i, int)]
    rows = conn.execute(
        "SELECT id, title, last_item_at FROM stories WHERE id IN (SELECT value FROM json_each(?)) "
        "AND merged_into IS NULL AND dismissed = 0 AND muted < 2 ORDER BY last_item_at DESC, id LIMIT ?",
        (json.dumps(ids), tuning.BIG_THREAD_SHOWN)).fetchall()
    return {"outlets": s["thread_outlets"], "n_stories": len(ids) + 1,
            "stories": [{"id": r["id"], "title": r["title"], "last_item_at": r["last_item_at"]} for r in rows]}


def idea_json(conn: sqlite3.Connection, r: sqlite3.Row) -> dict:
    stories = conn.execute(
        "SELECT s.id, s.title, (SELECT url FROM items WHERE story_id = s.id ORDER BY id LIMIT 1) AS url "
        "FROM stories s JOIN idea_stories x ON x.story_id = s.id WHERE x.idea_id = ? ORDER BY s.id",
        (r["id"],)).fetchall()
    log = [e for e in brain.json_list(r["search_log"]) if isinstance(e, dict)]
    return {
        "id": r["id"], "title": r["title"], "pitch": r["pitch"], "problem": r["problem"],
        "who": r["who"], "why_now": r["why_now"], "build": r["build"], "first_slice": r["first_slice"],
        "twist": r["twist"], "chain": r["chain"], "lens": r["lens"],
        "obviousness": max(r["obviousness"], r["judge_obviousness"] or 0), "status": r["status"],
        "kill_reason": r["kill_reason"], "created_at": r["created_at"], "surfaced_on": r["surfaced_on"],
        "searched": r["searched_at"] is not None,
        "judged": r["judged_at"] is not None and r["fit"] is not None, "crowdedness": r["crowdedness"],
        "neighbours": brain.json_list(r["neighbours"]), "scores": brain.json_dict(r["scores"]),
        "gates": brain.json_list(r["gates"]), "objection": r["objection"],
        "cheapest_test": r["cheapest_test"], "fit": r["fit"],
        "searches": {"run": len(log), "failed": sum(1 for e in log if not e.get("ok")),
                     "sources": sorted({e.get("source") for e in log if isinstance(e.get("source"), str)}),
                     "results": len(brain.json_list(r["candidates"])),
                     # Rule 6: the search log is shown, query by query, not summarised away.
                     "log": [{"source": e.get("source"), "query": e.get("query"), "ok": bool(e.get("ok")),
                              "hits": e.get("hits", 0)} for e in log]},
        "stories": [dict(s) for s in stories],
    }


def touch_ranking(conn: sqlite3.Connection) -> None:
    """Ask the worker to re-rank soon: the reader just told us something about what they want."""
    conn.execute("INSERT INTO kv (key, value) VALUES ('rank_dirty', ?) ON CONFLICT (key) "
                 "DO UPDATE SET value = excluded.value", (iso(utcnow()) + str(time.monotonic_ns()),))


def own_host(host: str, allowed: tuple[str, ...]) -> bool:
    """Whether a Host header names this server. An outside site can point its own name at this
    machine (DNS rebinding) and then counts as the page's own server. It cannot do that with an
    address, a name without a dot, .local or Tailscale's ts.net."""
    try:
        name = urlsplit(f"//{host}").hostname or ""
    except ValueError:
        return False
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        return bool(name) and ("." not in name or name.endswith((".ts.net", ".local")) or name in allowed)


def cross_site(request: Request) -> bool:
    """Whether another site's page sent this. Browsers send some writes across sites without
    asking first: a POST with no body, for one."""
    site = request.headers.get("sec-fetch-site")
    if site is not None:
        return site not in ("same-origin", "none")
    origin = request.headers.get("origin")   # browsers from before Sec-Fetch-Site
    return origin is not None and origin.partition("://")[2].lower() != request.headers.get("host", "").lower()


def create_app(cfg: Config | None = None) -> FastAPI:
    cfg = cfg or load()
    open_db(cfg.db_path).close()  # run migrations once, up front
    # Only the public half is used here: the browser needs it to subscribe.
    sender = notify.try_sender(cfg.push_key, cfg.push_contact)
    push_key = sender.public_key if sender else None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # The reader is the API's only outbound traffic: fetching an article the reader opened.
        async with httpx.AsyncClient(headers={"User-Agent": cfg.user_agent}, timeout=20,
                                     follow_redirects=True) as client:
            app.state.fetcher = Fetcher(client)
            yield

    async def guard(request: Request) -> None:
        """There is no login, so a website the reader visits must not reach the API through
        their browser."""
        if not own_host(request.headers.get("host", ""), cfg.allowed_hosts):
            raise HTTPException(403, "unknown host name: add it to MYNEWS_ALLOWED_HOSTS")
        if request.method not in ("GET", "HEAD") and cross_site(request):
            raise HTTPException(403, "cross-site requests are not allowed")

    app = FastAPI(title="MyNews", docs_url="/api/docs", openapi_url="/api/openapi.json",
                  lifespan=lifespan, dependencies=[Depends(guard)])

    def db() -> Iterator[sqlite3.Connection]:
        conn = connect(cfg.db_path)
        try:
            yield conn
        finally:
            conn.close()

    def get_story(conn: sqlite3.Connection, story_id: int) -> sqlite3.Row:
        # A card on screen may point at a story that has since been merged into another.
        s = conn.execute(STORY + "WHERE s.id = ?", (merge.resolve(conn, story_id),)).fetchone()
        if s is None:
            raise HTTPException(404, "no such story")
        return s

    @app.get("/api/health")
    def health(conn: sqlite3.Connection = Depends(db)) -> dict:
        row = conn.execute("SELECT count(*) AS n, max(id) AS latest FROM stories").fetchone()
        return {"ok": True, "stories": row["n"], "latest_id": row["latest"] or 0}

    @app.get("/api/recent")
    def recent(lane: str | None = Query(None), before: str | None = Query(None),
               limit: int = Query(30, ge=1, le=100),
               conn: sqlite3.Connection = Depends(db)) -> dict:
        if lane is not None and lane not in LANES:
            raise HTTPException(400, "unknown lane")
        rows = recent_page(conn, lane, decode_cursor(before) if before else None, limit)
        latest = conn.execute("SELECT coalesce(max(id), 0) FROM stories").fetchone()[0]
        return {
            "stories": [story_json(conn, r) for r in rows],
            "next_cursor": encode_cursor(rows[-1]["sort_ts"], rows[-1]["id"])
            if len(rows) == limit else None,
            "latest_id": latest,
        }

    @app.get("/api/recent/count")
    def recent_count(after_id: int = Query(..., ge=0), lane: str | None = Query(None),
                     conn: sqlite3.Connection = Depends(db)) -> dict:
        if lane is not None and lane not in LANES:
            raise HTTPException(400, "unknown lane")
        sql, args = f"SELECT count(*) FROM stories WHERE {VISIBLE} AND id > ?", [after_id]
        if lane:
            sql, args = sql + " AND lane = ?", [after_id, lane]
        return {"count": conn.execute(sql, args).fetchone()[0]}

    @app.get("/api/stories/{story_id}")
    def story(story_id: int, conn: sqlite3.Connection = Depends(db)) -> dict:
        return story_json(conn, get_story(conn, story_id))

    @app.get("/api/stories/{story_id}/read")
    async def read(story_id: int, item: int | None = Query(None, ge=1)) -> dict:
        """The story as an article to read in the app: the most trusted outlet that serves
        its full text, with the other outlets offered as alternatives."""
        conn = connect(cfg.db_path)
        try:
            story = get_story(conn, story_id)
            try:
                used, art, options = await asyncio.wait_for(
                    reader.read_story(conn, app.state.fetcher, story["id"], utcnow(), item),
                    tuning.READER_TOTAL_SECONDS)
            except TimeoutError:
                # Never leave the reader waiting on slow publishers: answer with the summary.
                used, art, options = None, reader.Article("unavailable"), reader.candidates(conn, story["id"])
            return {
                "story": story_json(conn, story),
                "status": art.status, "title": art.title, "byline": art.byline, "blocks": art.blocks,
                "words": art.words,
                "source": {"item_id": used["id"], "domain": used["domain"], "url": used["url"],
                           "published_at": used["published_at"]} if used is not None else None,
                "outlets": [{"item_id": o["id"], "domain": o["domain"], "title": o["title"]} for o in options],
            }
        finally:
            conn.close()

    @app.put("/api/stories/{story_id}/saved")
    def save(story_id: int, conn: sqlite3.Connection = Depends(db)) -> dict:
        story_id = get_story(conn, story_id)["id"]
        conn.execute("INSERT OR IGNORE INTO saved (story_id, saved_at) VALUES (?, ?)",
                     (story_id, iso(utcnow())))
        conn.execute("INSERT INTO events (ts, kind, story_id) VALUES (?, 'save', ?)",
                     (iso(utcnow()), story_id))
        touch_ranking(conn)
        conn.commit()
        return {"saved": True}

    @app.delete("/api/stories/{story_id}/saved")
    def unsave(story_id: int, conn: sqlite3.Connection = Depends(db)) -> dict:
        story_id = merge.resolve(conn, story_id)
        conn.execute("DELETE FROM saved WHERE story_id = ?", (story_id,))
        conn.execute("INSERT INTO events (ts, kind, story_id) VALUES (?, 'unsave', ?)",
                     (iso(utcnow()), story_id))
        touch_ranking(conn)
        conn.commit()
        return {"saved": False}

    @app.get("/api/saved")
    def saved(conn: sqlite3.Connection = Depends(db)) -> dict:
        rows = conn.execute(
            # CROSS JOIN fixes the order: start from the few saved rows, not a scan of stories.
            "SELECT s.*, 1 AS saved FROM saved v CROSS JOIN stories s ON s.id = v.story_id "
            "WHERE s.merged_into IS NULL "
            "ORDER BY v.saved_at DESC, s.id DESC").fetchall()
        return {"stories": [story_json(conn, r) for r in rows]}

    @app.get("/api/search")
    def search(q: str = Query(..., min_length=1, max_length=200),
               limit: int = Query(30, ge=1, le=100),
               conn: sqlite3.Connection = Depends(db)) -> dict:
        match = fts_query(q)
        if not match:
            return {"stories": []}
        rows = conn.execute(
            "SELECT s.*, (SELECT 1 FROM saved WHERE story_id = s.id) AS saved FROM stories s "
            "JOIN (SELECT i.story_id AS sid, min(f.rank) AS best FROM items_fts f "
            "      JOIN items i ON i.id = f.rowid WHERE items_fts MATCH ? GROUP BY i.story_id) m "
            "ON m.sid = s.id ORDER BY m.best, s.sort_ts DESC LIMIT ?", (match, limit)).fetchall()
        return {"stories": [story_json(conn, r) for r in rows]}

    @app.get("/api/sources")
    def sources(conn: sqlite3.Connection = Depends(db)) -> dict:
        rows = conn.execute(
            "SELECT id, lane, every_min, enabled, last_fetch_at, last_ok_at, last_status, "
            "fail_count, items_total FROM sources ORDER BY enabled DESC, lane, id").fetchall()
        return {"sources": [dict(r) for r in rows]}

    @app.get("/api/top")
    def top(conn: sqlite3.Connection = Depends(db)) -> dict:
        """The big stories (the most covered, whoever they are for), then Top without them."""
        now = utcnow()
        big = []
        for story_id in ranker.big(conn, now):
            row = conn.execute(STORY + "WHERE s.id = ?", (story_id,)).fetchone()
            if row is not None:
                big.append(story_json(conn, row, "big") | {"thread": thread_json(conn, row)})
        out = []
        for story_id, slot in ranker.top(conn, now, frozenset(s["id"] for s in big)):
            row = conn.execute(STORY + "WHERE s.id = ?", (story_id,)).fetchone()
            if row is not None:
                out.append(story_json(conn, row, slot))
        return {"big": big, "stories": out}

    @app.put("/api/stories/{story_id}/vote")
    def vote(story_id: int, body: VoteIn, conn: sqlite3.Connection = Depends(db)) -> dict:
        story_id = get_story(conn, story_id)["id"]
        conn.execute("UPDATE stories SET vote = ? WHERE id = ?", (body.value, story_id))
        conn.execute("INSERT INTO events (ts, kind, story_id) VALUES (?, ?, ?)",
                     (iso(utcnow()), {1: "up", -1: "down", 0: "unvote"}[body.value], story_id))
        touch_ranking(conn)
        conn.commit()
        return {"vote": body.value}

    @app.put("/api/stories/{story_id}/dismissed")
    def dismiss(story_id: int, conn: sqlite3.Connection = Depends(db)) -> dict:
        story_id = get_story(conn, story_id)["id"]
        conn.execute("UPDATE stories SET dismissed = 1 WHERE id = ?", (story_id,))
        conn.execute("INSERT INTO events (ts, kind, story_id) VALUES (?, 'dismiss', ?)",
                     (iso(utcnow()), story_id))
        touch_ranking(conn)
        conn.commit()
        return {"dismissed": True}

    @app.delete("/api/stories/{story_id}/dismissed")
    def restore(story_id: int, conn: sqlite3.Connection = Depends(db)) -> dict:
        story_id = merge.resolve(conn, story_id)
        conn.execute("UPDATE stories SET dismissed = 0 WHERE id = ?", (story_id,))
        touch_ranking(conn)
        conn.commit()
        return {"dismissed": False}

    @app.get("/api/profile")
    def get_profile(conn: sqlite3.Connection = Depends(db)) -> dict:
        rows = conn.execute("SELECT id, kind, text, weight, origin, status, note, vec IS NOT NULL AS ready "
                            "FROM profile_entries WHERE status != 'dismissed' ORDER BY kind, id").fetchall()
        return {"entries": [dict(r) | {"ready": bool(r["ready"])} for r in rows],
                "kinds": list(profile.KINDS), "meta": profile.meta(conn)}

    @app.post("/api/profile", status_code=201)
    def add_profile(body: ProfileIn, conn: sqlite3.Connection = Depends(db)) -> dict:
        new = profile.add(conn, body.kind, body.text, utcnow(), body.weight)
        if new is None:
            raise HTTPException(409, "that line already exists")
        conn.commit()
        return {"id": new}

    @app.patch("/api/profile/{entry_id}")
    def patch_profile(entry_id: int, body: ProfilePatch, conn: sqlite3.Connection = Depends(db)) -> dict:
        row = conn.execute("SELECT id FROM profile_entries WHERE id = ?", (entry_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "no such line")
        if body.text is not None:
            # New words need a new vector; the worker embeds it on its next pass.
            conn.execute("UPDATE profile_entries SET text = ?, vec = NULL WHERE id = ?",
                         (" ".join(body.text.split()), entry_id))
        if body.weight is not None:
            conn.execute("UPDATE profile_entries SET weight = ? WHERE id = ?", (body.weight, entry_id))
        if body.status is not None:
            conn.execute("UPDATE profile_entries SET status = ? WHERE id = ?", (body.status, entry_id))
        touch_ranking(conn)
        conn.commit()
        return {"ok": True}

    @app.get("/api/status")
    def status(conn: sqlite3.Connection = Depends(db)) -> dict:
        now = utcnow()
        paused = brain.paused_until(conn, now)
        stats = conn.execute("SELECT value FROM kv WHERE key = 'model_stats'").fetchone()
        counts = conn.execute(
            "SELECT (SELECT count(*) FROM stories) AS stories, "
            "(SELECT count(*) FROM stories WHERE triaged_at IS NOT NULL) AS triaged, "
            "(SELECT count(*) FROM llm_jobs WHERE status = 'queued') AS queued, "
            "(SELECT count(*) FROM sources WHERE enabled = 1) AS sources, "
            "(SELECT count(*) FROM sources WHERE enabled = 1 AND fail_count > 0) AS failing").fetchone()
        return {
            "counts": dict(counts),
            "model": {m: {"used": brain.used_today(conn, m, now), "cap": brain.daily_cap(m)}
                      for m in tuning.LLM_DAILY_CAP},
            "paused_until": iso(paused) if paused else None,
            "pause_reason": brain.pause_reason(conn) if paused else "",
            "learning": json.loads(stats[0]) if stats else None,
        }

    @app.get("/api/notifications")
    def notifications(conn: sqlite3.Connection = Depends(db)) -> dict:
        """Settings, the devices that receive, and what was sent or held lately."""
        devices = conn.execute("SELECT device, created_at, last_ok_at, last_error, fail_count "
                               "FROM push_subscriptions ORDER BY id").fetchall()
        recent = conn.execute(
            "SELECT n.id, n.kind, n.title, n.body, n.url, n.created_at, n.status, p.sent_at, p.delivered "
            "FROM notifications n LEFT JOIN pushes p ON p.id = n.push_id "
            "WHERE n.kind != 'test' ORDER BY n.id DESC LIMIT 30").fetchall()
        last = conn.execute("SELECT sent_at, test, delivered, failed, error FROM pushes "
                            "ORDER BY id DESC LIMIT 1").fetchone()
        return {"public_key": push_key, "prefs": notify.load_prefs(conn).as_json(),
                "kinds": list(notify.KINDS), "devices": [dict(d) for d in devices],
                "recent": [dict(r) for r in recent], "last_push": dict(last) if last else None,
                "limits": {"per_day": tuning.NOTIFY_DAILY_CAP, "gap_minutes": tuning.NOTIFY_MIN_GAP_MINUTES}}

    @app.put("/api/notifications/subscription")
    def push_subscribe(body: PushSubscriptionIn, request: Request,
                       conn: sqlite3.Connection = Depends(db)) -> dict:
        if push_key is None:
            raise HTTPException(503, "notifications are not set up on the server: see the API log")
        if not notify.endpoint_ok(body.endpoint):
            raise HTTPException(400, "not a push service this app sends to")
        if not notify.key_ok(body.keys.p256dh, 65) or not notify.key_ok(body.keys.auth, 16):
            raise HTTPException(400, "malformed subscription keys")
        notify.subscribe(conn, body.endpoint, body.keys.p256dh, body.keys.auth,
                         notify.device_name(request.headers.get("user-agent", "")), utcnow())
        conn.commit()
        return {"subscribed": True}

    @app.delete("/api/notifications/subscription")
    def push_unsubscribe(body: PushEndpoint, conn: sqlite3.Connection = Depends(db)) -> dict:
        conn.execute("DELETE FROM push_subscriptions WHERE endpoint = ?", (body.endpoint,))
        conn.commit()
        return {"subscribed": False}

    @app.put("/api/notifications/prefs")
    def push_prefs(body: NotifyPrefsIn, conn: sqlite3.Connection = Depends(db)) -> dict:
        tz = notify.valid_tz(body.tz)
        if tz is None:
            raise HTTPException(400, "unknown time zone")
        prefs = notify.Prefs(frozenset(k for k in notify.KINDS if body.kinds.get(k, False)),
                             body.quiet_start, body.quiet_end, tz)
        notify.save_prefs(conn, prefs)
        conn.commit()
        return prefs.as_json()

    @app.post("/api/notifications/test", status_code=202)
    def push_test(conn: sqlite3.Connection = Depends(db)) -> dict:
        """The worker sends it on its next pass: this app makes no push requests."""
        if not conn.execute("SELECT 1 FROM push_subscriptions").fetchone():
            raise HTTPException(409, "no device is subscribed")
        notify.ask_for_test(conn, utcnow())
        conn.commit()
        return {"queued": True}

    @app.get("/api/ideas")
    def list_ideas(conn: sqlite3.Connection = Depends(db)) -> dict:
        rows = conn.execute("SELECT * FROM ideas ORDER BY (surfaced_on IS NULL), surfaced_on DESC, "
                            "fit DESC, id DESC LIMIT 300").fetchall()
        last = conn.execute("SELECT value FROM kv WHERE key = 'ideas_last_run'").fetchone()
        return {"ideas": [idea_json(conn, r) for r in rows],
                "last_run": brain.json_dict(last[0]) if last else None,
                "limits": {"sparks_per_day": tuning.IDEA_SPARKS_PER_DAY,
                           "validating": tuning.IDEA_VALIDATING_LIMIT}}

    @app.post("/api/ideas", status_code=201)
    def add_idea(body: IdeaIn, conn: sqlite3.Connection = Depends(db)) -> dict:
        """An idea of the reader's own, to be searched for and reviewed like a generated one."""
        idea_id, refused = ideas.add_own(conn, body.title, body.what, body.who, body.problem, utcnow())
        if idea_id is None:
            raise HTTPException(409, refused)
        conn.commit()
        return {"id": idea_id}

    @app.patch("/api/ideas/{idea_id}")
    def patch_idea(idea_id: int, body: IdeaPatch, conn: sqlite3.Connection = Depends(db)) -> dict:
        refused = ideas.set_status(conn, idea_id, body.status, body.reason, utcnow())
        if refused == "no such idea":
            raise HTTPException(404, refused)
        if refused:
            raise HTTPException(409, refused)
        conn.commit()
        return {"status": body.status}

    @app.get("/api/ideas/{idea_id}/brief.md", response_class=PlainTextResponse)
    def idea_brief(idea_id: int, conn: sqlite3.Connection = Depends(db)) -> PlainTextResponse:
        row = conn.execute("SELECT * FROM ideas WHERE id = ?", (idea_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "no such idea")
        return PlainTextResponse(ideas.brief_markdown(conn, row), media_type="text/markdown; charset=utf-8",
                                 headers={"Content-Disposition": f'attachment; filename="idea-{idea_id}.md"'})

    @app.get("/api/brief")
    def brief(conn: sqlite3.Connection = Depends(db)) -> dict:
        return {"brief": learn.latest_brief(conn)}

    @app.get("/api/learn")
    def learn_page(conn: sqlite3.Connection = Depends(db)) -> dict:
        now = utcnow()
        week = learn.concepts(conn, now)
        return {"concepts": week["learn"], "familiar": week["familiar"], "learned": learn.learned(conn),
                "trends": learn.trends(conn, now), "problems": learn.problem_matches(conn, now)}

    @app.put("/api/concepts/learned")
    def concept_learned(body: LearnedIn, conn: sqlite3.Connection = Depends(db)) -> dict:
        """Move a concept to the reader's shelf of things already learned, or back."""
        if not learn.set_learned(conn, body.name, body.learned, utcnow()):
            raise HTTPException(404, "no such concept")
        conn.commit()
        return {"learned": body.learned}

    @app.get("/api/signals")
    def signals(conn: sqlite3.Connection = Depends(db)) -> dict:
        """The signal ledger: recent stories the model tagged with an opportunity signal."""
        rows = conn.execute(
            STORY + f"WHERE {VISIBLE} AND s.signals != '[]' AND s.triaged_at IS NOT NULL "
            "ORDER BY s.significance DESC, s.id DESC LIMIT 60").fetchall()
        return {"stories": [story_json(conn, r) for r in rows]}

    @app.post("/api/events", status_code=204)
    def event(ev: EventIn, conn: sqlite3.Connection = Depends(db)) -> None:
        meta = json.dumps({"seconds": ev.seconds}) if ev.seconds is not None else "{}"
        conn.execute("INSERT INTO events (ts, kind, story_id, surface, position, meta) "
                     "VALUES (?, ?, ?, ?, ?, ?)",
                     (iso(utcnow()), ev.kind, merge.resolve(conn, ev.story_id), ev.surface, ev.position, meta))
        conn.commit()

    @app.get("/api/stream")
    async def stream() -> StreamingResponse:
        """Server-sent events: the newest story id, whenever it changes.

        Each stream ends after a few minutes and the browser reconnects, so a
        restart never waits on a client that keeps its connection open forever.
        """
        async def gen():
            conn = connect(cfg.db_path)
            try:
                last = None
                for tick in range(STREAM_SECONDS // 2):
                    latest = conn.execute("SELECT coalesce(max(id), 0) FROM stories").fetchone()[0]
                    if latest != last:
                        last = latest
                        yield f"retry: 3000\ndata: {json.dumps({'latest_id': latest})}\n\n"
                    elif tick % 8 == 7:
                        yield ": keep-alive\n\n"
                    await asyncio.sleep(2)
            finally:
                conn.close()
        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    mount_frontend(app, cfg.frontend_dist)
    return app


def mount_frontend(app: FastAPI, dist: Path) -> None:
    """Serve the built single-page app, with index.html for client-side routes."""
    if not (dist / "index.html").is_file():
        return
    root = dist.resolve()

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str) -> FileResponse:
        if path.startswith("api/"):
            raise HTTPException(404)
        target = (root / path).resolve()
        if path and target.is_file() and root in target.parents:
            # Built assets carry a content hash in their name, so they never change.
            fixed = path.startswith("assets/")
            return FileResponse(target, headers={
                "Cache-Control": "public, max-age=31536000, immutable" if fixed else "no-cache"})
        if "." in path.rsplit("/", 1)[-1]:
            # A missing file must be a 404: answering a stale page's request for an old
            # script with HTML would leave it blank.
            raise HTTPException(404)
        return FileResponse(root / "index.html", headers={"Cache-Control": "no-cache"})
