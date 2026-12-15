"""HTTP API and static frontend. Reads the database only; no model, no network."""
import asyncio
import json
import re
import sqlite3
from pathlib import Path
from typing import Iterator
from urllib.parse import quote_plus

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from .config import Config, load
from .db import connect, open_db
from .timeutil import iso, now as utcnow

LANES = ("ai", "labs", "analysis", "papers", "code", "world", "ideas")
ITEMS_PER_STORY = 6
_CURSOR = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)\|(\d+)$")
_FTS_WORD = re.compile(r"\w+")


class EventIn(BaseModel):
    kind: str = Field(pattern=r"^(open|video|impression)$")
    story_id: int
    surface: str = Field(default="", max_length=20)
    position: int | None = Field(default=None, ge=0)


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
    where, args = [], []
    if lane:
        where.append("lane = ?")
        args.append(lane)
    if before:
        where.append("(sort_ts, id) < (?, ?)")
        args.extend(before)
    sql = ("SELECT s.*, (SELECT 1 FROM saved WHERE story_id = s.id) AS saved FROM stories s "
           + (f"WHERE {' AND '.join(where)} " if where else "")
           + "ORDER BY sort_ts DESC, id DESC LIMIT ?")
    return conn.execute(sql, (*args, limit)).fetchall()


def story_json(conn: sqlite3.Connection, s: sqlite3.Row) -> dict:
    # Arrival order: the first item is the one the story's title came from, so the
    # headline always links to the article it belongs to.
    items = conn.execute(
        "SELECT source_id, url, domain, title, summary, published_at, extra FROM items "
        "WHERE story_id = ? ORDER BY id LIMIT ?", (s["id"], ITEMS_PER_STORY)).fetchall()
    summary = next((i["summary"] for i in items if i["summary"]), "")
    return {
        "id": s["id"], "title": s["title"], "lane": s["lane"], "sort_ts": s["sort_ts"],
        "last_item_at": s["last_item_at"], "n_items": s["n_items"], "n_domains": s["n_domains"],
        "saved": bool(s["saved"]), "summary": summary,
        "video_url": "https://www.youtube.com/results?search_query=" + quote_plus(s["title"]),
        "items": [{"source": i["source_id"], "url": i["url"], "domain": i["domain"],
                   "title": i["title"], "published_at": i["published_at"],
                   "extra": json.loads(i["extra"])} for i in items],
    }


def create_app(cfg: Config | None = None) -> FastAPI:
    cfg = cfg or load()
    open_db(cfg.db_path).close()  # run migrations once, up front
    app = FastAPI(title="MyNews", docs_url="/api/docs", openapi_url="/api/openapi.json")

    def db() -> Iterator[sqlite3.Connection]:
        conn = connect(cfg.db_path)
        try:
            yield conn
        finally:
            conn.close()

    def get_story(conn: sqlite3.Connection, story_id: int) -> sqlite3.Row:
        s = conn.execute(
            "SELECT s.*, (SELECT 1 FROM saved WHERE story_id = s.id) AS saved FROM stories s "
            "WHERE id = ?", (story_id,)).fetchone()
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
        sql, args = "SELECT count(*) FROM stories WHERE id > ?", [after_id]
        if lane:
            sql, args = sql + " AND lane = ?", [after_id, lane]
        return {"count": conn.execute(sql, args).fetchone()[0]}

    @app.get("/api/stories/{story_id}")
    def story(story_id: int, conn: sqlite3.Connection = Depends(db)) -> dict:
        return story_json(conn, get_story(conn, story_id))

    @app.put("/api/stories/{story_id}/saved")
    def save(story_id: int, conn: sqlite3.Connection = Depends(db)) -> dict:
        get_story(conn, story_id)
        conn.execute("INSERT OR IGNORE INTO saved (story_id, saved_at) VALUES (?, ?)",
                     (story_id, iso(utcnow())))
        conn.execute("INSERT INTO events (ts, kind, story_id) VALUES (?, 'save', ?)",
                     (iso(utcnow()), story_id))
        conn.commit()
        return {"saved": True}

    @app.delete("/api/stories/{story_id}/saved")
    def unsave(story_id: int, conn: sqlite3.Connection = Depends(db)) -> dict:
        conn.execute("DELETE FROM saved WHERE story_id = ?", (story_id,))
        conn.execute("INSERT INTO events (ts, kind, story_id) VALUES (?, 'unsave', ?)",
                     (iso(utcnow()), story_id))
        conn.commit()
        return {"saved": False}

    @app.get("/api/saved")
    def saved(conn: sqlite3.Connection = Depends(db)) -> dict:
        rows = conn.execute(
            "SELECT s.*, 1 AS saved FROM stories s JOIN saved v ON v.story_id = s.id "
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

    @app.post("/api/events", status_code=204)
    def event(ev: EventIn, conn: sqlite3.Connection = Depends(db)) -> None:
        conn.execute("INSERT INTO events (ts, kind, story_id, surface, position) "
                     "VALUES (?, ?, ?, ?, ?)",
                     (iso(utcnow()), ev.kind, ev.story_id, ev.surface, ev.position))
        conn.commit()

    @app.get("/api/stream")
    async def stream() -> StreamingResponse:
        """Server-sent events: the newest story id, whenever it changes."""
        async def gen():
            conn = connect(cfg.db_path)
            try:
                last, idle = None, 0
                while True:
                    latest = conn.execute("SELECT coalesce(max(id), 0) FROM stories").fetchone()[0]
                    if latest != last:
                        last, idle = latest, 0
                        yield f"data: {json.dumps({'latest_id': latest})}\n\n"
                    elif (idle := idle + 1) % 8 == 0:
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
            return FileResponse(target)
        return FileResponse(root / "index.html", headers={"Cache-Control": "no-cache"})
