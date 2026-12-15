"""Has someone already built this? Search first, judge later.

For each idea the worker runs its search queries against public indexes and stores
what came back, together with a log of every query. Nothing here claims an idea is
new: the output is a list of possible neighbours and a record of where it looked.
The judging model classifies the candidates; it cannot add any of its own.
"""
import json
import sqlite3
from datetime import datetime
from urllib.parse import urlencode

from . import tuning
from .fetch import Fetcher
from .text import clean_text, is_web_url
from .timeutil import iso

PER_QUERY = 5


def _s(v) -> str:
    return v if isinstance(v, str) else ""


def _rows(body: bytes, *path: str) -> list[dict]:
    """A list of dicts at `path` inside a JSON body, or [] for anything else."""
    try:
        data = json.loads(body)
        for key in path:
            data = data[key]
    except (ValueError, KeyError, TypeError, IndexError):
        return []
    return [r for r in data if isinstance(r, dict)] if isinstance(data, list) else []


def _cand(source: str, title: str, url: str, text: str = "", meta: str = "") -> dict | None:
    title, url = clean_text(title, 140), url.strip()
    if not title or not is_web_url(url):
        return None
    return {"source": source, "title": title, "url": url, "text": clean_text(text, 220),
            "meta": clean_text(meta, 60)}


def parse_hn(body: bytes) -> list[dict]:
    out = []
    for h in _rows(body, "hits"):
        oid = str(h.get("objectID") or "")
        year = _s(h.get("created_at"))[:4]
        c = _cand("Hacker News", _s(h.get("title")), f"https://news.ycombinator.com/item?id={oid}",
                  _s(h.get("url")), f"{h.get('points') or 0} points, {year}") if oid else None
        if c:
            out.append(c)
    return out


def parse_github(body: bytes) -> list[dict]:
    out = []
    for r in _rows(body, "items"):
        c = _cand("GitHub", _s(r.get("full_name")), _s(r.get("html_url")), _s(r.get("description")),
                  f"{r.get('stargazers_count') or 0} stars, pushed {_s(r.get('pushed_at'))[:7]}")
        if c:
            out.append(c)
    return out


def parse_apps(body: bytes) -> list[dict]:
    out = []
    for r in _rows(body, "results"):
        c = _cand("App Store", _s(r.get("trackName")), _s(r.get("trackViewUrl")),
                  _s(r.get("description")), f"{r.get('userRatingCount') or 0} ratings")
        if c:
            out.append(c)
    return out


def parse_npm(body: bytes) -> list[dict]:
    out = []
    for r in _rows(body, "objects"):
        p = r.get("package") if isinstance(r.get("package"), dict) else {}
        name = _s(p.get("name"))
        c = _cand("npm", name, f"https://www.npmjs.com/package/{name}", _s(p.get("description")),
                  f"updated {_s(p.get('date'))[:7]}") if name else None
        if c:
            out.append(c)
    return out


def plan_queries(queries: list[str]) -> list[tuple[str, str, str]]:
    """(source name, query, url) for one idea. Every query goes to Hacker News, whose
    search is free and holds both prior art and the graveyard; the rate-limited
    indexes get a few each."""
    q = [x for x in queries if isinstance(x, str) and x.strip()][:6]
    out = []
    for query in q:
        out.append(("Hacker News", query, "https://hn.algolia.com/api/v1/search?" + urlencode(
            {"query": query, "tags": "story", "hitsPerPage": PER_QUERY})))
    for query in (q[-2:] + q[:1])[:3]:
        out.append(("GitHub", query, "https://api.github.com/search/repositories?" + urlencode(
            {"q": query, "sort": "stars", "per_page": PER_QUERY})))
    for query in q[2:4] or q[:1]:
        out.append(("App Store", query, "https://itunes.apple.com/search?" + urlencode(
            {"term": query, "entity": "software", "limit": PER_QUERY})))
    for query in q[-1:]:
        out.append(("npm", query, "https://registry.npmjs.org/-/v1/search?" + urlencode(
            {"text": query, "size": PER_QUERY})))
    return out


PARSERS = {"Hacker News": parse_hn, "GitHub": parse_github, "App Store": parse_apps, "npm": parse_npm}


async def search_next(conn: sqlite3.Connection, fetcher: Fetcher, now: datetime) -> int | None:
    """Run the searches for one idea that has not been searched yet. Returns its id."""
    idea = conn.execute("SELECT id, queries FROM ideas WHERE searched_at IS NULL AND status = 'spark' "
                        "ORDER BY id LIMIT 1").fetchone()
    if idea is None:
        return None
    try:
        queries = json.loads(idea["queries"])
    except ValueError:
        queries = []
    log, found, seen = [], [], set()
    for source, query, url in plan_queries(queries if isinstance(queries, list) else []):
        res = await fetcher.get(url)
        hits = PARSERS[source](res.body) if res.body is not None else []
        log.append({"source": source, "query": query, "ok": res.body is not None, "hits": len(hits)})
        for c in hits:
            if c["url"] not in seen and len(found) < tuning.IDEA_CANDIDATES_MAX:
                seen.add(c["url"])
                found.append(c | {"query": query})
    conn.execute("UPDATE ideas SET candidates = ?, search_log = ?, searched_at = ?, updated_at = ? "
                 "WHERE id = ?", (json.dumps(found), json.dumps(log), iso(now), iso(now), idea["id"]))
    conn.commit()
    return idea["id"]
