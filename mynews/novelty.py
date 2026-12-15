"""Has a developer already built this? Search first, judge later.

For each idea the worker runs its search queries against Hacker News and GitHub and
stores what came back, together with a log of every query. Nothing here claims an
idea is new: the output is a list of possible neighbours and a record of where it
looked. These indexes are blind to consumer services and companies; the reviewer's
own web search (mynews/ideas.py) covers those.
"""
import json
import re
import sqlite3
from datetime import datetime
from urllib.parse import urlencode

from . import tuning
from .fetch import Fetcher
from .text import clean_text, is_web_url
from .timeutil import iso

PER_QUERY = 5


# An idea is searched and reviewed while the reader still has it in play, not only while it is
# a spark: keeping one before its review must not leave it unchecked for good.
OPEN = "('spark', 'thesis', 'validating', 'started')"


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


_WORD = re.compile(r"[\w.+#-]+")
# Words that name where to look, not what to look for. GitHub's search requires every
# word to match, so "dues-tracker github" finds nothing a repository would be called.
_NOISE = frozenset({"github", "repo", "repository", "gitlab", "npm", "pypi", "the", "a", "an", "for",
                    "to", "of", "how", "do", "i", "my", "with", "and", "in", "on"})


def keywords(query: str, limit: int) -> str:
    """The first few meaningful words of a query. Search indexes that AND every term
    return nothing for a sentence, so each query is cut down to its keywords."""
    words = [w for w in _WORD.findall(query.lower().replace("-", " ")) if w not in _NOISE]
    return " ".join(words[:limit])


def plan_queries(queries: list[str]) -> list[tuple[str, str, str]]:
    """(source name, query, url) for one idea: every query on Hacker News, whose search
    holds both prior art and the graveyard, and a few on GitHub, which is rate-limited.

    These two indexes only see developer-facing work. Consumer services, companies and
    official tools are found by the reviewer's own web search, not here.
    """
    q = [x for x in queries if isinstance(x, str) and x.strip()][:6]
    out, seen = [], set()
    for query in q:
        k = keywords(query, 5)
        if k and ("hn", k) not in seen:
            seen.add(("hn", k))
            out.append(("Hacker News", k, "https://hn.algolia.com/api/v1/search?" + urlencode(
                {"query": k, "tags": "story", "hitsPerPage": PER_QUERY})))
    for query in q[-2:] + q[:4]:
        k = keywords(query, 3)
        if k and ("gh", k) not in seen and sum(1 for s, _, _ in out if s == "GitHub") < 3:
            seen.add(("gh", k))
            out.append(("GitHub", k, "https://api.github.com/search/repositories?" + urlencode(
                {"q": k, "sort": "stars", "per_page": PER_QUERY})))
    return out


PARSERS = {"Hacker News": parse_hn, "GitHub": parse_github}


async def search_next(conn: sqlite3.Connection, fetcher: Fetcher, now: datetime) -> int | None:
    """Run the searches for one idea that has not been searched yet. Returns its id."""
    idea = conn.execute(f"SELECT id, queries FROM ideas WHERE searched_at IS NULL AND status IN {OPEN} "
                        "AND obvious_checked = 1 "
                        "ORDER BY (lens != 'own'), id LIMIT 1").fetchone()   # the reader's own first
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
