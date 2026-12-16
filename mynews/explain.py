"""Explainers for the concepts triage names: a Wikipedia summary and a video search link.

No video API and no transcripts (docs/PLAN.md §12): the video link is a YouTube
search built from the concept's name. When Wikipedia has nothing, the card shows
only the link — never a guess dressed up as an explanation.
"""
import json
import re
import sqlite3
from datetime import datetime, timedelta
from urllib.parse import quote_plus, urlencode

from . import tuning
from .fetch import Fetcher
from .text import clean_text
from .timeutil import iso

WIKI_API = "https://en.wikipedia.org/w/api.php"


def wiki_url(name: str) -> str:
    return WIKI_API + "?" + urlencode({
        "action": "query", "generator": "search", "gsrsearch": name, "gsrlimit": 1,
        "prop": "extracts|info", "exintro": 1, "explaintext": 1, "exsentences": 3,
        "inprop": "url", "redirects": 1, "format": "json", "formatversion": 2})


def title_url(title: str) -> str:
    """The article with exactly this title (following redirects), not a search."""
    return WIKI_API + "?" + urlencode({
        "action": "query", "titles": title, "prop": "extracts|info", "exintro": 1, "explaintext": 1,
        "exsentences": 3, "inprop": "url", "redirects": 1, "format": "json", "formatversion": 2})


def _spelling(word: str) -> str:
    """British and American spellings alike: organised/organized, colour/color."""
    word = re.sub(r"is(ation|ations|e|ed|es|er|ers|ing)$", r"iz\1", word)
    return re.sub(r"our(s?)$", r"or\1", word) if len(word) > 4 else word


def _words(text: str) -> str:
    return " " + " ".join(_spelling(w) for w in re.sub(r"[^\w]+", " ", text.casefold()).split()) + " "


def mentions(name: str, title: str, extract: str) -> bool:
    """Whether an article names the concept, in its title or its opening, as whole words.
    A qualifier in brackets ("Quantization (machine learning)") is not required, nor a plural
    "s". A name whose symbols carry its meaning (C++, C#) never matches: without them it would
    match another thing. Naming is not being about: the rating judges that afterwards. Pure."""
    if re.search(r"[+#]", name):
        return False
    core = _words(re.sub(r"\([^)]*\)", " ", name))
    if not core.strip():
        return False
    text = _words(title) + _words(extract)
    singular = core[:-2] + " " if core.endswith("s ") and len(core.strip()) > 3 else core
    return core in text or singular in text


def video_url(name: str) -> str:
    return "https://www.youtube.com/results?search_query=" + quote_plus(f"{name} explained")


def parse_wiki(body: bytes) -> tuple[str, str, str] | None:
    """(title, extract, url) of the top hit, or None. Never raises."""
    try:
        pages = json.loads(body)["query"]["pages"]
        page = pages[0]
        if page.get("ns", 0) != 0:
            return None   # an article, not a draft, user or talk page
        title, extract, url = page["title"], page.get("extract", ""), page["fullurl"]
    except (ValueError, KeyError, IndexError, TypeError):
        return None
    if not (isinstance(title, str) and isinstance(extract, str) and isinstance(url, str)):
        return None
    extract = clean_text(extract, 600)
    if not title or not extract or not url.startswith("https://en.wikipedia.org/"):
        return None
    return clean_text(title, 120), extract, url


async def resolve(conn: sqlite3.Connection, fetcher: Fetcher, now: datetime,
                  limit: int = tuning.CONCEPTS_PER_TICK) -> int:
    """Look up a few unresolved concepts. A miss is recorded so it is not retried; a
    failed request stops this pass and holds off the next ones, so a rate limit is
    never answered with more requests."""
    hold = conn.execute("SELECT value FROM kv WHERE key = 'wiki_hold_until'").fetchone()
    if hold and hold[0] > iso(now):
        return 0
    rows = conn.execute("SELECT key, name, NULL AS alt FROM concepts WHERE checked_at IS NULL ORDER BY rowid "
                        "LIMIT ?", (limit,)).fetchall()
    # Then the articles the rating named for a concept whose search hit was wrong or missing.
    rows += conn.execute("SELECT key, name, wiki_alt AS alt FROM concepts WHERE wiki_alt IS NOT NULL "
                         "AND alt_checked_at IS NULL ORDER BY rowid LIMIT ?", (limit - len(rows),)).fetchall()
    done = 0
    for r in rows:
        res = await fetcher.get(title_url(r["alt"]) if r["alt"] else wiki_url(r["name"]))
        refused = res.status.startswith("HTTP 4") and res.status != "HTTP 429"
        if res.body is None and not refused:
            # Rate limit, server error or network trouble: stop and hold off. (A request
            # Wikipedia rejects outright is recorded as a miss, so it cannot block the rest.)
            conn.execute("INSERT INTO kv (key, value) VALUES ('wiki_hold_until', ?) ON CONFLICT (key) "
                         "DO UPDATE SET value = excluded.value", (iso(now + timedelta(minutes=15)),))
            conn.commit()
            break
        hit = parse_wiki(res.body) if res.body is not None else None
        if not r["alt"]:
            conn.execute("UPDATE concepts SET wiki_title = ?, wiki_extract = ?, wiki_url = ?, "
                         "checked_at = ? WHERE key = ?", (*(hit or (None, None, None)), iso(now), r["key"]))
        elif hit and mentions(r["name"], hit[0], hit[1]):
            # The model only names the article, and it is taken only if it names the concept. Whether
            # it is about the concept is then judged by the rating, once: it names no other.
            conn.execute("UPDATE concepts SET wiki_title = ?, wiki_extract = ?, wiki_url = ?, wiki_fits = NULL, "
                         "rated_at = NULL, alt_checked_at = ? WHERE key = ?", (*hit, iso(now), r["key"]))
        else:
            conn.execute("UPDATE concepts SET alt_checked_at = ? WHERE key = ?", (iso(now), r["key"]))
        conn.commit()   # before the next request: the write lock is never held across the network
        done += 1
    return done


def cards(conn: sqlite3.Connection, names: list[str]) -> list[dict]:
    from .triage import concept_key

    out = []
    for name in names:
        row = conn.execute("SELECT wiki_title, wiki_extract, wiki_url, wiki_fits FROM concepts WHERE key = ?",
                           (concept_key(name),)).fetchone()
        wiki = None
        if row and row["wiki_url"] and row["wiki_fits"] != 0:   # 0: the hit is about something else
            wiki = {"title": row["wiki_title"], "extract": row["wiki_extract"], "url": row["wiki_url"]}
        out.append({"name": name, "wiki": wiki, "video_url": video_url(name)})
    return out
