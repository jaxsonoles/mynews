"""The ranking pass over the database: score recent stories, learn from feedback, build Top.

Runs in the worker every cycle. Uses no model calls: with the queue paused, Top is
still ranked, just without the model's significance score.
"""
import json
import random
import sqlite3
from datetime import datetime, timedelta

import numpy as np

from . import brain, rank, trust, tuning
from .cluster import unpack
from .profile import load_probes
from .timeutil import iso, parse

# stories.muted: similarity to a muted topic only makes a story a suspect (kept out of
# Top). It is hidden everywhere only once the model, which reads the headline, agrees.
MUTE_SUSPECT, MUTE_CONFIRMED = 1, 2


# The vector that stands for a story: the mean of its similarity-clustered members, or
# the first item's vector for one-of-a-kind stories (papers, launches).
_VEC_COLS = ("s.vec_sum, s.n_vec, (SELECT vec FROM items WHERE story_id = s.id AND vec IS NOT NULL "
             "ORDER BY id LIMIT 1) AS first_vec")
_FEEDBACK_COLS = "s.vote, s.dismissed, (SELECT 1 FROM saved WHERE story_id = s.id) AS saved"


def story_vec(r: sqlite3.Row) -> np.ndarray | None:
    raw = r["vec_sum"] if r["n_vec"] else r["first_vec"]
    if raw is None:
        return None
    v = unpack(raw).astype(np.float64)
    norm = float(np.linalg.norm(v))
    return v / norm if len(v) == tuning.EMBED_DIM and norm > 0 else None


def _with_vecs(rows) -> tuple[list, np.ndarray]:
    kept, vecs = [], []
    for r in rows:
        v = story_vec(r)
        if v is not None:
            kept.append(r)
            vecs.append(v)
    return kept, (np.stack(vecs) if vecs else np.zeros((0, tuning.EMBED_DIM)))


def _load(conn: sqlite3.Connection, now: datetime):
    """Recent stories that have a vector, as (rows, matrix of unit vectors)."""
    cutoff = iso(now - timedelta(hours=tuning.RANK_WINDOW_HOURS))
    return _with_vecs(conn.execute(
        f"SELECT s.id, s.lane, s.last_item_at, s.n_domains, s.significance, s.muted, s.mute_checked, "
        f"{_FEEDBACK_COLS}, {_VEC_COLS} FROM stories s "
        f"WHERE s.last_item_at >= ? AND s.merged_into IS NULL", (cutoff,)).fetchall())


def visible(conn: sqlite3.Connection, now: datetime):
    """Recent stories the reader has not hidden, with titles, as (rows, unit vectors)."""
    cutoff = iso(now - timedelta(hours=tuning.RANK_WINDOW_HOURS))
    return _with_vecs(conn.execute(
        f"SELECT s.id, s.title, {_VEC_COLS} FROM stories s WHERE s.last_item_at >= ? "
        f"AND s.merged_into IS NULL AND s.muted < 2 AND s.dismissed = 0", (cutoff,)).fetchall())


# Mild, implicit interest: opening the original article, or reading in the app for a while.
ENGAGED = (f"(kind = 'open' OR (kind = 'read' AND json_extract(meta, '$.seconds') >= "
           f"{tuning.READ_SECONDS_FOR_INTEREST}))")


def _opened(conn: sqlite3.Connection) -> set[int]:
    return {r[0] for r in conn.execute(
        f"SELECT DISTINCT story_id FROM events WHERE story_id IS NOT NULL AND {ENGAGED}")}


def _feedback(conn: sqlite3.Connection):
    """Every story the reader has reacted to, however old, oldest reaction first.

    The ids come from three small indexed lookups inside the query (not bound one by
    one: SQLite caps bound parameters at 32,766, and passing that would stop ranking).
    """
    return _with_vecs(conn.execute(
        f"SELECT s.id, {_FEEDBACK_COLS}, {_VEC_COLS}, coalesce((SELECT max(ts) FROM events "
        f"WHERE story_id = s.id AND (kind IN ('up', 'down', 'save', 'dismiss') OR {ENGAGED})), "
        f"s.first_seen_at) AS reacted_at FROM stories s WHERE s.merged_into IS NULL AND s.id IN ("
        f"SELECT id FROM stories WHERE vote != 0 OR dismissed = 1 UNION SELECT story_id FROM saved "
        f"UNION SELECT story_id FROM events WHERE story_id IS NOT NULL AND {ENGAGED}) "
        f"ORDER BY reacted_at, s.id").fetchall())


def _item_signals(conn: sqlite3.Connection, now: datetime):
    """Per story: trust-weighted coverage, the best social score, items in the last six hours."""
    cutoff = iso(now - timedelta(hours=tuning.RANK_WINDOW_HOURS))
    fresh = iso(now - timedelta(hours=6))
    domains: dict[int, set[str]] = {}
    points: dict[int, int] = {}
    recent: dict[int, int] = {}
    for r in conn.execute("SELECT i.story_id, i.domain, i.extra, i.published_at FROM items i "
                          "JOIN stories s ON s.id = i.story_id WHERE s.last_item_at >= ?", (cutoff,)):
        domains.setdefault(r["story_id"], set()).add(r["domain"])
        if r["published_at"] >= fresh:
            recent[r["story_id"]] = recent.get(r["story_id"], 0) + 1
        extra = brain.json_dict(r["extra"])
        for key in ("points", "upvotes", "likes"):
            v = extra.get(key)
            if isinstance(v, int) and not isinstance(v, bool) and v > points.get(r["story_id"], 0):
                points[r["story_id"]] = v
    return {sid: trust.coverage(d) for sid, d in domains.items()}, points, recent


def _thread_updates(conn: sqlite3.Connection, now: datetime, ids: list[int]) -> list[tuple]:
    """(big, thread, thread outlets, story id) for each recent story.

    Threads are found among the headlines of the last BIG_POOL_DAYS, so a launch from
    five days ago still counts toward the follow-ups people are reading today.
    """
    cutoff = iso(now - timedelta(days=tuning.BIG_POOL_DAYS))
    fresh = iso(now - timedelta(hours=6))
    rows = conn.execute(
        "SELECT i.story_id, i.title, i.domain, i.published_at, i.extra, i.vec, s.significance "
        "FROM items i JOIN stories s ON s.id = i.story_id "
        "WHERE i.published_at >= ? AND i.vec IS NOT NULL", (cutoff,)).fetchall()
    known = rank.names(r["title"] for r in rows)
    story_of, item_names, vecs = [], [], []
    outlets: dict[int, dict[str, float]] = {}
    points: dict[int, int] = {}
    recent: dict[int, int] = {}
    sig: dict[int, int] = {}
    for r in rows:
        v = unpack(r["vec"]).astype(np.float32)
        norm = float(np.linalg.norm(v))
        if len(v) != tuning.EMBED_DIM or norm == 0:
            continue
        sid = r["story_id"]
        story_of.append(sid)
        item_names.append(rank.title_names(r["title"], known))
        vecs.append(v / norm)
        age = max((now - parse(r["published_at"])).total_seconds() / 3600.0, 0.0)
        seen = outlets.setdefault(sid, {})
        seen[r["domain"]] = min(seen.get(r["domain"], age), age)
        if r["published_at"] >= fresh:
            recent[sid] = recent.get(sid, 0) + 1
        if r["significance"] is not None:
            sig[sid] = r["significance"]
        extra = brain.json_dict(r["extra"])
        for key in ("points", "upvotes", "likes"):
            p = extra.get(key)
            if isinstance(p, int) and not isinstance(p, bool) and p > points.get(sid, 0):
                points[sid] = p
    n_stories = len(outlets)
    max_df = max(tuning.BIG_NAME_MIN_DF, tuning.BIG_NAME_MAX_SHARE * n_stories)
    found = rank.threads(story_of, item_names, np.stack(vecs) if vecs else np.zeros((0, tuning.EMBED_DIM)),
                         max_df)
    out = []
    for sid in ids:
        members = found.get(sid, frozenset({sid}))
        coverage, n_outlets = rank.reach(outlets, members)
        sigs = [sig[m] for m in members if m in sig]
        big = rank.impact(coverage, max((points.get(m, 0) for m in members), default=0),
                          sum(recent.get(m, 0) for m in members), max(sigs) if sigs else None)
        out.append((big, json.dumps(sorted(members - {sid})), n_outlets, sid))
    return out


def labels_for(rows, opened: set[int]) -> tuple[np.ndarray, np.ndarray]:
    """(label, weight) per story; weight 0 means no feedback. Explicit beats implicit."""
    y, w = np.zeros(len(rows)), np.zeros(len(rows))
    for i, r in enumerate(rows):
        if r["vote"] > 0 or r["saved"]:
            y[i], w[i] = 1.0, 1.0
        elif r["vote"] < 0:
            y[i], w[i] = 0.0, 1.0
        elif r["dismissed"]:
            y[i], w[i] = 0.0, 0.5
        elif r["id"] in opened:
            y[i], w[i] = 1.0, 0.5
    return y, w


_cache: dict = {}  # the last fitted model, keyed by the feedback it was fitted on


def _fit(vecs: np.ndarray, y: np.ndarray, w: np.ndarray, background: np.ndarray) -> np.ndarray:
    # Unlabelled stories as weak negatives keep the model from deciding that everything
    # resembling the handful of labelled stories is wanted.
    x = np.vstack([vecs, background]) if len(background) else vecs
    return rank.train_logistic(x, np.concatenate([y, np.zeros(len(background))]),
                               np.concatenate([w, np.full(len(background), 0.1)]))


def learn(vecs: np.ndarray, y: np.ndarray, w: np.ndarray, background: np.ndarray,
          seed: int) -> tuple[np.ndarray | None, dict]:
    """Fit the personal model on all feedback ever given. Returns (weights, stats).

    `vecs`, `y`, `w` are the reacted-to stories in the order the reader reacted.
    `background` is unlabelled recent stories. The AUC is an honest check: the same
    recipe fitted on the older two thirds of the feedback, scored on the newest third.
    """
    pos, neg = int((y > 0.5).sum()), int((y <= 0.5).sum())
    stats = {"labels": pos + neg, "positive": pos, "negative": neg, "active": False, "auc": None,
             "auc_on": 0}
    if pos + neg < tuning.CLASSIFIER_MIN_LABELS or pos < 5 or neg < 5:
        return None, stats
    # Keyed on the feedback only. The background sample is whatever was recent when the
    # model was last fitted; refitting every time a new story arrives would cost a fit a
    # minute for no real change, so within a day the model moves only when feedback does.
    key = (vecs.tobytes(), y.tobytes(), w.tobytes(), seed)
    if _cache.get("key") == key:
        return _cache["model"], _cache["stats"]
    rng = random.Random(seed)
    bg = background[rng.sample(range(len(background)), min(200, len(background)))] \
        if len(background) else background
    model = _fit(vecs, y, w, bg)
    cut = (2 * len(y)) // 3
    held = slice(cut, len(y))
    newest = y[held]
    # Reported only when it means something: at least eight held-out stories with at
    # least two of each kind, and both kinds to learn from before them.
    if (len(newest) >= 8 and min((newest > 0.5).sum(), (newest <= 0.5).sum()) >= 2
            and len(set(y[:cut].tolist())) == 2):
        early = _fit(vecs[:cut], y[:cut], w[:cut], bg)
        stats["auc"] = round(rank.auc(rank.predict_logistic(early, vecs[held]), y[held]), 3)
        stats["auc_on"] = len(y) - cut
    stats["active"] = True
    _cache.update(key=key, model=model, stats=stats)
    return model, stats


def tick(conn: sqlite3.Connection, now: datetime) -> int:
    """Rescore every recent story. Returns how many were scored."""
    rows, vecs = _load(conn, now)
    if not rows:
        return 0
    probes = load_probes(conn, tuning.EMBED_DIM)
    rel = rank.relevance(vecs, probes.pos_vecs.astype(np.float64), probes.pos_weights,
                         probes.mute_vecs.astype(np.float64), probes.anti_vecs.astype(np.float64))
    opened = _opened(conn)
    fb_rows, fb_vecs = _feedback(conn)
    fb_y, fb_w = labels_for(fb_rows, opened)
    _, window_w = labels_for(rows, opened)
    model, stats = learn(fb_vecs, fb_y, fb_w, vecs[window_w == 0], seed=now.toordinal())
    stats = dict(stats)
    score = rel.score
    if model is not None:
        b = tuning.CLASSIFIER_BLEND
        score = (1 - b) * score + b * rank.percentiles(np.round(rank.predict_logistic(model, vecs), 9))
    coverage, points, recent = _item_signals(conn, now)

    updates = []
    for i, r in enumerate(rows):
        imp = rank.impact(coverage.get(r["id"], 0.0), points.get(r["id"], 0), recent.get(r["id"], 0),
                          r["significance"])
        age = (now - parse(r["last_item_at"])).total_seconds() / 3600.0
        decided = r["mute_checked"] or r["muted"] == MUTE_CONFIRMED
        muted = r["muted"] if decided else int(bool(rel.muted[i]))
        entry = probes.pos_ids[int(rel.best[i])] if rel.best[i] >= 0 and probes.pos_ids else None
        updates.append((float(score[i]), imp, rank.top_score(float(score[i]), imp, age, r["lane"]),
                        entry, muted, r["id"]))
    conn.executemany("UPDATE stories SET relevance = ?, impact = ?, top_score = ?, match_entry = ?, "
                     "muted = ? WHERE id = ?", updates)
    conn.executemany("UPDATE stories SET big = ?, thread = ?, thread_outlets = ? WHERE id = ?",
                     _thread_updates(conn, now, [r["id"] for r in rows]))
    stats["scored"], stats["at"] = len(rows), iso(now)
    conn.execute("INSERT INTO kv (key, value) VALUES ('model_stats', ?) "
                 "ON CONFLICT (key) DO UPDATE SET value = excluded.value", (json.dumps(stats),))
    conn.commit()
    return len(rows)


def big(conn: sqlite3.Connection, now: datetime) -> list[int]:
    """The big stories, biggest first: one story for each of the most covered threads."""
    cutoff = iso(now - timedelta(hours=tuning.RANK_WINDOW_HOURS))
    cands = [rank.BigCandidate(r["id"], r["lane"], r["big"], r["impact"] or 0.0, bool(r["muted"]),
                               frozenset(i for i in brain.json_list(r["thread"]) if isinstance(i, int)))
             for r in conn.execute(
                 "SELECT id, lane, big, impact, muted, thread FROM stories WHERE last_item_at >= ? "
                 "AND big IS NOT NULL AND merged_into IS NULL AND dismissed = 0 AND vote >= 0 "
                 "ORDER BY big DESC, id LIMIT 400", (cutoff,))]
    hidden = {r[0] for r in conn.execute(
        "SELECT id FROM stories WHERE (dismissed = 1 OR vote < 0) AND last_item_at >= ?",
        (iso(now - timedelta(days=tuning.BIG_POOL_DAYS)),))}
    return rank.assemble_big(cands, hidden)


def top(conn: sqlite3.Connection, now: datetime, exclude: frozenset[int] = frozenset()) -> list[tuple[int, str]]:
    """Today's Top: (story id, slot label) in display order. `exclude` is what the big
    stories already show."""
    cutoff = iso(now - timedelta(hours=tuning.RANK_WINDOW_HOURS))
    base = (f"SELECT s.id, s.lane, s.top_score, s.relevance, s.impact, s.muted, {_VEC_COLS} "
            "FROM stories s WHERE s.last_item_at >= ? AND s.top_score IS NOT NULL "
            "AND s.merged_into IS NULL "
            "AND s.dismissed = 0 AND s.vote >= 0 ")
    seen: dict[int, rank.Candidate] = {}
    for order, limit in (("s.top_score DESC, s.id", 300), ("s.impact DESC, s.id", 150)):
        for r in conn.execute(base + f"ORDER BY {order} LIMIT ?", (cutoff, limit)):
            if r["id"] in seen or r["id"] in exclude:
                continue
            seen[r["id"]] = rank.Candidate(r["id"], r["lane"], r["top_score"], r["relevance"],
                                           r["impact"], bool(r["muted"]), story_vec(r))
    return rank.assemble_top(list(seen.values()), seed=now.toordinal())
