"""The ranking pass over the database: score recent stories, learn from feedback, build Top.

Runs in the worker every cycle. Uses no model calls: with the queue paused, Top is
still ranked, just without the model's significance score.
"""
import json
import random
import sqlite3
from datetime import datetime, timedelta

import numpy as np

from . import rank, trust, tuning
from .cluster import unpack
from .profile import load_probes
from .timeutil import iso, parse

# stories.muted: similarity to a muted topic only makes a story a suspect (kept out of
# Top). It is hidden everywhere only once the model, which reads the headline, agrees.
MUTE_SUSPECT, MUTE_CONFIRMED = 1, 2


def _load(conn: sqlite3.Connection, now: datetime):
    """Recent stories that have a vector, as (rows, matrix of unit vectors)."""
    cutoff = iso(now - timedelta(hours=tuning.RANK_WINDOW_HOURS))
    rows, vecs = [], []
    for r in conn.execute(
            "SELECT s.id, s.lane, s.last_item_at, s.n_domains, s.significance, s.muted, s.mute_checked, s.vote, "
            "s.dismissed, s.vec_sum, s.n_vec, (SELECT 1 FROM saved WHERE story_id = s.id) AS saved, "
            "(SELECT vec FROM items WHERE story_id = s.id AND vec IS NOT NULL ORDER BY id LIMIT 1) "
            "AS first_vec FROM stories s WHERE s.last_item_at >= ? AND s.merged_into IS NULL", (cutoff,)):
        raw = r["vec_sum"] if r["n_vec"] else r["first_vec"]
        if raw is None:
            continue
        v = unpack(raw).astype(np.float64)
        norm = float(np.linalg.norm(v))
        if len(v) != tuning.EMBED_DIM or norm == 0:
            continue
        rows.append(r)
        vecs.append(v / norm)
    return rows, (np.stack(vecs) if vecs else np.zeros((0, tuning.EMBED_DIM)))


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
        try:
            extra = json.loads(r["extra"])
        except ValueError:
            continue
        if not isinstance(extra, dict):
            continue
        for key in ("points", "upvotes", "likes"):
            v = extra.get(key)
            if isinstance(v, int) and not isinstance(v, bool) and v > points.get(r["story_id"], 0):
                points[r["story_id"]] = v
    return {sid: trust.coverage(d) for sid, d in domains.items()}, points, recent


def _opened(conn: sqlite3.Connection) -> set[int]:
    return {r[0] for r in conn.execute("SELECT DISTINCT story_id FROM events WHERE kind = 'open'")}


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


def learn(vecs: np.ndarray, y: np.ndarray, w: np.ndarray, seed: int) -> tuple[np.ndarray | None, dict]:
    """Fit the personal model when there is enough feedback. Returns (weights, stats)."""
    labelled = w > 0
    pos, neg = int((labelled & (y > 0.5)).sum()), int((labelled & (y <= 0.5)).sum())
    stats = {"labels": pos + neg, "positive": pos, "negative": neg, "active": False, "auc": None}
    if pos + neg < tuning.CLASSIFIER_MIN_LABELS or pos < 5 or neg < 5:
        return None, stats
    # A sample of unlabelled stories as weak negatives keeps the model from deciding that
    # everything resembling the handful of labelled stories is wanted.
    rng = random.Random(seed)
    background = [i for i in range(len(w)) if not labelled[i]]
    extra = rng.sample(background, min(200, len(background)))
    idx = np.concatenate([np.flatnonzero(labelled), np.asarray(extra, dtype=int)])
    weights = np.concatenate([w[labelled], np.full(len(extra), 0.1)])
    model = rank.train_logistic(vecs[idx], y[idx], weights)
    # Honest check: fit on the older two thirds of the labels, score the newest third.
    lab = np.flatnonzero(labelled)
    cut = (2 * len(lab)) // 3
    held = lab[cut:]
    if len(set(y[lab[:cut]].tolist())) == 2 and len(set(y[held].tolist())) == 2:
        early = rank.train_logistic(vecs[lab[:cut]], y[lab[:cut]], w[lab[:cut]])
        stats["auc"] = round(rank.auc(rank.predict_logistic(early, vecs[held]), y[held]), 3)
    stats["active"] = True
    return model, stats


def tick(conn: sqlite3.Connection, now: datetime) -> int:
    """Rescore every recent story. Returns how many were scored."""
    rows, vecs = _load(conn, now)
    if not rows:
        return 0
    probes = load_probes(conn, tuning.EMBED_DIM)
    rel = rank.relevance(vecs, probes.pos_vecs.astype(np.float64), probes.pos_weights,
                         probes.mute_vecs.astype(np.float64), probes.anti_vecs.astype(np.float64))
    y, w = labels_for(rows, _opened(conn))
    model, stats = learn(vecs, y, w, seed=now.toordinal())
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
    stats["scored"], stats["at"] = len(rows), iso(now)
    conn.execute("INSERT INTO kv (key, value) VALUES ('model_stats', ?) "
                 "ON CONFLICT (key) DO UPDATE SET value = excluded.value", (json.dumps(stats),))
    conn.commit()
    return len(rows)


def top(conn: sqlite3.Connection, now: datetime) -> list[tuple[int, str]]:
    """Today's Top: (story id, slot label) in display order."""
    cutoff = iso(now - timedelta(hours=tuning.RANK_WINDOW_HOURS))
    base = ("SELECT s.id, s.lane, s.top_score, s.relevance, s.impact, s.muted, s.vec_sum, s.n_vec, "
            "(SELECT vec FROM items WHERE story_id = s.id AND vec IS NOT NULL ORDER BY id LIMIT 1) "
            "AS first_vec FROM stories s WHERE s.last_item_at >= ? AND s.top_score IS NOT NULL "
            "AND s.merged_into IS NULL "
            "AND s.dismissed = 0 AND s.vote >= 0 ")
    seen: dict[int, rank.Candidate] = {}
    for order, limit in (("s.top_score DESC, s.id", 300), ("s.impact DESC, s.id", 150)):
        for r in conn.execute(base + f"ORDER BY {order} LIMIT ?", (cutoff, limit)):
            if r["id"] in seen:
                continue
            raw = r["vec_sum"] if r["n_vec"] else r["first_vec"]
            vec = None
            if raw is not None:
                v = unpack(raw).astype(np.float64)
                norm = float(np.linalg.norm(v))
                vec = v / norm if norm > 0 else None
            seen[r["id"]] = rank.Candidate(r["id"], r["lane"], r["top_score"], r["relevance"],
                                           r["impact"], bool(r["muted"]), vec)
    return rank.assemble_top(list(seen.values()), seed=now.toordinal())
