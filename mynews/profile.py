"""the owner's profile: editable lines of text that steer ranking and idea generation.

`profile.seed.yaml` is read once, into an empty table. After that the database is
the profile. The model may add lines only as `status = 'suggested'`; nothing it
writes becomes active without an explicit accept.
"""
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from .cluster import pack, unpack
from .embed import Embedder
from .timeutil import iso

# What each kind is used for.
PROBE_KINDS = ("interest", "problem")          # matched against stories for relevance
NEGATIVE_KINDS = ("mute", "anti")              # mute hides; anti lowers
CONTEXT_KINDS = ("build", "beneficiary", "skill")  # given to idea generation only
KINDS = PROBE_KINDS + NEGATIVE_KINDS + CONTEXT_KINDS
MAX_TEXT = 300


def add(conn: sqlite3.Connection, kind: str, text: str, now: datetime, weight: float = 1.0,
        origin: str = "user", status: str = "active", note: str = "") -> int | None:
    text = " ".join(text.split())[:MAX_TEXT]
    if kind not in KINDS or not text:
        return None
    if conn.execute("SELECT 1 FROM profile_entries WHERE kind = ? AND lower(text) = lower(?) "
                    "AND status != 'dismissed'", (kind, text)).fetchone():
        return None
    return conn.execute(
        "INSERT INTO profile_entries (kind, text, weight, origin, status, note, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (kind, text, max(0.0, min(2.0, weight)), origin, status, note[:300], iso(now))).lastrowid


def seed(conn: sqlite3.Connection, path: Path, now: datetime) -> int:
    """Load the seed file into an empty profile. Returns the number of lines added."""
    if conn.execute("SELECT 1 FROM profile_entries LIMIT 1").fetchone() or not path.is_file():
        return 0
    data = yaml.safe_load(path.read_text()) or {}
    plan = [("interest", "interests", 1.0), ("interest", "world_focus", 1.0),
            ("interest", "world_background", 0.5), ("problem", "open_problems", 1.0),
            ("mute", "mutes", 1.0), ("anti", "anti_interests", 1.0), ("build", "build_types", 1.0),
            ("beneficiary", "beneficiaries", 1.0), ("skill", "skills", 1.0)]
    n = 0
    for kind, key, weight in plan:
        for text in data.get(key) or []:
            if isinstance(text, str) and add(conn, kind, text, now, weight, origin="seed"):
                n += 1
    meta = {"impact": data.get("impact") or {}, "mix": data.get("mix") or {},
            "papers": data.get("papers") or ""}
    conn.execute("INSERT OR REPLACE INTO kv (key, value) VALUES ('profile_meta', ?)",
                 (json.dumps(meta),))
    conn.commit()
    return n


def meta(conn: sqlite3.Connection) -> dict:
    row = conn.execute("SELECT value FROM kv WHERE key = 'profile_meta'").fetchone()
    try:
        value = json.loads(row[0]) if row else {}
    except ValueError:
        value = {}
    return value if isinstance(value, dict) else {}


def embed_pending(conn: sqlite3.Connection, embedder: Embedder) -> int:
    """Embed lines added or edited since the last pass (the API cannot: it has no model)."""
    rows = conn.execute("SELECT id, text FROM profile_entries WHERE vec IS NULL "
                        "AND status = 'active'").fetchall()
    if not rows:
        return 0
    for row, vec in zip(rows, embedder.embed([r["text"] for r in rows])):
        conn.execute("UPDATE profile_entries SET vec = ? WHERE id = ?", (pack(vec), row["id"]))
    conn.commit()
    return len(rows)


@dataclass
class Probes:
    pos_ids: list[int]
    pos_vecs: np.ndarray
    pos_weights: np.ndarray
    mute_vecs: np.ndarray
    anti_vecs: np.ndarray


def _stack(vecs: list[np.ndarray], dim: int) -> np.ndarray:
    return np.stack(vecs) if vecs else np.zeros((0, dim), dtype=np.float32)


def load_probes(conn: sqlite3.Connection, dim: int) -> Probes:
    pos_ids, pos, weights, mute, anti = [], [], [], [], []
    for r in conn.execute("SELECT id, kind, weight, vec FROM profile_entries "
                          "WHERE status = 'active' AND vec IS NOT NULL AND weight > 0 ORDER BY id"):
        vec = unpack(r["vec"])
        if len(vec) != dim:
            continue
        if r["kind"] in PROBE_KINDS:
            pos_ids.append(r["id"])
            pos.append(vec)
            weights.append(r["weight"])
        elif r["kind"] == "mute":
            mute.append(vec)
        elif r["kind"] == "anti":
            anti.append(vec)
    return Probes(pos_ids, _stack(pos, dim), np.asarray(weights, dtype=float),
                  _stack(mute, dim), _stack(anti, dim))


def context(conn: sqlite3.Connection) -> dict[str, list[str]]:
    """The active profile as plain text, grouped by kind, for prompts."""
    out: dict[str, list[str]] = {k: [] for k in KINDS}
    for r in conn.execute("SELECT kind, text FROM profile_entries WHERE status = 'active' "
                          "AND weight > 0 ORDER BY weight DESC, id"):
        if r["kind"] in out:
            out[r["kind"]].append(r["text"])
    return out
