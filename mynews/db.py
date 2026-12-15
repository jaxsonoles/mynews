"""SQLite connection and schema. MIGRATIONS is append-only: never edit a shipped entry."""
import sqlite3
from pathlib import Path

MIGRATIONS = [
    # 1 — phase 1 spine
    """
    CREATE TABLE sources (
        id            TEXT PRIMARY KEY,
        lane          TEXT NOT NULL,
        kind          TEXT NOT NULL,
        parser        TEXT,
        url           TEXT NOT NULL,
        every_min     INTEGER NOT NULL,
        enabled       INTEGER NOT NULL DEFAULT 1,
        etag          TEXT,
        last_modified TEXT,
        last_fetch_at TEXT,
        last_ok_at    TEXT,
        last_status   TEXT,
        fail_count    INTEGER NOT NULL DEFAULT 0,
        next_due_at   TEXT,
        items_total   INTEGER NOT NULL DEFAULT 0
    );

    CREATE TABLE stories (
        id            INTEGER PRIMARY KEY,
        title         TEXT NOT NULL,
        lane          TEXT NOT NULL,
        sort_ts       TEXT NOT NULL,
        first_seen_at TEXT NOT NULL,
        last_item_at  TEXT NOT NULL,
        n_items       INTEGER NOT NULL DEFAULT 0,
        n_domains     INTEGER NOT NULL DEFAULT 0,
        vec_sum       BLOB,
        n_vec         INTEGER NOT NULL DEFAULT 0
    );
    CREATE INDEX stories_recent ON stories (sort_ts DESC, id DESC);
    CREATE INDEX stories_lane_recent ON stories (lane, sort_ts DESC, id DESC);
    CREATE INDEX stories_active ON stories (last_item_at);

    CREATE TABLE items (
        id            INTEGER PRIMARY KEY,
        source_id     TEXT NOT NULL REFERENCES sources (id),
        ext_id        TEXT NOT NULL,
        story_id      INTEGER NOT NULL REFERENCES stories (id),
        url           TEXT NOT NULL,
        canonical_url TEXT NOT NULL,
        domain        TEXT NOT NULL,
        title         TEXT NOT NULL,
        title_key     TEXT NOT NULL,
        summary       TEXT NOT NULL DEFAULT '',
        author        TEXT NOT NULL DEFAULT '',
        published_at  TEXT NOT NULL,
        fetched_at    TEXT NOT NULL,
        extra         TEXT NOT NULL DEFAULT '{}',
        vec           BLOB,
        UNIQUE (source_id, ext_id)
    );
    CREATE INDEX items_story ON items (story_id);
    CREATE INDEX items_canonical ON items (canonical_url, fetched_at);
    CREATE INDEX items_title_key ON items (title_key, fetched_at);

    CREATE VIRTUAL TABLE items_fts USING fts5 (
        title, summary, content='items', content_rowid='id', tokenize='porter unicode61'
    );
    CREATE TRIGGER items_ai AFTER INSERT ON items BEGIN
        INSERT INTO items_fts (rowid, title, summary) VALUES (new.id, new.title, new.summary);
    END;
    CREATE TRIGGER items_ad AFTER DELETE ON items BEGIN
        INSERT INTO items_fts (items_fts, rowid, title, summary)
        VALUES ('delete', old.id, old.title, old.summary);
    END;

    CREATE TABLE saved (
        story_id INTEGER PRIMARY KEY REFERENCES stories (id),
        saved_at TEXT NOT NULL,
        note     TEXT NOT NULL DEFAULT ''
    );

    CREATE TABLE events (
        id       INTEGER PRIMARY KEY,
        ts       TEXT NOT NULL,
        kind     TEXT NOT NULL,
        story_id INTEGER,
        surface  TEXT NOT NULL DEFAULT '',
        position INTEGER,
        meta     TEXT NOT NULL DEFAULT '{}'
    );
    CREATE INDEX events_story ON events (story_id, kind);
    """,
]


def connect(path: Path | str) -> sqlite3.Connection:
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def migrate(conn: sqlite3.Connection) -> None:
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    for i, sql in enumerate(MIGRATIONS[version:], start=version + 1):
        conn.executescript(f"BEGIN;\n{sql}\nPRAGMA user_version={i};\nCOMMIT;")


def open_db(path: Path | str) -> sqlite3.Connection:
    conn = connect(path)
    migrate(conn)
    return conn
