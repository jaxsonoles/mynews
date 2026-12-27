"""SQLite connection and schema. MIGRATIONS is append-only: never edit a shipped entry."""
import sqlite3
import time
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
    # 2 — phase 2: model queue and ledger, profile, ranking, triage, explainers
    """
    CREATE TABLE kv (key TEXT PRIMARY KEY, value TEXT NOT NULL);

    CREATE TABLE llm_jobs (
        id            INTEGER PRIMARY KEY,
        kind          TEXT NOT NULL,
        payload       TEXT NOT NULL,
        model         TEXT NOT NULL,
        priority      INTEGER NOT NULL,
        status        TEXT NOT NULL,
        dedupe        TEXT,
        created_at    TEXT NOT NULL,
        started_at    TEXT,
        finished_at   TEXT,
        called        INTEGER NOT NULL DEFAULT 0,
        input_tokens  INTEGER NOT NULL DEFAULT 0,
        output_tokens INTEGER NOT NULL DEFAULT 0,
        duration_ms   INTEGER NOT NULL DEFAULT 0,
        error         TEXT NOT NULL DEFAULT ''
    );
    CREATE INDEX llm_jobs_queue ON llm_jobs (status, priority, id);
    CREATE INDEX llm_jobs_ledger ON llm_jobs (model, started_at);

    CREATE TABLE profile_entries (
        id         INTEGER PRIMARY KEY,
        kind       TEXT NOT NULL,
        text       TEXT NOT NULL,
        weight     REAL NOT NULL DEFAULT 1.0,
        origin     TEXT NOT NULL DEFAULT 'user',
        status     TEXT NOT NULL DEFAULT 'active',
        note       TEXT NOT NULL DEFAULT '',
        vec        BLOB,
        created_at TEXT NOT NULL
    );

    ALTER TABLE stories ADD COLUMN relevance REAL;
    ALTER TABLE stories ADD COLUMN impact REAL;
    ALTER TABLE stories ADD COLUMN top_score REAL;
    ALTER TABLE stories ADD COLUMN match_entry INTEGER;
    ALTER TABLE stories ADD COLUMN muted INTEGER NOT NULL DEFAULT 0;
    ALTER TABLE stories ADD COLUMN vote INTEGER NOT NULL DEFAULT 0;
    ALTER TABLE stories ADD COLUMN dismissed INTEGER NOT NULL DEFAULT 0;
    ALTER TABLE stories ADD COLUMN triaged_at TEXT;
    ALTER TABLE stories ADD COLUMN significance INTEGER;
    ALTER TABLE stories ADD COLUMN brief TEXT;
    ALTER TABLE stories ADD COLUMN why TEXT;
    ALTER TABLE stories ADD COLUMN signals TEXT NOT NULL DEFAULT '[]';
    ALTER TABLE stories ADD COLUMN concepts TEXT NOT NULL DEFAULT '[]';
    CREATE INDEX stories_top ON stories (top_score DESC);

    ALTER TABLE stories ADD COLUMN merged_into INTEGER;
    ALTER TABLE stories ADD COLUMN mute_checked INTEGER NOT NULL DEFAULT 0;
    CREATE TABLE merge_candidates (
        id         INTEGER PRIMARY KEY,
        story_id   INTEGER NOT NULL,
        other_id   INTEGER NOT NULL,
        score      REAL NOT NULL,
        status     TEXT NOT NULL DEFAULT 'pending',
        created_at TEXT NOT NULL,
        UNIQUE (story_id, other_id)
    );
    CREATE INDEX merge_pending ON merge_candidates (status, id);

    CREATE TABLE concepts (
        key          TEXT PRIMARY KEY,
        name         TEXT NOT NULL,
        wiki_title   TEXT,
        wiki_extract TEXT,
        wiki_url     TEXT,
        checked_at   TEXT
    );
    """,
    # 3 — phase 3: the idea engine
    """
    CREATE TABLE ideas (
        id           INTEGER PRIMARY KEY,
        title        TEXT NOT NULL,
        pitch        TEXT NOT NULL,
        problem      TEXT NOT NULL DEFAULT '',
        who          TEXT NOT NULL DEFAULT '',
        why_now      TEXT NOT NULL DEFAULT '',
        build        TEXT NOT NULL DEFAULT '',
        first_slice  TEXT NOT NULL DEFAULT '',
        twist        TEXT NOT NULL DEFAULT '',
        lens         TEXT NOT NULL DEFAULT '',
        obviousness  INTEGER NOT NULL DEFAULT 50,
        queries      TEXT NOT NULL DEFAULT '[]',
        status       TEXT NOT NULL DEFAULT 'spark',
        kill_reason  TEXT NOT NULL DEFAULT '',
        created_at   TEXT NOT NULL,
        updated_at   TEXT NOT NULL,
        searched_at  TEXT,
        judged_at    TEXT,
        surfaced_on  TEXT,
        candidates   TEXT NOT NULL DEFAULT '[]',
        search_log   TEXT NOT NULL DEFAULT '[]',
        crowdedness  TEXT NOT NULL DEFAULT '',
        neighbours   TEXT NOT NULL DEFAULT '[]',
        scores       TEXT NOT NULL DEFAULT '{}',
        gates        TEXT NOT NULL DEFAULT '[]',
        objection    TEXT NOT NULL DEFAULT '',
        cheapest_test TEXT NOT NULL DEFAULT '',
        fit          REAL,
        vec          BLOB
    );
    CREATE INDEX ideas_status ON ideas (status, id);

    CREATE TABLE idea_stories (
        idea_id  INTEGER NOT NULL REFERENCES ideas (id),
        story_id INTEGER NOT NULL REFERENCES stories (id),
        PRIMARY KEY (idea_id, story_id)
    );
    """,
    # 4 — reader cache; idea fields added after the phase 3 review
    """
    CREATE TABLE articles (
        item_id    INTEGER PRIMARY KEY REFERENCES items (id),
        url        TEXT NOT NULL,
        status     TEXT NOT NULL,
        title      TEXT NOT NULL DEFAULT '',
        byline     TEXT NOT NULL DEFAULT '',
        blocks     TEXT NOT NULL DEFAULT '[]',
        words      INTEGER NOT NULL DEFAULT 0,
        fetched_at TEXT NOT NULL
    );
    ALTER TABLE ideas ADD COLUMN chain TEXT NOT NULL DEFAULT '';
    ALTER TABLE ideas ADD COLUMN judge_obviousness INTEGER;

    -- Partial indexes for lookups that otherwise scan every story each worker pass.
    CREATE INDEX stories_mute_suspects ON stories (id)
        WHERE muted = 1 AND mute_checked = 0 AND merged_into IS NULL;
    CREATE INDEX stories_feedback ON stories (id) WHERE vote != 0 OR dismissed = 1;
    CREATE INDEX stories_triaged ON stories (id) WHERE triaged_at IS NOT NULL;
    CREATE INDEX stories_signals ON stories (significance DESC, id DESC)
        WHERE triaged_at IS NOT NULL AND signals != '[]';
    CREATE INDEX llm_jobs_kind ON llm_jobs (kind, created_at);
    CREATE INDEX events_kind ON events (kind, story_id);
    """,
    # 5 — obvious-idea baseline: what the fast model proposes first, to measure ideas against
    """
    CREATE TABLE idea_baseline (
        id   INTEGER PRIMARY KEY,
        day  TEXT NOT NULL,
        text TEXT NOT NULL,
        vec  BLOB NOT NULL
    );
    CREATE INDEX idea_baseline_day ON idea_baseline (day);
    """,
    # 6 — each new idea is compared with the day's obvious ideas before anything else
    """
    ALTER TABLE ideas ADD COLUMN obvious_checked INTEGER NOT NULL DEFAULT 0;
    """,
    # 7 — the daily brief
    """
    CREATE TABLE briefs (
        day        TEXT PRIMARY KEY,
        created_at TEXT NOT NULL,
        data       TEXT NOT NULL
    );
    """,
    # 8 — the big stories: impact of the thread a story belongs to, whoever it is for
    """
    ALTER TABLE stories ADD COLUMN big REAL;
    ALTER TABLE stories ADD COLUMN thread TEXT NOT NULL DEFAULT '[]';
    ALTER TABLE stories ADD COLUMN thread_outlets INTEGER NOT NULL DEFAULT 0;
    """,
    # 9 — notifications to the phone
    """
    CREATE TABLE push_subscriptions (
        id          INTEGER PRIMARY KEY,
        endpoint    TEXT NOT NULL UNIQUE,
        p256dh      TEXT NOT NULL,
        auth        TEXT NOT NULL,
        device      TEXT NOT NULL DEFAULT '',
        created_at  TEXT NOT NULL,
        last_ok_at  TEXT,
        last_error  TEXT NOT NULL DEFAULT '',
        fail_count  INTEGER NOT NULL DEFAULT 0
    );
    CREATE TABLE pushes (
        id          INTEGER PRIMARY KEY,
        sent_at     TEXT NOT NULL,
        test        INTEGER NOT NULL DEFAULT 0,
        title       TEXT NOT NULL,
        body        TEXT NOT NULL,
        delivered   INTEGER NOT NULL DEFAULT 0,
        failed      INTEGER NOT NULL DEFAULT 0,
        error       TEXT NOT NULL DEFAULT ''
    );
    CREATE INDEX pushes_sent ON pushes (sent_at);
    CREATE TABLE notifications (
        id          INTEGER PRIMARY KEY,
        key         TEXT NOT NULL UNIQUE,
        kind        TEXT NOT NULL,
        title       TEXT NOT NULL,
        body        TEXT NOT NULL,
        url         TEXT NOT NULL,
        story_id    INTEGER,
        created_at  TEXT NOT NULL,
        status      TEXT NOT NULL DEFAULT 'pending',
        push_id     INTEGER REFERENCES pushes (id)
    );
    CREATE INDEX notifications_status ON notifications (status, id);
    CREATE INDEX notifications_story ON notifications (story_id);
    """,
    # 10 — the strong tier moved from Sonnet to Opus, with Sonnet as its fallback. Record which
    # model answered; a Sonnet job still waiting would otherwise have no budget and never run.
    """
    ALTER TABLE llm_jobs ADD COLUMN served_by TEXT NOT NULL DEFAULT '';
    UPDATE llm_jobs SET model = 'opus' WHERE model = 'sonnet' AND status = 'queued';
    """,
    # 11 — the Learn page: how hard each concept is for this reader, whether its Wikipedia
    # hit is really about it, and the concepts the reader has marked as learned
    """
    ALTER TABLE concepts ADD COLUMN level INTEGER;
    ALTER TABLE concepts ADD COLUMN wiki_fits INTEGER;
    ALTER TABLE concepts ADD COLUMN rated_at TEXT;
    ALTER TABLE concepts ADD COLUMN learned_at TEXT;
    """,
    # 12 — when the Wikipedia search found the wrong article (or none), the rating names the
    # right one and it is looked up by title. Concepts already rated that way are rated again.
    """
    ALTER TABLE concepts ADD COLUMN wiki_alt TEXT;
    ALTER TABLE concepts ADD COLUMN alt_checked_at TEXT;
    UPDATE concepts SET rated_at = NULL WHERE rated_at IS NOT NULL AND (wiki_fits = 0 OR wiki_url IS NULL);
    """,
    # 13 — the name check now accepts British and American spellings alike: look again at the
    # named articles it turned down
    """
    UPDATE concepts SET alt_checked_at = NULL WHERE wiki_alt IS NOT NULL AND wiki_fits = 0;
    """,
    # 14 — the strong tier is asked for by its full id (claude-opus-5-6), because the `opus`
    # alias still meant 5.5. A job still queued for `opus` would have no budget and never run.
    """
    UPDATE llm_jobs SET model = 'claude-opus-5-6' WHERE model = 'opus' AND status = 'queued';
    """,
]


def _patiently(conn: sqlite3.Connection, sql: str, tries: int = 100) -> None:
    """Run a statement that SQLite may refuse outright with "database is locked".

    Switching to WAL and taking the write lock up front can fail immediately,
    without waiting for the busy timeout, when another process is doing the same.
    """
    for attempt in range(tries):
        try:
            conn.execute(sql)
            return
        except sqlite3.OperationalError as e:
            if "locked" not in str(e) or attempt == tries - 1:
                raise
            time.sleep(0.05)


def connect(path: Path | str) -> sqlite3.Connection:
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    _patiently(conn, "PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def _statements(script: str):
    """Split a migration into single statements (triggers contain semicolons)."""
    buf = ""
    for line in script.splitlines(keepends=True):
        buf += line
        if sqlite3.complete_statement(buf):
            yield buf.strip()
            buf = ""


def migrate(conn: sqlite3.Connection) -> None:
    """Apply pending migrations. Safe when the API and the worker start together: the
    version is read again under the write lock, so each migration runs exactly once."""
    if conn.execute("PRAGMA user_version").fetchone()[0] >= len(MIGRATIONS):
        return
    _patiently(conn, "BEGIN IMMEDIATE")
    try:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        for i, script in enumerate(MIGRATIONS[version:], start=version + 1):
            for statement in _statements(script):
                conn.execute(statement)
            conn.execute(f"PRAGMA user_version={i}")
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise


def open_db(path: Path | str) -> sqlite3.Connection:
    conn = connect(path)
    migrate(conn)
    return conn
