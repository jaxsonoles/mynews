"""Migrations: applied exactly once, even when two processes start together."""
import sqlite3
import tempfile
import threading
from pathlib import Path

from mynews.db import MIGRATIONS, _statements, connect, migrate, open_db


def test_concurrent_migrations_apply_exactly_once():
    for _ in range(25):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.db"
            errors: list[BaseException] = []

            def start() -> None:
                try:
                    conn = connect(path)
                    migrate(conn)
                    conn.close()
                except BaseException as e:  # noqa: BLE001
                    errors.append(e)

            threads = [threading.Thread(target=start) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            assert errors == []
            conn = connect(path)
            assert conn.execute("PRAGMA user_version").fetchone()[0] == len(MIGRATIONS)
            assert conn.execute("SELECT count(*) FROM sqlite_master WHERE name = 'stories'").fetchone()[0] == 1


def test_migrating_twice_changes_nothing_and_a_failed_migration_leaves_no_trace(monkeypatch):
    conn = open_db(":memory:")
    before = conn.execute("SELECT count(*) FROM sqlite_master").fetchone()[0]
    migrate(conn)
    assert conn.execute("SELECT count(*) FROM sqlite_master").fetchone()[0] == before

    monkeypatch.setattr("mynews.db.MIGRATIONS", MIGRATIONS + ["CREATE TABLE extra (x);\nCREATE TABLE stories (y);\n"])
    try:
        migrate(conn)
    except sqlite3.OperationalError:
        pass
    assert conn.execute("PRAGMA user_version").fetchone()[0] == len(MIGRATIONS)
    assert conn.execute("SELECT count(*) FROM sqlite_master WHERE name = 'extra'").fetchone()[0] == 0


def test_statements_are_split_whole_including_triggers():
    parts = list(_statements(MIGRATIONS[0]))
    assert all(sqlite3.complete_statement(p) for p in parts)
    assert sum(p.startswith("CREATE TRIGGER") for p in parts) == 2
    assert sum(p.startswith("CREATE TABLE") for p in parts) == 5


def test_concepts_rated_before_the_article_suggestions_are_rated_again_if_their_hit_was_wrong(monkeypatch):
    conn = connect(":memory:")
    monkeypatch.setattr("mynews.db.MIGRATIONS", MIGRATIONS[:11])
    migrate(conn)
    conn.executescript(
        "INSERT INTO concepts (key, name, wiki_url, wiki_fits, rated_at) VALUES "
        "('fits', 'Fits', 'https://en.wikipedia.org/wiki/F', 1, 'x'), "
        "('wrong', 'Wrong', 'https://en.wikipedia.org/wiki/W', 0, 'x'), "
        "('none', 'None', NULL, NULL, 'x'), ('unrated', 'Unrated', NULL, NULL, NULL);")
    monkeypatch.setattr("mynews.db.MIGRATIONS", MIGRATIONS)
    migrate(conn)
    rated = {r[0]: r[1] for r in conn.execute("SELECT key, rated_at FROM concepts")}
    assert rated == {"fits": "x", "wrong": None, "none": None, "unrated": None}


def test_named_articles_turned_down_before_the_spelling_rule_are_looked_up_again(monkeypatch):
    conn = connect(":memory:")
    monkeypatch.setattr("mynews.db.MIGRATIONS", MIGRATIONS[:12])
    migrate(conn)
    conn.executescript(
        "INSERT INTO concepts (key, name, wiki_fits, wiki_alt, alt_checked_at) VALUES "
        "('refused', 'Refused', 0, 'Other', 'x'), ('taken', 'Taken', NULL, 'Taken', 'x'), "
        "('judged', 'Judged', 1, 'Judged', 'x'), ('plain', 'Plain', 0, NULL, NULL);")
    monkeypatch.setattr("mynews.db.MIGRATIONS", MIGRATIONS)
    migrate(conn)
    checked = {r[0]: r[1] for r in conn.execute("SELECT key, alt_checked_at FROM concepts")}
    assert checked == {"refused": None, "taken": "x", "judged": "x", "plain": None}
