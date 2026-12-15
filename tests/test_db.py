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
