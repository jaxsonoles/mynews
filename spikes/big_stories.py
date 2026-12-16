"""Show the big stories and their threads on a copy of the live database.

Rerun after changing anything in tuning.BIG_*: read each thread and check that its
stories are about one thing, and that the biggest events of the week are on the list.

    ~/.local/bin/uv run python spikes/big_stories.py [path to database]

The live database is copied first and never written.
"""
import json
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mynews import db, ranker  # noqa: E402
from mynews.timeutil import now as utcnow  # noqa: E402


def main(path: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "copy.db"
        src = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        dst = sqlite3.connect(copy)
        src.backup(dst)
        src.close()
        dst.close()
        conn = db.open_db(copy)
        now = utcnow()
        start = time.monotonic()
        scored = ranker.tick(conn, now)
        print(f"ranked {scored} stories in {time.monotonic() - start:.2f} s\n")
        title = lambda sid: conn.execute("SELECT title FROM stories WHERE id = ?", (sid,)).fetchone()[0]  # noqa: E731
        for sid in ranker.big(conn, now):
            r = conn.execute("SELECT lane, big, impact, thread, thread_outlets FROM stories WHERE id = ?",
                             (sid,)).fetchone()
            thread = json.loads(r["thread"])
            print(f"{r['big']:.2f} (alone {r['impact']:.2f})  {r['lane']:<8} {r['thread_outlets']:>2} outlets  "
                  f"#{sid} {title(sid)[:90]}")
            for other in thread:
                print(f"{'':>34}#{other} {title(other)[:90]}")
            print()


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "mynews.db")
