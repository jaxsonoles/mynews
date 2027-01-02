"""Shared test helpers. The suite makes no network and no model calls."""
import hashlib
import os
import sqlite3
from datetime import UTC, datetime

import numpy as np
import pytest
from hypothesis import settings

from mynews import timeutil

NOW = datetime(2026, 12, 15, 12, 0, 0, tzinfo=UTC)

# The fixtures are dated around NOW, and old stories drop out of the app. So its clock starts
# there too, before the other modules import it; otherwise the suite fails a few weeks later.
_BEHIND = datetime.now(UTC) - NOW
timeutil.now = lambda: (datetime.now(UTC) - _BEHIND).replace(microsecond=0)

from mynews import tuning  # noqa: E402
from mynews.db import open_db  # noqa: E402
from mynews.sources import Source  # noqa: E402

settings.register_profile("default", deadline=None, max_examples=100)
settings.register_profile("fast", deadline=None, max_examples=25)
settings.register_profile("thorough", deadline=None, max_examples=2000)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))


class FakeEmbedder:
    """Deterministic stand-in for the model: a hashed bag of words, unit length.

    Titles that share most of their words get a high cosine; unrelated titles get
    a low one. That is the only property of a real embedder the code relies on.
    """
    dim = tuning.EMBED_DIM

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for word in text.lower().split():
                h = int.from_bytes(hashlib.blake2b(word.encode(), digest_size=4).digest(), "big")
                out[i, h % self.dim] += 1.0
            norm = np.linalg.norm(out[i])
            if norm == 0:
                out[i, 0] = 1.0
            else:
                out[i] /= norm
        return out


_template: bytes | None = None


def memory_db():
    """A fresh migrated in-memory database. Migrations run once per session; each call
    clones the result, which is about 50 times faster than migrating again."""
    global _template
    if _template is None:
        _template = open_db(":memory:").serialize()
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.deserialize(_template)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def add_source(conn, sid="src", lane="world", cluster="embed") -> Source:
    src = Source(id=sid, lane=lane, kind="feed", url=f"https://{sid}.example/feed", every=15,
                 cluster=cluster)
    conn.execute("INSERT OR IGNORE INTO sources (id, lane, kind, url, every_min) "
                 "VALUES (?, ?, ?, ?, ?)", (src.id, src.lane, src.kind, src.url, src.every))
    conn.commit()
    return src


@pytest.fixture(autouse=True)
def _fresh_module_state():
    """The ranker caches its fitted model and the worker remembers when it last ranked.
    Neither may leak from one test into the next."""
    from mynews import notify, ranker, worker
    ranker._cache.clear()
    worker._ranked.update(at=None, newest_item=-1)
    notify._planned.update(at=None)
    yield
