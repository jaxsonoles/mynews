"""Shared test helpers. The suite makes no network and no model calls."""
import hashlib
import os
from datetime import UTC, datetime

import numpy as np
from hypothesis import settings

from mynews import tuning
from mynews.db import open_db
from mynews.sources import Source

settings.register_profile("default", deadline=None, max_examples=150)
settings.register_profile("thorough", deadline=None, max_examples=2000)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))

NOW = datetime(2026, 12, 15, 12, 0, 0, tzinfo=UTC)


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


def memory_db():
    conn = open_db(":memory:")
    return conn


def add_source(conn, sid="src", lane="world", cluster="embed") -> Source:
    src = Source(id=sid, lane=lane, kind="feed", url=f"https://{sid}.example/feed", every=15,
                 cluster=cluster)
    conn.execute("INSERT OR IGNORE INTO sources (id, lane, kind, url, every_min) "
                 "VALUES (?, ?, ?, ?, ?)", (src.id, src.lane, src.kind, src.url, src.every))
    conn.commit()
    return src
