"""Online story clustering. Pure functions plus one in-memory index.

Average linkage: an item's similarity to a story is its mean cosine to the story's
members. With unit vectors that is `(sum of members · item) / count`, so a story
only needs its vector sum and count.

A story's vector state does not depend on the order its members arrived in. Which
story an item joins does: clustering is greedy and online, so A,B,C can group
differently from C,B,A. That is accepted, not hidden.
"""
import math

import numpy as np

from . import tuning


def pack(v: np.ndarray) -> bytes:
    return np.asarray(v, dtype=np.float32).tobytes()


def unpack(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype=np.float32)


def time_kernel(dt_hours: float, sigma: float = tuning.CLUSTER_SIGMA_HOURS) -> float:
    """Gaussian in the time gap: 1 at zero, falling symmetrically towards 0."""
    return math.exp(-(dt_hours * dt_hours) / (2.0 * sigma * sigma))


def average_similarity(vec_sum: np.ndarray, count: int, vec: np.ndarray) -> float:
    """Mean cosine between `vec` and the `count` unit vectors that add up to `vec_sum`."""
    return float(vec_sum @ vec) / count


def join_threshold(same_source: bool) -> float:
    return tuning.CLUSTER_SAME_SOURCE_JOIN if same_source else tuning.CLUSTER_JOIN


def score(vec_sum: np.ndarray, count: int, vec: np.ndarray, dt_hours: float) -> float:
    """The scalar definition of what `ActiveStories` computes for every story at once.
    Kept as the specification the vectorised code is tested against."""
    return average_similarity(vec_sum, count, vec) * time_kernel(dt_hours)


class ActiveStories:
    """Join candidates: stories with a recent item. Rebuilt from the DB each cycle.

    Sums live in one preallocated matrix that grows by doubling and is updated in
    place, so matching an item is a single matrix-vector product, not a rebuild.
    """

    def __init__(self) -> None:
        self.ids: list[int] = []
        self.counts: list[int] = []
        self.last_ts: list[float] = []
        self.sources: list[set[str]] = []   # sources with an item in the story
        self._row: dict[int, int] = {}
        self._m = np.zeros((0, 0), dtype=np.float32)

    @property
    def sums(self) -> np.ndarray:
        """Sum of member unit vectors, one row per story."""
        return self._m[:len(self.ids)]

    def add(self, story_id: int, vec_sum: np.ndarray, count: int, last_ts: float,
            sources: str | set[str] = "") -> None:
        vec_sum = np.asarray(vec_sum, dtype=np.float32)
        n = len(self.ids)
        if n and self._m.shape[1] != len(vec_sum):
            # Mixing vectors from two embedding models would compare nonsense.
            raise ValueError(f"vector of dimension {len(vec_sum)} in an index of {self._m.shape[1]}")
        if n == self._m.shape[0]:
            grown = np.zeros((max(64, 2 * n), len(vec_sum)), dtype=np.float32)
            if n:
                grown[:n] = self._m[:n]
            self._m = grown
        self._m[n] = vec_sum
        self._row[story_id] = n
        self.ids.append(story_id)
        self.counts.append(count)
        self.last_ts.append(last_ts)
        self.sources.append({sources} - {""} if isinstance(sources, str) else set(sources))

    def update(self, story_id: int, vec: np.ndarray, ts: float, source: str = "") -> None:
        i = self._row[story_id]
        self._m[i] += vec
        self.counts[i] += 1
        self.touch(story_id, ts, source)

    def touch(self, story_id: int, ts: float, source: str = "") -> None:
        """An item joined: the story is fresher and may have one more outlet. For an
        exact duplicate this is all that changes; its vector sum stays as it was."""
        i = self._row.get(story_id)
        if i is not None:
            self.last_ts[i] = max(self.last_ts[i], ts)
            if source:
                self.sources[i].add(source)

    def __contains__(self, story_id: int) -> bool:
        return story_id in self._row

    def _scores(self, vec: np.ndarray, ts: float, source: str) -> tuple[np.ndarray, np.ndarray]:
        """(score, threshold) per story: `score()` and `join_threshold()`, all at once."""
        sims = (self.sums @ vec) / np.asarray(self.counts)
        dts = (np.asarray(self.last_ts) - ts) / 3600.0
        scores = sims * np.exp(-(dts * dts) / (2.0 * tuning.CLUSTER_SIGMA_HOURS ** 2))
        need = np.fromiter((join_threshold(bool(source) and source in s) for s in self.sources),
                           dtype=float, count=len(self.sources))
        return scores, need

    def match(self, vec: np.ndarray, ts: float, source: str = "") -> int | None:
        """The story this item belongs to, or None for a new story. The best-scoring
        story that clears its own threshold wins; a story that already holds an item
        from `source` has the higher threshold."""
        if not self.ids:
            return None
        scores, need = self._scores(vec, ts, source)
        ok = scores >= need
        return self.ids[int(np.argmax(np.where(ok, scores, -np.inf)))] if ok.any() else None

    def near(self, vec: np.ndarray, ts: float, source: str = "") -> tuple[int, float] | None:
        """The closest story that did NOT clear its threshold but is close enough to be
        worth a second opinion: (story id, score), or None."""
        if not self.ids:
            return None
        scores, need = self._scores(vec, ts, source)
        band = (scores >= tuning.CLUSTER_REVIEW) & (scores < need)
        if not band.any():
            return None
        best = int(np.argmax(np.where(band, scores, -np.inf)))
        return self.ids[best], float(scores[best])

    def state(self) -> dict[int, tuple[int, float, frozenset[str]]]:
        """Comparable snapshot (without vectors), for checking against the database."""
        return {i: (c, t, frozenset(s))
                for i, c, t, s in zip(self.ids, self.counts, self.last_ts, self.sources)}
