"""Online story clustering. Pure functions plus one in-memory index.

Average linkage: an item's similarity to a story is its mean cosine to the story's
members. With unit vectors that is `(sum of members · item) / count`, so a story
only needs its vector sum and count.

A story's vector state does not depend on the order its members arrived in. Which
story an item joins does: clustering is greedy and online, so A,B,C can group
differently from C,B,A. That is accepted, not hidden.
"""
import math
from dataclasses import dataclass, field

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
    """What `ActiveStories.match` compares against the threshold, for one story."""
    return average_similarity(vec_sum, count, vec) * time_kernel(dt_hours)


@dataclass
class ActiveStories:
    """Join candidates: stories with a recent item. Rebuilt from the DB each cycle."""
    ids: list[int] = field(default_factory=list)
    sums: list[np.ndarray] = field(default_factory=list)   # sum of member unit vectors
    counts: list[int] = field(default_factory=list)        # members in that sum
    last_ts: list[float] = field(default_factory=list)     # epoch seconds
    sources: list[set[str]] = field(default_factory=list)  # sources with an item in the story

    def add(self, story_id: int, vec_sum: np.ndarray, count: int, last_ts: float,
            sources: str | set[str] = "") -> None:
        self.ids.append(story_id)
        self.sums.append(np.asarray(vec_sum, dtype=np.float32).copy())
        self.counts.append(count)
        self.last_ts.append(last_ts)
        self.sources.append({sources} - {""} if isinstance(sources, str) else set(sources))

    def update(self, story_id: int, vec: np.ndarray, ts: float, source: str = "") -> None:
        i = self.ids.index(story_id)
        self.sums[i] = self.sums[i] + vec
        self.counts[i] += 1
        self.last_ts[i] = max(self.last_ts[i], ts)
        if source:
            self.sources[i].add(source)

    def touch(self, story_id: int, ts: float, source: str = "") -> None:
        """An exact duplicate joined: the story is fresher and has one more outlet,
        but its vector sum is unchanged."""
        if story_id in self.ids:
            i = self.ids.index(story_id)
            self.last_ts[i] = max(self.last_ts[i], ts)
            if source:
                self.sources[i].add(source)

    def match(self, vec: np.ndarray, ts: float, source: str = "") -> int | None:
        """The story this item belongs to, or None for a new story.

        The best-scoring story that clears its own threshold wins; a story that
        already holds an item from `source` has the higher threshold.
        """
        if not self.ids:
            return None
        sims = (np.stack(self.sums) @ vec) / np.asarray(self.counts)
        dts = (np.asarray(self.last_ts) - ts) / 3600.0
        scores = sims * np.exp(-(dts * dts) / (2.0 * tuning.CLUSTER_SIGMA_HOURS ** 2))
        need = np.array([join_threshold(bool(source) and source in s) for s in self.sources])
        ok = scores >= need
        if not ok.any():
            return None
        return self.ids[int(np.argmax(np.where(ok, scores, -np.inf)))]

    def near(self, vec: np.ndarray, ts: float, source: str = "") -> tuple[int, float] | None:
        """The closest story that did NOT clear its threshold but is close enough to be
        worth a second opinion: (story id, score), or None."""
        if not self.ids:
            return None
        sims = (np.stack(self.sums) @ vec) / np.asarray(self.counts)
        dts = (np.asarray(self.last_ts) - ts) / 3600.0
        scores = sims * np.exp(-(dts * dts) / (2.0 * tuning.CLUSTER_SIGMA_HOURS ** 2))
        need = np.array([join_threshold(bool(source) and source in s) for s in self.sources])
        band = (scores >= tuning.CLUSTER_REVIEW) & (scores < need)
        if not band.any():
            return None
        best = int(np.argmax(np.where(band, scores, -np.inf)))
        return self.ids[best], float(scores[best])

    def state(self) -> dict[int, tuple[int, float, frozenset[str]]]:
        """Comparable snapshot (without vectors), for checking against the database."""
        return {i: (c, t, frozenset(s))
                for i, c, t, s in zip(self.ids, self.counts, self.last_ts, self.sources)}
