"""Online story clustering. Pure functions plus one in-memory index.

Average linkage: an item's similarity to a story is its mean cosine to the story's
members. With unit vectors that is `(sum of members · item) / count`, so a story
only needs its vector sum and count, and neither depends on arrival order.

Average linkage was chosen over centroid linkage by measurement
(spikes/calibrate_cluster.py): a centroid drifts into a topic and then attracts
everything on that topic, while the mean penalises a story that is already diffuse.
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


@dataclass
class ActiveStories:
    """Join candidates: stories with a recent item. Rebuilt from the DB each cycle."""
    ids: list[int] = field(default_factory=list)
    sums: list[np.ndarray] = field(default_factory=list)   # sum of member unit vectors
    counts: list[int] = field(default_factory=list)        # members in that sum
    last_ts: list[float] = field(default_factory=list)     # epoch seconds

    def add(self, story_id: int, vec_sum: np.ndarray, count: int, last_ts: float) -> None:
        self.ids.append(story_id)
        self.sums.append(np.asarray(vec_sum, dtype=np.float32).copy())
        self.counts.append(count)
        self.last_ts.append(last_ts)

    def update(self, story_id: int, vec: np.ndarray, ts: float) -> None:
        i = self.ids.index(story_id)
        self.sums[i] = self.sums[i] + vec
        self.counts[i] += 1
        self.last_ts[i] = max(self.last_ts[i], ts)

    def match(self, vec: np.ndarray, ts: float) -> int | None:
        """Return the id of the story this item belongs to, or None for a new story."""
        if not self.ids:
            return None
        sims = (np.stack(self.sums) @ vec) / np.asarray(self.counts)
        dts = (np.asarray(self.last_ts) - ts) / 3600.0
        scores = sims * np.exp(-(dts * dts) / (2.0 * tuning.CLUSTER_SIGMA_HOURS ** 2))
        best = int(np.argmax(scores))
        return self.ids[best] if scores[best] >= tuning.CLUSTER_JOIN else None
