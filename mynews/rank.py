"""Scoring for Top: impact, personal relevance, time decay, and slot assembly. Pure functions.

Relevance is rank-based on purpose. The embedding model packs cosines into a narrow
band, and a broad profile line ("AI") sits close to everything, so raw cosines are
not comparable across profile lines. Each line's similarities are standardised
across the current pool of stories, a story takes its best weighted z-score, and
the result is turned into a percentile.
"""
import math
import random
from dataclasses import dataclass

import numpy as np

from . import tuning


def clamp01(x: float) -> float:
    return 0.0 if x < 0 else 1.0 if x > 1 else x


def impact(coverage: float, points: int, recent_items: int, significance: int | None) -> float:
    """Importance before personalisation, in [0, 1].

    `coverage` is the trust-weighted count of outlets carrying the story. Without a
    model score the other three parts are renormalised, so an untriaged story is not
    penalised for it.
    """
    w = tuning.IMPACT_WEIGHTS
    parts = {
        "coverage": clamp01(math.log2(1 + max(coverage, 0.0)) / math.log2(1 + tuning.IMPACT_COVERAGE_FULL)),
        "velocity": clamp01(max(recent_items, 0) / tuning.IMPACT_VELOCITY_FULL),
        "social": clamp01(math.log10(1 + max(points, 0)) / math.log10(1 + tuning.IMPACT_SOCIAL_FULL)),
    }
    total = sum(w[k] * v for k, v in parts.items())
    weight = sum(w[k] for k in parts)
    if significance is not None:
        total += w["significance"] * clamp01(significance / 10.0)
        weight += w["significance"]
    return total / weight


def percentiles(values: np.ndarray) -> np.ndarray:
    """Rank of each value in [0, 1]; equal values share the mean of their ranks."""
    n = len(values)
    if n == 0:
        return np.zeros(0)
    if n == 1:
        return np.array([0.5])
    order = np.argsort(values, kind="stable")
    ranks = np.empty(n)
    ranks[order] = np.arange(n, dtype=float)
    sorted_vals = values[order]
    start = 0
    for i in range(1, n + 1):
        if i == n or sorted_vals[i] != sorted_vals[start]:
            ranks[order[start:i]] = (start + i - 1) / 2.0
            start = i
    return ranks / (n - 1)


def zscores(sims: np.ndarray) -> np.ndarray:
    """Standardise each column (one profile line) across the rows (stories)."""
    if sims.size == 0:
        return sims
    mu = sims.mean(axis=0, keepdims=True)
    sd = sims.std(axis=0, keepdims=True)
    flat = sd < 1e-6  # a line that matches every story equally tells us nothing
    return np.where(flat, 0.0, (sims - mu) / np.where(flat, 1.0, sd))


@dataclass
class Relevance:
    score: np.ndarray        # percentile in [0, 1]
    best: np.ndarray         # index of the best positive profile line, -1 if none
    muted: np.ndarray        # bool


def relevance(story_vecs: np.ndarray, pos_vecs: np.ndarray, pos_weights: np.ndarray,
              mute_vecs: np.ndarray, anti_vecs: np.ndarray) -> Relevance:
    n = len(story_vecs)
    if n == 0:
        return Relevance(np.zeros(0), np.zeros(0, dtype=int), np.zeros(0, dtype=bool))
    if len(pos_vecs):
        z = zscores(story_vecs @ pos_vecs.T)
        # Weights scale only how far a story stands ABOVE a line's average. Scaling a
        # negative z-score too would make turning a line down lift the stories that
        # match it least.
        z = np.where(z > 0, z * pos_weights[None, :], z)
        best = z.argmax(axis=1)
        raw = z.max(axis=1)
    else:
        best, raw = np.full(n, -1), np.zeros(n)
    if len(anti_vecs):
        raw = raw - tuning.ANTI_PENALTY * np.maximum(zscores(story_vecs @ anti_vecs.T).max(axis=1), 0)
    if len(mute_vecs):
        mz = zscores(story_vecs @ mute_vecs.T).max(axis=1)
        muted = (mz >= tuning.MUTE_Z) & (mz > raw)
    else:
        muted = np.zeros(n, dtype=bool)
    # Rounded so float noise cannot order stories that score the same.
    return Relevance(percentiles(np.round(raw, 9)), best, muted)


def decay(age_hours: float, half_life: float) -> float:
    return 0.5 ** (max(age_hours, 0.0) / half_life)


def top_score(rel: float, imp: float, age_hours: float, lane: str) -> float:
    half = tuning.HALF_LIFE_HOURS.get(lane, 30.0)
    return (clamp01(rel) ** tuning.TOP_RELEVANCE_EXP) * (clamp01(imp) ** tuning.TOP_IMPACT_EXP) \
        * decay(age_hours, half)


# --- the learned model -----------------------------------------------------

def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def train_logistic(x: np.ndarray, y: np.ndarray, weights: np.ndarray | None = None,
                   l2: float = tuning.CLASSIFIER_L2, iters: int = 60) -> np.ndarray:
    """L2-regularised logistic regression, solved by damped Newton. Returns [w..., bias].

    The loss is strictly convex, so the answer is unique: it does not depend on row
    order, and weighting a row by 2 is the same as listing it twice.
    """
    n, d = x.shape
    sw = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    xb = np.hstack([x, np.ones((n, 1))])
    reg = np.full(d + 1, float(l2))
    reg[-1] = 1e-3  # a whisper on the bias keeps the problem strictly convex

    def loss(w: np.ndarray) -> float:
        z = np.clip(xb @ w, -30, 30)
        return float(sw @ (np.logaddexp(0.0, z) - y * z) + 0.5 * reg @ (w * w))

    w = np.zeros(d + 1)
    for _ in range(iters):
        p = _sigmoid(xb @ w)
        grad = xb.T @ (sw * (p - y)) + reg * w
        if float(np.abs(grad).max()) < 1e-10:
            break
        hess = (xb.T * (sw * p * (1 - p))) @ xb + np.diag(reg)
        step = np.linalg.solve(hess, grad)
        t, here = 1.0, loss(w)
        while loss(w - t * step) > here and t > 1e-10:
            t /= 2
        w = w - t * step
    return w


def predict_logistic(w: np.ndarray, x: np.ndarray) -> np.ndarray:
    return _sigmoid(x @ w[:-1] + w[-1])


# --- Top assembly ----------------------------------------------------------

@dataclass
class Candidate:
    id: int
    lane: str
    score: float      # top_score
    relevance: float  # percentile
    impact: float
    muted: bool
    vec: np.ndarray | None = None


def mmr(cands: list[Candidate], k: int, chosen: list[Candidate], lam: float = tuning.MMR_LAMBDA,
        lane_cap: int = tuning.TOP_PER_LANE_CAP) -> list[Candidate]:
    """Greedy maximal marginal relevance: high score, unlike what is already chosen."""
    picked: list[Candidate] = []
    pool = sorted(cands, key=lambda c: (-c.score, c.id))
    top = pool[0].score if pool and pool[0].score > 0 else 1.0
    while pool and len(picked) < k:
        best, best_val = None, -math.inf
        placed = chosen + picked
        for c in pool:
            if sum(1 for p in placed if p.lane == c.lane) >= lane_cap:
                continue
            sim = max((float(c.vec @ p.vec) for p in placed if c.vec is not None and p.vec is not None),
                      default=0.0)
            val = lam * (c.score / top) - (1 - lam) * sim
            if val > best_val:
                best, best_val = c, val
        if best is None:
            break
        picked.append(best)
        pool.remove(best)
    return picked


def assemble_top(cands: list[Candidate], seed: int, slots: int = tuning.TOP_SLOTS) -> list[tuple[int, str]]:
    """Choose what Top shows. Returns (story id, slot label) in display order.

    Labels: "for-you", "adjacent" (near your interests, high impact), "outside"
    (far from them, high impact), "wildcard". Muted stories appear only when their
    impact clears IMPACT_OVERRIDE. No story appears twice.
    """
    live = [c for c in cands if not c.muted or c.impact >= tuning.IMPACT_OVERRIDE]
    explore = tuning.TOP_EXPLORE
    n_exploit = max(0, slots - sum(explore.values()))
    n_world = round(n_exploit * tuning.TOP_WORLD_SHARE)

    chosen: list[Candidate] = []
    world = [c for c in live if c.lane == "world"]
    tech = [c for c in live if c.lane != "world"]
    chosen += mmr(tech, n_exploit - n_world, chosen)
    chosen += mmr(world, n_world, chosen)
    taken = {c.id for c in chosen}
    # A thin lane must not leave exploit slots empty.
    chosen += mmr([c for c in live if c.id not in taken], n_exploit - len(chosen), chosen)
    out = [(c.id, "for-you") for c in sorted(chosen, key=lambda c: (-c.score, c.id))]
    taken = {c.id for c in chosen}

    def by_impact(pool: list[Candidate], k: int, label: str) -> None:
        for c in sorted(pool, key=lambda c: (-c.impact, c.id)):
            if k == 0:
                return
            if c.id not in taken:
                taken.add(c.id)
                out.append((c.id, label))
                k -= 1

    lo, hi = tuning.ADJACENT_BAND
    by_impact([c for c in live if lo <= c.relevance < hi], explore["adjacent"], "adjacent")
    by_impact([c for c in live if c.relevance < tuning.OUTSIDE_BELOW], explore["outside"], "outside")
    rest = sorted((c for c in live if c.id not in taken), key=lambda c: c.id)
    if rest and explore["wildcard"]:
        median = sorted(c.impact for c in rest)[len(rest) // 2]
        strong = [c for c in rest if c.impact >= median]
        for c in random.Random(seed).sample(strong, min(explore["wildcard"], len(strong))):
            taken.add(c.id)
            out.append((c.id, "wildcard"))
    return out[:slots]


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Probability that a positive outranks a negative (ties count half). 0.5 if undefined."""
    pos, neg = scores[labels > 0.5], scores[labels <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    ranks = percentiles(np.concatenate([pos, neg])) * (len(pos) + len(neg) - 1)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) - 1) / 2) / (len(pos) * len(neg)))
