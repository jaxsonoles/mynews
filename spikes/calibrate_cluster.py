"""Choose the story-clustering rule and threshold from data.

Positives: Kagi News clusters (headlines from different outlets about one event).
Hard negatives: arXiv papers and Show HN posts already in the local database —
each is its own story, so any merge among them is a false merge.

Simulates online clustering (items arrive one at a time, shuffled) under several
linkage rules and thresholds. Reports pairwise precision/recall on Kagi and the
share of hard negatives that got merged with anything.

Run after one `python -m mynews once`:
    ~/.local/bin/uv run python spikes/calibrate_cluster.py [model]
"""
import random
import sqlite3
import sys
from pathlib import Path

import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mynews import config, tuning  # noqa: E402
from mynews.embed import FastEmbedder  # noqa: E402

UA = "MyNews/0.1 (personal feed reader)"
CATEGORIES = ["world", "usa", "business", "tech", "science", "ai"]
MAX_PER_CLUSTER = 8


def kagi() -> tuple[list[str], list[int]]:
    """Headlines and event labels. The same event shows up in several categories,
    so clusters that share a headline are merged into one label."""
    titles: list[str] = []
    labels: list[int] = []
    parent: dict[int, int] = {}
    first_cluster: dict[str, int] = {}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    cid = 0
    with httpx.Client(headers={"User-Agent": UA}, timeout=30) as c:
        for cat in CATEGORIES:
            for cl in c.get(f"https://news.kagi.com/{cat}.json").json()["clusters"]:
                parent[cid] = cid
                kept = 0
                for a in cl["articles"]:
                    t = (a.get("title") or "").strip()
                    if len(t) < 20 or not t.isascii():
                        continue
                    k = t.lower()
                    if k in first_cluster:
                        parent[find(cid)] = find(first_cluster[k])
                        continue
                    first_cluster[k] = cid
                    if kept < MAX_PER_CLUSTER:
                        titles.append(t)
                        labels.append(cid)
                        kept += 1
                cid += 1
    return titles, [find(x) for x in labels]


def hard_negatives(db: Path) -> list[str]:
    conn = sqlite3.connect(db)
    rows = conn.execute(
        "SELECT DISTINCT title FROM items WHERE source_id LIKE 'arxiv-%' OR source_id = 'hn-show'")
    return [r[0] for r in rows]


def simulate(vecs: np.ndarray, rule: str, thr: float, order: list[int]) -> list[int]:
    """Online clustering. Returns a cluster id per item."""
    assign = [-1] * len(vecs)
    sums: list[np.ndarray] = []
    counts: list[int] = []
    members: list[list[int]] = []
    for i in order:
        v = vecs[i]
        best, best_score = -1, -1.0
        if sums:
            m = np.stack(sums)
            if rule == "centroid":
                scores = (m @ v) / np.linalg.norm(m, axis=1)
            elif rule == "average":
                scores = (m @ v) / np.asarray(counts)
            else:  # single: nearest member
                scores = np.array([float(np.max(vecs[ms] @ v)) for ms in members])
            best = int(np.argmax(scores))
            best_score = float(scores[best])
        if best_score >= thr:
            sums[best] = sums[best] + v
            counts[best] += 1
            members[best].append(i)
            assign[i] = best
        else:
            sums.append(v.copy())
            counts.append(1)
            members.append([i])
            assign[i] = len(sums) - 1
    return assign


def pairwise(assign: list[int], labels: list[int]) -> tuple[float, float, float]:
    a, y = np.asarray(assign), np.asarray(labels)
    iu = np.triu_indices(len(a), k=1)
    pred, true = a[iu[0]] == a[iu[1]], y[iu[0]] == y[iu[1]]
    tp = int((pred & true).sum())
    p = tp / max(int(pred.sum()), 1)
    r = tp / max(int(true.sum()), 1)
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def merged_share(assign: list[int]) -> float:
    a = np.asarray(assign)
    _, counts = np.unique(a, return_counts=True)
    return float((counts[np.searchsorted(np.unique(a), a)] > 1).mean())


def main() -> None:
    cfg = config.load()
    name = sys.argv[1] if len(sys.argv) > 1 else tuning.EMBED_MODEL
    emb = FastEmbedder(cfg.model_cache if name == tuning.EMBED_MODEL
                       else Path("/tmp/fastembed_cache"), name)
    titles, labels = kagi()
    neg = hard_negatives(cfg.db_path)
    kv, nv = emb.embed(titles), emb.embed(neg)
    print(f"{name}\nkagi: {len(titles)} headlines in {len(set(labels))} events; "
          f"hard negatives: {len(neg)} titles\n")
    rng = random.Random(7)
    orders = [rng.sample(range(len(titles)), len(titles)) for _ in range(5)]
    norders = [rng.sample(range(len(neg)), len(neg)) for _ in range(3)]

    def row(label: str, thr: float, run_k, run_n) -> None:
        prf = np.mean([pairwise(run_k(o), labels) for o in orders], axis=0)
        nm = np.mean([merged_share(run_n(o)) for o in norders])
        print(f"{label:<26} {thr:>5.2f} {prf[0]:>6.3f} {prf[1]:>6.3f} {prf[2]:>6.3f} {nm:>10.1%}",
              flush=True)

    print(f"{'rule':<26} {'thr':>5} {'P':>6} {'R':>6} {'F1':>6} {'neg merged':>10}")
    grid = [round(x, 2) for x in np.arange(0.84, 0.95, 0.01)]
    for rule in ("centroid", "average", "single"):
        for thr in grid:
            row(rule, thr, lambda o: simulate(kv, rule, thr, o), lambda o: simulate(nv, rule, thr, o))
        print()


if __name__ == "__main__":
    main()
