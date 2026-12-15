"""Benchmark CPU embedding models for story clustering on this machine.

Ground truth: Kagi News publishes pre-clustered stories. Two titles from the same
cluster are a positive pair; two titles from different clusters in the same
category are a negative pair. Reports throughput, pair-separation AUC, and the
cosine threshold with the best F1.

Run: ~/.local/bin/uv run python spikes/embed_bench.py [model ...]
"""
import sys
import time
from pathlib import Path

import httpx
import numpy as np
from fastembed import TextEmbedding

UA = "MyNews/0.1 (personal feed reader)"
# Not the library default: that is /tmp, which is RAM on this machine, and six models are 1.8 GB.
CACHE = Path(__file__).resolve().parent.parent / "data" / "bench-models"
CATEGORIES = ["world", "usa", "business", "tech", "science", "ai"]
MAX_PER_CLUSTER = 8
DEFAULT_MODELS = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "BAAI/bge-small-en-v1.5",
    "snowflake/snowflake-arctic-embed-s",
    "ibm-granite/granite-embedding-small-english-r2",
    "nomic-ai/nomic-embed-text-v1.5-Q",
    "google/embeddinggemma-300m",
]


def load_titles() -> tuple[list[str], np.ndarray, np.ndarray]:
    titles, cluster, category = [], [], []
    cid = 0
    with httpx.Client(headers={"User-Agent": UA}, timeout=30) as c:
        for ci, cat in enumerate(CATEGORIES):
            data = c.get(f"https://news.kagi.com/{cat}.json").json()
            for cl in data["clusters"]:
                seen = set()
                for a in cl["articles"]:
                    t = (a.get("title") or "").strip()
                    if len(t) < 20 or t.lower() in seen or not t.isascii():
                        continue
                    seen.add(t.lower())
                    titles.append(t)
                    cluster.append(cid)
                    category.append(ci)
                    if len(seen) >= MAX_PER_CLUSTER:
                        break
                cid += 1
    return titles, np.array(cluster), np.array(category)


def pair_scores(emb: np.ndarray, cluster: np.ndarray, category: np.ndarray):
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    sim = emb @ emb.T
    iu = np.triu_indices(len(emb), k=1)
    same_cat = category[iu[0]] == category[iu[1]]
    same_cl = cluster[iu[0]] == cluster[iu[1]]
    s = sim[iu][same_cat]
    y = same_cl[same_cat]
    return s, y


def auc(s: np.ndarray, y: np.ndarray) -> float:
    order = np.argsort(s)
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    pos = y.sum()
    neg = len(y) - pos
    return float((ranks[y].sum() - pos * (pos + 1) / 2) / (pos * neg))


def best_f1(s: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
    best = (0.0, 0.0, 0.0, 0.0)
    for th in np.arange(0.30, 0.96, 0.01):
        pred = s >= th
        tp = (pred & y).sum()
        if tp == 0:
            continue
        p = tp / pred.sum()
        r = tp / y.sum()
        f = 2 * p * r / (p + r)
        if f > best[0]:
            best = (float(f), float(th), float(p), float(r))
    return best


def main() -> None:
    models = sys.argv[1:] or DEFAULT_MODELS
    titles, cluster, category = load_titles()
    print(f"{len(titles)} titles, {len(set(cluster))} clusters, {len(CATEGORIES)} categories\n")
    print(f"{'model':<50} {'dim':>4} {'load_s':>6} {'txt/s':>6} {'AUC':>6} {'F1':>5} {'thr':>5} {'P':>5} {'R':>5}")
    for name in models:
        try:
            t0 = time.monotonic()
            model = TextEmbedding(name, cache_dir=str(CACHE))
            list(model.embed(["warm up"]))
            load = time.monotonic() - t0
            t0 = time.monotonic()
            emb = np.array(list(model.embed(titles, batch_size=32)))
            rate = len(titles) / (time.monotonic() - t0)
        except Exception as e:  # a gated or missing model must not stop the run
            print(f"{name:<50} FAILED {type(e).__name__}: {str(e)[:90]}")
            continue
        for dim in dict.fromkeys([emb.shape[1], 256]):
            if dim > emb.shape[1]:
                continue
            s, y = pair_scores(emb[:, :dim], cluster, category)
            f, th, p, r = best_f1(s, y)
            label = name if dim == emb.shape[1] else "  └ truncated"
            print(f"{label:<50} {dim:>4} {load:>6.1f} {rate:>6.0f} {auc(s, y):>6.3f} "
                  f"{f:>5.2f} {th:>5.2f} {p:>5.2f} {r:>5.2f}", flush=True)


if __name__ == "__main__":
    main()
