"""The clustering thresholds against real headlines and real embedding geometry.

tests/fixtures/headlines.* is a snapshot of one day of live traffic: vectors from
the production embedding model and 791 headline pairs judged by the model (see
spikes/calibrate_cluster.py). No network and no model call happen here. If the
embedding model or a threshold changes, this is the test that notices.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from mynews import tuning
from mynews.cluster import ActiveStories
from mynews.timeutil import parse

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def data():
    meta = json.loads((FIX / "headlines.json").read_text())
    return meta, np.load(FIX / "headlines.npy").astype(np.float32)


def replay(meta, vecs):
    """Run the stream through the production index, as ingest does."""
    active, assign, review = ActiveStories(), [], []
    for n, item in enumerate(meta["items"]):
        ts = parse(item["published"]).timestamp()
        sid = active.match(vecs[n], ts, item["source"])
        if sid is None:
            near = active.near(vecs[n], ts, item["source"])
            sid = n + 1
            active.add(sid, vecs[n], 1, ts, item["source"])
            if near:
                review.append((n, near[0] - 1))
        else:
            active.update(sid, vecs[n], ts, item["source"])
        assign.append(sid)
    return assign, review


def pairs_of(assign):
    groups = {}
    for n, sid in enumerate(assign):
        groups.setdefault(sid, []).append(n)
    return {f"{a}-{b}" for g in groups.values() for i, a in enumerate(g) for b in g[i + 1:]}, groups


def test_the_fixture_matches_the_configured_model(data):
    meta, vecs = data
    assert meta["model"] == tuning.EMBED_MODEL and vecs.shape == (len(meta["items"]), tuning.EMBED_DIM)
    assert len(meta["labels"]) >= 700 and 0.3 < np.mean(list(meta["labels"].values())) < 0.7


def test_automatic_merges_are_almost_always_the_same_event(data):
    meta, vecs = data
    merged, groups = pairs_of(replay(meta, vecs)[0])
    known = [p for p in merged if p in meta["labels"]]
    assert len(known) >= 0.95 * len(merged)  # the labels cover what the code merges
    precision = np.mean([meta["labels"][p] for p in known])
    assert precision >= 0.93, precision
    multi = [g for g in groups.values() if len(g) > 1]
    pure = np.mean([all(meta["labels"].get(f"{a}-{b}", False) for i, a in enumerate(g) for b in g[i + 1:])
                    for g in multi])
    assert pure >= 0.85, pure


def test_the_looser_setting_this_replaced_would_fail(data, monkeypatch):
    """Guards the guard: the test above must be able to tell a bad threshold from a good one."""
    meta, vecs = data
    monkeypatch.setattr(tuning, "CLUSTER_JOIN", 0.87)
    monkeypatch.setattr(tuning, "CLUSTER_SAME_SOURCE_JOIN", 0.87)
    merged, _ = pairs_of(replay(meta, vecs)[0])
    known = [p for p in merged if p in meta["labels"]]
    assert np.mean([meta["labels"][p] for p in known]) < 0.80


def test_the_review_band_recovers_most_of_what_the_strict_threshold_misses(data):
    """Recall comes from the second opinion: most same-event pairs the code declines to
    merge are at least sent for review."""
    meta, vecs = data
    assign, review = replay(meta, vecs)
    merged, _ = pairs_of(assign)
    positives = {p for p, same in meta["labels"].items() if same}
    auto = len(merged & positives) / len(positives)
    # A reviewed pair links two stories; if the judge says yes, every pair across them merges.
    story_of = dict(enumerate(assign))
    linked = {(story_of[a], story_of[b]) for a, b in review} | {(story_of[b], story_of[a]) for a, b in review}
    reachable = sum(1 for p in positives - merged
                    if (story_of[int(p.split("-")[0])], story_of[int(p.split("-")[1])]) in linked)
    with_review = (len(merged & positives) + reachable) / len(positives)
    assert 0.35 <= auto <= 0.60, auto          # strict on its own: under half
    assert with_review >= auto + 0.15, with_review
