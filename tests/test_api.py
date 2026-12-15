"""API behaviour, including the pagination law: pages partition the full list."""
import tempfile
from datetime import timedelta
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from hypothesis import given
from hypothesis import strategies as st

from mynews.api import LANES, create_app, decode_cursor, encode_cursor, fts_query
from mynews.config import Config
from mynews.db import open_db
from mynews.timeutil import iso

from .conftest import NOW


def make(stories: list[tuple[int, str]]):
    """A fresh app over a temp database holding one story per (minutes_ago, lane)."""
    tmp = tempfile.TemporaryDirectory()
    cfg = Config(db_path=Path(tmp.name) / "t.db", sources_path=Path("x"), model_cache=Path("x"),
                 frontend_dist=Path(tmp.name) / "none", host="127.0.0.1", port=0, user_agent="t")
    conn = open_db(cfg.db_path)
    conn.execute("INSERT INTO sources (id, lane, kind, url, every_min) VALUES ('s','ai','feed','u',5)")
    for n, (minutes, lane) in enumerate(stories, start=1):
        ts = iso(NOW - timedelta(minutes=minutes))
        conn.execute("INSERT INTO stories (id, title, lane, sort_ts, first_seen_at, last_item_at, "
                     "n_items, n_domains) VALUES (?, ?, ?, ?, ?, ?, 1, 1)",
                     (n, f"Story {n} about tariffs", lane, ts, ts, ts))
        conn.execute("INSERT INTO items (source_id, ext_id, story_id, url, canonical_url, domain, "
                     "title, title_key, summary, published_at, fetched_at) "
                     "VALUES ('s', ?, ?, ?, ?, 'ex.com', ?, ?, ?, ?, ?)",
                     (str(n), n, f"https://ex.com/{n}", f"https://ex.com/{n}",
                      f"Story {n} about tariffs", str(n), f"Summary {n} mentions ports", ts, ts))
    conn.commit()
    conn.close()
    client = TestClient(create_app(cfg))
    client.tmp = tmp  # keep the directory alive as long as the client
    return client


story_sets = st.lists(st.tuples(st.integers(0, 30), st.sampled_from(["ai", "world", "papers"])),
                      max_size=40)


def walk(client, limit, lane=None):
    """Follow next_cursor to the end; return every story id in the order served."""
    ids, cursor, pages = [], None, 0
    while True:
        params = {"limit": limit} | ({"lane": lane} if lane else {}) | ({"before": cursor} if cursor else {})
        body = client.get("/api/recent", params=params).json()
        ids += [s["id"] for s in body["stories"]]
        cursor, pages = body["next_cursor"], pages + 1
        assert len(body["stories"]) <= limit
        if cursor is None:
            return ids
        assert pages < 200


@given(story_sets, st.integers(1, 12), st.sampled_from([None, "ai", "world"]))
def test_pages_partition_the_full_list_in_order(stories, limit, lane):
    client = make(stories)
    want = [(minutes, -n) for n, (minutes, ln) in enumerate(stories, start=1) if lane in (None, ln)]
    expected = [-neg_id for _, neg_id in sorted(want)]  # newest first, ties by higher id
    assert walk(client, limit, lane) == expected


@given(story_sets, st.integers(1, 12))
def test_page_size_does_not_change_what_is_served(stories, limit):
    client = make(stories)
    assert walk(client, limit) == walk(client, 100)


@given(story_sets, st.integers(0, 45))
def test_count_after_id_matches_the_ids_above_it(stories, after):
    client = make(stories)
    got = client.get("/api/recent/count", params={"after_id": after}).json()["count"]
    assert got == max(0, len(stories) - after)


@given(st.integers(0, 10**9), st.integers(0, 10**6))
def test_cursor_round_trip(minutes, story_id):
    ts = iso(NOW - timedelta(minutes=minutes))
    assert decode_cursor(encode_cursor(ts, story_id)) == (ts, story_id)


@given(st.text(max_size=40))
def test_anything_that_is_not_a_cursor_is_rejected(s):
    try:
        ts, sid = decode_cursor(s)
    except HTTPException as e:
        assert e.status_code == 400
        return
    assert encode_cursor(ts, sid) == s


@given(st.text(max_size=60))
def test_no_search_text_can_break_the_query(q):
    client = make([(1, "ai"), (2, "world")])
    r = client.get("/api/search", params={"q": q})
    assert r.status_code in (200, 422)  # 422 only for an empty q
    if r.status_code == 200:
        assert isinstance(r.json()["stories"], list)


@given(st.text(max_size=60))
def test_fts_query_is_only_quoted_words(q):
    for term in fts_query(q).split():
        assert term.startswith('"') and term.endswith('"') and '"' not in term[1:-1]


def test_search_finds_titles_and_summaries():
    client = make([(1, "ai"), (2, "world"), (3, "ai")])
    assert {s["id"] for s in client.get("/api/search", params={"q": "tariffs"}).json()["stories"]} == {1, 2, 3}
    assert [s["id"] for s in client.get("/api/search", params={"q": "summary 2"}).json()["stories"]] == [2]
    assert client.get("/api/search", params={"q": "zebra"}).json()["stories"] == []


def test_story_payload_shape():
    s = make([(5, "ai")]).get("/api/stories/1").json()
    assert s["title"] == "Story 1 about tariffs" and s["summary"] == "Summary 1 mentions ports"
    assert s["video_url"] == "https://www.youtube.com/results?search_query=Story+1+about+tariffs"
    assert s["items"][0]["url"] == "https://ex.com/1" and s["saved"] is False


def test_saving_is_idempotent_and_reversible():
    client = make([(1, "ai"), (2, "ai")])
    for _ in range(2):
        assert client.put("/api/stories/2/saved").json() == {"saved": True}
    assert [s["id"] for s in client.get("/api/saved").json()["stories"]] == [2]
    assert client.get("/api/stories/2").json()["saved"] is True
    for _ in range(2):
        assert client.delete("/api/stories/2/saved").json() == {"saved": False}
    assert client.get("/api/saved").json()["stories"] == []


def test_unknown_things_are_rejected():
    client = make([(1, "ai")])
    assert client.get("/api/stories/99").status_code == 404
    assert client.put("/api/stories/99/saved").status_code == 404
    assert client.get("/api/recent", params={"lane": "nope"}).status_code == 400
    assert client.get("/api/recent", params={"before": "garbage"}).status_code == 400
    assert client.get("/api/recent", params={"limit": 0}).status_code == 422
    assert client.post("/api/events", json={"kind": "delete-everything", "story_id": 1}).status_code == 422
    assert client.get("/api/nope").status_code == 404


def test_events_are_recorded():
    client = make([(1, "ai")])
    r = client.post("/api/events", json={"kind": "open", "story_id": 1, "surface": "recent", "position": 3})
    assert r.status_code == 204


def test_health_and_lanes():
    body = make([(1, "ai"), (2, "world")]).get("/api/health").json()
    assert body == {"ok": True, "stories": 2, "latest_id": 2}
    assert "world" in LANES and "papers" in LANES


@pytest.mark.parametrize("path", ["", "saved", "search", "assets/missing.js"])
def test_without_a_built_frontend_non_api_paths_are_404(path):
    assert make([]).get(f"/{path}").status_code == 404


def test_the_headline_links_to_the_article_it_came_from():
    """A later-arriving item with an earlier publish time must not become the lead."""
    client = make([(5, "world")])
    conn = open_db(client.tmp.name + "/t.db")
    early = iso(NOW - timedelta(hours=9))
    conn.execute("INSERT INTO items (source_id, ext_id, story_id, url, canonical_url, domain, title, "
                 "title_key, published_at, fetched_at) VALUES ('s', 'late', 1, 'https://other.com/x', "
                 "'https://other.com/x', 'other.com', 'A different headline', 'k', ?, ?)", (early, early))
    conn.commit()
    story = client.get("/api/stories/1").json()
    assert story["title"] == story["items"][0]["title"] == "Story 1 about tariffs"
    assert [i["domain"] for i in story["items"]] == ["ex.com", "other.com"]
