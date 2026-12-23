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
from mynews import tuning
from mynews.timeutil import iso

from .conftest import NOW


class NoNetwork:
    """Stands in for the fetcher so no test can reach the network by accident, or
    inherit another test's fake."""

    async def get(self, url, **kw):
        raise AssertionError(f"test tried to fetch {url}")


_shared: dict = {}
_TABLES = ("notifications", "pushes", "push_subscriptions", "briefs", "idea_baseline", "idea_stories", "ideas", "articles", "merge_candidates", "concepts", "profile_entries",
           "llm_jobs", "kv", "events", "saved", "items", "stories", "sources")


def make(stories: list[tuple[int, str]]):
    """The app over a temp database holding one story per (minutes_ago, lane).

    The app and its database are created once and emptied on each call: building a
    FastAPI app per Hypothesis example was a quarter of the suite's runtime.
    """
    if not _shared:
        tmp = tempfile.TemporaryDirectory()
        cfg = Config(db_path=Path(tmp.name) / "t.db", sources_path=Path("x"),
                     profile_seed=Path("x"), model_cache=Path("x"),
                     frontend_dist=Path(tmp.name) / "none", host="127.0.0.1", port=0, user_agent="t",
                     push_key=Path(tmp.name) / "vapid.pem", push_contact="mailto:t@example.com")
        client = TestClient(create_app(cfg))
        client.__enter__()          # run the app's lifespan once, for the reader's fetcher
        client.tmp = tmp            # tests reach the database through client.tmp.name
        _shared.update(cfg=cfg, client=client)
    _shared["client"].app.state.fetcher = NoNetwork()   # a test that reads replaces it
    conn = open_db(_shared["cfg"].db_path)
    for table in _TABLES:
        conn.execute(f"DELETE FROM {table}")
    conn.execute("INSERT INTO items_fts (items_fts) VALUES ('rebuild')")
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
    return _shared["client"]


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


@given(story_sets, st.integers(1, 8), st.integers(1, 6))
def test_stories_arriving_mid_walk_never_disturb_the_pages_already_being_read(stories, limit, extra):
    """Recent is an arrival stream: anything new sorts above where the reader started."""
    client = make(stories)
    before = walk(client, 100)
    first = client.get("/api/recent", params={"limit": limit}).json()
    conn = open_db(client.tmp.name + "/t.db")
    newest = iso(NOW + timedelta(minutes=5))
    for n in range(extra):
        conn.execute("INSERT INTO stories (title, lane, sort_ts, first_seen_at, last_item_at, n_items, "
                     "n_domains) VALUES (?, 'ai', ?, ?, ?, 0, 0)", (f"late {n}", newest, newest, newest))
    conn.commit()
    ids, cursor = [s["id"] for s in first["stories"]], first["next_cursor"]
    while cursor:
        body = client.get("/api/recent", params={"limit": limit, "before": cursor}).json()
        ids += [s["id"] for s in body["stories"]]
        cursor = body["next_cursor"]
    assert ids == before
    # ...and the banner counts exactly the stories a fresh load puts on top.
    count = client.get("/api/recent/count", params={"after_id": first["latest_id"]}).json()["count"]
    assert count == extra and walk(client, 100)[:extra] == sorted(
        range(len(stories) + 1, len(stories) + extra + 1), reverse=True)


def test_dismissed_and_confirmed_muted_stories_leave_recent_unless_impact_overrides():
    client = make([(1, "ai"), (2, "ai"), (3, "ai"), (4, "ai"), (5, "ai")])
    conn = open_db(client.tmp.name + "/t.db")
    conn.execute("UPDATE stories SET dismissed = 1 WHERE id = 1")
    conn.execute("UPDATE stories SET muted = 1, impact = 0.2 WHERE id = 2")   # only a suspect: stays
    conn.execute("UPDATE stories SET muted = 2, impact = 0.95 WHERE id = 3")  # confirmed, but huge
    conn.execute("UPDATE stories SET muted = 2, impact = 0.2 WHERE id = 5")   # confirmed: hidden
    conn.commit()
    assert walk(client, 10) == [2, 3, 4]
    assert client.get("/api/recent/count", params={"after_id": 0}).json()["count"] == 3


# --- phase 2 endpoints -----------------------------------------------------

def test_the_most_trusted_outlet_leads_the_story():
    client = make([(5, "world")])
    conn = open_db(client.tmp.name + "/t.db")
    ts = iso(NOW)
    for ext, domain, title in (("b", "random-blog.biz", "Blog take"), ("r", "reuters.com", "Wire headline")):
        conn.execute("INSERT INTO items (source_id, ext_id, story_id, url, canonical_url, domain, title, "
                     "title_key, published_at, fetched_at) VALUES ('s', ?, 1, ?, ?, ?, ?, ?, ?, ?)",
                     (ext, f"https://{domain}/x", f"https://{domain}/x", domain, title, ext, ts, ts))
    conn.commit()
    story = client.get("/api/stories/1").json()
    assert story["title"] == "Wire headline" and story["items"][0]["domain"] == "reuters.com"
    assert story["reliability"] == "established"
    assert [i["domain"] for i in story["items"][1:]] == ["ex.com", "random-blog.biz"]  # then arrival order


def test_an_unknown_single_outlet_is_labelled_unverified():
    assert make([(5, "world")]).get("/api/stories/1").json()["reliability"] == "unverified"


@given(st.lists(st.sampled_from([-1, 0, 1]), min_size=1, max_size=6))
def test_the_last_vote_wins_and_every_vote_is_logged(votes):
    client = make([(1, "ai")])
    for v in votes:
        assert client.put("/api/stories/1/vote", json={"value": v}).json() == {"vote": v}
    assert client.get("/api/stories/1").json()["vote"] == votes[-1]
    conn = open_db(client.tmp.name + "/t.db")
    assert conn.execute("SELECT count(*) FROM events WHERE kind IN ('up','down','unvote')").fetchone()[0] == len(votes)


def test_votes_outside_the_range_are_rejected():
    client = make([(1, "ai")])
    for bad in (2, -2, "up", None, 0.5):
        assert client.put("/api/stories/1/vote", json={"value": bad}).status_code == 422
    assert client.put("/api/stories/9/vote", json={"value": 1}).status_code == 404


def test_dismissing_hides_a_story_everywhere_and_can_be_undone():
    client = make([(1, "ai"), (2, "ai")])
    assert client.put("/api/stories/1/dismissed").json() == {"dismissed": True}
    assert walk(client, 10) == [2]
    assert client.delete("/api/stories/1/dismissed").json() == {"dismissed": False}
    assert walk(client, 10) == [1, 2]


def test_profile_lines_can_be_added_edited_and_removed():
    client = make([])
    assert client.get("/api/profile").json()["entries"] == []
    new = client.post("/api/profile", json={"kind": "interest", "text": "  battery   chemistry "}).json()["id"]
    assert client.post("/api/profile", json={"kind": "interest", "text": "Battery chemistry"}).status_code == 409
    for bad in ({"kind": "wizard", "text": "x"}, {"kind": "interest", "text": ""},
                {"kind": "interest", "text": "x", "weight": 9}):
        assert client.post("/api/profile", json=bad).status_code == 422
    entry, = client.get("/api/profile").json()["entries"]
    assert (entry["text"], entry["weight"], entry["ready"]) == ("battery chemistry", 1.0, False)
    conn = open_db(client.tmp.name + "/t.db")
    conn.execute("UPDATE profile_entries SET vec = x'00'")
    conn.commit()
    assert client.patch(f"/api/profile/{new}", json={"weight": 1.5}).status_code == 200
    assert client.get("/api/profile").json()["entries"][0]["ready"] is True  # weight keeps the vector
    assert client.patch(f"/api/profile/{new}", json={"text": "solid state batteries"}).status_code == 200
    entry, = client.get("/api/profile").json()["entries"]
    assert (entry["text"], entry["weight"], entry["ready"]) == ("solid state batteries", 1.5, False)
    assert client.patch(f"/api/profile/{new}", json={"status": "dismissed"}).status_code == 200
    assert client.get("/api/profile").json()["entries"] == []
    assert client.patch("/api/profile/999", json={"weight": 1}).status_code == 404


def test_status_reports_budget_pause_and_counts():
    client = make([(1, "ai")])
    body = client.get("/api/status").json()
    assert body["counts"]["stories"] == 1 and body["paused_until"] is None
    assert body["model"] == {"haiku": {"used": 0, "cap": tuning.LLM_DAILY_CAP["haiku"]}, tuning.LLM_STRONG: {"used": 0, "cap": 6}}


def test_top_is_empty_until_stories_are_ranked_and_then_serves_them():
    client = make([(1, "ai"), (2, "world"), (3, "ai")])
    assert client.get("/api/top").json() == {"big": [], "stories": []}
    conn = open_db(client.tmp.name + "/t.db")
    conn.execute("UPDATE stories SET top_score = 0.1 * id, relevance = 0.5, impact = 0.5")
    conn.commit()
    top = client.get("/api/top").json()["stories"]
    assert {s["id"] for s in top} == {1, 2, 3} and all(s["slot"] for s in top)


def test_the_big_stories_lead_top_with_their_thread_and_are_not_repeated():
    client = make([(1, "ai"), (2, "ai"), (3, "world"), (4, "ai")])
    conn = open_db(client.tmp.name + "/t.db")
    conn.execute("UPDATE stories SET top_score = 0.1 * id, relevance = 0.5, impact = 0.5")
    conn.execute("UPDATE stories SET big = 0.8, thread = '[2, 4]', thread_outlets = 9, impact = 0.6 WHERE id = 1")
    conn.execute("UPDATE stories SET big = 0.7, thread = '[1, 4]', thread_outlets = 9 WHERE id = 2")
    conn.execute("UPDATE stories SET big = 0.7, thread = '[1, 2]', thread_outlets = 9 WHERE id = 4")
    conn.execute("UPDATE stories SET dismissed = 1 WHERE id = 4")
    conn.commit()
    assert client.get("/api/top").json()["big"] == []   # hidden anywhere: the thread is gone
    conn.execute("UPDATE stories SET dismissed = 0 WHERE id = 4")
    conn.commit()
    body = client.get("/api/top").json()
    big, = body["big"]
    assert big["id"] == 1 and big["slot"] == "big"
    assert big["thread"]["outlets"] == 9 and big["thread"]["n_stories"] == 3
    assert {s["id"] for s in big["thread"]["stories"]} == {2, 4}
    assert 1 not in {s["id"] for s in body["stories"]}


# --- ideas -----------------------------------------------------------------

def with_ideas(n=5):
    client = make([(1, "ai"), (2, "world")])
    conn = open_db(client.tmp.name + "/t.db")
    ts = iso(NOW)
    for i in range(1, n + 1):
        conn.execute("INSERT INTO ideas (title, pitch, created_at, updated_at, fit, search_log, candidates) "
                     "VALUES (?, 'A pitch.', ?, ?, ?, ?, ?)",
                     (f"Idea {i}", ts, ts, float(i), '[{"source": "GitHub", "ok": true}, {"source": "npm", "ok": false}]',
                      '[{"title": "x"}]'))
        conn.execute("INSERT INTO idea_stories (idea_id, story_id) VALUES (?, 1)", (i,))
    conn.execute("UPDATE ideas SET surfaced_on = '2026-12-15' WHERE id = 2")
    conn.commit()
    return client


def test_ideas_list_surfaced_first_then_by_fit_with_their_search_record():
    body = with_ideas().get("/api/ideas").json()
    assert [i["id"] for i in body["ideas"]] == [2, 5, 4, 3, 1]
    first = body["ideas"][0]
    assert first["searches"] == {"run": 2, "failed": 1, "sources": ["GitHub", "npm"], "results": 1, "log": [
        {"source": "GitHub", "query": None, "ok": True, "hits": 0},
        {"source": "npm", "query": None, "ok": False, "hits": 0}]}
    assert first["stories"] == [{"id": 1, "title": "Story 1 about tariffs", "url": "https://ex.com/1"}]
    assert body["limits"] == {"sparks_per_day": 3, "validating": 3}


def test_idea_status_changes_obey_the_lifecycle_rules():
    client = with_ideas()
    for i in (1, 2, 3):
        assert client.patch(f"/api/ideas/{i}", json={"status": "validating"}).status_code == 200
    r = client.patch("/api/ideas/4", json={"status": "validating"})
    assert r.status_code == 409 and "already validating" in r.json()["detail"]
    assert client.patch("/api/ideas/4", json={"status": "killed"}).status_code == 409
    assert client.patch("/api/ideas/4", json={"status": "killed", "reason": "exists already"}).status_code == 200
    assert client.patch("/api/ideas/4", json={"status": "dreaming"}).status_code == 422
    assert client.patch("/api/ideas/99", json={"status": "parked"}).status_code == 404
    killed = next(i for i in client.get("/api/ideas").json()["ideas"] if i["id"] == 4)
    assert (killed["status"], killed["kill_reason"]) == ("killed", "exists already")


def test_the_brief_downloads_as_markdown():
    client = with_ideas()
    r = client.get("/api/ideas/2/brief.md")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/markdown")
    assert 'filename="idea-2.md"' in r.headers["content-disposition"] and r.text.startswith("# Idea 2")
    assert client.get("/api/ideas/99/brief.md").status_code == 404


def test_the_signal_ledger_lists_only_visible_signal_stories():
    client = make([(1, "ai"), (2, "world"), (3, "ai")])
    conn = open_db(client.tmp.name + "/t.db")
    conn.execute("UPDATE stories SET signals = '[\"cost_collapse\"]', triaged_at = ?, significance = id", (iso(NOW),))
    conn.execute("UPDATE stories SET signals = '[]' WHERE id = 1")
    conn.execute("UPDATE stories SET dismissed = 1 WHERE id = 3")
    conn.commit()
    assert [s["id"] for s in client.get("/api/signals").json()["stories"]] == [2]


# --- reader ----------------------------------------------------------------

class OnePage:
    def __init__(self, body):
        self.body, self.urls = body, []

    async def get(self, url, etag=None, last_modified=None, **kw):
        from mynews.fetch import FetchResult
        self.urls.append(url)
        return FetchResult("ok", self.body.encode()) if self.body else FetchResult("HTTP 500")


def test_a_story_can_be_read_in_the_app():
    from .test_reader import ARTICLE
    client = make([(5, "world")])
    client.app.state.fetcher = pages = OnePage(ARTICLE)
    body = client.get("/api/stories/1/read").json()
    assert body["status"] == "ok" and body["title"] == "Ports reopen after strike" and body["words"] > 150
    assert body["source"]["domain"] == "ex.com" and body["source"]["url"] == "https://ex.com/1"
    assert all(set(b) == {"t", "x"} for b in body["blocks"]) and body["story"]["id"] == 1
    assert body["outlets"] == [{"item_id": 1, "domain": "ex.com", "title": "Story 1 about tariffs"}]
    client.get("/api/stories/1/read")
    assert pages.urls == ["https://ex.com/1"]                 # cached after the first open
    assert client.get("/api/stories/9/read").status_code == 404


def test_an_unreadable_story_still_answers_with_its_summary():
    client = make([(5, "world")])
    client.app.state.fetcher = OnePage("")
    body = client.get("/api/stories/1/read").json()
    assert body["status"] == "unavailable" and body["blocks"] == [] and body["story"]["summary"]


def test_reading_time_is_recorded_and_only_real_reading_counts_as_interest():
    from mynews import ranker
    client = make([(1, "ai"), (2, "ai"), (3, "ai")])
    for story_id, seconds in ((1, 4), (2, 45)):
        assert client.post("/api/events", json={"kind": "read", "story_id": story_id, "seconds": seconds}).status_code == 204
    assert client.post("/api/events", json={"kind": "open", "story_id": 3}).status_code == 204
    assert client.post("/api/events", json={"kind": "read", "story_id": 1, "seconds": -5}).status_code == 422
    assert client.post("/api/events", json={"kind": "impression", "story_id": 1}).status_code == 422
    conn = open_db(client.tmp.name + "/t.db")
    assert ranker._opened(conn) == {2, 3}      # a four-second bounce is not interest


def test_feedback_and_profile_edits_ask_for_a_prompt_re_rank():
    client = make([(1, "ai")])
    path = client.tmp.name + "/t.db"
    flag = lambda: open_db(path).execute("SELECT count(*) FROM kv WHERE key = 'rank_dirty'").fetchone()[0]  # noqa: E731

    def cleared():
        conn = open_db(path)
        conn.execute("DELETE FROM kv WHERE key = 'rank_dirty'")
        conn.commit()

    assert flag() == 0
    for act in (lambda: client.put("/api/stories/1/vote", json={"value": 1}),
                lambda: client.put("/api/stories/1/saved"), lambda: client.delete("/api/stories/1/saved"),
                lambda: client.put("/api/stories/1/dismissed"), lambda: client.delete("/api/stories/1/dismissed")):
        act()
        assert flag() == 1
        cleared()
    new = client.post("/api/profile", json={"kind": "interest", "text": "ports"}).json()["id"]
    cleared()
    client.patch(f"/api/profile/{new}", json={"weight": 0.5})     # a weight change keeps the vector...
    assert flag() == 1                                             # ...so it must ask for the re-rank itself


def test_brief_and_learn_endpoints_answer_even_when_empty():
    client = make([(1, "ai")])
    assert client.get("/api/brief").json() == {"brief": None}
    body = client.get("/api/learn").json()
    assert body["concepts"] == body["familiar"] == body["learned"] == [] and body["problems"] == []
    assert len(body["trends"]["days"]) == 7
    conn = open_db(client.tmp.name + "/t.db")
    conn.execute("INSERT INTO briefs (day, created_at, data) VALUES ('2026-12-15', ?, ?)",
                 (iso(NOW), '{"headline": "H", "themes": [{"title": "T", "what_happened": "W", '
                            '"why_it_matters": "Y", "story_ids": [1, 99]}], "watch": ["x"]}'))
    conn.commit()
    brief = client.get("/api/brief").json()["brief"]
    assert brief["headline"] == "H" and brief["themes"][0]["stories"] == [{"id": 1, "title": "Story 1 about tariffs"}]


def test_an_idea_of_your_own_is_accepted_listed_and_refused_twice():
    client = with_ideas()
    mine = {"title": "Chapter dues by text", "what": "Members pay chapter dues from a text link.",
            "who": "treasurers", "problem": ""}
    r = client.post("/api/ideas", json=mine)
    assert r.status_code == 201
    listed = next(i for i in client.get("/api/ideas").json()["ideas"] if i["id"] == r.json()["id"])
    assert (listed["lens"], listed["status"], listed["searched"], listed["judged"]) == ("own", "spark", False, False)
    assert listed["pitch"] == mine["what"] and listed["stories"] == [] and listed["surfaced_on"] is None
    again = client.post("/api/ideas", json=mine)
    assert again.status_code == 409 and "already have an idea" in again.json()["detail"]
    assert client.post("/api/ideas", json={"title": "No description"}).status_code == 422
    assert client.post("/api/ideas", json=mine | {"title": "x" * 121}).status_code == 422
    assert client.post("/api/ideas", json=mine | {"title": "   "}).status_code == 409


def _subscription(endpoint="https://fcm.googleapis.com/fcm/send/abc"):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from py_vapid.utils import b64urlencode
    public = ec.generate_private_key(ec.SECP256R1()).public_key().public_bytes(
        serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
    return {"endpoint": endpoint, "keys": {"p256dh": b64urlencode(public), "auth": b64urlencode(b"0123456789abcdef")}}


def test_a_device_subscribes_once_and_can_leave():
    client = make([])
    key = client.get("/api/notifications").json()["public_key"]
    assert len(key) == 87                      # base64url of a 65-byte P-256 point
    sub = _subscription()
    for _ in range(2):
        r = client.put("/api/notifications/subscription", json=sub, headers={"User-Agent": "x (iPhone; y)"})
        assert r.status_code == 200
    devices = client.get("/api/notifications").json()["devices"]
    assert [d["device"] for d in devices] == ["iPhone"]
    assert client.request("DELETE", "/api/notifications/subscription", json={"endpoint": sub["endpoint"]}).status_code == 200
    assert client.get("/api/notifications").json()["devices"] == []
    assert client.get("/api/notifications").json()["public_key"] == key    # the key pair is kept


@pytest.mark.parametrize("change", [
    {"endpoint": "https://evil.example/push"},
    {"endpoint": "http://fcm.googleapis.com/fcm/send/x"},
    {"keys": {"p256dh": "short", "auth": "AAAAAAAAAAAAAAAAAAAAAA"}},
])
def test_a_subscription_that_is_not_a_real_push_service_is_refused(change):
    client = make([])
    r = client.put("/api/notifications/subscription", json=_subscription() | change)
    assert r.status_code in (400, 422)
    assert client.get("/api/notifications").json()["devices"] == []


def test_notification_settings_round_trip_and_refuse_an_unknown_zone():
    client = make([])
    body = {"kinds": {"big": True, "problem": False, "idea": True, "brief": False, "system": True},
            "quiet_start": 23, "quiet_end": 6, "tz": "America/Chicago"}
    assert client.put("/api/notifications/prefs", json=body).json() == body
    assert client.get("/api/notifications").json()["prefs"] == body
    assert client.put("/api/notifications/prefs", json=body | {"tz": "Mars/Base"}).status_code == 400
    assert client.put("/api/notifications/prefs", json=body | {"quiet_start": 24}).status_code == 422


def test_a_test_notification_needs_a_device_and_is_left_for_the_worker():
    client = make([])
    assert client.post("/api/notifications/test").status_code == 409
    client.put("/api/notifications/subscription", json=_subscription())
    assert client.post("/api/notifications/test").status_code == 202
    conn = open_db(Path(client.tmp.name) / "t.db")
    assert conn.execute("SELECT kind, status FROM notifications").fetchall()[0][:] == ("test", "pending")
    assert conn.execute("SELECT count(*) FROM pushes").fetchone()[0] == 0     # the API sends nothing


def test_a_concept_can_be_marked_learned_and_put_back():
    client = make([(1, "ai")])
    conn = open_db(client.tmp.name + "/t.db")
    conn.execute("INSERT INTO concepts (key, name) VALUES ('mixture of experts', 'Mixture of experts')")
    conn.commit()
    assert client.put("/api/concepts/learned", json={"name": "Mixture of Experts", "learned": True}).json() == \
        {"learned": True}
    assert [c["key"] for c in client.get("/api/learn").json()["learned"]] == ["mixture of experts"]
    client.put("/api/concepts/learned", json={"name": "mixture of experts", "learned": False})
    assert client.get("/api/learn").json()["learned"] == []
    assert client.put("/api/concepts/learned", json={"name": "nothing", "learned": True}).status_code == 404
    assert client.put("/api/concepts/learned", json={"name": "", "learned": True}).status_code == 422
