"""Ingestion invariants: nothing is lost, nothing is counted twice, order is irrelevant."""
from datetime import timedelta

from hypothesis import given
from hypothesis import strategies as st

from mynews import tuning
from mynews.cluster import ActiveStories
from mynews.ingest import ingest, load_active
from mynews.sources import RawItem
from mynews.timeutil import iso, parse

from .conftest import NOW, FakeEmbedder, add_source, memory_db

WORDS = ["quake", "china", "rescue", "tariff", "trade", "deal", "model", "launch", "chips",
         "court", "ruling", "storm", "bank", "rates", "strike", "ports", "vaccine", "satellite"]

titles = st.lists(st.sampled_from(WORDS), min_size=4, max_size=7).map(" ".join)
raw_items = st.builds(
    lambda i, title, host, age_h: RawItem(
        ext_id=f"id-{i}", url=f"https://{host}.example/{i}", title=title,
        published_at=NOW - timedelta(hours=age_h)),
    st.integers(0, 40), titles, st.sampled_from(["a", "b", "c"]), st.integers(0, 100))
batches = st.lists(raw_items, max_size=25)


def check_invariants(conn):
    """Every item belongs to exactly one story, and the story's counters agree with its items."""
    assert conn.execute("SELECT count(*) FROM items i LEFT JOIN stories s ON s.id = i.story_id "
                        "WHERE s.id IS NULL").fetchone()[0] == 0
    for s in conn.execute("SELECT * FROM stories"):
        items = conn.execute("SELECT domain, published_at, vec FROM items WHERE story_id = ?",
                             (s["id"],)).fetchall()
        assert s["n_items"] == len(items) >= 1
        assert s["n_domains"] == len({i["domain"] for i in items})
        assert s["last_item_at"] == max(i["published_at"] for i in items)
        assert s["sort_ts"] <= s["last_item_at"]
        assert s["n_vec"] <= s["n_items"]
        assert (s["vec_sum"] is None) == (s["n_vec"] == 0)
    assert (conn.execute("SELECT coalesce(sum(n_items), 0) FROM stories").fetchone()[0]
            == conn.execute("SELECT count(*) FROM items").fetchone()[0])


def run(conn, src, batch, now=NOW):
    return ingest(conn, src, batch, now, FakeEmbedder(), load_active(conn, now))


@given(batches, batches)
def test_counters_always_agree_with_items(first, second):
    conn = memory_db()
    src = add_source(conn)
    run(conn, src, first)
    run(conn, src, second)
    check_invariants(conn)


@given(batches)
def test_ingesting_a_batch_twice_adds_nothing(batch):
    conn = memory_db()
    src = add_source(conn)
    run(conn, src, batch)
    before = conn.execute("SELECT count(*) FROM items").fetchone()[0]
    stories = conn.execute("SELECT count(*) FROM stories").fetchone()[0]
    again = run(conn, src, batch)
    assert again.new_items == 0 and again.new_stories == 0
    assert conn.execute("SELECT count(*) FROM items").fetchone()[0] == before
    assert conn.execute("SELECT count(*) FROM stories").fetchone()[0] == stories


@given(batches)
def test_every_item_is_accounted_for(batch):
    conn = memory_db()
    res = run(conn, add_source(conn), batch)
    assert res.new_items + res.updated + res.skipped == len(batch)
    assert res.new_stories <= res.new_items


@given(batches)
def test_exact_sources_only_merge_identical_titles_or_urls(batch):
    conn = memory_db()
    run(conn, add_source(conn, cluster="exact"), batch)
    check_invariants(conn)
    for s in conn.execute("SELECT id, n_vec FROM stories"):
        assert s["n_vec"] == 0
        rows = conn.execute("SELECT title_key, canonical_url FROM items WHERE story_id = ?",
                            (s["id"],)).fetchall()
        assert len({r["title_key"] for r in rows}) == 1 or len({r["canonical_url"] for r in rows}) == 1


@given(titles, st.integers(0, 24 * (tuning.MAX_ITEM_AGE_DAYS - 1)))
def test_same_url_from_two_sources_is_one_story(title, age_h):
    conn = memory_db()
    a, b = add_source(conn, "a"), add_source(conn, "b", cluster="exact")
    when = NOW - timedelta(hours=age_h)
    run(conn, a, [RawItem("1", "https://www.ex.com/post/?utm_source=a", title, published_at=when)])
    run(conn, b, [RawItem("9", "http://ex.com/post#top", "completely different words here now",
                          published_at=when)])
    assert conn.execute("SELECT count(*) FROM stories").fetchone()[0] == 1
    assert conn.execute("SELECT n_items FROM stories").fetchone()[0] == 2
    check_invariants(conn)


@given(titles)
def test_same_title_from_two_outlets_is_one_story_with_two_domains(title):
    conn = memory_db()
    src = add_source(conn)
    run(conn, src, [RawItem("1", "https://a.example/x", title, published_at=NOW),
                    RawItem("2", "https://b.example/y", title.upper() + "!", published_at=NOW)])
    row = conn.execute("SELECT n_items, n_domains, n_vec FROM stories").fetchall()
    assert [tuple(r) for r in row] == [(2, 2, 1)]


def test_similar_headlines_merge_and_unrelated_ones_do_not():
    conn = memory_db()
    src = add_source(conn)
    run(conn, src, [
        RawItem("1", "https://a.example/1", "china quake rescue storm bank rates strike ports",
                published_at=NOW),
        RawItem("2", "https://b.example/2", "china quake rescue storm bank rates strike ports vaccine",
                published_at=NOW),
        RawItem("3", "https://c.example/3", "tariff trade deal court ruling", published_at=NOW)])
    sizes = sorted(r[0] for r in conn.execute("SELECT n_items FROM stories"))
    assert sizes == [1, 2]
    check_invariants(conn)


def test_similar_headlines_far_apart_in_time_stay_separate():
    conn = memory_db()
    src = add_source(conn)
    title = "china quake rescue storm bank rates strike ports"
    run(conn, src, [RawItem("1", "https://a.example/1", title, published_at=NOW)])
    later = NOW + timedelta(hours=tuning.CLUSTER_SIGMA_HOURS)
    run(conn, src, [RawItem("2", "https://b.example/2", title + " vaccine", published_at=later)],
        now=later)
    assert conn.execute("SELECT count(*) FROM stories").fetchone()[0] == 2


@given(st.integers(tuning.MAX_ITEM_AGE_DAYS * 24 + 1, 10_000))
def test_items_older_than_the_cutoff_are_skipped(age_h):
    conn = memory_db()
    res = run(conn, add_source(conn), [RawItem("1", "https://a.example/1", "old story about a thing",
                                              published_at=NOW - timedelta(hours=age_h))])
    assert (res.new_items, res.skipped) == (0, 1)


@given(st.integers(1, 10_000))
def test_future_timestamps_are_clamped_to_now(ahead_h):
    conn = memory_db()
    run(conn, add_source(conn), [RawItem("1", "https://a.example/1", "story from the future today",
                                         published_at=NOW + timedelta(hours=ahead_h))])
    assert conn.execute("SELECT published_at FROM items").fetchone()[0] == iso(NOW)


def test_missing_date_uses_fetch_time_and_blank_items_are_skipped():
    conn = memory_db()
    res = run(conn, add_source(conn), [
        RawItem("1", "https://a.example/1", "undated but perfectly valid"),
        RawItem("2", "https://a.example/2", "   "), RawItem("3", "", "no url at all here"),
        RawItem("", "https://a.example/4", "no id at all here")])
    assert (res.new_items, res.skipped) == (1, 3)
    assert parse(conn.execute("SELECT published_at FROM items").fetchone()[0]) == NOW


def test_reseen_item_refreshes_its_counters():
    conn = memory_db()
    src = add_source(conn)
    run(conn, src, [RawItem("1", "https://a.example/1", "a story with points", extra={"points": 3})])
    res = run(conn, src, [RawItem("1", "https://a.example/1", "a story with points",
                                  extra={"points": 90})])
    assert res.updated == 1
    assert conn.execute("SELECT extra FROM items").fetchone()[0] == '{"points": 90}'


def test_stories_past_the_active_window_are_not_join_candidates():
    conn = memory_db()
    run(conn, add_source(conn), [RawItem("1", "https://a.example/1", "china quake rescue storm",
                                         published_at=NOW)])
    assert load_active(conn, NOW).ids == [1]
    later = NOW + timedelta(hours=tuning.CLUSTER_ACTIVE_HOURS + 1)
    assert load_active(conn, later).ids == []
    assert isinstance(load_active(conn, later), ActiveStories)
