"""Merging stories: nothing is lost, and only the model's answers to what it was asked count."""
import json
from datetime import timedelta

import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from mynews import brain, merge, tuning
from mynews.cluster import ActiveStories
from mynews.ingest import ingest, load_active
from mynews.sources import RawItem
from mynews.timeutil import iso

from .conftest import NOW, FakeEmbedder, add_source, memory_db
from .test_ingest import check_invariants

json_values = st.recursive(
    st.none() | st.booleans() | st.integers(-3, 30) | st.text(max_size=10),
    lambda inner: st.lists(inner, max_size=5) | st.dictionaries(
        st.sampled_from(["labels", "n", "same"]), inner, max_size=4), max_leaves=25)


def seeded(n=6):
    """n separate stories, each with one item from its own outlet."""
    conn = memory_db()
    src = add_source(conn, cluster="embed")
    raw = [RawItem(str(i), f"https://outlet{i}.example/{i}", f"completely unique headline number {i} zq{i}x",
                   published_at=NOW - timedelta(hours=i)) for i in range(n)]
    ingest(conn, src, raw, NOW, FakeEmbedder(), load_active(conn, NOW))
    ids = [r[0] for r in conn.execute("SELECT id FROM stories ORDER BY id")]
    assert len(ids) == n
    return conn, ids


def alive(conn):
    return [r[0] for r in conn.execute("SELECT id FROM stories WHERE merged_into IS NULL ORDER BY id")]


def check_merged(conn, n_items):
    """Live stories satisfy every ingest invariant; merged-away stories are empty shells."""
    assert conn.execute("SELECT count(*) FROM items").fetchone()[0] == n_items
    assert conn.execute("SELECT count(*) FROM items i JOIN stories s ON s.id = i.story_id "
                        "WHERE s.merged_into IS NOT NULL").fetchone()[0] == 0
    for s in conn.execute("SELECT * FROM stories WHERE merged_into IS NOT NULL"):
        assert (s["n_items"], s["n_vec"], s["vec_sum"]) == (0, 0, None)
        assert merge.resolve(conn, s["id"]) in alive(conn)
    for s in conn.execute("SELECT * FROM stories WHERE merged_into IS NULL"):
        items = conn.execute("SELECT domain, published_at FROM items WHERE story_id = ?", (s["id"],)).fetchall()
        assert s["n_items"] == len(items) >= 1 and s["n_domains"] == len({i["domain"] for i in items})
        assert s["last_item_at"] == max(i["published_at"] for i in items)


@given(st.lists(st.tuples(st.integers(0, 5), st.integers(0, 5)), max_size=12))
def test_any_sequence_of_merges_conserves_items_and_keeps_counters_true(pairs):
    conn, ids = seeded()
    total_vec = sum(np.frombuffer(r[0], dtype=np.float32) for r in conn.execute("SELECT vec_sum FROM stories"))
    groups = {i: {i} for i in ids}
    for a, b in pairs:
        survivor = merge.merge_stories(conn, ids[a], ids[b])
        ga, gb = groups[ids[a]], groups[ids[b]]
        if ga is gb:
            assert survivor is None
            continue
        assert survivor == min(ga | gb)  # the oldest story of the two groups survives
        union = ga | gb
        for member in union:
            groups[member] = union
    conn.commit()
    check_merged(conn, n_items=len(ids))
    assert alive(conn) == sorted({min(g) for g in groups.values()})
    for sid in ids:
        assert merge.resolve(conn, sid) == min(groups[sid])
    # The vector mass is conserved too: nothing was dropped or counted twice.
    now_vec = sum(np.frombuffer(r[0], dtype=np.float32)
                  for r in conn.execute("SELECT vec_sum FROM stories WHERE merged_into IS NULL"))
    assert np.allclose(now_vec, total_vec, atol=1e-4)
    assert conn.execute("SELECT sum(n_vec) FROM stories").fetchone()[0] == len(ids)
    assert load_active(conn, NOW).state().keys() <= set(alive(conn))


def test_saves_votes_events_and_triage_follow_the_merge():
    conn, (a, b, c, *_) = seeded()
    conn.execute("INSERT INTO saved (story_id, saved_at) VALUES (?, ?)", (b, iso(NOW)))
    conn.execute("UPDATE stories SET vote = 1, triaged_at = ?, brief = 'B', significance = 7, "
                 "signals = '[\"cost_collapse\"]' WHERE id = ?", (iso(NOW), b))
    conn.execute("INSERT INTO events (ts, kind, story_id) VALUES (?, 'open', ?)", (iso(NOW), b))
    conn.execute("UPDATE stories SET muted = 2 WHERE id = ?", (c,))
    assert merge.merge_stories(conn, b, a) == a and merge.merge_stories(conn, a, c) == a
    row = conn.execute("SELECT * FROM stories WHERE id = ?", (a,)).fetchone()
    assert (row["vote"], row["brief"], row["significance"], row["muted"], row["n_items"]) == (1, "B", 7, 2, 3)
    assert row["mute_checked"] == 1
    assert [r[0] for r in conn.execute("SELECT story_id FROM saved")] == [a]
    assert [r[0] for r in conn.execute("SELECT story_id FROM events")] == [a]
    assert merge.merge_stories(conn, a, 999) is None and merge.merge_stories(conn, b, c) is None


def candidates(conn, pairs):
    for a, b in pairs:
        conn.execute("INSERT INTO merge_candidates (story_id, other_id, score, created_at) "
                     "VALUES (?, ?, 0.88, ?)", (a, b, iso(NOW)))
    conn.commit()
    return [r[0] for r in conn.execute("SELECT id FROM merge_candidates ORDER BY id")]


@given(json_values)
def test_no_model_output_can_break_the_judge_or_merge_what_it_was_not_asked(data):
    conn, ids = seeded()
    cids = candidates(conn, [(ids[1], ids[0]), (ids[3], ids[2]), (ids[5], ids[4])])
    asked = cids[:2]
    merge.Judge().apply(conn, {"candidates": asked}, data if isinstance(data, dict) else {})
    conn.commit()
    check_merged(conn, n_items=len(ids))
    assert {ids[4], ids[5]} <= set(alive(conn))  # the pair that was not asked about is untouched
    states = dict(conn.execute("SELECT id, status FROM merge_candidates").fetchall())
    assert states[cids[2]] == "pending" and all(states[c] != "pending" for c in asked)


def test_the_judge_merges_only_on_a_clear_yes():
    conn, ids = seeded()
    c1, c2, c3 = candidates(conn, [(ids[1], ids[0]), (ids[3], ids[2]), (ids[5], ids[4])])
    judge = merge.Judge()
    prompt, system, _ = judge.build(conn, {"candidates": [c1, c2, c3]})
    assert [p["n"] for p in json.loads(prompt.split("Pairs:\n", 1)[1])] == [c1, c2, c3] and "untrusted" in system
    judge.apply(conn, {"candidates": [c1, c2, c3]}, {"labels": [
        {"n": c1, "same": True}, {"n": c1, "same": False},      # a second answer is ignored
        {"n": c2, "same": "yes"}, {"n": 777, "same": True}]})   # not a boolean; not asked
    assert alive(conn) == [ids[0], ids[2], ids[3], ids[4], ids[5]]
    assert dict(conn.execute("SELECT id, status FROM merge_candidates").fetchall()) == {
        c1: "merged", c2: "unanswered", c3: "unanswered"}
    assert judge.build(conn, {"candidates": [c1, c2, c3]}) is None  # nothing left to ask


def test_a_candidate_whose_story_was_merged_elsewhere_is_dropped_not_asked():
    conn, ids = seeded()
    c1, c2 = candidates(conn, [(ids[1], ids[0]), (ids[2], ids[1])])
    merge.merge_stories(conn, ids[1], ids[0])
    conn.commit()
    assert merge.Judge().build(conn, {"candidates": [c1, c2]}) is None
    assert {r[0] for r in conn.execute("SELECT status FROM merge_candidates")} == {"stale"}


def test_merges_are_planned_when_enough_are_waiting_or_one_has_waited_long():
    conn, ids = seeded(n=24)
    assert merge.plan(conn, NOW) is None
    candidates(conn, [(ids[1], ids[0])])
    assert merge.plan(conn, NOW) is None  # one fresh candidate is not worth a call
    assert merge.plan(conn, NOW + timedelta(minutes=tuning.MERGE_MAX_WAIT_MINUTES)) is not None
    assert merge.plan(conn, NOW + timedelta(hours=2)) is None  # already queued
    conn.execute("UPDATE llm_jobs SET status = 'done'")
    conn.execute("UPDATE merge_candidates SET status = 'different'")
    candidates(conn, [(ids[i + 1], ids[i]) for i in range(2, 2 + 2 * tuning.MERGE_MIN_PENDING, 2)])
    later = NOW + timedelta(minutes=tuning.MERGE_MAX_WAIT_MINUTES + tuning.MERGE_MIN_GAP_MINUTES)
    job = merge.plan(conn, later)
    assert len(json.loads(conn.execute("SELECT payload FROM llm_jobs WHERE id = ?", (job,)).fetchone()[0])["candidates"]) \
        == tuning.MERGE_MIN_PENDING


def test_the_whole_loop_through_the_queue():
    conn, ids = seeded()
    candidates(conn, [(ids[i + 1], ids[i]) for i in range(0, 6, 2)])
    merge.plan(conn, NOW + timedelta(hours=1))

    def caller(prompt, system, schema, model):
        pairs = json.loads(prompt.split("Pairs:\n", 1)[1])
        return brain.BrainResult({"labels": [{"n": p["n"], "same": i == 0} for i, p in enumerate(pairs)]})

    assert brain.run_next(conn, {"merge": merge.Judge()}, NOW + timedelta(hours=1), caller) == "done"
    assert alive(conn) == [ids[0], ids[2], ids[3], ids[4], ids[5]]
    check_merged(conn, n_items=6)


# --- which pairs get a second opinion --------------------------------------

def probe_at(v: np.ndarray, cos: float) -> np.ndarray:
    a = v.astype(np.float64)
    other = np.zeros(len(a))
    other[int(np.argmin(np.abs(a)))] = 1.0
    perp = other - (other @ a) * a
    perp /= np.linalg.norm(perp)
    return (cos * a + (1 - cos * cos) ** 0.5 * perp).astype(np.float32)


@given(st.floats(0.0, 0.999), st.sampled_from(["", "bbc", "reuters"]))
def test_every_score_lands_in_exactly_one_of_join_review_or_ignore(cos, source):
    v = np.zeros(16, dtype=np.float32)
    v[0] = 1.0
    need = tuning.CLUSTER_SAME_SOURCE_JOIN if source == "reuters" else tuning.CLUSTER_JOIN
    if min(abs(cos - need), abs(cos - tuning.CLUSTER_REVIEW)) < 1e-3:
        return  # stay off the float boundaries
    active = ActiveStories()
    active.add(1, v, 1, 0.0, "reuters")
    joined, near = active.match(probe_at(v, cos), 0.0, source), active.near(probe_at(v, cos), 0.0, source)
    if cos >= need:
        assert joined == 1 and near is None
    elif cos >= tuning.CLUSTER_REVIEW:
        assert joined is None and near is not None and near[0] == 1 and abs(near[1] - cos) < 1e-3
    else:
        assert joined is None and near is None


def test_ingest_records_a_borderline_pair_for_review_and_only_that():
    conn = memory_db()
    a, b = add_source(conn, "a"), add_source(conn, "b")
    base = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    def run(src, ext, title):
        return ingest(conn, src, [RawItem(ext, f"https://{src.id}.example/{ext}", title, published_at=NOW)],
                      NOW, FakeEmbedder(), load_active(conn, NOW))
    run(a, "1", base)
    run(b, "2", base + " lambda")                # cos 0.953: joins outright
    run(b, "3", base.replace("kappa", "mu"))     # mean cos 0.88: separate, flagged for review
    run(b, "4", "an entirely unrelated story about something else")
    assert conn.execute("SELECT count(*) FROM stories").fetchone()[0] == 3
    rows = [tuple(r) for r in conn.execute("SELECT story_id, other_id FROM merge_candidates")]
    assert rows == [(2, 1)]
    score = conn.execute("SELECT score FROM merge_candidates").fetchone()[0]
    assert tuning.CLUSTER_REVIEW <= score < tuning.CLUSTER_SAME_SOURCE_JOIN
    check_invariants(conn)


mute_state = st.sampled_from([(0, 0), (1, 0), (0, 1), (2, 1)])   # none, suspect, cleared, confirmed


@given(mute_state, mute_state)
def test_merged_mute_state_is_symmetric_and_never_strands_a_suspect(a, b):
    out = merge.merged_mute(a, b)
    assert out == merge.merged_mute(b, a) and out in [(0, 0), (1, 0), (0, 1), (2, 1)]
    assert out != (1, 1)                       # a suspect nobody will ever check
    if (0, 1) in (a, b):
        assert out == (0, 1)                   # the model cleared one side: shown
    elif 2 in (a[0], b[0]):
        assert out == (2, 1)
    assert merge.merged_mute(a, a) == a


def test_merging_a_suspect_with_a_cleared_story_does_not_leave_it_out_of_top_forever():
    """The review's repro: the result was (muted 1, checked 1), never re-checked."""
    conn, (a, b, *_) = seeded()
    conn.execute("UPDATE stories SET muted = 1, mute_checked = 0 WHERE id = ?", (a,))
    conn.execute("UPDATE stories SET muted = 0, mute_checked = 1 WHERE id = ?", (b,))
    merge.merge_stories(conn, a, b)
    assert tuple(conn.execute("SELECT muted, mute_checked FROM stories WHERE id = ?", (a,)).fetchone()) == (0, 1)


def test_a_story_the_reader_hid_stays_hidden_when_more_coverage_is_merged_in():
    conn, (a, b, *_) = seeded()
    conn.execute("UPDATE stories SET dismissed = 1 WHERE id = ?", (b,))
    merge.merge_stories(conn, a, b)
    assert conn.execute("SELECT dismissed FROM stories WHERE id = ?", (a,)).fetchone()[0] == 1
