"""Profile, triage, explainers and the ranking pass over the database."""
import asyncio
import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from mynews import brain, explain, profile, rank, ranker, triage, tuning
from mynews.fetch import FetchResult
from mynews.ingest import ingest, load_active
from mynews.sources import RawItem
from mynews.timeutil import iso

from .conftest import NOW, FakeEmbedder, add_source, memory_db

ROOT = Path(__file__).resolve().parent.parent
json_values = st.recursive(
    st.none() | st.booleans() | st.integers(-5, 40) | st.floats() | st.text(max_size=20),
    lambda inner: st.lists(inner, max_size=5) | st.dictionaries(
        st.sampled_from(["items", "id", "significance", "signals", "summary", "why_it_matters",
                         "concepts", "muted", "query", "pages", "title", "extract", "fullurl"]),
        inner, max_size=7),
    max_leaves=30)


def stories(conn, titles, lane="world", cluster="exact", sid="src"):
    src = add_source(conn, sid, lane=lane, cluster=cluster)
    raw = [RawItem(f"{sid}-{i}", f"https://{sid}{i}.example/{i}", t, summary=f"About {t}.",
                   published_at=NOW) for i, t in enumerate(titles)]
    ingest(conn, src, raw, NOW, FakeEmbedder(), load_active(conn, NOW))
    return [r[0] for r in conn.execute("SELECT id FROM stories ORDER BY id")]


# --- profile ---------------------------------------------------------------

def test_the_seed_file_loads_once_and_only_into_an_empty_profile():
    conn = memory_db()
    first = profile.seed(conn, ROOT / "profile.seed.yaml", NOW)
    assert first > 10 and profile.seed(conn, ROOT / "profile.seed.yaml", NOW) == 0
    kinds = {r[0] for r in conn.execute("SELECT DISTINCT kind FROM profile_entries")}
    assert {"interest", "mute", "build", "beneficiary", "skill"} <= kinds <= set(profile.KINDS)
    assert profile.meta(conn)["impact"]["money"] == "does not matter"


@given(st.sampled_from(profile.KINDS + ("nonsense", "")), st.text(max_size=400),
       st.floats(-50, 50, allow_nan=False))
def test_added_lines_are_normalised_bounded_and_valid(kind, text, weight):
    conn = memory_db()
    new = profile.add(conn, kind, text, NOW, weight)
    rows = conn.execute("SELECT kind, text, weight FROM profile_entries").fetchall()
    if kind not in profile.KINDS or not text.split():
        assert new is None and rows == []
        return
    (k, t, w), = [tuple(r) for r in rows]
    assert k == kind and t == " ".join(text.split())[:profile.MAX_TEXT] and 0.0 <= w <= 2.0


def test_a_line_is_not_added_twice_whatever_its_case():
    conn = memory_db()
    assert profile.add(conn, "interest", "AI agents", NOW) is not None
    assert profile.add(conn, "interest", "  ai  AGENTS ", NOW) is None
    assert profile.add(conn, "mute", "AI agents", NOW) is not None  # another kind is another line


def test_only_active_lines_with_vectors_become_probes():
    conn = memory_db()
    profile.add(conn, "interest", "chips and compute", NOW, weight=2.0)
    profile.add(conn, "problem", "how do clubs collect dues", NOW)
    profile.add(conn, "mute", "sports results", NOW)
    profile.add(conn, "anti", "crypto tokens", NOW)
    profile.add(conn, "skill", "python", NOW)
    profile.add(conn, "interest", "proposed by the model", NOW, origin="llm", status="suggested")
    profile.add(conn, "interest", "switched off", NOW, weight=0.0)
    assert len(profile.load_probes(conn, tuning.EMBED_DIM).pos_ids) == 0  # nothing embedded yet
    assert profile.embed_pending(conn, FakeEmbedder()) == 6 and profile.embed_pending(conn, FakeEmbedder()) == 0
    p = profile.load_probes(conn, tuning.EMBED_DIM)
    assert (len(p.pos_ids), len(p.mute_vecs), len(p.anti_vecs)) == (2, 1, 1)
    assert sorted(p.pos_weights.tolist()) == [1.0, 2.0]
    assert profile.context(conn)["skill"] == ["python"] and "proposed by the model" not in str(profile.context(conn))


# --- triage ----------------------------------------------------------------

def good_item(sid, **kw):
    return {"id": sid, "significance": 6, "signals": ["cost_collapse"], "summary": "S.",
            "why_it_matters": "W.", "concepts": ["Tariff"]} | kw


@given(json_values)
def test_no_model_output_can_break_triage_or_touch_other_stories(data):
    conn = memory_db()
    ids = stories(conn, ["tariff ruling shakes ports", "quake rescue continues", "chips export deal"])
    asked, other = ids[:2], ids[2]
    triage.Triage().apply(conn, {"story_ids": asked, "now": iso(NOW)}, data if isinstance(data, dict) else {})
    rows = {r["id"]: r for r in conn.execute("SELECT * FROM stories")}
    assert rows[other]["triaged_at"] is None and rows[other]["signals"] == "[]"
    for sid in asked:
        r = rows[sid]
        assert r["triaged_at"] == iso(NOW)
        assert r["significance"] is None or 0 <= r["significance"] <= 10
        assert set(json.loads(r["signals"])) <= set(triage.SIGNAL_NAMES)
        assert len(json.loads(r["concepts"])) <= tuning.TRIAGE_CONCEPTS and len(r["brief"] or "") <= 600
    # Triage describes stories; nothing it says can hide one.
    assert all((r["muted"], r["mute_checked"]) == (0, 0) for r in rows.values())


def test_triage_stores_clean_fields_and_registers_concepts():
    conn = memory_db()
    a, b = stories(conn, ["tariff ruling shakes ports", "quake rescue continues"])
    triage.Triage().apply(conn, {"story_ids": [a, b], "now": iso(NOW)}, {"items": [
        good_item(a, significance=99, signals=["cost_collapse", "made_up", "cost_collapse"],
                  summary="Line one.\n\n  Line two.", concepts=["Tariff", "tariff", 7, "Supply chain"]),
        good_item(a, significance=1, summary="a second answer for the same story is ignored"),
        good_item(999, summary="a story that was never shown"),
        good_item(b, muted=True, signals="not a list", concepts=None)]})   # "muted" is ignored
    ra, rb = (conn.execute("SELECT * FROM stories WHERE id = ?", (i,)).fetchone() for i in (a, b))
    assert (ra["significance"], json.loads(ra["signals"]), ra["brief"]) == (10, ["cost_collapse"], "Line one. Line two.")
    assert json.loads(ra["concepts"]) == ["Tariff", "tariff", "Supply chain"]
    assert (rb["muted"], json.loads(rb["signals"]), json.loads(rb["concepts"])) == (0, [], [])
    assert {r[0] for r in conn.execute("SELECT key FROM concepts")} == {"tariff", "supply chain"}


def test_a_triaged_story_is_never_sent_or_overwritten_again():
    conn = memory_db()
    a, b = stories(conn, ["tariff ruling shakes ports", "quake rescue continues"])
    t = triage.Triage()
    t.apply(conn, {"story_ids": [a], "now": iso(NOW)}, {"items": [good_item(a, summary="First.")]})
    t.apply(conn, {"story_ids": [a], "now": iso(NOW)}, {"items": [good_item(a, summary="Second.")]})
    assert conn.execute("SELECT brief FROM stories WHERE id = ?", (a,)).fetchone()[0] == "First."
    prompt, system, schema = t.build(conn, {"story_ids": [a, b]})
    sent = json.loads(prompt.split("Stories:\n", 1)[1])
    assert [s["id"] for s in sent] == [b] and "untrusted" in system
    assert "muted" not in json.dumps(schema) and "muted" not in system.lower()
    assert t.build(conn, {"story_ids": [a]}) is None and t.build(conn, {"story_ids": "junk"}) is None


def test_triage_is_planned_within_its_gap_cap_and_shortlist():
    conn = memory_db()
    assert triage.plan(conn, NOW) is None  # nothing to triage
    ids = stories(conn, [f"story number {i} about trade and ports" for i in range(30)])
    assert triage.plan(conn, NOW) is None  # not ranked yet
    ranker.tick(conn, NOW)
    job = triage.plan(conn, NOW)
    payload = json.loads(conn.execute("SELECT payload FROM llm_jobs WHERE id = ?", (job,)).fetchone()[0])
    assert len(payload["story_ids"]) == tuning.TRIAGE_BATCH and set(payload["story_ids"]) <= set(ids)
    assert triage.plan(conn, NOW) is None  # one is already queued
    conn.execute("UPDATE llm_jobs SET status = 'done'")
    assert triage.plan(conn, NOW + timedelta(minutes=tuning.TRIAGE_MIN_GAP_MINUTES - 1)) is None
    assert triage.plan(conn, NOW + timedelta(minutes=tuning.TRIAGE_MIN_GAP_MINUTES)) is not None


def test_triage_runs_end_to_end_through_the_queue():
    conn = memory_db()
    ids = stories(conn, [f"story number {i} about trade and ports" for i in range(8)])
    ranker.tick(conn, NOW)
    triage.plan(conn, NOW)

    def caller(prompt, system, schema, model):
        sent = json.loads(prompt.split("Stories:\n", 1)[1])
        return brain.BrainResult({"items": [good_item(s["id"]) for s in sent]}, 100, 50, 1)

    assert brain.run_next(conn, {"triage": triage.Triage()}, NOW, caller) == "done"
    assert conn.execute("SELECT count(*) FROM stories WHERE significance = 6").fetchone()[0] == len(ids)


# --- explainers ------------------------------------------------------------

@given(st.one_of(st.binary(max_size=200), json_values.map(lambda v: json.dumps(v).encode())))
def test_wikipedia_parsing_never_raises(body):
    hit = explain.parse_wiki(body)
    assert hit is None or (all(hit) and hit[2].startswith("https://en.wikipedia.org/"))


def wiki_body(**page) -> bytes:
    return json.dumps({"query": {"pages": [{"title": "Tariff", "extract": "A tariff is a tax.",
                                            "fullurl": "https://en.wikipedia.org/wiki/Tariff"} | page]}}).encode()


def test_only_an_article_becomes_a_card():
    assert explain.parse_wiki(wiki_body(ns=0)) is not None
    assert explain.parse_wiki(wiki_body(ns=118)) is None and explain.parse_wiki(wiki_body(ns=2)) is None


def test_wikipedia_card_fields():
    assert explain.parse_wiki(wiki_body()) == ("Tariff", "A tariff is a tax.", "https://en.wikipedia.org/wiki/Tariff")
    assert explain.parse_wiki(wiki_body(fullurl="https://evil.example/Tariff")) is None
    assert explain.parse_wiki(wiki_body(extract="")) is None
    assert explain.video_url("Flow matching & co") == \
        "https://www.youtube.com/results?search_query=Flow+matching+%26+co+explained"


class WikiFetcher:
    def __init__(self, bodies):
        self.bodies = list(bodies)

    async def get(self, url, etag=None, last_modified=None, **kw):
        body = self.bodies.pop(0)
        return FetchResult("ok", body) if body is not None else FetchResult("HTTP 503")


def test_concepts_resolve_once_and_a_miss_is_remembered():
    conn = memory_db()
    for name in ("Tariff", "Zzyzx nonsense", "Flaky"):
        conn.execute("INSERT INTO concepts (key, name) VALUES (?, ?)", (triage.concept_key(name), name))
    fetcher = WikiFetcher([wiki_body(), b'{"batchcomplete": true}', None])
    asyncio.run(explain.resolve(conn, fetcher, NOW, limit=5))
    cards = explain.cards(conn, ["Tariff", "Zzyzx nonsense", "Flaky", "Never seen"])
    assert cards[0]["wiki"]["title"] == "Tariff" and all(c["wiki"] is None for c in cards[1:])
    assert all(c["video_url"].startswith("https://www.youtube.com/results?search_query=") for c in cards)
    pending = [r[0] for r in conn.execute("SELECT name FROM concepts WHERE checked_at IS NULL")]
    assert pending == ["Flaky"]  # the network failure is retried; the miss is not


# --- AUC -------------------------------------------------------------------

# Integer scores: an affine map of floats can merge two nearly equal values.
scored = st.lists(st.tuples(st.integers(-1000, 1000), st.booleans()), min_size=2, max_size=40)


@given(scored)
def test_auc_is_bounded_and_flips_when_scores_are_negated(pairs):
    s, y = np.array([float(p[0]) for p in pairs]), np.array([float(p[1]) for p in pairs])
    a = rank.auc(s, y)
    assert 0.0 <= a <= 1.0
    if 0 < y.sum() < len(y):
        assert abs(rank.auc(-s, y) - (1 - a)) < 1e-9
        assert abs(rank.auc(s * 3 + 7, y) - a) < 1e-9
    else:
        assert a == 0.5


def test_auc_extremes():
    y = np.array([1.0, 1, 0, 0])
    assert rank.auc(np.array([4.0, 3, 2, 1]), y) == 1.0 and rank.auc(np.array([1.0, 2, 3, 4]), y) == 0.0
    assert rank.auc(np.array([5.0, 5, 5, 5]), y) == 0.5


# --- the ranking pass ------------------------------------------------------

def ranked_db():
    conn = memory_db()
    ids = stories(conn, [f"tariff trade ports deal number {i}" for i in range(12)], lane="world", sid="w")
    ids += stories(conn, [f"new ai model agents release number {i}" for i in range(12)], lane="ai", sid="a")
    ids += stories(conn, [f"football league match result number {i}" for i in range(6)], lane="world", sid="s")
    ids = [r[0] for r in conn.execute("SELECT id FROM stories ORDER BY id")]
    profile.add(conn, "interest", "new ai model agents release", NOW)
    profile.add(conn, "mute", "football league match result", NOW)
    profile.embed_pending(conn, FakeEmbedder())
    return conn, ids


def titles(conn, ids):
    return [conn.execute("SELECT title FROM stories WHERE id = ?", (i,)).fetchone()[0] for i in ids]


def test_the_pass_scores_every_story_within_bounds():
    conn, ids = ranked_db()
    assert ranker.tick(conn, NOW) == len(ids)
    for r in conn.execute("SELECT relevance, impact, top_score FROM stories"):
        assert all(0.0 <= v <= 1.0 for v in r)


def test_profile_lines_steer_relevance_and_mutes():
    conn, _ = ranked_db()
    ranker.tick(conn, NOW)
    by = lambda word: [r[0] for r in conn.execute(  # noqa: E731
        "SELECT relevance FROM stories WHERE title LIKE ?", (f"%{word}%",))]
    assert min(by("agents")) > max(by("tariff"))
    assert conn.execute("SELECT count(*) FROM stories WHERE muted = 1 AND title LIKE '%football%'").fetchone()[0] == 6
    assert conn.execute("SELECT count(*) FROM stories WHERE muted = 1 AND title NOT LIKE '%football%'").fetchone()[0] == 0
    shown = titles(conn, [i for i, _ in ranker.top(conn, NOW)])
    assert shown and not any("football" in t for t in shown)


def test_a_model_mute_survives_later_passes_and_a_profile_mute_can_lift():
    conn, ids = ranked_db()
    conn.execute("UPDATE stories SET muted = 2 WHERE id = ?", (ids[0],))
    ranker.tick(conn, NOW)
    assert conn.execute("SELECT muted FROM stories WHERE id = ?", (ids[0],)).fetchone()[0] == 2
    conn.execute("UPDATE profile_entries SET status = 'dismissed' WHERE kind = 'mute'")
    ranker.tick(conn, NOW)
    assert conn.execute("SELECT count(*) FROM stories WHERE muted = 1").fetchone()[0] == 0


def test_dismissed_and_down_voted_stories_leave_top():
    conn, _ = ranked_db()
    ranker.tick(conn, NOW)
    first = [i for i, _ in ranker.top(conn, NOW)]
    conn.execute("UPDATE stories SET dismissed = 1 WHERE id = ?", (first[0],))
    conn.execute("UPDATE stories SET vote = -1 WHERE id = ?", (first[1],))
    after = [i for i, _ in ranker.top(conn, NOW)]
    assert first[0] not in after and first[1] not in after and len(after) == len(set(after))


def skydive_db():
    """The ranking fixture plus one launch covered by three outlets, each its own story."""
    conn, _ = ranked_db()
    words = "Skydive, the agent that drives your computer by voice today"
    launch = stories(conn, [f"{lead} {words}" for lead in ("Introducing", "Reviewing", "Explaining")],
                     lane="ai", sid="k")[-3:]
    return conn, launch


def test_coverage_spread_over_several_stories_makes_one_big_story():
    conn, launch = skydive_db()
    ranker.tick(conn, NOW)
    rows = {r["id"]: r for r in conn.execute("SELECT id, big, thread, thread_outlets FROM stories")}
    for sid in launch:
        assert set(json.loads(rows[sid]["thread"])) == set(launch) - {sid}
        assert rows[sid]["thread_outlets"] == 3
    # Headlines alike in wording but sharing no name stay on their own.
    assert all(json.loads(r["thread"]) == [] for sid, r in rows.items() if sid not in launch)
    assert all(0.0 <= r["big"] <= 1.0 for r in rows.values())
    big = ranker.big(conn, NOW)
    assert len(set(big) & set(launch)) == 1
    assert not set(big) & {i for i, _ in ranker.top(conn, NOW, frozenset(big))}


def test_hiding_any_story_of_a_thread_takes_the_thread_out_of_the_big_stories():
    conn, launch = skydive_db()
    ranker.tick(conn, NOW)
    conn.execute("UPDATE stories SET dismissed = 1 WHERE id = ?", (launch[1],))
    assert not set(ranker.big(conn, NOW)) & set(launch)
    conn.execute("UPDATE stories SET dismissed = 0, vote = -1 WHERE id = ?", (launch[1],))
    assert not set(ranker.big(conn, NOW)) & set(launch)


def test_feedback_only_counts_once_there_is_enough_of_it():
    conn, ids = ranked_db()
    conn.execute("UPDATE stories SET vote = 1 WHERE title LIKE '%tariff%' AND id % 2 = 0")
    ranker.tick(conn, NOW)
    assert json.loads(conn.execute("SELECT value FROM kv WHERE key='model_stats'").fetchone()[0])["active"] is False
    conn.execute("UPDATE stories SET vote = 1 WHERE title LIKE '%tariff%'")
    conn.execute("UPDATE stories SET vote = -1 WHERE title LIKE '%agents%'")
    ranker.tick(conn, NOW)
    stats = json.loads(conn.execute("SELECT value FROM kv WHERE key='model_stats'").fetchone()[0])
    assert stats["active"] and stats["positive"] == 12 and stats["negative"] == 12
    # The interest line says "agents", but two dozen votes say otherwise: the gap narrows or flips.
    tariff = conn.execute("SELECT avg(relevance) FROM stories WHERE title LIKE '%tariff%'").fetchone()[0]
    agents = conn.execute("SELECT avg(relevance) FROM stories WHERE title LIKE '%agents%'").fetchone()[0]
    assert tariff > agents - 0.35


def test_label_precedence():
    rows = [{"id": 1, "vote": 1, "saved": None, "dismissed": 1}, {"id": 2, "vote": -1, "saved": 1, "dismissed": 0},
            {"id": 3, "vote": 0, "saved": None, "dismissed": 1}, {"id": 4, "vote": 0, "saved": None, "dismissed": 0},
            {"id": 5, "vote": 0, "saved": None, "dismissed": 0}]
    y, w = ranker.labels_for(rows, opened={4})
    assert y.tolist() == [1, 1, 0, 1, 0] and w.tolist() == [1, 1, 0.5, 0.5, 0]


@pytest.mark.parametrize("pos,neg,active", [(4, 30, False), (30, 4, False), (10, 9, False), (10, 10, True)])
def test_the_model_needs_both_kinds_of_feedback(pos, neg, active):
    rng = np.random.default_rng(3)
    vecs = rng.normal(size=(pos + neg, 8))
    y = np.array([1.0] * pos + [0.0] * neg)
    model, stats = ranker.learn(vecs, y, np.ones(pos + neg), rng.normal(size=(50, 8)), seed=pos * 100 + neg)
    assert stats["active"] is active and (model is not None) is active


def test_the_held_out_score_is_on_the_newest_feedback_and_needs_enough_of_it():
    rng = np.random.default_rng(5)
    liked = rng.normal(size=(30, 8)) + np.array([2.0] + [0] * 7)
    disliked = rng.normal(size=(30, 8)) - np.array([2.0] + [0] * 7)
    order = rng.permutation(60)                      # feedback arrives interleaved over time
    vecs, y = np.vstack([liked, disliked])[order], np.array([1.0] * 30 + [0.0] * 30)[order]
    _, stats = ranker.learn(vecs, y, np.ones(60), rng.normal(size=(40, 8)), seed=11)
    assert stats["auc"] > 0.9 and stats["auc_on"] == 20       # the newest third: 20 of 60
    # Old feedback all one way, newest all the other: there is nothing honest to report.
    _, stats = ranker.learn(np.vstack([liked, disliked]), np.array([1.0] * 30 + [0.0] * 30), np.ones(60),
                            rng.normal(size=(40, 8)), seed=12)
    assert stats["active"] and stats["auc"] is None


def test_feedback_on_stories_older_than_the_ranking_window_still_teaches_the_model():
    """The review's repro: votes on old stories were silently dropped."""
    conn, ids = ranked_db()
    old = iso(NOW - timedelta(hours=tuning.RANK_WINDOW_HOURS + 200))
    conn.execute("UPDATE stories SET vote = 1, last_item_at = ? WHERE title LIKE '%tariff%'", (old,))
    conn.execute("UPDATE stories SET vote = -1, last_item_at = ? WHERE title LIKE '%football%'", (old,))
    conn.execute("UPDATE stories SET vote = -1, last_item_at = ? WHERE title LIKE '%agents%' AND id % 2 = 0", (old,))
    ranker.tick(conn, NOW)
    stats = json.loads(conn.execute("SELECT value FROM kv WHERE key = 'model_stats'").fetchone()[0])
    assert (stats["positive"], stats["negative"], stats["active"]) == (12, 12, True)
    assert stats["scored"] == 6   # only the six recent stories are ranked, but all 24 votes are learned from


def test_the_model_is_refitted_only_when_feedback_changes(monkeypatch):
    conn, ids = ranked_db()
    conn.execute("UPDATE stories SET vote = 1 WHERE title LIKE '%tariff%'")
    conn.execute("UPDATE stories SET vote = -1 WHERE title LIKE '%agents%'")
    fits = []
    real = rank.train_logistic
    monkeypatch.setattr(rank, "train_logistic", lambda *a, **kw: fits.append(1) or real(*a, **kw))
    ranker.tick(conn, NOW)
    first = len(fits)
    ranker.tick(conn, NOW)
    ranker.tick(conn, NOW)
    assert first >= 1 and len(fits) == first
    conn.execute("UPDATE stories SET vote = 1 WHERE title LIKE '%football%' AND id % 2 = 0")
    ranker.tick(conn, NOW)
    assert len(fits) > first


@given(st.floats(0.0, 2.0), st.floats(0.0, 2.0))
def test_turning_a_profile_line_down_never_lifts_the_stories_that_match_it_least(w1, w2):
    lo, hi = sorted((w1, w2))
    rng = np.random.default_rng(2)
    stories_ = rng.normal(size=(40, 8))
    stories_ /= np.linalg.norm(stories_, axis=1, keepdims=True)
    probe = stories_[:1]
    none = np.zeros((0, 8))
    z = rank.zscores(stories_ @ probe.T)[:, 0]
    worst = int(np.argmin(z))
    raw = lambda w: np.where(z > 0, z * w, z)  # noqa: E731 - what relevance() does per line
    assert raw(lo)[worst] == raw(hi)[worst]                       # below average: weight is irrelevant
    assert (raw(lo) <= raw(hi) + 1e-12).all()                     # above average: never higher at lower weight
    if hi >= 0.25:  # the smallest step the profile slider offers
        assert rank.relevance(stories_, probe, np.array([hi]), none, none).score[0] == 1.0


# --- confirming mutes ------------------------------------------------------

def suspects():
    conn, ids = ranked_db()
    ranker.tick(conn, NOW)
    return conn, [r[0] for r in conn.execute("SELECT id FROM stories WHERE muted = 1 ORDER BY id")]


@given(json_values)
def test_no_model_output_can_hide_a_story_it_was_not_asked_about(data):
    conn, sus = suspects()
    asked, other = sus[:3], sus[3:]
    triage.MuteCheck().apply(conn, {"story_ids": asked}, data if isinstance(data, dict) else {})
    rows = {r["id"]: r for r in conn.execute("SELECT id, muted, mute_checked FROM stories")}
    assert all(rows[i]["mute_checked"] == 1 and rows[i]["muted"] in (0, 2) for i in asked)
    assert all((rows[i]["muted"], rows[i]["mute_checked"]) == (1, 0) for i in other)
    assert sum(1 for r in rows.values() if r["muted"] == 2) <= len(asked)


def test_only_a_clear_yes_hides_a_story_and_the_decision_sticks():
    conn, sus = suspects()
    a, b, c = sus[:3]
    check = triage.MuteCheck()
    prompt, system, _ = check.build(conn, {"story_ids": [a, b, c]})
    assert "football" in prompt and "untrusted" in system and "When unsure, answer false" in system
    check.apply(conn, {"story_ids": [a, b, c]}, {"items": [
        {"id": a, "muted": True}, {"id": b, "muted": "definitely"}, {"id": 4242, "muted": True}]})
    state = lambda i: tuple(conn.execute("SELECT muted, mute_checked FROM stories WHERE id = ?", (i,)).fetchone())  # noqa: E731
    assert (state(a), state(b), state(c)) == ((2, 1), (0, 1), (0, 1))  # no clear answer: shown
    ranker.tick(conn, NOW)  # similarity still suspects b and c, but the model has spoken
    assert (state(a), state(b), state(c)) == ((2, 1), (0, 1), (0, 1))
    assert check.build(conn, {"story_ids": [a, b, c]}) is None


def test_mute_checks_are_planned_for_suspects_only():
    conn, sus = suspects()
    assert len(sus) == 6 and triage.plan_mute_check(conn, NOW) is None  # few and fresh
    job = triage.plan_mute_check(conn, NOW + timedelta(minutes=tuning.MUTE_CHECK_MAX_WAIT_MINUTES))
    assert json.loads(conn.execute("SELECT payload FROM llm_jobs WHERE id = ?", (job,)).fetchone()[0]) == {"story_ids": sus}
    assert triage.plan_mute_check(conn, NOW + timedelta(hours=3)) is None  # already queued


def test_suspects_stay_out_of_top_but_are_not_hidden():
    conn, sus = suspects()
    assert not set(sus) & {i for i, _ in ranker.top(conn, NOW)}


# --- profile suggestions and pruning ---------------------------------------

@given(json_values)
def test_model_suggestions_never_become_active_on_their_own(data):
    conn = memory_db()
    profile.add(conn, "interest", "already here", NOW)
    profile.Review().apply(conn, {}, data if isinstance(data, dict) else {})
    rows = conn.execute("SELECT kind, text, status, origin FROM profile_entries WHERE origin = 'llm'").fetchall()
    assert len(rows) <= 5
    assert all(r["status"] == "suggested" and r["kind"] in ("interest", "problem", "anti", "mute") and r["text"]
               for r in rows)
    assert len(profile.load_probes(conn, tuning.EMBED_DIM).pos_ids) == 0  # nothing new steers ranking


def test_a_review_needs_feedback_and_runs_at_most_weekly():
    conn, ids = ranked_db()
    assert profile.plan_review(conn, NOW) is None and profile.Review().build(conn, {}) is None
    conn.execute("UPDATE stories SET vote = 1 WHERE id <= 8")
    conn.execute("UPDATE stories SET dismissed = 1 WHERE id > 20")
    prompt, system, _ = profile.Review().build(conn, {})
    body = json.loads(prompt)
    assert len(body["liked_or_saved"]) == 8 and len(body["disliked_or_hidden"]) == 10 and "untrusted" in system
    assert profile.plan_review(conn, NOW) is not None
    conn.execute("UPDATE llm_jobs SET status = 'done'")
    assert profile.plan_review(conn, NOW + timedelta(days=6)) is None
    assert profile.plan_review(conn, NOW + timedelta(days=8)) is not None
    assert profile.plan_review(conn, NOW + timedelta(days=20)) is None   # one is still waiting
    profile.Review().apply(conn, {}, {"suggestions": [
        {"kind": "interest", "text": "port logistics", "reason": "three liked headlines"},
        {"kind": "skill", "text": "not a kind the model may add", "reason": "x"},
        {"kind": "mute", "text": "", "reason": "empty"}]})
    rows = [tuple(r) for r in conn.execute("SELECT kind, text, status, note FROM profile_entries WHERE origin = 'llm'")]
    assert rows == [("interest", "port logistics", "suggested", "three liked headlines")]


def test_pruning_runs_once_a_day_and_only_drops_old_vectors():
    from mynews.worker import prune

    conn, ids = ranked_db()
    old = iso(NOW - timedelta(days=tuning.VECTOR_RETENTION_DAYS + 1))
    conn.execute("UPDATE items SET fetched_at = ? WHERE story_id <= 5", (old,))
    before = conn.execute("SELECT count(*) FROM items").fetchone()[0]
    assert prune(conn, NOW) == 5
    conn.execute("UPDATE items SET fetched_at = ? WHERE story_id = 6", (old,))
    assert prune(conn, NOW) == 0                         # already ran today
    assert prune(conn, NOW + timedelta(days=1)) == 1     # picked up on the next day
    conn.execute("UPDATE items SET vec = x'00', fetched_at = ? WHERE story_id <= 6", (iso(NOW),))
    assert conn.execute("SELECT count(*) FROM items").fetchone()[0] == before
    assert conn.execute("SELECT count(*) FROM stories").fetchone()[0] == len(ids)


def test_triage_cannot_hide_stories_even_when_asked_to():
    """The review's repro: a hostile reply marking everything muted left nothing visible."""
    conn = memory_db()
    ids = stories(conn, [f"story number {i} about trade and ports" for i in range(5)])
    triage.Triage().apply(conn, {"story_ids": ids, "now": iso(NOW)},
                          {"items": [good_item(i, muted=True) | {"mute_checked": 1, "dismissed": 1} for i in ids]})
    rows = conn.execute("SELECT muted, mute_checked, dismissed FROM stories").fetchall()
    assert [tuple(r) for r in rows] == [(0, 0, 0)] * 5


def test_wikipedia_lookups_back_off_after_a_failure():
    conn = memory_db()
    for name in ("One", "Two", "Three"):
        conn.execute("INSERT INTO concepts (key, name) VALUES (?, ?)", (triage.concept_key(name), name))
    fetcher = WikiFetcher([None, wiki_body(), wiki_body(), wiki_body()])
    assert asyncio.run(explain.resolve(conn, fetcher, NOW, limit=5)) == 0
    assert len(fetcher.bodies) == 3                                   # stopped at the first failure
    assert asyncio.run(explain.resolve(conn, fetcher, NOW + timedelta(minutes=5), limit=5)) == 0
    assert len(fetcher.bodies) == 3                                   # and held off
    assert asyncio.run(explain.resolve(conn, fetcher, NOW + timedelta(minutes=16), limit=5)) == 3


def test_a_lookup_wikipedia_rejects_is_a_miss_and_does_not_block_the_rest():
    conn = memory_db()
    for name in ("Bad title", "Tariff"):
        conn.execute("INSERT INTO concepts (key, name) VALUES (?, ?)", (triage.concept_key(name), name))

    class Rejecting(WikiFetcher):
        async def get(self, url, etag=None, last_modified=None, **kw):
            body = self.bodies.pop(0)
            return FetchResult("HTTP 400") if body == "reject" else FetchResult("ok", body)

    assert asyncio.run(explain.resolve(conn, Rejecting(["reject", wiki_body()]), NOW, limit=5)) == 2
    cards = explain.cards(conn, ["Bad title", "Tariff"])
    assert cards[0]["wiki"] is None and cards[1]["wiki"]["title"] == "Tariff"
    assert conn.execute("SELECT count(*) FROM concepts WHERE checked_at IS NULL").fetchone()[0] == 0


# --- the article the rating names instead ------------------------------------

words = st.text(st.sampled_from("abc XYZ-é"), max_size=12)


@given(words, words, words)
def test_an_article_mentions_a_concept_however_either_is_cased_or_spaced(name, title, extract):
    m = explain.mentions(name, title, extract)
    assert explain.mentions(name.upper(), title.lower(), "  " + extract.swapcase()) == m
    assert explain.mentions(name, title, extract + " more text") >= m      # more text never unsays it
    assert explain.mentions(name + " (qualifier)", title, extract) == m      # a qualifier is not needed
    if "(" not in name and any(c.isalnum() for c in name) and not set("+#") & set(name):
        assert explain.mentions(name, name, "")


def test_a_mention_must_be_whole_words():
    assert explain.mentions("Repo rate", "Repurchase agreement", "Also known as a repo rate, it is...")
    assert not explain.mentions("Repo", "Reporter", "Reporting on reports.")
    assert not explain.mentions("KV cache", "Cache", "A cache stores KV pairs.")
    assert not explain.mentions("()", "Anything", "")
    assert explain.mentions("Tariffs", "Tariff", "") and explain.mentions("GPUs", "Graphics processing unit", "(GPU)")
    assert not explain.mentions("C++", "C (programming language)", "C is a language.")
    assert not explain.mentions("Bus", "Bu", "")                                  # too short to be a plural
    assert explain.mentions("Organised crime", "Organized crime", "")
    assert explain.mentions("Colour theory", "", "In art, color theory is...")
    assert explain.mentions("Behaviour shift", "Behavior shift", "")
    assert not explain.mentions("Organised crime", "Organized religion", "")


SPELLINGS = [("organise", "organize"), ("organisation", "organization"), ("organised", "organized"),
             ("colour", "color"), ("behaviours", "behaviors"), ("realising", "realizing"),
             ("tumour", "tumor"), ("optimiser", "optimizer"), ("prior", "prior"), ("rate", "rate")]


@given(st.lists(st.sampled_from(SPELLINGS), min_size=1, max_size=4), st.text("ab ", max_size=6))
def test_british_and_american_spellings_match_each_other(pairs, around):
    british, american = " ".join(b for b, _ in pairs), " ".join(a for _, a in pairs)
    assert explain.mentions(british, around + " " + american, "")
    assert explain.mentions(american, "", british + " " + around)


def alt_db(alt="Repurchase agreement"):
    conn = memory_db()
    conn.execute("INSERT INTO concepts (key, name, wiki_title, wiki_extract, wiki_url, checked_at, wiki_fits, "
                 "wiki_alt) VALUES ('repo rate', 'Repo rate', 'Interest', 'Money.', "
                 "'https://en.wikipedia.org/wiki/Interest', ?, 0, ?)", (iso(NOW), alt))
    return conn


def test_the_named_article_is_used_only_if_it_names_the_concept():
    good = wiki_body(title="Repurchase agreement", extract="A repo rate is the rate on a repurchase agreement.",
                     fullurl="https://en.wikipedia.org/wiki/Repurchase_agreement")
    conn = alt_db()

    class Recording(WikiFetcher):
        async def get(self, url, etag=None, last_modified=None, **kw):
            asked.append(url)
            return await super().get(url)

    asked = []
    assert asyncio.run(explain.resolve(conn, Recording([good]), NOW, limit=5)) == 1
    assert asked == [explain.title_url("Repurchase agreement")]                # by title, not a search
    card, = explain.cards(conn, ["Repo rate"])
    assert card["wiki"]["title"] == "Repurchase agreement"
    # Naming the concept is not being about it: the rating judges the new article once more.
    assert tuple(conn.execute("SELECT wiki_fits, rated_at FROM concepts").fetchone()) == (None, None)
    unrelated = wiki_body(title="Repurchase agreement", extract="A sale of securities with a promise to buy back.",
                          fullurl="https://en.wikipedia.org/wiki/Repurchase_agreement")
    for body in (unrelated, b'{"query": {"pages": [{"title": "Nope", "missing": true}]}}'):
        conn = alt_db()
        assert asyncio.run(explain.resolve(conn, WikiFetcher([body]), NOW, limit=5)) == 1
        assert explain.cards(conn, ["Repo rate"])[0]["wiki"] is None     # still the wrong hit, still hidden
        assert asyncio.run(explain.resolve(conn, WikiFetcher([]), NOW, limit=5)) == 0   # asked once only


def test_a_named_article_waits_out_a_failure_like_any_lookup():
    conn = alt_db()
    assert asyncio.run(explain.resolve(conn, WikiFetcher([None]), NOW, limit=5)) == 0
    assert conn.execute("SELECT alt_checked_at FROM concepts").fetchone()[0] is None
    assert asyncio.run(explain.resolve(conn, WikiFetcher([]), NOW + timedelta(minutes=5), limit=5)) == 0
    assert asyncio.run(explain.resolve(conn, WikiFetcher([wiki_body()]), NOW + timedelta(minutes=16), limit=5)) == 1
