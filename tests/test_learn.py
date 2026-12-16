"""The daily brief and the Learn page: themes rest on real stories; counts are just counts."""
import json
from datetime import timedelta

import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from mynews import brain, learn, profile, rank, tuning
from mynews.cluster import pack
from mynews.timeutil import iso
from mynews.triage import concept_key

from .conftest import NOW, FakeEmbedder, add_source, memory_db

junk = st.recursive(
    st.none() | st.booleans() | st.integers(-3, 60) | st.text(max_size=16),
    lambda inner: st.lists(inner, max_size=4) | st.dictionaries(
        st.sampled_from(["headline", "themes", "watch", "title", "what_happened", "why_it_matters", "story_ids"]),
        inner, max_size=5), max_leaves=20)


def world(n=30, vec=False):
    """n triaged stories, one an hour going back, each with a signal and two concepts."""
    conn = memory_db()
    add_source(conn)
    emb = FakeEmbedder()
    for i in range(1, n + 1):
        ts = iso(NOW - timedelta(hours=i))
        signal = ["cost_collapse", "new_capability", "crisis_need"][i % 3]
        concepts = ["Tariff", "tariff"] if i % 2 else ["Flow matching"]
        title = f"Story {i} about ports and tariffs" if i % 2 else f"Story {i} about model training"
        conn.execute(
            "INSERT INTO stories (id, title, lane, sort_ts, first_seen_at, last_item_at, n_items, n_domains, "
            "triaged_at, significance, brief, why, signals, concepts, vec_sum, n_vec) "
            "VALUES (?, ?, 'world', ?, ?, ?, 1, 1, ?, ?, ?, ?, ?, ?, ?, ?)",
            (i, title, ts, ts, ts, ts, i % 7, f"Brief {i}.", f"Why {i}.", json.dumps([signal]),
             json.dumps(concepts), emb.embed([title])[0].tobytes() if vec else None, 1 if vec else 0))
    conn.execute("INSERT INTO concepts (key, name, wiki_title, wiki_extract, wiki_url, checked_at) "
                 "VALUES ('tariff', 'Tariff', 'Tariff', 'A tax on imports.', 'https://en.wikipedia.org/wiki/Tariff', ?)",
                 (iso(NOW),))
    conn.commit()
    return conn


def theme(**kw):
    return {"title": "Ports reopen", "what_happened": "Several ports reopened.", "why_it_matters": "Backlogs clear.",
            "story_ids": [1, 2]} | kw


def write(conn, data):
    h = learn.Brief()
    payload = {"now": iso(NOW)}
    assert h.build(conn, payload) is not None
    h.apply(conn, payload, data)
    conn.commit()
    return learn.latest_brief(conn)


brief_like = st.fixed_dictionaries({
    "headline": st.one_of(st.text(max_size=400), junk),
    "themes": st.one_of(st.lists(st.one_of(junk, st.fixed_dictionaries({
        "title": st.one_of(st.text("abc def", min_size=1, max_size=30), st.just(""), junk),
        "what_happened": st.one_of(st.text("ghi jkl", min_size=1, max_size=900), junk),
        "why_it_matters": junk,
        "story_ids": st.one_of(st.lists(st.one_of(st.integers(-2, 60), st.booleans(), st.text(max_size=2), junk),
                                        max_size=12), junk)})), max_size=14), junk),
    "watch": junk})


@given(st.one_of(brief_like, junk))
def test_no_model_output_can_break_the_brief_or_cite_a_story_it_was_not_shown(data):
    conn = world(n=60)
    brief = write(conn, data if isinstance(data, dict) else {})
    if brief is None:
        return
    shown = set(range(1, 31))      # only the last 30 hours are sent
    assert 1 <= len(brief["themes"]) <= tuning.BRIEF_THEMES and len(brief["headline"]) <= 240
    assert len(brief["watch"]) <= 4 and brief["day"] == iso(NOW)[:10]
    for t in brief["themes"]:
        assert t["title"] and t["what_happened"] and len(t["what_happened"]) <= 600
        assert t["stories"] and {s["id"] for s in t["stories"]} <= shown


def test_the_brief_fuzz_reaches_the_storing_path():
    from hypothesis import find
    assert find(brief_like, lambda d: write(world(), d) is not None)


def test_a_theme_must_rest_on_stories_that_were_shown_and_follows_them_through_a_merge():
    from mynews import merge
    conn = world()
    brief = write(conn, {"headline": "A day of ports.", "watch": ["the vote on Friday", 7, ""], "themes": [
        theme(), theme(title="Invented", story_ids=[98, 99]), theme(title="No stories", story_ids=[]),
        theme(title="", story_ids=[3]), theme(title="Mixed", story_ids=[5, 999, "x", 5, 6])]})
    assert [t["title"] for t in brief["themes"]] == ["Ports reopen", "Mixed"]
    assert [s["id"] for s in brief["themes"][1]["stories"]] == [5, 6] and brief["watch"] == ["the vote on Friday"]
    merge.merge_stories(conn, 5, 6)
    conn.commit()
    assert [s["id"] for s in learn.latest_brief(conn)["themes"][1]["stories"]] == [5]


def test_one_brief_a_day_once_there_is_enough_to_say():
    assert learn.plan_brief(world(n=tuning.BRIEF_MIN_STORIES - 1), NOW) is None
    conn = world()
    early = NOW.replace(hour=tuning.BRIEF_AFTER_HOUR_UTC - 1)
    assert learn.plan_brief(conn, early) is None                               # the night's news is not in yet
    job = learn.plan_brief(conn, NOW)
    assert job and learn.plan_brief(conn, NOW) is None                         # one is waiting

    def caller(prompt, system, schema, model, *extra):
        assert model == tuning.LLM_STRONG and "untrusted" in system and extra == ()
        sent = json.loads(prompt)["stories"]
        assert len(sent) <= tuning.BRIEF_STORIES and sent[0]["summary"]
        return brain.BrainResult({"headline": "H", "themes": [theme(story_ids=[sent[0]["id"]])], "watch": []})

    assert brain.run_next(conn, {"brief": learn.Brief()}, NOW, caller) == "done"
    assert learn.latest_brief(conn)["headline"] == "H"
    assert learn.latest_brief(memory_db()) is None


def test_a_brief_that_came_back_empty_is_not_asked_for_again_that_day():
    conn = world()
    assert learn.plan_brief(conn, NOW)
    empty = lambda *a: brain.BrainResult({"headline": "Nothing.", "themes": [], "watch": []})  # noqa: E731
    assert brain.run_next(conn, {"brief": learn.Brief()}, NOW, empty) == "done"
    assert learn.latest_brief(conn) is None
    later = NOW + timedelta(hours=4)             # past the gap, and still enough fresh stories
    assert len(learn._recent_triaged(conn, later, 30, 99)) >= tuning.BRIEF_MIN_STORIES
    assert learn.plan_brief(conn, later) is None


def test_a_brief_that_waited_out_a_pause_is_about_the_day_it_runs_and_is_the_only_one_that_day():
    conn = world()
    assert learn.plan_brief(conn, NOW)
    late = NOW + timedelta(days=3)
    conn.execute("UPDATE stories SET last_item_at = ?", (iso(late - timedelta(hours=1)),))
    seen = {}

    def caller(prompt, *a):
        seen["ids"] = [s["id"] for s in json.loads(prompt)["stories"]]
        return brain.BrainResult({"headline": "Late.", "themes": [theme(story_ids=seen["ids"][:2])], "watch": []})

    assert brain.run_next(conn, {"brief": learn.Brief()}, late, caller) == "done"
    brief = learn.latest_brief(conn)
    assert brief["day"] == iso(late)[:10] and brief["created_at"] == iso(late)
    assert learn.plan_brief(conn, late + timedelta(hours=4)) is None           # that day already has its brief
    # ... and a job that finds its day already written makes no call at all
    brain.enqueue(conn, "brief", {"now": iso(late)}, tuning.LLM_STRONG, priority=50, now=late)
    assert brain.run_next(conn, {"brief": learn.Brief()}, late, caller) == "skipped"


def test_the_newest_brief_is_the_one_shown_and_a_missing_headline_falls_back_to_the_first_theme():
    conn = world()
    for day in ("2026-12-13", "2026-12-14", "2026-12-12"):
        conn.execute("INSERT INTO briefs (day, created_at, data) VALUES (?, ?, ?)",
                     (day, day + "T10:00:00Z", json.dumps({"headline": day, "themes": [], "watch": []})))
    assert learn.latest_brief(conn)["headline"] == "2026-12-14"
    assert write(conn, {"headline": 7, "themes": [theme()]})["headline"] == "Ports reopen"


def week(conn):
    got = learn.concepts(conn, NOW)
    return got["learn"] + got["familiar"]


def test_a_concept_counts_once_per_story_and_carries_its_explanation():
    out = week(world())
    by = {c["name"].lower(): c for c in out}
    # 15 stories name the tariff twice, in two spellings; 15 others name flow matching
    assert by["tariff"]["count"] == 15 and by["flow matching"]["count"] == 15
    for c in out:
        ids = [s["id"] for s in c["stories"]]
        assert len(ids) == len(set(ids)) == min(c["count"], 6)
    assert by["tariff"]["wiki"]["extract"] == "A tax on imports." and by["flow matching"]["wiki"] is None
    assert by["flow matching"]["video_url"].endswith("Flow+matching+explained")
    counts = [c["count"] for c in out]
    assert counts == sorted(counts, reverse=True)


@given(st.integers(0, 40), st.integers(1, 9))
def test_every_story_counted_in_a_trend_has_a_day(n, step):
    """Stories spread over up to fifteen days, some refreshed long after they were first seen:
    a signal's total is exactly its daily bars, and nothing outside the week is counted."""
    conn = world(n=n)
    for i in range(1, n + 1):
        conn.execute("UPDATE stories SET first_seen_at = ? WHERE id = ?", (iso(NOW - timedelta(hours=i * step)), i))
    t = learn.trends(conn, NOW)
    assert len(t["days"]) == tuning.LEARN_DAYS and t["days"] == sorted(t["days"]) and t["days"][-1] == iso(NOW)[:10]
    in_week = sum(1 for i in range(1, n + 1) if iso(NOW - timedelta(hours=i * step))[:10] in t["days"])
    assert sum(s["total"] for s in t["signals"]) == in_week          # one signal per story in this world
    for s in t["signals"]:
        assert sum(s["by_day"]) == s["total"] and len(s["by_day"]) == tuning.LEARN_DAYS
    totals = [s["total"] for s in t["signals"]]
    assert totals == sorted(totals, reverse=True)


def test_the_trend_property_reaches_stories_outside_the_week():
    conn = world(n=40)
    for i in range(1, 41):
        conn.execute("UPDATE stories SET first_seen_at = ? WHERE id = ?", (iso(NOW - timedelta(hours=i * 9)), i))
    t = learn.trends(conn, NOW)
    assert 0 < sum(s["total"] for s in t["signals"]) < 40


def test_old_and_hidden_stories_drop_out_of_the_learn_page():
    conn = world()
    conn.execute("UPDATE stories SET muted = 2 WHERE id % 3 = 0")
    conn.execute("UPDATE stories SET dismissed = 1 WHERE id % 3 = 1")
    shown = 10                                                        # ids 2, 5, ..., 29
    assert sum(s["total"] for s in learn.trends(conn, NOW)["signals"]) == shown
    assert sum(c["count"] for c in week(conn)) == shown
    old = iso(NOW - timedelta(days=tuning.LEARN_DAYS + 1))
    conn.execute("UPDATE stories SET last_item_at = ?, first_seen_at = ?", (old, old))
    assert week(conn) == [] and sum(s["total"] for s in learn.trends(conn, NOW)["signals"]) == 0


def toward(axis: int, cos: float, rng) -> np.ndarray:
    """A unit vector with exactly this cosine to the given axis, and noise everywhere else."""
    noise = rng.normal(size=tuning.EMBED_DIM)
    noise[axis] = 0
    v = np.sqrt(1 - cos * cos) * noise / np.linalg.norm(noise)
    v[axis] = cos
    return v


def problem_world(cosines: dict[int, float]):
    """Thirty stories; `cosines` says how close some are to problem 0 (axis 0). Problem 1
    (axis 1) is about nothing in the news."""
    conn, rng = world(), np.random.default_rng(7)
    vecs = {i: toward(0, cosines.get(i, 0.70), rng) for i in range(1, 31)}
    for i, v in vecs.items():
        conn.execute("UPDATE stories SET vec_sum = ?, n_vec = 1 WHERE id = ?", (pack(v), i))
    for axis, text in enumerate(("ports and tariffs", "underwater basket weaving")):
        pid = profile.add(conn, "problem", text, NOW)
        conn.execute("UPDATE profile_entries SET vec = ? WHERE id = ?",
                     (pack(np.eye(tuning.EMBED_DIM)[axis] * 3.0), pid))     # not unit length: must not matter
    profile.add(conn, "interest", "not a problem", NOW)
    conn.commit()
    return conn, np.stack([vecs[i] for i in range(1, 31)])


def test_an_open_problem_shows_only_stories_that_are_really_about_it():
    assert learn.problem_matches(world(), NOW) == []                           # no problems yet
    close = {1: 0.95, 2: 0.84, 3: tuning.PROBLEM_MATCH_COS - 0.02}
    conn, vecs = problem_world(close)
    ports, baskets = learn.problem_matches(conn, NOW)
    assert ports["problem"] == "ports and tariffs"
    assert [(s["id"], s["strong"]) for s in ports["stories"]] == [(1, True), (2, False)]
    assert [s["similarity"] for s in ports["stories"]] == [0.95, 0.84] and ports["stories"][0]["title"]
    # The floor is what keeps story 3 and the basket weaving out: both stand far enough
    # above the average to pass on z-score alone.
    assert rank.zscores((vecs @ np.eye(tuning.EMBED_DIM)[0])[:, None])[2, 0] >= tuning.PROBLEM_MATCH_Z
    assert rank.zscores((vecs @ np.eye(tuning.EMBED_DIM)[1])[:, None])[:, 0].max() >= tuning.PROBLEM_MATCH_Z
    assert baskets["stories"] == []


def test_a_broad_problem_stays_short_and_hidden_stories_never_match():
    conn, _ = problem_world({i: 0.9 + i / 1000 for i in range(1, 7)})          # six good matches
    assert [s["id"] for s in learn.problem_matches(conn, NOW)[0]["stories"]] == [6, 5, 4, 3, 2]
    conn.execute("UPDATE stories SET muted = 2 WHERE id = 6")
    conn.execute("UPDATE stories SET dismissed = 1 WHERE id = 5")
    conn.execute("UPDATE stories SET merged_into = 1 WHERE id = 4")
    assert [s["id"] for s in learn.problem_matches(conn, NOW)[0]["stories"]] == [3, 2, 1]
    conn, _ = problem_world({i: 0.9 for i in range(1, 31)})                    # every story equally close
    assert learn.problem_matches(conn, NOW)[0]["stories"] == []                # none stands out: say nothing


# --- the concepts to learn, the learned shelf, and the rating ----------------------------

def concept_world(spec):
    """One story per (name, level, learned) in `spec`, story i naming concept i (i + 1 times
    for the first, so counts differ), each concept registered with its level and wiki."""
    conn = memory_db()
    add_source(conn)
    sid = 0
    for i, (name, level, done) in enumerate(spec):
        for _ in range(1 + (i % 3)):
            sid += 1
            ts = iso(NOW - timedelta(hours=sid))
            conn.execute(
                "INSERT INTO stories (id, title, lane, sort_ts, first_seen_at, last_item_at, n_items, n_domains, "
                "triaged_at, significance, concepts) VALUES (?, ?, 'ai', ?, ?, ?, 1, 1, ?, 3, ?)",
                (sid, f"Story {sid}", ts, ts, ts, ts, json.dumps([name])))
        conn.execute("INSERT INTO concepts (key, name, level, wiki_title, wiki_extract, wiki_url, checked_at, "
                     "learned_at) VALUES (?, ?, ?, ?, 'About it.', ?, ?, ?)",
                     (name.lower(), name, level, name, f"https://en.wikipedia.org/wiki/{i}", iso(NOW),
                      iso(NOW) if done else None))
    conn.commit()
    return conn


@given(st.lists(st.tuples(st.sampled_from([None, 1, 2, 3]), st.integers(1, 50), st.text("abc", min_size=1, max_size=3)),
                max_size=20, unique_by=lambda t: t[2]))
def test_harder_concepts_come_first_then_the_more_mentioned(entries):
    out = sorted(entries, key=lambda e: learn.order_key(*e))
    for (l1, c1, _), (l2, c2, _) in zip(out, out[1:]):
        h1, h2 = l1 or learn.UNRATED, l2 or learn.UNRATED
        assert h1 > h2 or (h1 == h2 and c1 >= c2)


@given(st.lists(st.tuples(st.sampled_from([None, 1, 2, 3]), st.booleans()), min_size=1, max_size=12))
def test_every_concept_of_the_week_is_in_exactly_one_place(spec):
    conn = concept_world([(f"Concept {i}", level, done) for i, (level, done) in enumerate(spec)])
    got, shelf = learn.concepts(conn, NOW), learn.learned(conn)
    to_learn, familiar, kept = ({c["key"] for c in got["learn"]}, {c["key"] for c in got["familiar"]},
                              {c["key"] for c in shelf})
    assert len(to_learn) + len(familiar) + len(kept) == len(spec)          # nothing twice, nothing lost
    assert to_learn | familiar | kept == {f"concept {i}" for i in range(len(spec))}
    assert kept == {f"concept {i}" for i, (_, done) in enumerate(spec) if done}
    assert all(c["level"] in (1, 2) for c in got["familiar"]) and all(c["level"] in (3, None) for c in got["learn"])
    for part in (got["learn"], got["familiar"]):
        assert part == sorted(part, key=lambda c: learn.order_key(c["level"], c["count"], c["key"]))


def test_marking_a_concept_learned_moves_it_to_the_shelf_and_back():
    conn = world()
    assert learn.set_learned(conn, "  TARIFF ", True, NOW)
    keys = {c["key"] for c in week(conn)}
    shelf = learn.learned(conn)
    assert "tariff" not in keys and "flow matching" in keys
    assert [c["key"] for c in shelf] == ["tariff"] and shelf[0]["learned_at"] == iso(NOW)
    assert shelf[0]["wiki"]["extract"] == "A tax on imports."
    assert learn.set_learned(conn, "Tariff", False, NOW)
    assert learn.learned(conn) == [] and "tariff" in {c["key"] for c in week(conn)}
    assert not learn.set_learned(conn, "never named by any story", True, NOW)


def test_a_wikipedia_hit_about_something_else_is_never_shown_as_the_explanation():
    from mynews import explain
    conn = world()
    conn.execute("UPDATE concepts SET wiki_fits = 0 WHERE key = 'tariff'")
    assert next(c for c in week(conn) if c["key"] == "tariff")["wiki"] is None
    assert explain.cards(conn, ["Tariff"])[0]["wiki"] is None
    learn.set_learned(conn, "Tariff", True, NOW)
    assert learn.learned(conn)[0]["wiki"] is None
    conn.execute("UPDATE concepts SET wiki_fits = 1 WHERE key = 'tariff'")
    assert explain.cards(conn, ["Tariff"])[0]["wiki"]["title"] == "Tariff"


def rate_world():
    """Concepts 1-5: 1 an exact Wikipedia match, 2 and 3 other hits, 4 not asked, 5 no article."""
    conn = memory_db()
    for name, wiki in (("Tariff", "Tariff"), ("Pull request", "Distributed version control"),
                       ("Repo rate", "Repurchase agreement"), ("Inflation", "Inflation"), ("Flow matching", None)):
        conn.execute("INSERT INTO concepts (key, name, wiki_title, wiki_extract, wiki_url, checked_at) "
                     "VALUES (?, ?, ?, ?, ?, ?)", (name.lower(), name, wiki, wiki and "Text.",
                                                   wiki and f"https://en.wikipedia.org/wiki/{wiki}", iso(NOW)))
    conn.commit()
    return conn


RATE_ASKED = [1, 2, 3, 5]
rate_junk = st.recursive(
    st.none() | st.booleans() | st.integers(-3, 8) | st.text(max_size=12),
    lambda inner: st.lists(inner, max_size=4) | st.dictionaries(
        st.sampled_from(["items", "id", "level", "wiki_fits"]), inner, max_size=4), max_leaves=20)
rate_like = st.fixed_dictionaries({"items": st.one_of(st.lists(st.one_of(rate_junk, st.fixed_dictionaries({
    "id": st.one_of(st.integers(-1, 7), st.booleans(), st.floats(), rate_junk),
    "level": st.one_of(st.sampled_from(["common", "insider", "specialist", "expert", "", "Specialist"]), rate_junk),
    "wiki_fits": st.one_of(st.booleans(), rate_junk),
    "better_article": st.one_of(st.sampled_from(["Repurchase agreement", "Tariff", "tariff", "", "Git", "A|B"]),
                                rate_junk)})),
    max_size=12), rate_junk)})


def rate(conn, data):
    learn.Rate().apply(conn, {"ids": RATE_ASKED, "now": iso(NOW)}, data if isinstance(data, dict) else {})
    return {r["id"]: r for r in conn.execute("SELECT rowid AS id, * FROM concepts")}


@given(st.one_of(rate_like, rate_junk))
def test_no_model_output_can_break_the_rating_or_rate_a_term_it_was_not_shown(data):
    rows = rate(rate_world(), data)
    assert rows[4]["rated_at"] is None and rows[4]["level"] is None and rows[4]["wiki_fits"] is None
    for cid in RATE_ASKED:   # every term shown is marked, so none is asked about forever
        assert rows[cid]["rated_at"] == iso(NOW) and rows[cid]["level"] in (None, 1, 2, 3)
        assert rows[cid]["wiki_fits"] in (None, 0, 1)
    assert rows[1]["wiki_fits"] != 0        # an article titled with the concept's own name stays
    assert rows[5]["wiki_fits"] is None     # no article, nothing to fit
    assert rows[1]["wiki_alt"] is None and rows[4]["wiki_alt"] is None   # its own article fits; not asked
    for cid in RATE_ASKED:   # never the article it already has
        alt = rows[cid]["wiki_alt"]
        assert alt is None or (concept_key(alt) != concept_key(rows[cid]["wiki_title"] or "") and "|" not in alt)


def test_the_rating_fuzz_reaches_the_storing_path():
    from hypothesis import find
    assert find(rate_like, lambda d: rate(rate_world(), d)[2]["level"] is not None)


def test_the_rating_stores_levels_and_drops_a_hit_about_something_else():
    rows = rate(rate_world(), {"items": [
        {"id": 1, "level": "common", "wiki_fits": False},          # wrong: the title is the concept's own
        {"id": 2, "level": "insider", "wiki_fits": False},
        {"id": 2, "level": "common", "wiki_fits": True},           # a second answer is ignored
        {"id": 3, "level": "specialist", "wiki_fits": True},
        {"id": 4, "level": "common", "wiki_fits": True},           # not asked
        {"id": 5, "level": "expert", "wiki_fits": True}]})         # not a level
    assert [(rows[i]["level"], rows[i]["wiki_fits"]) for i in (1, 2, 3, 4, 5)] == \
        [(1, 1), (2, 0), (3, 1), (None, None), (None, None)]
    assert learn.Rate().build(rate_world(), {"ids": []}) is None


def test_rating_is_planned_for_the_weeks_unrated_concepts_most_mentioned_first():
    spec = [(f"Concept {i}", None, i == 0) for i in range(tuning.CONCEPT_RATE_MIN_PENDING + 3)]
    conn = concept_world(spec)
    conn.execute("INSERT INTO concepts (key, name, checked_at) VALUES ('old', 'Old', ?)", (iso(NOW),))  # in no story
    conn.execute("UPDATE concepts SET checked_at = NULL WHERE key = 'concept 1'")       # Wikipedia not asked yet
    conn.execute("UPDATE concepts SET rated_at = ? WHERE key = 'concept 2'", (iso(NOW),))
    job = learn.plan_rating(conn, NOW)
    payload = json.loads(conn.execute("SELECT payload FROM llm_jobs WHERE id = ?", (job,)).fetchone()[0])
    names = [conn.execute("SELECT key FROM concepts WHERE rowid = ?", (i,)).fetchone()[0] for i in payload["ids"]]
    # not unchecked (1), rated (2) or in no story ("old"); the learned one (0) is, for its shelf card
    assert set(names) == {"concept 0"} | {f"concept {i}" for i in range(3, len(spec))}
    counts = [1 + (int(n.split()[1]) % 3) for n in names]
    assert counts == sorted(counts, reverse=True)
    assert learn.plan_rating(conn, NOW) is None                          # one at a time


def test_a_few_new_concepts_wait_for_company_unless_they_have_waited_long():
    conn = concept_world([(f"Concept {i}", None, False) for i in range(3)])
    assert learn.plan_rating(conn, NOW) is None
    old = iso(NOW - timedelta(hours=tuning.CONCEPT_RATE_MAX_WAIT_HOURS + 1))
    conn.execute("UPDATE concepts SET checked_at = ? WHERE key = 'concept 0'", (old,))
    assert learn.plan_rating(conn, NOW) is not None


def test_the_lists_stop_at_their_limits_and_keep_the_hardest(monkeypatch):
    monkeypatch.setattr(tuning, "LEARN_CONCEPTS", 3)
    monkeypatch.setattr(tuning, "LEARN_FAMILIAR", 2)
    conn = concept_world([(f"Concept {i}", [None, 1, 2, 3][i % 4], False) for i in range(12)])
    got = learn.concepts(conn, NOW)
    assert [c["level"] for c in got["learn"]] == [3, 3, 3] and len(got["familiar"]) == 2
    assert [c["level"] for c in got["familiar"]] == [2, 2]


def test_a_junk_answer_never_marks_a_differently_titled_hit_either_way():
    rows = rate(rate_world(), {"items": [{"id": 2, "level": "insider", "wiki_fits": "no"},
                                         {"id": 3, "level": "specialist", "wiki_fits": None}]})
    assert (rows[2]["level"], rows[2]["wiki_fits"]) == (2, None) and (rows[3]["level"], rows[3]["wiki_fits"]) == (3, None)


def test_the_rating_is_told_what_the_reader_already_knows():
    conn = rate_world()
    assert "already knows" not in learn.Rate().build(conn, {"ids": [1, 2]})[0]
    learn.set_learned(conn, "Inflation", True, NOW)
    prompt = learn.Rate().build(conn, {"ids": [1, 2]})[0]
    assert '"Inflation"' in prompt.split("Terms:")[0] and "Pull request" in prompt


def test_the_rating_names_another_article_only_where_the_hit_is_wrong_or_missing():
    rows = rate(rate_world(), {"items": [
        {"id": 1, "level": "common", "wiki_fits": False, "better_article": "Customs duty"},     # own title: fits
        {"id": 2, "level": "insider", "wiki_fits": False, "better_article": "Git"},
        {"id": 3, "level": "specialist", "wiki_fits": True, "better_article": "Interest rate"},  # it fits: no lookup
        {"id": 5, "level": "specialist", "wiki_fits": False, "better_article": "  Flow   matching "}]})
    assert [rows[i]["wiki_alt"] for i in (1, 2, 3, 5)] == [None, "Git", None, "Flow matching"]
    conn = rate_world()
    rows = rate(conn, {"items": [{"id": 2, "level": "insider", "wiki_fits": False,
                                  "better_article": "distributed version control"}]})   # the hit it already has
    assert rows[2]["wiki_alt"] is None
    conn = rate_world()
    conn.execute("UPDATE concepts SET alt_checked_at = ? WHERE rowid = 3", (iso(NOW),))   # named one already
    rows = rate(conn, {"items": [{"id": 2, "level": "insider", "wiki_fits": False, "better_article": "Git|Linux"},
                                 {"id": 3, "level": "specialist", "wiki_fits": False, "better_article": "Interest rate"}]})
    assert rows[2]["wiki_alt"] is None and rows[3]["wiki_alt"] is None and rows[3]["wiki_fits"] == 0
