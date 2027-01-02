"""The idea engine: scoring laws, and model output that cannot invent evidence."""
import asyncio
import json
import math
from datetime import timedelta

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from mynews import brain, ideas, merge, novelty, tuning
from mynews.fetch import FetchResult
from mynews.timeutil import iso

from .conftest import NOW, FakeEmbedder, add_source, memory_db

junk = st.recursive(
    st.none() | st.booleans() | st.integers(-3, 60) | st.text(max_size=16),
    lambda inner: st.lists(inner, max_size=4) | st.dictionaries(
        st.sampled_from(["ideas", "drafts", "id", "title", "pitch", "story_ids", "queries", "candidates",
                         "n", "kind", "scores", "score", "evidence", "gates", "why_now", "web_found",
                         "url", "name", "dominant_incumbent", "obviousness", "hits", "items"]),
        inner, max_size=6), max_leaves=20)
kinds = st.lists(st.sampled_from(ideas.KINDS), max_size=30)
score = st.integers(1, 5)


# --- scoring laws ----------------------------------------------------------

@given(kinds, st.booleans(), score, st.integers(0, 12), st.integers(0, 3))
def test_crowdedness_is_a_known_class_and_never_open_when_anything_was_found_or_named(
        ks, dominant, why, searched, named):
    c = ideas.crowdedness(ks, dominant, why, searched, named)
    assert c in ideas.CROWDEDNESS
    if "direct" in ks or named:
        assert c not in ("open", "suspicious-empty")
    if c == "open":
        assert why >= 3 and searched >= 4 and "direct" not in ks and named == 0
    assert (c in ("graveyard", "saturated")) or ks.count("dead") < 3
    if c == "graveyard":
        assert not dominant
    if c == "saturated":
        assert dominant
    if c == "likely-exists":
        assert named > 0 and "direct" not in ks


@given(kinds, st.booleans(), score, st.integers(0, 12))
def test_an_empty_search_is_never_good_news_without_a_why_now(ks, dominant, why, searched):
    ks = [k for k in ks if k not in ("direct", "dead")]
    c = ideas.crowdedness(ks, dominant, why, searched)
    assert c == ("open" if why >= 3 and searched >= 4 else "suspicious-empty")


@given(kinds, st.booleans(), st.integers(3, 5), st.integers(4, 12), st.integers(0, 2),
       st.sampled_from(["direct", "dead", "named"]))
def test_finding_another_attempt_never_makes_an_idea_look_more_open(ks, dominant, why, searched, named, found):
    """Given a real why-now and a search that ran, more prior art can only lower neglectedness."""
    before = ideas.NEGLECTEDNESS[ideas.crowdedness(ks, dominant, why, searched, named)]
    after = ideas.NEGLECTEDNESS[ideas.crowdedness(
        ks + ([found] if found != "named" else []), dominant, why, searched, named + (found == "named"))]
    assert after <= before and set(ideas.CROWDEDNESS) == set(ideas.NEGLECTEDNESS)


scores7 = st.fixed_dictionaries({d: score for d in ideas.DIMENSIONS})


@given(scores7)
def test_fit_is_a_geometric_mean(s):
    f = ideas.fit_score(s)
    assert 1.0 <= f <= 5.0
    assert f <= sum(s.values()) / len(s) + 1e-9          # never above the plain average
    assert min(s.values()) - 1e-9 <= f <= max(s.values()) + 1e-9
    assert math.isclose(f ** len(s), math.prod(s.values()), rel_tol=1e-9)


@given(scores7, st.sampled_from(sorted(ideas.DIMENSIONS)))
def test_fit_rises_with_any_dimension_and_one_fatal_weakness_sinks_it(s, dim):
    if s[dim] < 5:
        assert ideas.fit_score(s | {dim: s[dim] + 1}) > ideas.fit_score(s)
    assert ideas.fit_score({d: 5 for d in ideas.DIMENSIONS} | {dim: 1}) < 4.0
    assert ideas.fit_score({}) == 1.0  # missing scores count as the worst


@given(st.floats(1, 5), st.floats(1, 5), st.integers(0, 100), st.integers(0, 100),
       st.sampled_from(ideas.CROWDEDNESS))
def test_spark_rank_prefers_fit_and_surprise(f1, f2, o1, o2, crowd):
    lo_f, hi_f = sorted((f1, f2))
    lo_o, hi_o = sorted((o1, o2))
    assert ideas.spark_rank(hi_f, o1, crowd) >= ideas.spark_rank(lo_f, o1, crowd)
    assert ideas.spark_rank(f1, lo_o, crowd) >= ideas.spark_rank(f1, hi_o, crowd)
    assert ideas.spark_rank(f1, o1, "open") >= ideas.spark_rank(f1, o1, "likely-exists") \
        >= ideas.spark_rank(f1, o1, "saturated")


REF = dict(cited={1, 2}, n_results=6, urls={"https://www.which.co.uk/letter"},
           profile_lines=["Telegram bots", "Python, FastAPI, SQLite"])


@pytest.mark.parametrize("source,ref,dim,ok", [
    ("story", "1", "why_now", True), ("story", "#2", "impact", True),
    ("result", "5", "severity", True), ("web", "https://www.which.co.uk/letter", "severity", True),
    ("web", "https://www.which.co.uk/letter/", "severity", True),
    ("profile", "Telegram bots", "fit", True), ("profile", "fastapi", "fit", True),
    # ...and everything a careless or gaming reply might try:
    ("story", "689", "why_now", False),                    # not a story this idea cites
    ("story", "1 and 689", "why_now", False), ("story", "", "impact", False),
    ("result", "6", "severity", False),                    # only results 0-5 exist
    ("result", "-1", "severity", False), ("result", "4.5", "severity", False),
    ("web", "https://made-up.example/proof", "severity", False),   # a link nobody found
    ("profile", "Telegram bots", "impact", False),         # the profile is evidence for fit only
    ("profile", "Rust", "fit", False), ("profile", "bot", "fit", False),   # not a line; too short to match
    ("unknown", "story 1", "fit", False), ("made-up", "1", "fit", False), ("", "", "fit", False)])
def test_a_reference_must_be_to_something_that_exists(source, ref, dim, ok):
    assert ideas.reference_ok(source, ref, dim, **REF) is ok


@given(st.sampled_from(ideas.EVIDENCE_SOURCES + ("x", "")), st.text(max_size=40),
       st.sampled_from(sorted(ideas.DIMENSIONS)))
def test_nothing_can_be_referenced_when_nothing_exists(source, ref, dim):
    assert ideas.reference_ok(source, ref, dim, cited=set(), n_results=0, urls=set(), profile_lines=[]) is False


@given(st.integers(0, 4000))
def test_the_two_lenses_of_a_day_are_distinct_and_change_the_next_day(day):
    today, tomorrow = ideas.lenses_for(day), ideas.lenses_for(day + 1)
    assert len(set(today)) == 2 and set(today) <= set(ideas.LENSES) and not set(today) & set(tomorrow)
    assert set(ideas.LENS_STEP) == set(ideas.LENSES)


# --- generation ------------------------------------------------------------

LANES = ["ai", "world", "papers", "ideas"]


def world(n=16, baseline=True):
    """A database with n triaged, signal-carrying stories. Story i is in lane LANES[i % 4]."""
    conn = memory_db()
    add_source(conn)
    for i in range(1, n + 1):
        ts = iso(NOW - timedelta(hours=i))
        conn.execute("INSERT INTO stories (id, title, lane, sort_ts, first_seen_at, last_item_at, n_items, "
                     "n_domains, triaged_at, significance, brief, why, signals) "
                     "VALUES (?, ?, ?, ?, ?, ?, 1, 1, ?, ?, ?, ?, ?)",
                     (i, f"Story {i}", LANES[i % 4], ts, ts, ts, ts, 3 + i % 5, f"Brief {i}.", f"Why {i}.",
                      '["cost_collapse"]'))
    if baseline:   # the day's obvious ideas are already recorded, so generation may run
        vec = FakeEmbedder().embed(["an obvious price tracker for shoppers"])[0]
        conn.execute("INSERT INTO idea_baseline (day, text, vec) VALUES (?, ?, ?)",
                     (iso(NOW)[:10], "an obvious price tracker for shoppers", vec.tobytes()))
    conn.commit()
    return conn


def idea(**kw):
    return {"title": "Dues ledger over SMS", "pitch": "A text-message ledger for small clubs.",
            "problem": "P", "who": "A treasurer", "why_now": "Because of story 1 and 2.", "chain": "A so B so C.",
            "story_ids": [1, 2], "build": "B", "first_slice": "F", "twist": "T", "obviousness": 20,
            "queries": ["club dues sms", "dues tracker"]} | kw


def drafts(*levels):
    levels = levels or (10, 20, 30, 40, 50, 60, 70, 80, 90, 95)
    return [{"title": f"draft {i}", "obviousness": o} for i, o in enumerate(levels)]


def generate(conn, data, lens="collision"):
    h = ideas.Ideate(FakeEmbedder())
    payload = {"lens": lens, "seed": 7, "now": iso(NOW)}
    assert h.build(conn, payload) is not None
    h.apply(conn, payload, data)
    conn.commit()
    return [dict(r) for r in conn.execute("SELECT * FROM ideas ORDER BY id")]


# Mostly-plausible replies with damage mixed in, so the storing path is really exercised.
idea_like = st.fixed_dictionaries({
    "title": st.one_of(st.text("abcdefg hij", min_size=3, max_size=30), st.just(""), st.none()),
    "pitch": st.one_of(st.text("klmnop qrs", min_size=3, max_size=40), st.integers()),
    "story_ids": st.one_of(st.lists(st.one_of(st.integers(-2, 22), st.text(max_size=2), st.booleans()), max_size=5),
                           st.none(), st.just("1,2")),
    "obviousness": st.one_of(st.integers(-20, 140), st.none(), st.text(max_size=3)),
    "queries": st.one_of(st.lists(st.text(max_size=120), max_size=9), st.none()),
    "why_now": st.one_of(st.text(max_size=700), st.none()),
}, optional={"chain": junk, "build": junk, "twist": junk})
# An idea is only stored next to IDEA_MIN_DRAFTS rated drafts, which random lists hardly ever reach.
rated_drafts = st.lists(st.fixed_dictionaries({"obviousness": st.integers(30, 100)}),
                        min_size=tuning.IDEA_MIN_DRAFTS, max_size=16)
gen_reply = st.fixed_dictionaries({
    "drafts": st.one_of(rated_drafts, st.lists(st.fixed_dictionaries({"obviousness": st.one_of(st.integers(-5, 120), st.none())}),
                                 max_size=16), junk),
    "ideas": st.one_of(st.lists(st.one_of(idea_like, junk), max_size=14), junk)})


@given(st.one_of(gen_reply, junk), st.sampled_from(ideas.LENSES))
def test_no_model_output_can_break_generation_or_cite_a_story_it_was_not_shown(data, lens):
    conn = world()
    rows = generate(conn, data if isinstance(data, dict) else {}, lens)
    assert len(rows) <= tuning.IDEAS_PER_CALL
    for r in rows:
        cited = {x[0] for x in conn.execute("SELECT story_id FROM idea_stories WHERE idea_id = ?", (r["id"],))}
        assert cited and cited <= set(range(1, 17)) and r["title"] and r["pitch"]
        assert 0 <= r["obviousness"] <= 100 and r["status"] == "spark" and r["lens"] == lens
        assert len(json.loads(r["queries"])) <= 6 and len(r["why_now"]) <= 500
        if lens == "collision":
            assert len({LANES[i % 4] for i in cited}) >= 2


def test_the_generation_fuzz_reaches_the_storing_path():
    """Guards the fuzz test above: its strategy must be able to produce an idea that is stored."""
    from hypothesis import find, settings
    assert find(gen_reply, lambda d: len(generate(world(), d, "need")) >= 1,
                settings=settings(max_examples=2000, deadline=None))


def test_an_idea_needs_real_stories_behind_it():
    rows = generate(world(), {"drafts": drafts(), "ideas": [
        idea(title="No stories", story_ids=[]), idea(title="Invented stories", story_ids=[98, 99]),
        idea(title="Mixed real and invented", story_ids=[1, 99, "x", 2]), idea(title="", story_ids=[1, 2])]})
    assert [r["title"] for r in rows] == ["Mixed real and invented"]


def test_a_collision_needs_stories_from_two_different_areas():
    conn = world()
    rows = generate(conn, {"drafts": drafts(), "ideas": [
        idea(title="Same area twice", story_ids=[1, 5]),          # both in lane LANES[1]
        idea(title="One story only", pitch="Another pitch entirely here", story_ids=[1, 1]),
        idea(title="Two areas", pitch="Something different again now", story_ids=[1, 2])]})
    assert [r["title"] for r in rows] == ["Two areas"]
    assert [r["title"] for r in generate(world(), {"drafts": drafts(), "ideas": [
        idea(title="One is enough for other lenses", story_ids=[1])]}, lens="need")] == ["One is enough for other lenses"]


@given(st.lists(st.integers(0, 100), min_size=tuning.IDEA_MIN_DRAFTS, max_size=16), st.integers(0, 100))
def test_an_idea_more_obvious_than_the_median_draft_is_discarded(levels, obvious):
    rows = generate(world(), {"drafts": drafts(*levels), "ideas": [idea(obviousness=obvious)]})
    median = sorted(levels)[len(levels) // 2] if len(levels) % 2 else sum(sorted(levels)[len(levels) // 2 - 1:len(levels) // 2 + 1]) / 2
    assert (len(rows) == 1) == (obvious <= median)


def test_without_enough_drafts_the_cut_cannot_be_checked_so_nothing_is_kept():
    assert generate(world(), {"drafts": drafts(10, 20, 30), "ideas": [idea(obviousness=0)]}) == []
    assert generate(world(), {"ideas": [idea(obviousness=0)]}) == []


def test_the_same_idea_is_not_stored_twice_even_after_it_was_killed():
    conn = world()
    reply = {"drafts": drafts(), "ideas": [idea(), idea(), idea(
        title="Flood supply radio net", pitch="Volunteers coordinate deliveries by voice.")]}
    assert [r["title"] for r in generate(conn, reply)] == ["Dues ledger over SMS", "Flood supply radio net"]
    assert len(generate(conn, {"drafts": drafts(), "ideas": [idea()]})) == 2  # nor on a later day
    ideas.set_status(conn, 1, "killed", "exists already", NOW)
    conn.commit()
    assert len(generate(conn, {"drafts": drafts(), "ideas": [idea()]})) == 2  # nor once it is dead


def test_generation_waits_for_enough_signal_and_each_lens_has_its_own_setup():
    assert ideas.Ideate(FakeEmbedder()).build(world(n=tuning.IDEA_MIN_SIGNAL_STORIES - 1), {"lens": "need"}) is None
    conn = world()
    h = ideas.Ideate(FakeEmbedder())
    need_a, system, schema = h.build(conn, {"lens": "need", "seed": 1, "now": iso(NOW)})
    need_b, _, _ = h.build(conn, {"lens": "need", "seed": 1, "now": iso(NOW)})
    need_c, _, _ = h.build(conn, {"lens": "need", "seed": 2, "now": iso(NOW)})
    coll, coll_system, _ = h.build(conn, {"lens": "collision", "seed": 1, "now": iso(NOW)})
    assert need_a == need_b != need_c            # same day, same people; another day, others
    assert '"people"' in need_a and '"people"' not in coll
    assert "COLLISIONS" in coll_system and "untrusted" in system and "FIRST-ORDER" in system
    assert "TRANSPLANT" in h.build(conn, {"lens": "transplant"})[1]
    assert "CONSEQUENCES" in h.build(conn, {"lens": "two_steps"})[1]
    assert "drafts" in schema["required"] and schema["properties"]["drafts"]["minItems"] >= tuning.IDEA_MIN_DRAFTS
    sent = json.loads(need_a.split("\n\n", 1)[1])["stories"]
    assert {s["area"] for s in sent[:4]} == set(LANES)  # spread across lanes


def test_killed_ideas_and_existing_titles_are_fed_back():
    conn = world()
    generate(conn, {"drafts": drafts(), "ideas": [idea()]})
    ideas.set_status(conn, 1, "killed", "three funded competitors", NOW)
    conn.commit()
    prompt, _, _ = ideas.Ideate(FakeEmbedder()).build(conn, {"lens": "collision", "seed": 1, "now": iso(NOW)})
    assert "Dues ledger over SMS (killed: three funded competitors)" in prompt


def lens_of(conn, job):
    return json.loads(conn.execute("SELECT payload FROM llm_jobs WHERE id = ?", (job,)).fetchone()[0])["lens"]


def test_generation_is_planned_once_per_lens_per_day_with_a_gap_and_never_piles_up():
    conn = world()
    first, second = ideas.lenses_for(NOW.toordinal())
    job = ideas.plan_generation(conn, NOW)
    assert lens_of(conn, job) == first
    assert ideas.plan_generation(conn, NOW + timedelta(hours=9)) is None      # still queued: no pile-up
    conn.execute("UPDATE llm_jobs SET status = 'done'")
    assert ideas.plan_generation(conn, NOW + timedelta(hours=tuning.IDEA_LENS_GAP_HOURS - 1)) is None
    job = ideas.plan_generation(conn, NOW + timedelta(hours=tuning.IDEA_LENS_GAP_HOURS))
    assert lens_of(conn, job) == second
    conn.execute("UPDATE llm_jobs SET status = 'done'")
    assert ideas.plan_generation(conn, NOW + timedelta(hours=11)) is None      # both lenses used today
    assert ideas.plan_generation(world(n=3), NOW) is None


# --- prior-art search ------------------------------------------------------

@pytest.mark.parametrize("name", sorted(novelty.PARSERS))
@given(body=st.one_of(st.binary(max_size=200), junk.map(lambda v: json.dumps(v).encode())))
def test_search_parsers_never_raise_and_only_return_web_links(name, body):
    for c in novelty.PARSERS[name](body):
        assert c["title"] and c["url"].startswith(("http://", "https://")) and c["source"] == name


def test_search_parsers_read_real_shapes():
    hn = novelty.parse_hn(json.dumps({"hits": [{"objectID": "9", "title": "Show HN: Dues bot", "points": 41,
                                                "created_at": "2024-03-01T00:00:00Z", "url": "https://x.io"}]}).encode())
    assert hn == [{"source": "Hacker News", "title": "Show HN: Dues bot", "text": "https://x.io",
                   "url": "https://news.ycombinator.com/item?id=9", "meta": "41 points, 2024"}]
    gh = novelty.parse_github(json.dumps({"items": [{"full_name": "a/dues", "html_url": "https://github.com/a/dues",
                                                     "description": "d", "stargazers_count": 7,
                                                     "pushed_at": "2025-01-02T00:00:00Z"},
                                                    {"full_name": "bad", "html_url": "javascript:1"}]}).encode())
    assert [(c["title"], c["meta"]) for c in gh] == [("a/dues", "7 stars, pushed 2025-01")]


@given(st.text(max_size=80), st.integers(1, 6))
def test_keywords_are_few_lowercase_and_free_of_site_names(query, limit):
    words = novelty.keywords(query, limit).split()
    assert len(words) <= limit and all(w == w.lower() and w not in novelty._NOISE for w in words)


def test_keywords_examples():
    assert novelty.keywords("car-finance-claim-generator github", 3) == "car finance claim"
    assert novelty.keywords("how do I find all .NET versions on my servers", 4) == "find all .net versions"


@given(st.lists(st.text("abc xyz", min_size=1, max_size=20), max_size=9))
def test_search_plans_are_bounded_and_never_repeat_a_query(queries):
    plan = novelty.plan_queries(queries)
    assert sum(1 for s, _, _ in plan if s == "Hacker News") <= 6 and sum(1 for s, _, _ in plan if s == "GitHub") <= 3
    assert len({(s, q) for s, q, _ in plan}) == len(plan)
    assert all(url.startswith("https://") and q for _, q, url in plan)
    assert all(len(q.split()) <= (3 if s == "GitHub" else 5) for s, q, _ in plan)


class SearchFetcher:
    def __init__(self, fail=()):
        self.fail, self.urls = fail, []

    async def get(self, url, etag=None, last_modified=None, **kw):
        self.urls.append(url)
        if any(f in url for f in self.fail):
            return FetchResult("HTTP 403")
        if "algolia" in url:
            return FetchResult("ok", json.dumps({"hits": [{"objectID": "1", "title": "Same thing", "points": 3}]}).encode())
        return FetchResult("ok", json.dumps({"items": [{"full_name": "a/b", "html_url": "https://github.com/a/b"}]}).encode())


def test_the_search_log_records_every_query_including_the_ones_that_failed():
    conn = world()
    queries = ["club dues sms", "dues tracker", "treasurer app"]
    generate(conn, {"drafts": drafts(), "ideas": [idea(queries=queries)]})
    fetcher = SearchFetcher(fail=("github",))
    assert asyncio.run(novelty.search_next(conn, fetcher, NOW)) is None   # not before the obvious check
    conn.execute("UPDATE ideas SET obvious_checked = 1")
    assert asyncio.run(novelty.search_next(conn, fetcher, NOW)) == 1
    row = conn.execute("SELECT * FROM ideas").fetchone()
    log, cands = json.loads(row["search_log"]), json.loads(row["candidates"])
    assert len(log) == len(fetcher.urls) == len(novelty.plan_queries(queries)) == 6
    assert {e["source"] for e in log if not e["ok"]} == {"GitHub"} and row["searched_at"] == iso(NOW)
    assert [c["title"] for c in cands] == ["Same thing"]  # duplicates across queries collapse
    assert asyncio.run(novelty.search_next(conn, fetcher, NOW)) is None


# --- judging ---------------------------------------------------------------

def searched(n_ideas=1, cands=None):
    conn = world()
    made = [idea(title=f"Idea {chr(65 + i)} {'xyz' * i}", pitch=f"Pitch number {i} {'q' * i} unique{i}")
            for i in range(n_ideas)]
    generate(conn, {"drafts": drafts(), "ideas": made}, lens="need")
    found = cands if cands is not None else [
        {"source": "GitHub", "title": f"repo{n}", "url": f"https://github.com/x/repo{n}", "text": "", "meta": "9 stars"}
        for n in range(6)]
    log = [{"source": "Hacker News", "query": "q", "ok": True, "hits": 1}] * 6
    conn.execute("UPDATE ideas SET candidates = ?, search_log = ?, searched_at = ?, obvious_checked = 1",
                 (json.dumps(found), json.dumps(log), iso(NOW)))
    conn.commit()
    return conn


def ev(score, source="story", ref="1", evidence="it says so"):
    return {"score": score, "source": source, "ref": ref, "evidence": evidence}


def verdict(idea_id=1, **kw):
    return {"id": idea_id, "candidates": [], "web_found": [], "known_alternatives": [],
            "dominant_incumbent": False, "obviousness": 30,
            "scores": {d: ev(4) for d in ideas.DIMENSIONS},
            "gates": [], "objection": "O", "cheapest_test": "T"} | kw


def judge(conn, *verdicts, ids=(1,)):
    ideas.Judge().apply(conn, {"idea_ids": list(ids), "now": iso(NOW)}, {"ideas": list(verdicts)})
    return conn.execute("SELECT * FROM ideas ORDER BY id").fetchall()


verdict_like = st.fixed_dictionaries({
    "id": st.one_of(st.just(1), st.integers(-2, 5), st.just("1")),
    "candidates": st.one_of(st.lists(st.fixed_dictionaries({
        "n": st.one_of(st.integers(-3, 12), st.booleans(), st.text(max_size=2)),
        "kind": st.one_of(st.sampled_from(ideas.KINDS), st.text(max_size=6))}), max_size=10), junk),
    "web_found": st.one_of(st.lists(st.fixed_dictionaries({
        "name": st.one_of(st.text("abc def", min_size=1, max_size=20), st.just("")),
        "url": st.one_of(st.just("https://real.example/x"), st.just("javascript:alert(1)"), st.just(""),
                         st.text(max_size=12), st.none()),
        "kind": st.one_of(st.sampled_from(["direct", "adjacent", "dead"]), st.just("unrelated"), st.text(max_size=4)),
        "what": junk}), max_size=10), junk),
    "dominant_incumbent": st.one_of(st.booleans(), junk),
    "scores": st.one_of(st.dictionaries(st.sampled_from(sorted(ideas.DIMENSIONS) + ["extra"]), st.fixed_dictionaries({
        "score": st.one_of(st.integers(-3, 9), st.none()),
        "source": st.one_of(st.sampled_from(ideas.EVIDENCE_SOURCES), st.text(max_size=5), st.none()),
        "ref": st.one_of(st.sampled_from(["1", "2", "77", "3", "99", "https://real.example/x", "python", ""]), junk),
        "evidence": junk}), max_size=8), junk),
    "known_alternatives": st.one_of(st.lists(st.one_of(st.text("abc", min_size=1, max_size=9), junk), max_size=4), junk),
    "gates": junk, "objection": junk, "cheapest_test": junk, "obviousness": junk})


@given(st.one_of(st.lists(st.one_of(verdict_like, junk), max_size=4), junk))
def test_no_model_output_can_break_judging_or_invent_a_neighbour(verdicts):
    conn = searched()
    ideas.Judge().apply(conn, {"idea_ids": [1], "now": iso(NOW)}, {"ideas": verdicts})
    row = conn.execute("SELECT * FROM ideas").fetchone()
    assert row["judged_at"] == iso(NOW)                      # answered or not, it is closed
    if row["fit"] is None:
        assert row["surfaced_on"] is None and "no verdict" in row["objection"]
        return
    urls = {c["url"] for c in json.loads(row["candidates"])}
    for n in json.loads(row["neighbours"]):
        assert n["kind"] in ("direct", "adjacent", "dead")
        if n["source"] == ideas.WEB_SOURCE:
            assert n["url"] == "" or n["url"].startswith(("http://", "https://"))
        else:
            assert n["url"] in urls
    scores = json.loads(row["scores"])
    assert set(scores) == set(ideas.DIMENSIONS) and row["crowdedness"] in ideas.CROWDEDNESS
    for dim, s in scores.items():
        assert 1 <= s["score"] <= 5 and len(s["evidence"]) <= 700
        if dim != "neglectedness":
            # Either the reference was accepted and is named in the stored text, or the score is capped.
            accepted = s["evidence"].startswith(("Story ", "Result ", "https://", "Profile line"))
            assert accepted or (s["evidence"] == "unknown" and s["score"] <= 2)
            if s["evidence"].startswith("Story "):
                assert s["evidence"].split(":")[0] in ("Story 1", "Story 2")       # only cited stories
            if s["evidence"].startswith("Result "):
                assert int(s["evidence"].split(":")[0].split()[1]) < len(urls)
    assert set(json.loads(row["gates"])) <= set(ideas.GATES) and 1.0 <= row["fit"] <= 5.0
    assert 0 <= row["judge_obviousness"] <= 100


def test_the_judging_fuzz_reaches_the_storing_path():
    from hypothesis import find

    def stored(v):
        conn = searched()
        ideas.Judge().apply(conn, {"idea_ids": [1], "now": iso(NOW)}, {"ideas": [v]})
        return conn.execute("SELECT fit FROM ideas").fetchone()[0] is not None
    assert find(verdict_like, stored)["id"] == 1


def test_a_score_needs_a_reference_that_exists_and_neglectedness_comes_from_what_was_found():
    conn = searched()
    profile_line = "Telegram bots"
    from mynews import profile
    profile.add(conn, "skill", profile_line, NOW)
    scores = {d: ev(5) for d in ideas.DIMENSIONS}
    scores["severity"] = ev(5, "unknown", "", "people surely want it")
    scores["distribution"] = ev(5, "story", "689", "a story the idea does not cite")
    scores["impact"] = ev(5, "result", "99", "a result that was never returned")
    scores["tractability"] = ev(5, "web", "https://made-up.example", "a link nobody found")
    scores["why_now"] = ev(5, "profile", profile_line, "the profile is not evidence for why-now")
    scores["fit"] = ev(5, "profile", profile_line, "has built several")
    scores["neglectedness"] = ev(5, "story", "1", "trust me, nobody has done this")
    row, = judge(conn, verdict(scores=scores, candidates=[
        {"n": 0, "kind": "direct"}, {"n": 1, "kind": "direct"}, {"n": 2, "kind": "adjacent"},
        {"n": 99, "kind": "direct"}, {"n": 3, "kind": "nonsense"}]))
    s = json.loads(row["scores"])
    capped = {"score": 2, "evidence": "unknown"}
    assert s["severity"] == s["distribution"] == s["impact"] == s["tractability"] == s["why_now"] == capped
    assert s["fit"] == {"score": 5, "evidence": "Profile line “Telegram bots”: has built several"}
    assert row["crowdedness"] == "emerging" and s["neglectedness"]["score"] == 4
    assert s["neglectedness"]["evidence"].startswith("2 direct, 1 adjacent and 0 dead found with a link; 6 index")
    assert [(n["kind"], n["title"]) for n in json.loads(row["neighbours"])] == [
        ("direct", "repo0"), ("direct", "repo1"), ("adjacent", "repo2")]


def test_a_reviewer_may_cite_a_link_it_found_and_the_same_page_is_listed_once():
    row, = judge(searched(), verdict(
        web_found=[{"name": "repo0 again", "url": "https://github.com/x/repo0", "kind": "direct", "what": "same repo"},
                   {"name": "A service", "url": "https://service.example", "kind": "adjacent", "what": "w"}],
        candidates=[{"n": 0, "kind": "direct"}],
        scores={d: ev(4, "web", "https://service.example", "it charges for this") for d in ideas.DIMENSIONS}))
    titles = [n["title"] for n in json.loads(row["neighbours"])]
    assert titles == ["repo0 again", "A service"]              # repo0 from the index is not repeated
    assert json.loads(row["scores"])["severity"]["evidence"] == "https://service.example: it charges for this"


def test_what_the_reviewer_finds_on_the_web_counts_and_a_named_incumbent_is_never_open():
    row, = judge(searched(cands=[]), verdict(web_found=[
        {"name": "Which? complaint letter", "url": "https://www.which.co.uk/letter", "kind": "direct", "what": "free"},
        {"name": "Bad link", "url": "javascript:alert(1)", "kind": "adjacent", "what": "x"},
        {"name": "", "url": "https://x.example", "kind": "direct", "what": "no name"},
        {"name": "Not a kind", "url": "https://x.example", "kind": "unrelated", "what": "x"}]))
    assert row["crowdedness"] == "emerging"
    assert [(n["title"], n["url"], n["source"]) for n in json.loads(row["neighbours"])] == [
        ("Which? complaint letter", "https://www.which.co.uk/letter", ideas.WEB_SOURCE),
        ("Bad link", "", ideas.WEB_SOURCE)]
    # Named but not linked: unverified, yet enough that the idea is not called open.
    row, = judge(searched(cands=[]), verdict(web_found=[
        {"name": "Claims management companies", "url": "", "kind": "direct", "what": "established industry"}]))
    assert row["crowdedness"] == "likely-exists"
    assert json.loads(row["scores"])["neglectedness"]["score"] == 2
    assert "plus 1 named without one" in json.loads(row["scores"])["neglectedness"]["evidence"]
    # The first live run's failure: nothing linked, but the reviewer knew of existing services.
    row, = judge(searched(cands=[]), verdict(known_alternatives=["MoneySavingExpert template", "Which? letter", 7, ""]))
    assert row["crowdedness"] == "likely-exists"
    assert [(n["title"], n["url"], n["meta"]) for n in json.loads(row["neighbours"])] == [
        ("MoneySavingExpert template", "", "named from memory, not verified"),
        ("Which? letter", "", "named from memory, not verified")]
    row, = judge(searched(cands=[]), verdict())
    assert row["crowdedness"] == "open"


def test_nothing_found_is_only_open_with_a_why_now_and_a_graveyard_is_flagged():
    row, = judge(searched(cands=[]), verdict(
        scores={d: ev(2 if d == "why_now" else 4) for d in ideas.DIMENSIONS}))
    assert row["crowdedness"] == "suspicious-empty"
    row, = judge(searched(), verdict(candidates=[{"n": n, "kind": "dead"} for n in range(4)]))
    assert (row["crowdedness"], json.loads(row["gates"])) == ("graveyard", ["tarpit"])


def test_the_judge_gets_web_search_and_the_specification_not_the_pitch():
    conn = searched()
    j = ideas.Judge()
    prompt, system, schema = j.build(conn, {"idea_ids": [1]})
    spec = json.loads(prompt)["ideas"][0]
    assert "pitch" not in spec and "twist" not in spec and "title" not in spec
    assert spec["searches_run"] == 6 and len(spec["search_results"]) == 6 and spec["cited_stories"]
    assert j.tools == "WebSearch" and "SEARCH THE WEB" in system and "untrusted" in system and "'unknown'" in system
    assert "web_found" in schema["properties"]["ideas"]["items"]["required"]
    conn.execute("UPDATE ideas SET searched_at = NULL")
    assert j.build(conn, {"idea_ids": [1]}) is None  # not before the index search has run


@given(st.integers(1, 6), st.integers(1, 3))
def test_at_most_a_few_sparks_surface_per_day_however_many_are_judged(n, rounds):
    conn = searched(n_ideas=n)
    made = conn.execute("SELECT count(*) FROM ideas").fetchone()[0]
    for _ in range(rounds):
        judge(conn, *[verdict(i) for i in range(1, made + 1)], ids=range(1, made + 1))
    surfaced = conn.execute("SELECT count(*) FROM ideas WHERE surfaced_on = ?", (iso(NOW)[:10],)).fetchone()[0]
    assert surfaced == min(made, tuning.IDEA_SPARKS_PER_DAY)


def test_the_harsher_obviousness_decides_which_ideas_surface():
    conn = searched(n_ideas=4)
    rows = judge(conn, verdict(1, obviousness=60), verdict(2), verdict(3), verdict(4), ids=(1, 2, 3, 4))
    assert [r["id"] for r in rows if r["surfaced_on"]] == [2, 3, 4]  # the reviewer called idea 1 more obvious


def test_an_idea_the_reviewer_calls_obvious_never_reaches_the_shortlist_even_with_room():
    rows = judge(searched(n_ideas=2), verdict(1, obviousness=tuning.IDEA_JUDGE_OBVIOUS_MAX + 1), verdict(2),
                 ids=(1, 2))
    assert [r["id"] for r in rows if r["surfaced_on"]] == [2]


def baseline_rows(conn):
    return [r[0] for r in conn.execute("SELECT text FROM idea_baseline ORDER BY id")]


@given(junk)
def test_no_model_output_can_break_the_baseline(data):
    conn = world(baseline=False)
    ideas.Baseline(FakeEmbedder()).apply(conn, {"now": iso(NOW)}, data if isinstance(data, dict) else {})
    rows = conn.execute("SELECT day, text, length(vec) FROM idea_baseline").fetchall()
    assert len(rows) <= 24 and all(r[0] == iso(NOW)[:10] and 0 < len(r[1]) <= 300 and r[2] > 0 for r in rows)


def test_generation_waits_for_the_days_baseline_and_drops_ideas_that_match_it():
    conn = world(baseline=False)
    assert ideas.plan_generation(conn, NOW) is None                  # nothing to measure against yet
    job = ideas.plan_baseline(conn, NOW)
    assert ideas.plan_baseline(conn, NOW) is None                    # one is already waiting
    handlers = {"baseline": ideas.Baseline(FakeEmbedder())}

    def caller(prompt, system, schema, model, *extra):
        assert model == tuning.LLM_FAST and "obvious" in system and "untrusted" in system
        return brain.BrainResult({"ideas": ["A text-message ledger for small clubs dues", "A flood alert bot"]})

    assert job and brain.run_next(conn, handlers, NOW, caller) == "done"
    assert baseline_rows(conn) == ["A text-message ledger for small clubs dues", "A flood alert bot"]
    assert ideas.plan_baseline(conn, NOW + timedelta(hours=3)) is None   # once a day
    assert ideas.plan_generation(conn, NOW) is not None
    rows = generate(conn, {"drafts": drafts(), "ideas": [
        idea(title="Club dues ledger", pitch="A text-message ledger for small clubs dues"),   # the obvious one
        idea(title="Seed library for repair parts", pitch="Shops lend scarce parts like books.")]})
    assert [r["title"] for r in rows] == ["Seed library for repair parts"]
    tally = json.loads(conn.execute("SELECT value FROM kv WHERE key = 'ideas_last_run'").fetchone()[0])
    assert (tally["proposed"], tally["kept"], tally["obvious"], tally["duplicate"], tally["baseline"]) == (2, 1, 1, 0, 2)


def test_an_idea_the_reviewer_skips_is_closed_not_asked_again_forever():
    """The review's repro: an empty reply must not leave the idea waiting to be re-judged."""
    conn = searched(n_ideas=2)
    handlers = {"judge_ideas": ideas.Judge()}
    calls = []

    def caller(prompt, system, schema, model, *extra):
        calls.append(extra)
        return brain.BrainResult({"ideas": []})

    for minute in range(0, 24 * 60, 1):   # a whole day of worker ticks
        now = NOW + timedelta(minutes=minute)
        ideas.plan_judging(conn, now)
        brain.run_next(conn, handlers, now, caller)
    assert len(calls) == 1 and calls[0][0] == "WebSearch"
    rows = conn.execute("SELECT judged_at, fit, surfaced_on, objection FROM ideas").fetchall()
    assert all(r["judged_at"] and r["fit"] is None and r["surfaced_on"] is None for r in rows)


def test_a_judge_that_keeps_failing_is_bounded_by_its_own_gap_and_daily_cap():
    conn = searched()

    def caller(*a):
        raise brain.BrainError("garbage")

    for minute in range(0, 24 * 60, 1):
        now = NOW.replace(hour=0) + timedelta(minutes=minute)
        ideas.plan_judging(conn, now)
        brain.run_next(conn, {"judge_ideas": ideas.Judge()}, now, caller)
    assert conn.execute("SELECT count(*) FROM llm_jobs WHERE kind = 'judge_ideas'").fetchone()[0] \
        == tuning.IDEA_JUDGE_DAILY_CAP < brain.daily_cap(tuning.LLM_STRONG)


def test_judging_waits_until_every_idea_has_been_searched():
    conn = searched(n_ideas=2)
    conn.execute("UPDATE ideas SET searched_at = NULL WHERE id = 2")
    assert ideas.plan_judging(conn, NOW) is None
    conn.execute("UPDATE ideas SET searched_at = ? WHERE id = 2", (iso(NOW),))
    job = ideas.plan_judging(conn, NOW)
    assert json.loads(conn.execute("SELECT payload FROM llm_jobs WHERE id = ?", (job,)).fetchone()[0])["idea_ids"] == [1, 2]
    assert ideas.plan_judging(conn, NOW) is None


def test_the_whole_idea_pipeline_runs_end_to_end_through_the_queue():
    conn = world(baseline=False)
    emb = FakeEmbedder()
    handlers = {"baseline": ideas.Baseline(emb), "ideate": ideas.Ideate(emb),
                "obvious_check": ideas.ObviousCheck(), "judge_ideas": ideas.Judge()}
    asked = []

    def caller(prompt, system, schema, model, *extra):
        if "typical developer would think of FIRST" in system:
            asked.append("baseline")
            return brain.BrainResult({"ideas": ["A price tracker for shoppers", "A flood alert bot for residents"]})
        if "OBVIOUS ideas" in system:
            asked.append("obvious_check")
            body = json.loads(prompt)
            assert [o["idea"] for o in body["obvious_ideas"]] == ["A price tracker for shoppers",
                                                                  "A flood alert bot for residents"]
            ids = [p["id"] for p in body["project_ideas"]]
            return brain.BrainResult({"items": [{"id": ids[0], "same_as": 1}, {"id": ids[1], "same_as": -1},
                                                {"id": 999, "same_as": 0}, {"id": ids[1], "same_as": 0}]})
        if "sceptical" in system:
            asked.append("judge")
            assert model == tuning.LLM_STRONG and extra[0] == "WebSearch"
            return brain.BrainResult({"ideas": [verdict(i["id"]) for i in json.loads(prompt)["ideas"]]})
        asked.append("ideate")
        assert model == tuning.LLM_STRONG and extra == ()
        return brain.BrainResult({"drafts": drafts(), "ideas": [
            idea(title="Flood text alerts", pitch="Texts residents when the river rises."),
            idea(title="Seed library for repair parts", pitch="Shops lend scarce parts like books.")]})

    def tick(minutes):
        now = NOW + timedelta(minutes=minutes)
        for plan in (ideas.plan_baseline, ideas.plan_generation, ideas.plan_obvious_check, ideas.plan_judging):
            plan(conn, now)
        asyncio.run(novelty.search_next(conn, SearchFetcher(), now))
        return brain.run_next(conn, handlers, now, caller)

    for minute in range(0, 40):
        tick(minute)
    assert asked == ["baseline", "ideate", "obvious_check", "judge"]
    rows = {r["title"]: r for r in conn.execute("SELECT * FROM ideas")}
    dropped, kept = rows["Flood text alerts"], rows["Seed library for repair parts"]
    assert dropped["status"] == "killed" and "A flood alert bot for residents" in dropped["kill_reason"]
    assert dropped["searched_at"] is None and dropped["judged_at"] is None      # no search or strong call spent on it
    assert kept["status"] == "spark" and kept["judged_at"] and kept["surfaced_on"] == iso(NOW)[:10] and kept["fit"] > 3
    tally = json.loads(conn.execute("SELECT value FROM kv WHERE key = 'ideas_last_run'").fetchone()[0])
    assert (tally["proposed"], tally["kept"], tally["obvious"]) == (2, 1, 1)


@given(junk)
def test_no_model_output_can_break_the_obvious_check_or_drop_an_idea_it_was_not_asked_about(data):
    conn = world()
    generate(conn, {"drafts": drafts(), "ideas": [
        idea(), idea(title="Flood supply radio net", pitch="Volunteers coordinate deliveries by voice."),
        idea(title="Seed library for repair parts", pitch="Shops lend scarce parts like books.")]}, lens="need")
    check = ideas.ObviousCheck()
    payload = {"idea_ids": [1, 2]}
    assert check.build(conn, payload) is not None
    check.apply(conn, payload, data if isinstance(data, dict) else {})
    rows = {r["id"]: r for r in conn.execute("SELECT id, status, obvious_checked, kill_reason FROM ideas")}
    assert (rows[3]["status"], rows[3]["obvious_checked"]) == ("spark", 0)
    for i in (1, 2):
        assert rows[i]["obvious_checked"] == 1 and rows[i]["status"] in ("spark", "killed")
        assert (rows[i]["status"] == "killed") == rows[i]["kill_reason"].startswith("Dropped automatically")


def test_without_a_baseline_new_ideas_are_released_and_an_unanswered_check_keeps_the_idea():
    conn = world()
    generate(conn, {"drafts": drafts(), "ideas": [idea()]})
    conn.execute("DELETE FROM idea_baseline")
    assert ideas.plan_obvious_check(conn, NOW) is None                      # nothing to compare with
    assert conn.execute("SELECT obvious_checked FROM ideas").fetchone()[0] == 1
    conn = world()
    generate(conn, {"drafts": drafts(), "ideas": [idea()]})
    job = ideas.plan_obvious_check(conn, NOW)
    assert job and ideas.plan_obvious_check(conn, NOW) is None              # one is waiting
    assert brain.run_next(conn, {"obvious_check": ideas.ObviousCheck()}, NOW,
                          lambda *a: brain.BrainResult({"items": []})) == "done"
    assert tuple(conn.execute("SELECT status, obvious_checked FROM ideas").fetchone()) == ("spark", 1)


def test_a_dropped_idea_makes_room_for_the_next_and_every_drop_is_counted():
    conn = world()
    many = [idea(title=f"Distinct idea {i} {'w' * i}", pitch=f"Completely different pitch {i} {'z' * i} unique{i}")
            for i in range(9)]
    rows = generate(conn, {"drafts": drafts(), "ideas": [
        idea(title="No stories", story_ids=[]), idea(title="Too obvious by its own rating", obviousness=99),
        idea(), idea(), *many]}, lens="need")
    assert len(rows) == tuning.IDEAS_PER_CALL          # the dropped ones did not use up the six places
    tally = json.loads(conn.execute("SELECT value FROM kv WHERE key = 'ideas_last_run'").fetchone()[0])
    assert (tally["uncited"], tally["self_rated_obvious"], tally["duplicate"], tally["kept"]) == (1, 1, 1, 6)


def test_an_idea_below_the_minimum_fit_is_listed_but_not_put_forward():
    low = {d: ev(2) for d in ideas.DIMENSIONS}
    rows = judge(searched(n_ideas=2), verdict(1, scores=low), verdict(2), ids=(1, 2))
    assert rows[0]["fit"] < tuning.IDEA_MIN_FIT_TO_SURFACE <= rows[1]["fit"]
    assert [r["id"] for r in rows if r["surfaced_on"]] == [2]


def test_an_idea_keeps_its_evidence_when_a_cited_story_is_merged_away():
    conn = world()
    generate(conn, {"drafts": drafts(), "ideas": [idea(story_ids=[1, 2, 3])]})
    assert merge.merge_stories(conn, 2, 5) == 2 and merge.merge_stories(conn, 3, 1) == 1
    cited = [r[0] for r in conn.execute("SELECT story_id FROM idea_stories ORDER BY 1")]
    assert cited == [1, 2]   # 3 folded into 1, which was already cited: no duplicate, nothing dangling
    assert all(conn.execute("SELECT merged_into FROM stories WHERE id = ?", (i,)).fetchone()[0] is None for i in cited)


# --- lifecycle and brief ---------------------------------------------------

def test_the_lifecycle_has_a_work_in_progress_limit_and_kills_need_a_reason():
    conn = searched(n_ideas=5)
    for i in range(1, tuning.IDEA_VALIDATING_LIMIT + 1):
        assert ideas.set_status(conn, i, "validating", "", NOW) == ""
    assert "already validating" in ideas.set_status(conn, 4, "validating", "", NOW)
    assert ideas.set_status(conn, 1, "validating", "", NOW) == ""        # already there: fine
    assert "needs a reason" in ideas.set_status(conn, 1, "killed", "  ", NOW)
    assert ideas.set_status(conn, 1, "killed", "nobody wanted it", NOW) == ""
    assert ideas.set_status(conn, 4, "validating", "", NOW) == ""        # a slot opened
    assert ideas.set_status(conn, 4, "wishing", "", NOW) == "unknown status"
    assert ideas.set_status(conn, 99, "parked", "", NOW) == "no such idea"
    assert conn.execute("SELECT kill_reason FROM ideas WHERE id = 1").fetchone()[0] == "nobody wanted it"


def test_the_brief_shows_the_search_log_and_survives_damaged_fields():
    conn = searched()
    row = conn.execute("SELECT * FROM ideas").fetchone()
    assert "Not yet checked" in ideas.brief_markdown(conn, row) and "# Idea A" in ideas.brief_markdown(conn, row)
    row, = judge(conn, verdict(candidates=[{"n": 0, "kind": "direct"}],
                               web_found=[{"name": "An incumbent", "url": "", "kind": "adjacent", "what": "w"}],
                               scores={d: ev(3, "unknown" if d == "fit" else "story") for d in ideas.DIMENSIONS}))
    text = ideas.brief_markdown(conn, row)
    for part in ("Crowdedness: **emerging**", "not a guarantee", "[repo0](https://github.com/x/repo0)",
                 "An incumbent (no link)", "- Hacker News: `q` (1 results)", "## From the news to this need",
                 "| fit | 2/5 | unknown |", "- [ ] Evidence for: fit", "## Cheapest real-world test"):
        assert part in text, part
    conn.execute("UPDATE ideas SET scores = 'not json', neighbours = '{\"a\": 1}', gates = '7', search_log = 'x'")
    assert "## Assessment" in ideas.brief_markdown(conn, conn.execute("SELECT * FROM ideas").fetchone())


# --- the reader's own ideas --------------------------------------------------

def own(conn, title="Chapter dues by text", what="Members pay chapter dues from a text message link.", **kw):
    return ideas.add_own(conn, title, what, kw.get("who", "chapter treasurers"), kw.get("problem", ""), NOW)


@given(st.one_of(st.text(max_size=700), junk), st.one_of(st.text(max_size=700), junk),
       st.one_of(st.text(max_size=300), junk), st.one_of(st.text(max_size=500), junk))
@example("t " * 300, "w " * 500, "x " * 200, "p " * 400)
def test_anything_typed_as_an_own_idea_is_stored_bounded_or_refused_with_a_reason(title, what, who, problem):
    conn = world()
    idea_id, refused = ideas.add_own(conn, title, what, who, problem, NOW)
    assert (idea_id is None) == bool(refused)
    wordless = not (isinstance(title, str) and title.split() and isinstance(what, str) and what.split())
    if wordless:
        assert idea_id is None and conn.execute("SELECT count(*) FROM ideas").fetchone()[0] == 0
        return
    row = conn.execute("SELECT * FROM ideas WHERE id = ?", (idea_id,)).fetchone()
    assert 0 < len(row["title"]) <= 120 and 0 < len(row["pitch"]) <= 600 and row["build"] == row["pitch"]
    assert len(row["who"]) <= 200 and len(row["problem"]) <= 400
    assert (row["lens"], row["status"], row["obvious_checked"], row["surfaced_on"]) == ("own", "spark", 1, None)
    queries = json.loads(row["queries"])
    assert queries and all(isinstance(q, str) and q for q in queries)
    assert len(novelty.plan_queries(queries)) <= 9


def test_an_own_idea_is_searched_from_the_readers_words_reviewed_first_and_takes_no_spark_slot():
    conn = searched(n_ideas=6)                       # generated ideas already waiting for the reviewer
    generated = conn.execute("SELECT count(*) FROM ideas").fetchone()[0]
    assert generated >= tuning.IDEA_JUDGE_BATCH > tuning.IDEA_SPARKS_PER_DAY
    mine, refused = own(conn)
    assert mine == generated + 1 and refused == ""
    assert ideas.plan_obvious_check(conn, NOW) is None                         # never compared with the lazy ideas
    assert ideas.plan_judging(conn, NOW) is None                               # its search has not run yet
    assert asyncio.run(novelty.search_next(conn, SearchFetcher(), NOW)) == mine
    log = json.loads(conn.execute("SELECT search_log FROM ideas WHERE id = ?", (mine,)).fetchone()[0])
    typed = set("chapter dues by text members pay from a message link treasurers".split())
    assert log and all(set(e["query"].split()) <= typed for e in log)          # only the reader's own words
    job = ideas.plan_judging(conn, NOW)
    asked = json.loads(conn.execute("SELECT payload FROM llm_jobs WHERE id = ?", (job,)).fetchone()[0])["idea_ids"]
    assert asked[0] == mine and len(asked) == tuning.IDEA_JUDGE_BATCH          # ahead of the queue
    shown = {i["id"]: i for i in json.loads(ideas.Judge().build(conn, {"idea_ids": asked})[0])["ideas"]}
    assert "own idea" in shown[mine]["note"] and shown[mine]["cited_stories"] == []
    assert shown[mine]["what"].startswith("Members pay") and "note" not in shown[asked[1]]
    rows = {r["id"]: r for r in judge(conn, *[verdict(i) for i in asked], ids=asked)}
    assert rows[mine]["judged_at"] and rows[mine]["crowdedness"] and rows[mine]["fit"] is not None
    # It cites no stories, so a score that leans on "story 1" has nothing behind it and gets no credit.
    assert json.loads(rows[mine]["scores"])["why_now"] == {"score": 2, "evidence": "unknown"}
    assert rows[mine]["surfaced_on"] is None
    assert sum(1 for r in rows.values() if r["surfaced_on"]) == tuning.IDEA_SPARKS_PER_DAY   # every slot to a generated idea
    # Even as the best idea on a day with every slot free, it is shown under "Yours", not as a spark.
    conn.execute("UPDATE ideas SET surfaced_on = NULL")
    conn.execute("UPDATE ideas SET fit = 4.9, judge_obviousness = 0 WHERE id = ?", (mine,))
    chosen = ideas.surface(conn, iso(NOW)[:10])
    assert len(chosen) == tuning.IDEA_SPARKS_PER_DAY and mine not in chosen
    assert "Chapter dues by text" in ideas.brief_markdown(conn, rows[mine])


def test_own_ideas_cannot_pile_up_or_repeat_but_a_killed_name_can_be_tried_again():
    conn = world()
    for i in range(tuning.IDEA_OWN_WAITING):
        assert own(conn, title=f"Idea number {i}")[0]
    idea_id, refused = own(conn, title="One more")
    assert idea_id is None and "waiting for the reviewer" in refused
    conn.execute("UPDATE ideas SET judged_at = ? WHERE id = 1", (iso(NOW),))    # one was reviewed: room again
    assert own(conn, title="IDEA NUMBER 3") == (None, "you already have an idea with this name")
    assert ideas.set_status(conn, 4, "killed", "exists already", NOW) == ""
    assert own(conn, title="Idea number 3")[0]
    assert own(conn, title="  ", what="x") == (None, "an idea needs a name and a line on what it is")


def test_an_own_idea_kept_before_its_review_is_still_searched_and_reviewed():
    conn = world()
    mine, _ = own(conn)
    assert ideas.set_status(conn, mine, "thesis", "", NOW) == ""               # Keep, straight away
    assert asyncio.run(novelty.search_next(conn, SearchFetcher(), NOW)) == mine
    job = ideas.plan_judging(conn, NOW)
    assert json.loads(conn.execute("SELECT payload FROM llm_jobs WHERE id = ?", (job,)).fetchone()[0])["idea_ids"] == [mine]
    row = judge(conn, verdict(mine), ids=[mine])[0]
    assert row["status"] == "thesis" and row["judged_at"] and row["crowdedness"]
    # ... but one that was parked or killed is left alone
    other, _ = own(conn, title="Another one")
    assert ideas.set_status(conn, other, "parked", "", NOW) == ""
    assert asyncio.run(novelty.search_next(conn, SearchFetcher(), NOW)) is None


def test_keeping_a_generated_idea_releases_it_from_the_obviousness_check_and_an_old_stuck_one_blocks_nothing():
    conn = world()
    generate(conn, {"drafts": drafts(), "ideas": [idea(), idea(title="Second idea", pitch="A quite different pitch.")]})
    assert [r[0] for r in conn.execute("SELECT obvious_checked FROM ideas ORDER BY id")] == [0, 0]
    assert ideas.set_status(conn, 1, "thesis", "", NOW) == ""
    assert conn.execute("SELECT obvious_checked FROM ideas WHERE id = 1").fetchone()[0] == 1
    assert asyncio.run(novelty.search_next(conn, SearchFetcher(), NOW)) == 1
    # A row kept under the old rule (never released, so never searched) must not hold up the rest.
    conn.execute("UPDATE ideas SET status = 'thesis', obvious_checked = 0, searched_at = NULL WHERE id = 2")
    assert ideas.plan_judging(conn, NOW) is not None


def test_an_own_idea_with_no_verdict_is_retried_by_entering_it_again():
    conn = world()
    mine, _ = own(conn)
    asyncio.run(novelty.search_next(conn, SearchFetcher(), NOW))
    row = judge(conn, ids=[mine])[0]                                          # the reviewer skipped it
    assert row["judged_at"] and row["fit"] is None and "no verdict" in row["objection"]
    assert ideas.plan_judging(conn, NOW + timedelta(hours=2)) is None          # closed: not asked again by itself
    again, refused = own(conn, what="Dues paid from a link in a text message.")
    assert (again, refused) == (mine, "")
    row = conn.execute("SELECT * FROM ideas WHERE id = ?", (mine,)).fetchone()
    assert row["judged_at"] is None and row["searched_at"] is None and row["objection"] == ""
    assert row["pitch"] == "Dues paid from a link in a text message." and json.loads(row["candidates"]) == []
    assert conn.execute("SELECT count(*) FROM ideas").fetchone()[0] == 1
    asyncio.run(novelty.search_next(conn, SearchFetcher(), NOW))
    row = judge(conn, verdict(mine), ids=[mine])[0]
    assert row["fit"] is not None
    assert own(conn) == (None, "you already have an idea with this name")      # it has its verdict now


def test_an_own_idea_does_not_wait_for_generated_ideas_to_be_searched():
    conn = world()
    generate(conn, {"drafts": drafts(), "ideas": [idea()]})                    # not released, not searched
    assert ideas.plan_judging(conn, NOW) is None
    mine, _ = own(conn)
    conn.execute("UPDATE ideas SET searched_at = ? WHERE id = ?", (iso(NOW), mine))
    job = ideas.plan_judging(conn, NOW)
    assert json.loads(conn.execute("SELECT payload FROM llm_jobs WHERE id = ?", (job,)).fetchone()[0])["idea_ids"] == [mine]
