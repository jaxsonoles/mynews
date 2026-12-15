"""The idea engine: scoring laws, and model output that cannot invent evidence."""
import asyncio
import json
import math
from datetime import timedelta

import pytest
from hypothesis import given
from hypothesis import strategies as st

from mynews import brain, ideas, novelty, tuning
from mynews.fetch import FetchResult
from mynews.timeutil import iso

from .conftest import NOW, FakeEmbedder, add_source, memory_db

json_values = st.recursive(
    st.none() | st.booleans() | st.integers(-3, 60) | st.text(max_size=16),
    lambda inner: st.lists(inner, max_size=5) | st.dictionaries(
        st.sampled_from(["ideas", "id", "title", "pitch", "story_ids", "queries", "candidates", "n",
                         "kind", "scores", "score", "evidence", "gates", "why_now", "fit",
                         "dominant_incumbent", "obviousness", "hits", "items", "results", "objects"]),
        inner, max_size=7), max_leaves=30)
kinds = st.lists(st.sampled_from(ideas.KINDS), max_size=30)
score = st.integers(1, 5)


# --- scoring laws ----------------------------------------------------------

@given(kinds, st.booleans(), score, st.integers(0, 12))
def test_crowdedness_is_a_known_class_and_never_open_when_a_direct_match_exists(ks, dominant, why, searched):
    c = ideas.crowdedness(ks, dominant, why, searched)
    assert c in ideas.CROWDEDNESS
    if "direct" in ks:
        assert c not in ("open", "suspicious-empty")
    if c == "open":
        assert why >= 3 and searched >= 4 and ks.count("direct") == 0
    assert (c in ("graveyard", "saturated")) or ks.count("dead") < 3
    if c == "graveyard":
        assert ks.count("dead") >= 3 and not dominant
    if c == "saturated":
        assert dominant


@given(kinds, st.booleans(), score, st.integers(0, 12))
def test_an_empty_search_is_never_good_news_without_a_why_now(ks, dominant, why, searched):
    ks = [k for k in ks if k not in ("direct", "dead")]
    c = ideas.crowdedness(ks, dominant, why, searched)
    assert c == ("open" if why >= 3 and searched >= 4 else "suspicious-empty")


@given(kinds, st.booleans(), st.integers(3, 5), st.integers(4, 12), st.sampled_from(["direct", "dead"]))
def test_finding_another_attempt_never_makes_an_idea_look_more_open(ks, dominant, why, searched, found):
    """Given a real why-now and a search that ran, more prior art can only lower neglectedness."""
    before = ideas.NEGLECTEDNESS[ideas.crowdedness(ks, dominant, why, searched)]
    after = ideas.NEGLECTEDNESS[ideas.crowdedness(ks + [found], dominant, why, searched)]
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
    assert ideas.spark_rank(f1, o1, "open") >= ideas.spark_rank(f1, o1, "saturated")


# --- generation ------------------------------------------------------------

def world(n=16):
    """A database with n triaged, signal-carrying stories across lanes."""
    conn = memory_db()
    add_source(conn)
    lanes = ["ai", "world", "papers", "ideas"]
    for i in range(1, n + 1):
        ts = iso(NOW - timedelta(hours=i))
        conn.execute("INSERT INTO stories (id, title, lane, sort_ts, first_seen_at, last_item_at, n_items, "
                     "n_domains, triaged_at, significance, brief, why, signals) "
                     "VALUES (?, ?, ?, ?, ?, ?, 1, 1, ?, ?, ?, ?, ?)",
                     (i, f"Story {i}", lanes[i % 4], ts, ts, ts, ts, 3 + i % 5, f"Brief {i}.", f"Why {i}.",
                      '["cost_collapse"]'))
    conn.commit()
    return conn


def idea(**kw):
    return {"title": "Dues ledger over SMS", "pitch": "A text-message ledger for small clubs.",
            "problem": "P", "who": "A treasurer", "why_now": "Because of story 1 and 2.",
            "story_ids": [1, 2], "build": "B", "first_slice": "F", "twist": "T", "obviousness": 20,
            "queries": ["club dues sms", "dues tracker"]} | kw


def generate(conn, data, lens="collision"):
    h = ideas.Ideate(FakeEmbedder())
    payload = {"lens": lens, "seed": 7, "now": iso(NOW)}
    assert h.build(conn, payload) is not None
    h.apply(conn, payload, data)
    conn.commit()
    return [dict(r) for r in conn.execute("SELECT * FROM ideas ORDER BY id")]


@given(json_values)
def test_no_model_output_can_break_generation_or_cite_a_story_it_was_not_shown(data):
    conn = world()
    rows = generate(conn, data if isinstance(data, dict) else {})
    assert len(rows) <= tuning.IDEAS_PER_CALL
    shown = set(range(1, 17))
    for r in rows:
        cited = {x[0] for x in conn.execute("SELECT story_id FROM idea_stories WHERE idea_id = ?", (r["id"],))}
        assert len(cited) >= 2 and cited <= shown and r["title"] and r["pitch"]
        assert 0 <= r["obviousness"] <= 100 and r["status"] == "spark"
        assert len(json.loads(r["queries"])) <= 6


def test_an_idea_needs_real_stories_behind_it():
    conn = world()
    rows = generate(conn, {"ideas": [
        idea(title="No stories", story_ids=[]), idea(title="Invented stories", story_ids=[98, 99]),
        idea(title="One story only", story_ids=[1, 1, 1]), idea(title="Mixed", story_ids=[1, 99, "x", 2]),
        idea(title="", story_ids=[1, 2])]})
    assert [r["title"] for r in rows] == ["Mixed"]
    assert [x[0] for x in conn.execute("SELECT story_id FROM idea_stories ORDER BY 1")] == [1, 2]
    assert [r["title"] for r in generate(world(), {"ideas": [idea(title="One is enough here", story_ids=[1])]},
                                         lens="need")] == ["One is enough here"]


def test_the_same_idea_in_the_same_words_is_not_stored_twice():
    conn = world()
    rows = generate(conn, {"ideas": [idea(), idea(), idea(title="Flood supply radio net",
                                                         pitch="Volunteers coordinate deliveries by voice.")]})
    assert [r["title"] for r in rows] == ["Dues ledger over SMS", "Flood supply radio net"]
    assert len(generate(conn, {"ideas": [idea()]})) == 2  # nor on a later day


def test_generation_waits_for_a_day_with_enough_signal_and_uses_a_daily_lens_setup():
    assert ideas.Ideate(FakeEmbedder()).build(world(n=tuning.IDEA_MIN_SIGNAL_STORIES - 1), {"lens": "need"}) is None
    conn = world()
    h = ideas.Ideate(FakeEmbedder())
    need_a, system, _ = h.build(conn, {"lens": "need", "seed": 1, "now": iso(NOW)})
    need_b, _, _ = h.build(conn, {"lens": "need", "seed": 1, "now": iso(NOW)})
    need_c, _, _ = h.build(conn, {"lens": "need", "seed": 2, "now": iso(NOW)})
    coll, coll_system, _ = h.build(conn, {"lens": "collision", "seed": 1, "now": iso(NOW)})
    assert need_a == need_b != need_c            # same day, same people; another day, others
    assert '"people"' in need_a and '"people"' not in coll
    assert "COLLISIONS" in coll_system and "untrusted" in system and "obviousness" in system
    sent = json.loads(need_a.split("\n\n", 1)[1])["stories"]
    assert {s["area"] for s in sent[:4]} == {"ai", "world", "papers", "ideas"}  # spread across lanes


def test_killed_ideas_and_existing_titles_are_fed_back():
    conn = world()
    generate(conn, {"ideas": [idea()]})
    ideas.set_status(conn, 1, "killed", "three funded competitors", NOW)
    conn.commit()
    prompt, _, _ = ideas.Ideate(FakeEmbedder()).build(conn, {"lens": "collision", "seed": 1, "now": iso(NOW)})
    assert "Dues ledger over SMS (killed: three funded competitors)" in prompt


def test_generation_is_planned_once_per_lens_per_day_with_a_gap():
    conn = world()
    first = ideas.plan_generation(conn, NOW)
    assert json.loads(conn.execute("SELECT payload FROM llm_jobs WHERE id = ?", (first,)).fetchone()[0])["lens"] == "collision"
    assert ideas.plan_generation(conn, NOW + timedelta(hours=tuning.IDEA_LENS_GAP_HOURS - 1)) is None
    second = ideas.plan_generation(conn, NOW + timedelta(hours=tuning.IDEA_LENS_GAP_HOURS))
    assert json.loads(conn.execute("SELECT payload FROM llm_jobs WHERE id = ?", (second,)).fetchone()[0])["lens"] == "need"
    assert ideas.plan_generation(conn, NOW + timedelta(hours=11)) is None  # both lenses used today
    assert ideas.plan_generation(world(n=3), NOW) is None


# --- prior-art search ------------------------------------------------------

@pytest.mark.parametrize("name", sorted(novelty.PARSERS))
@given(body=st.one_of(st.binary(max_size=200), json_values.map(lambda v: json.dumps(v).encode())))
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


@given(st.lists(st.text("abc xyz", min_size=1, max_size=12), max_size=9))
def test_every_query_reaches_hacker_news_and_the_rate_limited_indexes_get_a_few(queries):
    plan = novelty.plan_queries(queries)
    used = [q for q in queries if q.strip()][:6]
    assert [q for s, q, _ in plan if s == "Hacker News"] == used
    assert sum(1 for s, _, _ in plan if s == "GitHub") <= 3 and sum(1 for s, _, _ in plan if s == "npm") <= 1
    assert all(url.startswith("https://") for _, _, url in plan) and (plan or not used)


class SearchFetcher:
    def __init__(self, fail=()):
        self.fail, self.urls = fail, []

    async def get(self, url, etag=None, last_modified=None):
        self.urls.append(url)
        if any(f in url for f in self.fail):
            return FetchResult("HTTP 403")
        if "algolia" in url:
            return FetchResult("ok", json.dumps({"hits": [{"objectID": "1", "title": "Same thing", "points": 3}]}).encode())
        if "github" in url:
            return FetchResult("ok", json.dumps({"items": [{"full_name": "a/b", "html_url": "https://github.com/a/b"}]}).encode())
        return FetchResult("ok", b"{}")


def test_the_search_log_records_every_query_including_the_ones_that_failed():
    conn = world()
    generate(conn, {"ideas": [idea(queries=["club dues sms", "dues tracker", "treasurer app"])]})
    fetcher = SearchFetcher(fail=("github",))
    assert asyncio.run(novelty.search_next(conn, fetcher, NOW)) == 1
    row = conn.execute("SELECT * FROM ideas").fetchone()
    log, cands = json.loads(row["search_log"]), json.loads(row["candidates"])
    assert len(log) == len(fetcher.urls) == len(novelty.plan_queries(["club dues sms", "dues tracker", "treasurer app"]))
    assert {e["source"] for e in log if not e["ok"]} == {"GitHub"} and row["searched_at"] == iso(NOW)
    assert [c["title"] for c in cands] == ["Same thing"]  # duplicates across queries collapse
    assert asyncio.run(novelty.search_next(conn, fetcher, NOW)) is None


# --- judging ---------------------------------------------------------------

def searched(n_ideas=1, cands=None):
    conn = world()
    made = [idea(title=f"Idea {chr(65 + i)} {'xyz' * i}", pitch=f"Pitch number {i} {'q' * i} unique{i}")
            for i in range(n_ideas)]
    generate(conn, {"ideas": made}, lens="need")
    found = cands if cands is not None else [
        {"source": "GitHub", "title": f"repo{n}", "url": f"https://github.com/x/repo{n}", "text": "", "meta": "9 stars"}
        for n in range(6)]
    log = [{"source": "Hacker News", "query": "q", "ok": True, "hits": 1}] * 6
    conn.execute("UPDATE ideas SET candidates = ?, search_log = ?, searched_at = ?",
                 (json.dumps(found), json.dumps(log), iso(NOW)))
    conn.commit()
    return conn


def verdict(idea_id=1, **kw):
    return {"id": idea_id, "candidates": [], "dominant_incumbent": False,
            "scores": {d: {"score": 4, "evidence": "story 1 says so"} for d in ideas.DIMENSIONS},
            "gates": [], "objection": "O", "cheapest_test": "T"} | kw


@given(json_values)
def test_no_model_output_can_break_judging_or_invent_a_neighbour(data):
    conn = searched()
    ideas.Judge().apply(conn, {"idea_ids": [1], "now": iso(NOW)}, data if isinstance(data, dict) else {})
    row = conn.execute("SELECT * FROM ideas").fetchone()
    if row["judged_at"] is None:
        return
    urls = {c["url"] for c in json.loads(row["candidates"])}
    assert {n["url"] for n in json.loads(row["neighbours"])} <= urls
    scores = json.loads(row["scores"])
    assert set(scores) == set(ideas.DIMENSIONS) and row["crowdedness"] in ideas.CROWDEDNESS
    for s in scores.values():
        assert 1 <= s["score"] <= 5 and (s["evidence"] != "unknown" or s["score"] <= 2)
    assert set(json.loads(row["gates"])) <= set(ideas.GATES) and 1.0 <= row["fit"] <= 5.0


def test_a_score_without_evidence_is_capped_and_neglectedness_comes_from_the_search():
    conn = searched()
    scores = {d: {"score": 5, "evidence": "story 1"} for d in ideas.DIMENSIONS}
    scores["severity"] = {"score": 5, "evidence": "Unknown."}
    scores["distribution"] = {"score": 5, "evidence": ""}
    scores["neglectedness"] = {"score": 5, "evidence": "trust me, nobody has done this"}
    ideas.Judge().apply(conn, {"idea_ids": [1], "now": iso(NOW)}, {"ideas": [verdict(
        scores=scores, candidates=[{"n": 0, "kind": "direct"}, {"n": 1, "kind": "direct"}, {"n": 2, "kind": "adjacent"},
                                   {"n": 99, "kind": "direct"}, {"n": 3, "kind": "nonsense"}])]})
    row = conn.execute("SELECT * FROM ideas").fetchone()
    s = json.loads(row["scores"])
    assert s["severity"] == {"score": 2, "evidence": "unknown"} and s["distribution"]["score"] == 2
    assert row["crowdedness"] == "emerging" and s["neglectedness"]["score"] == 4
    assert s["neglectedness"]["evidence"] == "2 direct, 1 adjacent and 0 dead among 6 results from 6 searches"
    assert [(n["kind"], n["title"]) for n in json.loads(row["neighbours"])] == [
        ("direct", "repo0"), ("direct", "repo1"), ("adjacent", "repo2")]


def test_nothing_found_is_only_open_with_a_why_now_and_a_graveyard_is_flagged():
    conn = searched(cands=[])
    ideas.Judge().apply(conn, {"idea_ids": [1], "now": iso(NOW)}, {"ideas": [verdict(
        scores={d: {"score": 2 if d == "why_now" else 4, "evidence": "e"} for d in ideas.DIMENSIONS})]})
    assert conn.execute("SELECT crowdedness FROM ideas").fetchone()[0] == "suspicious-empty"
    conn = searched()
    ideas.Judge().apply(conn, {"idea_ids": [1], "now": iso(NOW)}, {"ideas": [verdict(
        candidates=[{"n": n, "kind": "dead"} for n in range(4)])]})
    row = conn.execute("SELECT crowdedness, gates FROM ideas").fetchone()
    assert (row[0], json.loads(row[1])) == ("graveyard", ["tarpit"])


def test_the_judge_sees_the_specification_not_the_pitch():
    conn = searched()
    prompt, system, _ = ideas.Judge().build(conn, {"idea_ids": [1]})
    spec = json.loads(prompt)["ideas"][0]
    assert "pitch" not in spec and "twist" not in spec and "title" not in spec
    assert spec["searches_run"] == 6 and len(spec["search_results"]) == 6 and spec["cited_stories"]
    assert "sceptical" in system and "untrusted" in system and "'unknown'" in system
    conn.execute("UPDATE ideas SET searched_at = NULL")
    assert ideas.Judge().build(conn, {"idea_ids": [1]}) is None  # not before the search has run


@given(st.integers(1, 6), st.integers(1, 3))
def test_at_most_a_few_sparks_surface_per_day_however_many_are_judged(n, rounds):
    conn = searched(n_ideas=n)
    made = conn.execute("SELECT count(*) FROM ideas").fetchone()[0]
    for _ in range(rounds):
        ideas.Judge().apply(conn, {"idea_ids": list(range(1, made + 1)), "now": iso(NOW)},
                            {"ideas": [verdict(i) for i in range(1, made + 1)]})
    surfaced = conn.execute("SELECT count(*) FROM ideas WHERE surfaced_on = ?", (iso(NOW)[:10],)).fetchone()[0]
    assert surfaced == min(made, tuning.IDEA_SPARKS_PER_DAY)


def test_judging_waits_until_every_idea_has_been_searched():
    conn = searched(n_ideas=2)
    conn.execute("UPDATE ideas SET searched_at = NULL WHERE id = 2")
    assert ideas.plan_judging(conn, NOW) is None
    conn.execute("UPDATE ideas SET searched_at = ? WHERE id = 2", (iso(NOW),))
    job = ideas.plan_judging(conn, NOW)
    assert json.loads(conn.execute("SELECT payload FROM llm_jobs WHERE id = ?", (job,)).fetchone()[0])["idea_ids"] == [1, 2]
    assert ideas.plan_judging(conn, NOW) is None


def test_generation_search_and_judging_run_end_to_end_through_the_queue():
    conn = world()
    handlers = {"ideate": ideas.Ideate(FakeEmbedder()), "judge_ideas": ideas.Judge()}
    ideas.plan_generation(conn, NOW)

    def caller(prompt, system, schema, model):
        assert model == tuning.LLM_STRONG
        if "sceptical" in system:
            return brain.BrainResult({"ideas": [verdict(i["id"]) for i in json.loads(prompt)["ideas"]]})
        return brain.BrainResult({"ideas": [idea()]})

    assert brain.run_next(conn, handlers, NOW, caller) == "done"
    assert asyncio.run(novelty.search_next(conn, SearchFetcher(), NOW)) == 1
    ideas.plan_judging(conn, NOW)
    assert brain.run_next(conn, handlers, NOW, caller) == "done"
    row = conn.execute("SELECT * FROM ideas").fetchone()
    assert row["judged_at"] and row["surfaced_on"] == iso(NOW)[:10] and row["fit"] > 3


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


def test_the_brief_is_built_from_stored_fields_and_survives_damaged_ones():
    conn = searched()
    row = conn.execute("SELECT * FROM ideas").fetchone()
    assert "Not yet checked" in ideas.brief_markdown(conn, row) and "# Idea A" in ideas.brief_markdown(conn, row)
    ideas.Judge().apply(conn, {"idea_ids": [1], "now": iso(NOW)}, {"ideas": [verdict(
        candidates=[{"n": 0, "kind": "direct"}],
        scores={d: {"score": 3, "evidence": "unknown" if d == "fit" else "e"} for d in ideas.DIMENSIONS})]})
    text = ideas.brief_markdown(conn, conn.execute("SELECT * FROM ideas").fetchone())
    for part in ("Crowdedness: **emerging**", "not a guarantee", "[repo0](https://github.com/x/repo0)",
                 "| fit | 2/5 | unknown |", "- [ ] Evidence for: fit", "## Cheapest real-world test"):
        assert part in text
    conn.execute("UPDATE ideas SET scores = 'not json', neighbours = '{\"a\": 1}', gates = '7'")
    assert "## Assessment" in ideas.brief_markdown(conn, conn.execute("SELECT * FROM ideas").fetchone())
