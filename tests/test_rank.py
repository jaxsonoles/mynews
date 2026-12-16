"""Ranking laws: bounds, monotonicity, order-independence, and what Top may contain."""
import math

import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from mynews import rank, tuning
from mynews.rank import Candidate

count = st.integers(0, 500)
cover = st.floats(0, 500, allow_nan=False)
points = st.integers(0, 200_000)
sig = st.one_of(st.none(), st.integers(0, 10))
unit01 = st.floats(0, 1, allow_nan=False)
LANES = ["ai", "labs", "analysis", "papers", "code", "world", "ideas"]


@given(cover, points, count, sig)
def test_impact_is_bounded(d, p, r, s):
    assert 0.0 <= rank.impact(d, p, r, s) <= 1.0


@given(cover, points, count, sig, st.floats(0, 50, allow_nan=False), st.integers(0, 5000), st.integers(0, 50))
def test_impact_never_falls_when_any_signal_grows(d, p, r, s, dd, dp, dr):
    base = rank.impact(d, p, r, s)
    assert rank.impact(d + dd, p, r, s) >= base - 1e-12
    assert rank.impact(d, p + dp, r, s) >= base - 1e-12
    assert rank.impact(d, p, r + dr, s) >= base - 1e-12


@given(cover, points, count, st.integers(0, 9))
def test_a_higher_model_score_never_lowers_impact(d, p, r, s):
    assert rank.impact(d, p, r, s + 1) >= rank.impact(d, p, r, s)


def test_impact_extremes():
    assert rank.impact(0, 0, 0, None) == 0.0 and rank.impact(0, 0, 0, 0) == 0.0
    assert math.isclose(rank.impact(10**6, 10**9, 10**6, 10), 1.0)
    assert math.isclose(rank.impact(10**6, 10**9, 10**6, None), 1.0)


values = arrays(np.float64, st.integers(0, 40), elements=st.floats(-1e6, 1e6, allow_nan=False))


@given(values)
def test_percentiles_are_bounded_and_order_preserving(v):
    p = rank.percentiles(v)
    assert len(p) == len(v) and ((p >= 0) & (p <= 1)).all()
    for i in range(len(v)):
        for j in range(len(v)):
            if v[i] < v[j]:
                assert p[i] < p[j]
            elif v[i] == v[j]:
                assert p[i] == p[j]


@given(values, st.randoms())
def test_percentiles_follow_their_values_under_shuffling(v, rnd):
    order = list(range(len(v)))
    rnd.shuffle(order)
    assert np.allclose(rank.percentiles(v[order]), rank.percentiles(v)[order])


@given(values, st.floats(0.1, 100), st.floats(-1000, 1000))
def test_percentiles_ignore_scale_and_shift(v, scale, shift):
    assume(len(set(v.tolist())) == len(set((v * scale + shift).tolist())))
    assert np.allclose(rank.percentiles(v * scale + shift), rank.percentiles(v))


@given(st.lists(st.floats(-1e6, 1e6, allow_nan=False), min_size=2, max_size=40, unique=True))
def test_distinct_values_spread_evenly_from_zero_to_one(v):
    assert np.allclose(np.sort(rank.percentiles(np.array(v))), np.linspace(0, 1, len(v)))


@given(st.floats(0, 10_000, allow_nan=False), st.floats(0, 10_000, allow_nan=False),
       st.floats(1, 500, allow_nan=False))
def test_decay_halves_each_half_life_and_never_rises(a, b, half):
    assert rank.decay(0, half) == 1.0
    assert math.isclose(rank.decay(half, half), 0.5)
    assert math.isclose(rank.decay(a + half, half), rank.decay(a, half) / 2, rel_tol=1e-9, abs_tol=1e-300)
    near, far = sorted((a, b))
    assert rank.decay(near, half) >= rank.decay(far, half)
    assert rank.decay(-a, half) == 1.0


@given(unit01, unit01, unit01, unit01, st.floats(0, 500, allow_nan=False), st.sampled_from(LANES))
def test_top_score_is_bounded_and_monotone_in_relevance_and_impact(r1, r2, i1, i2, age, lane):
    lo_r, hi_r = sorted((r1, r2))
    lo_i, hi_i = sorted((i1, i2))
    assert 0.0 <= rank.top_score(hi_r, hi_i, age, lane) <= 1.0
    assert rank.top_score(hi_r, i1, age, lane) >= rank.top_score(lo_r, i1, age, lane)
    assert rank.top_score(r1, hi_i, age, lane) >= rank.top_score(r1, lo_i, age, lane)
    assert rank.top_score(r1, i1, age + 1, lane) <= rank.top_score(r1, i1, age, lane)


DIM = 8


@st.composite
def unit_rows(draw, lo=0, hi=12):
    n = draw(st.integers(lo, hi))
    m = draw(arrays(np.float64, (n, DIM), elements=st.floats(-1, 1, allow_nan=False)))
    norms = np.linalg.norm(m, axis=1)
    assume(bool((norms > 1e-3).all()))
    return m / norms[:, None]


@given(unit_rows(), unit_rows(hi=4), unit_rows(hi=2), unit_rows(hi=2))
def test_relevance_shapes_and_bounds(stories, pos, mute, anti):
    r = rank.relevance(stories, pos, np.ones(len(pos)), mute, anti)
    n = len(stories)
    assert len(r.score) == len(r.best) == len(r.muted) == n
    assert ((r.score >= 0) & (r.score <= 1)).all()
    assert all(-1 <= b < max(len(pos), 1) for b in r.best)
    if not len(mute):
        assert not r.muted.any()


@given(unit_rows(lo=2), unit_rows(lo=1, hi=4), st.randoms())
def test_relevance_follows_stories_under_shuffling(stories, pos, rnd):
    order = list(range(len(stories)))
    rnd.shuffle(order)
    none = np.zeros((0, DIM))
    a = rank.relevance(stories, pos, np.ones(len(pos)), none, none)
    b = rank.relevance(stories[order], pos, np.ones(len(pos)), none, none)
    assert np.allclose(b.score, a.score[order], atol=1e-6)


def test_relevance_prefers_the_story_nearest_a_profile_line():
    rng = np.random.default_rng(0)
    stories = rng.normal(size=(30, DIM))
    stories /= np.linalg.norm(stories, axis=1, keepdims=True)
    probe = stories[7:8]
    none = np.zeros((0, DIM))
    r = rank.relevance(stories, probe, np.ones(1), none, none)
    assert r.score[7] == 1.0 and r.best[7] == 0
    muted = rank.relevance(stories, np.zeros((0, DIM)), np.zeros(0), probe, none)
    assert muted.muted[7] and muted.muted.sum() <= 3


@st.composite
def labelled(draw):
    n = draw(st.integers(6, 30))
    x = draw(arrays(np.float64, (n, 4), elements=st.floats(-3, 3, allow_nan=False)))
    y = draw(arrays(np.float64, (n,), elements=st.sampled_from([0.0, 1.0])))
    return x, y


@given(labelled(), st.randoms())
def test_training_is_deterministic_and_ignores_row_order(data, rnd):
    x, y = data
    order = list(range(len(y)))
    rnd.shuffle(order)
    a, b = rank.train_logistic(x, y), rank.train_logistic(x[order], y[order])
    assert np.allclose(a, b, atol=1e-6)
    p = rank.predict_logistic(a, x)
    assert ((p > 0) & (p < 1)).all()


def test_the_model_learns_a_separable_preference():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(200, 6))
    y = (x[:, 0] > 0).astype(float)
    w = rank.train_logistic(x, y, l2=0.01)
    assert ((rank.predict_logistic(w, x) > 0.5) == (y == 1)).mean() > 0.95


@given(labelled())
def test_doubling_a_rows_weight_equals_repeating_the_row(data):
    x, y = data
    w = np.ones(len(y))
    w[0] = 2.0
    a = rank.train_logistic(x, y, weights=w)
    b = rank.train_logistic(np.vstack([x, x[:1]]), np.append(y, y[0]))
    assert np.allclose(a, b, atol=1e-6)


@st.composite
def candidates(draw):
    """Stories for Top. Scores are drawn; the vectors come from one drawn seed, because
    drawing 60 x 8 floats one at a time made these the slowest tests in the suite."""
    rows = draw(st.lists(st.tuples(st.sampled_from(LANES), unit01, unit01, unit01, st.booleans(),
                                   st.booleans()), max_size=60))
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    vecs = rng.normal(size=(len(rows), DIM))
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    return [Candidate(id=i + 1, lane=lane, score=score, relevance=rel, impact=imp, muted=muted,
                      vec=vecs[i] if has_vec else None)
            for i, (lane, score, rel, imp, muted, has_vec) in enumerate(rows)]


@given(candidates(), st.integers(0, 10**6))
def test_top_never_repeats_a_story_or_overflows(cands, seed):
    top = rank.assemble_top(cands, seed)
    ids = [i for i, _ in top]
    assert len(ids) == len(set(ids)) <= tuning.TOP_SLOTS
    assert set(ids) <= {c.id for c in cands}
    assert {label for _, label in top} <= {"for-you", "adjacent", "outside", "wildcard"}


@given(candidates(), st.integers(0, 10**6))
def test_muted_stories_need_overriding_impact(cands, seed):
    by_id = {c.id: c for c in cands}
    for sid, _ in rank.assemble_top(cands, seed):
        assert not by_id[sid].muted or by_id[sid].impact >= tuning.IMPACT_OVERRIDE


@given(candidates(), st.integers(0, 10**6))
def test_explore_slots_hold_what_their_label_says(cands, seed):
    by_id = {c.id: c for c in cands}
    top = rank.assemble_top(cands, seed)
    lo, hi = tuning.ADJACENT_BAND
    for sid, label in top:
        if label == "adjacent":
            assert lo <= by_id[sid].relevance < hi
        if label == "outside":
            assert by_id[sid].relevance < tuning.OUTSIDE_BELOW
    for label, limit in tuning.TOP_EXPLORE.items():
        assert sum(1 for _, lb in top if lb == label) <= limit


@given(candidates(), st.integers(0, 10**6))
def test_top_is_deterministic_and_fills_when_supply_allows(cands, seed):
    top = rank.assemble_top(cands, seed)
    assert top == rank.assemble_top(list(reversed(cands)), seed)
    live = [c for c in cands if not c.muted or c.impact >= tuning.IMPACT_OVERRIDE]
    exploit = tuning.TOP_SLOTS - sum(tuning.TOP_EXPLORE.values())
    lanes = {}
    for c in live:
        lanes[c.lane] = lanes.get(c.lane, 0) + 1
    reachable = sum(min(n, tuning.TOP_PER_LANE_CAP) for n in lanes.values())
    assert sum(1 for _, lb in top if lb == "for-you") == min(exploit, reachable)


@given(candidates())
def test_for_you_slots_come_out_best_first(cands):
    by_id = {c.id: c for c in cands}
    scores = [by_id[i].score for i, lb in rank.assemble_top(cands, 1) if lb == "for-you"]
    assert scores == sorted(scores, reverse=True)


def test_mmr_prefers_a_different_story_over_a_near_copy():
    a = np.array([1.0, 0, 0, 0, 0, 0, 0, 0])
    b = np.array([0.0, 1, 0, 0, 0, 0, 0, 0])
    cands = [Candidate(1, "ai", 1.0, 1, 1, False, a), Candidate(2, "ai", 0.95, 1, 1, False, a.copy()),
             Candidate(3, "ai", 0.80, 1, 1, False, b)]
    assert [c.id for c in rank.mmr(cands, 2, [])] == [1, 3]


# --- the big stories -------------------------------------------------------

words = st.sampled_from(["Skydive", "skydive", "Astra", "astra", "launch", "Launch", "OpenAI", "the", "new",
                         "Gemini", "review", "Review", "6.3", "AI"])
headlines = st.lists(words, min_size=1, max_size=8).map(" ".join)


@given(st.lists(headlines, max_size=20), st.randoms())
def test_names_ignore_headline_order_and_need_capitals(titles, rnd):
    found = rank.names(titles)
    shuffled = titles[:]
    rnd.shuffle(shuffled)
    assert rank.names(shuffled) == found
    later = {w for t in titles for w in t.split()[1:]}
    for name in found:
        assert any(w.casefold() == name and w[0].isupper() for w in later)
        assert len(name) >= 3 and not name.isdigit()


def test_a_name_must_stay_capitalised_and_the_first_word_does_not_count():
    titles = ["OpenAI ships Skydive", "Why Skydive matters", "Launch day for skydive fans", "Review of the launch"]
    found = rank.names(titles)
    assert "skydive" not in found          # one use in three is lower case
    assert "launch" not in found           # capitalised only as a first word
    assert "openai" not in found           # only ever a first word
    assert rank.names(titles, caps=0.6) >= {"skydive"}


@st.composite
def headline_items(draw):
    """Headlines for `threads`: story ids, name sets and unit vectors. Vectors are a few
    shared directions plus a little noise, so some pairs clear the link threshold."""
    n = draw(st.integers(0, 30))
    rows = draw(st.lists(st.tuples(st.integers(1, 12), st.frozensets(st.sampled_from("abcdefg"), max_size=3),
                                   st.integers(0, 3)), min_size=n, max_size=n))
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    base = rng.normal(size=(4, DIM))
    vecs = np.array([base[k] + rng.normal(scale=draw(st.sampled_from([0.0, 0.2, 0.5])), size=DIM)
                     for _, _, k in rows]).reshape(len(rows), DIM)
    if len(rows):
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    return [r[0] for r in rows], [r[1] for r in rows], vecs


@given(headline_items(), st.integers(1, 12), st.floats(0.5, 0.99))
def test_threads_are_reflexive_and_symmetric(items, max_df, cos):
    story_of, item_names, vecs = items
    found = rank.threads(story_of, item_names, vecs, max_df, cos)
    assert set(found) == set(story_of)
    for sid, members in found.items():
        assert sid in members and members <= set(story_of)
        for m in members:
            assert sid in found[m]


@given(headline_items(), st.integers(1, 12), st.floats(0.5, 0.99), st.randoms())
def test_threads_ignore_headline_order(items, max_df, cos, rnd):
    story_of, item_names, vecs = items
    order = list(range(len(story_of)))
    rnd.shuffle(order)
    again = rank.threads([story_of[i] for i in order], [item_names[i] for i in order],
                         vecs[order] if len(order) else vecs, max_df, cos)
    assert again == rank.threads(story_of, item_names, vecs, max_df, cos)


@given(headline_items(), st.integers(1, 12), st.floats(0.5, 0.99), st.floats(0, 0.3))
def test_a_stricter_threshold_never_joins_more(items, max_df, cos, more):
    story_of, item_names, vecs = items
    loose = rank.threads(story_of, item_names, vecs, max_df, cos)
    strict = rank.threads(story_of, item_names, vecs, max_df, min(cos + more, 1.0))
    assert all(strict[s] <= loose[s] for s in loose)


@given(headline_items(), st.floats(0.5, 0.99))
def test_headlines_without_shared_names_never_join(items, cos):
    story_of, _, vecs = items
    found = rank.threads(story_of, [frozenset()] * len(story_of), vecs, 100, cos)
    assert all(members == {sid} for sid, members in found.items())


def test_a_name_used_too_widely_links_nothing_and_the_rarest_name_leads():
    v = np.ones((4, DIM)) / math.sqrt(DIM)
    google = [frozenset({"google", "lyria"}), frozenset({"google", "gemini"}),
              frozenset({"google", "gemini"}), frozenset({"google"})]
    found = rank.threads([1, 2, 3, 4], google, v, max_df=10)
    # Lyria's own name is rarer than Google, so Google is not what links it; the two Gemini
    # stories share their rarest name; the headline naming only Google joins through it.
    assert found[1] == {1, 4} and found[2] == {2, 3, 4} and found[4] == {1, 2, 3, 4}
    assert rank.threads([1, 2, 3, 4], google, v, max_df=3)[4] == {4}


outlet_maps = st.dictionaries(st.integers(1, 8), st.dictionaries(
    st.sampled_from(["reuters.com", "openai.com", "techcrunch.com", "news.ycombinator.com", "blog.example"]),
    st.floats(0, 500, allow_nan=False), max_size=5), max_size=8)


@given(outlet_maps, st.frozensets(st.integers(1, 8)), st.frozensets(st.integers(1, 8)))
def test_reach_never_falls_as_a_thread_grows_and_counts_an_outlet_once(outlets, a, b):
    small, n_small = rank.reach(outlets, a)
    big, n_big = rank.reach(outlets, a | b)
    assert big >= small - 1e-12 and n_big >= n_small
    assert n_big == len({d for s in a | b for d in outlets.get(s, {})})
    assert 0.0 <= big <= n_big


@given(outlet_maps, st.frozensets(st.integers(1, 8)), st.floats(0, 100, allow_nan=False))
def test_older_coverage_never_weighs_more(outlets, members, extra):
    aged = {s: {d: age + extra for d, age in ds.items()} for s, ds in outlets.items()}
    assert rank.reach(aged, members)[0] <= rank.reach(outlets, members)[0] + 1e-12


@st.composite
def big_candidates(draw):
    """Candidates whose threads are symmetric, as `threads` makes them."""
    n = draw(st.integers(0, 25))
    rows = draw(st.lists(st.tuples(st.sampled_from(LANES), unit01, unit01, st.booleans()),
                         min_size=n, max_size=n))
    pairs = draw(st.lists(st.tuples(st.integers(1, max(n, 1)), st.integers(1, max(n, 1))), max_size=30))
    thread = {i: {i} for i in range(1, n + 1)}
    for a, b in pairs:
        if a <= n and b <= n:
            thread[a].add(b)
            thread[b].add(a)
    return [rank.BigCandidate(i + 1, lane, b, imp, muted, frozenset(thread[i + 1] - {i + 1}))
            for i, (lane, b, imp, muted) in enumerate(rows)]


@given(big_candidates(), st.frozensets(st.integers(1, 25), max_size=4))
def test_big_stories_are_distinct_threads_within_their_slots(cands, hidden):
    by = {c.id: c for c in cands}
    picked = rank.assemble_big(cands, set(hidden))
    assert len(picked) == len(set(picked))
    assert sum(1 for i in picked if by[i].lane == "world") <= tuning.BIG_SLOTS["world"]
    assert sum(1 for i in picked if by[i].lane != "world") <= tuning.BIG_SLOTS["tech"]
    for i in picked:
        assert not (by[i].thread | {i}) & hidden
        assert not by[i].muted or by[i].big >= tuning.IMPACT_OVERRIDE
        assert all(j not in by[i].thread for j in picked if j != i)


@given(big_candidates(), st.randoms())
def test_big_stories_ignore_candidate_order(cands, rnd):
    shuffled = cands[:]
    rnd.shuffle(shuffled)
    assert rank.assemble_big(shuffled) == rank.assemble_big(cands)


def test_a_newsletter_naming_two_launches_stands_for_neither():
    digest = rank.BigCandidate(1, "analysis", 0.9, 0.1, False, frozenset({2, 3}))
    skydive = rank.BigCandidate(2, "ai", 0.6, 0.6, False, frozenset({1}))
    gemini = rank.BigCandidate(3, "ai", 0.7, 0.62, False, frozenset({1}))
    assert rank.assemble_big([digest, skydive, gemini]) == [3, 2]


def test_an_outlet_weighs_by_its_newest_word_on_the_thread():
    outlets = {1: {"openai.com": 120.0}, 2: {"openai.com": 0.0, "blog.example": 72.0}}
    coverage, n = rank.reach(outlets, {1, 2}, half_life=72.0)
    assert n == 2 and coverage == pytest.approx(1.0 + 0.3 * 0.5)
    assert rank.reach(outlets, {1}, half_life=72.0)[0] == pytest.approx(0.5 ** (120 / 72))
