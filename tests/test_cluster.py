"""Clustering maths: the kernel, average linkage, and the join decision."""
import math

import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from mynews import tuning
from mynews.cluster import ActiveStories, average_similarity, join_threshold, pack, score, time_kernel, unpack

DIM = 16
finite = st.floats(-1.0, 1.0, allow_nan=False, width=32)


@st.composite
def unit_vectors(draw, n=None):
    """n unit vectors in R^DIM (n drawn from 1..6 when not given)."""
    n = n or draw(st.integers(1, 6))
    m = draw(arrays(np.float32, (n, DIM), elements=finite))
    norms = np.linalg.norm(m, axis=1)
    assume(bool((norms > 1e-3).all()))
    return (m / norms[:, None]).astype(np.float32)


hours = st.floats(0, 5000, allow_nan=False)


def test_kernel_is_one_at_zero_gap():
    assert time_kernel(0.0) == 1.0


@given(hours)
def test_kernel_is_symmetric_and_bounded(dt):
    k = time_kernel(dt)
    assert k == time_kernel(-dt)
    assert 0.0 <= k <= 1.0


@given(hours, hours)
def test_kernel_never_increases_with_the_gap(a, b):
    near, far = sorted((a, b))
    assert time_kernel(near) >= time_kernel(far)


def test_kernel_at_one_sigma_is_exp_minus_half():
    assert math.isclose(time_kernel(tuning.CLUSTER_SIGMA_HOURS), math.exp(-0.5))


@given(arrays(np.float32, (DIM,), elements=st.floats(-1e6, 1e6, allow_nan=False, width=32)))
def test_pack_unpack_round_trip(v):
    assert np.array_equal(unpack(pack(v)), v)


@given(unit_vectors(), unit_vectors(n=1))
def test_average_similarity_is_the_mean_cosine_to_members(members, probe):
    v = probe[0]
    expected = float(np.mean([m @ v for m in members]))
    got = average_similarity(members.sum(axis=0), len(members), v)
    assert math.isclose(got, expected, abs_tol=1e-5)
    assert -1.0 - 1e-5 <= got <= 1.0 + 1e-5


@given(unit_vectors(), unit_vectors(n=1), st.randoms())
def test_average_similarity_ignores_member_order(members, probe, rnd):
    order = list(range(len(members)))
    rnd.shuffle(order)
    a = average_similarity(members.sum(axis=0), len(members), probe[0])
    b = average_similarity(members[order].sum(axis=0), len(members), probe[0])
    assert math.isclose(a, b, abs_tol=1e-5)


@given(unit_vectors(n=1), st.integers(1, 20))
def test_a_story_of_identical_members_scores_one_against_itself(v, n):
    assert math.isclose(average_similarity(v[0] * n, n, v[0]), 1.0, abs_tol=1e-4)


@given(unit_vectors(), unit_vectors(n=1))
def test_average_linkage_never_exceeds_centroid_linkage(members, probe):
    """|sum| <= count, so the mean cosine is the stricter of the two rules."""
    s, v = members.sum(axis=0), probe[0]
    centroid = float(s @ v) / float(np.linalg.norm(s)) if np.linalg.norm(s) > 1e-6 else 0.0
    avg = average_similarity(s, len(members), v)
    assert abs(avg) <= abs(centroid) + 1e-5


def story_of(vectors: np.ndarray, ts: float = 0.0) -> ActiveStories:
    active = ActiveStories()
    active.add(1, vectors[0], 1, ts)
    for v in vectors[1:]:
        active.update(1, v, ts)
    return active


def test_empty_index_matches_nothing():
    assert ActiveStories().match(np.ones(DIM, dtype=np.float32), 0.0) is None


@given(unit_vectors(n=1))
def test_identical_item_at_the_same_time_joins(v):
    assert story_of(v).match(v[0], 0.0) == 1


@given(unit_vectors(n=1))
def test_opposite_item_never_joins(v):
    assert story_of(v).match(-v[0], 0.0) is None


def test_orthogonal_item_never_joins():
    a, b = np.zeros(DIM, dtype=np.float32), np.zeros(DIM, dtype=np.float32)
    a[0], b[1] = 1.0, 1.0
    assert story_of(a[None, :]).match(b, 0.0) is None


@given(unit_vectors(n=1), hours)
def test_identical_item_joins_exactly_when_the_kernel_clears_the_threshold(v, gap_hours):
    kernel = time_kernel(gap_hours)
    assume(abs(kernel - tuning.CLUSTER_JOIN) > 1e-3)  # stay off the float boundary
    joined = story_of(v).match(v[0], gap_hours * 3600.0) == 1
    assert joined == (kernel >= tuning.CLUSTER_JOIN)


@given(unit_vectors(), unit_vectors(n=1), hours, hours)
def test_joining_is_monotone_in_the_time_gap(members, probe, a, b):
    near, far = sorted((a, b))
    active = story_of(members)
    if active.match(probe[0], far * 3600.0) == 1:
        assert active.match(probe[0], near * 3600.0) == 1


@given(unit_vectors(), st.randoms())
def test_story_state_does_not_depend_on_arrival_order(members, rnd):
    order = list(range(len(members)))
    rnd.shuffle(order)
    a, b = story_of(members), story_of(members[order])
    assert a.counts == b.counts
    assert np.allclose(a.sums[0], b.sums[0], atol=1e-5)


@given(unit_vectors(), unit_vectors(n=1))
def test_match_picks_the_best_scoring_story(members, probe):
    active = ActiveStories()
    for i, m in enumerate(members):
        active.add(i + 1, m, 1, 0.0)
    scores = members @ probe[0]
    assume(abs(float(scores.max()) - tuning.CLUSTER_JOIN) > 1e-3)  # stay off the float boundary
    got = active.match(probe[0], 0.0)
    if scores.max() >= tuning.CLUSTER_JOIN:
        assert scores[got - 1] == scores.max()
    else:
        assert got is None


@given(unit_vectors(n=1), unit_vectors(n=1), st.integers(2, 30))
def test_a_story_of_k_copies_matches_exactly_like_one_copy(member, probe, k):
    """Size alone must not make a story more attractive: the score is a mean, not a sum."""
    one = story_of(member)
    many = story_of(np.repeat(member, k, axis=0))
    assume(abs(float(member[0] @ probe[0]) - tuning.CLUSTER_JOIN) > 1e-3)
    assert many.match(probe[0], 0.0) == one.match(probe[0], 0.0)


@given(unit_vectors(n=1), st.floats(1, 5000))
def test_an_older_item_does_not_move_a_story_back_in_time(v, hours_back):
    active = story_of(v, ts=0.0)
    active.update(1, v[0], -hours_back * 3600.0)
    assert active.last_ts == [0.0]
    assert active.match(v[0], 0.0) == 1


@st.composite
def indexes(draw):
    """A few stories of varying size, age and contributing sources."""
    active, spec = ActiveStories(), []
    for sid in range(1, draw(st.integers(1, 5)) + 1):
        members = draw(unit_vectors())
        ts = draw(st.floats(-60, 60)) * 3600.0
        srcs = draw(st.sets(st.sampled_from(["a", "b", "c"]), max_size=2))
        active.add(sid, members.sum(axis=0), len(members), ts, srcs)
        spec.append((sid, members.sum(axis=0), len(members), ts, srcs))
    return active, spec


@given(indexes(), unit_vectors(n=1), st.floats(-60, 60), st.sampled_from(["", "a", "b", "z"]))
def test_match_agrees_with_the_scalar_definition(index, probe, hours, source):
    """The vectorised `match` must be `score` and `join_threshold`, story by story."""
    active, spec = index
    ts, v = hours * 3600.0, probe[0]
    scored = [(score(vs, n, v, (t - ts) / 3600.0), sid, join_threshold(bool(source) and source in srcs))
              for sid, vs, n, t, srcs in spec]
    assume(all(abs(sc - need) > 1e-4 for sc, _, need in scored))  # stay off the float boundary
    passing = [(sc, sid) for sc, sid, need in scored if sc >= need]
    got = active.match(v, ts, source)
    if not passing:
        assert got is None
    else:
        best = max(sc for sc, _ in passing)
        assert got in {sid for sc, sid in passing if abs(sc - best) < 1e-6}


@given(unit_vectors(n=1), st.floats(tuning.CLUSTER_JOIN + 0.005, tuning.CLUSTER_SAME_SOURCE_JOIN - 0.005))
def test_a_second_article_from_the_same_outlet_needs_a_closer_match(v, cos):
    """Build a probe at an exact cosine to the story, between the two thresholds."""
    a = v[0].astype(np.float64)
    other = np.zeros(DIM)
    other[int(np.argmin(np.abs(a)))] = 1.0
    perp = other - (other @ a) * a
    perp /= np.linalg.norm(perp)
    probe = (cos * a + (1 - cos * cos) ** 0.5 * perp).astype(np.float32)
    active = ActiveStories()
    active.add(1, v[0], 1, 0.0, "reuters")
    assert active.match(probe, 0.0, "bbc") == 1
    assert active.match(probe, 0.0, "") == 1
    assert active.match(probe, 0.0, "reuters") is None


def test_a_vector_of_another_dimension_is_an_error_not_silent_zeroes():
    active = ActiveStories()
    a = np.zeros(DIM, dtype=np.float32)
    a[0] = 1.0
    active.add(1, a, 1, 0.0)
    with pytest.raises(ValueError):
        active.add(2, np.ones(DIM * 2, dtype=np.float32), 1, 0.0)
    assert active.match(a, 0.0) == 1 and len(active.ids) == 1     # the first story is untouched


@given(st.lists(st.tuples(st.integers(1, 12), st.sampled_from(["add", "update", "touch"]), st.floats(-50, 50)),
                max_size=200), st.integers(0, 2**32 - 1))
def test_the_in_place_index_agrees_with_a_plain_list_based_one(ops, seed):
    """Differential test: the preallocated matrix must behave exactly like the naive version."""
    rng = np.random.default_rng(seed)
    active, naive = ActiveStories(), {}
    for sid, op, hours in ops:
        v = rng.normal(size=DIM).astype(np.float32)
        v /= np.linalg.norm(v)
        ts = hours * 3600.0
        if op == "add" and sid not in naive:
            active.add(sid, v, 1, ts, "s")
            naive[sid] = [v.copy(), 1, ts]
        elif op == "update" and sid in naive:
            active.update(sid, v, ts, "s")
            naive[sid] = [naive[sid][0] + v, naive[sid][1] + 1, max(naive[sid][2], ts)]
        elif op == "touch":
            active.touch(sid, ts)
            if sid in naive:
                naive[sid][2] = max(naive[sid][2], ts)
    assert {i: (c, t) for i, (c, t, _) in active.state().items()} == {i: (n[1], n[2]) for i, n in naive.items()}
    for row, sid in enumerate(active.ids):
        assert np.allclose(active.sums[row], naive[sid][0], atol=1e-5)
    assert len(active.sums) == len(naive) and all((sid in active) == (sid in naive) for sid in range(1, 13))
