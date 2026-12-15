"""The model queue: output is untrusted, the daily cap is never exceeded, a pause stops everything."""
import json
from datetime import timedelta

import pytest
from hypothesis import given
from hypothesis import strategies as st

from mynews import brain, tuning
from mynews.brain import BrainError, BrainPaused, BrainResult

from .conftest import NOW, memory_db

json_values = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats() | st.text(max_size=30),
    lambda inner: st.lists(inner, max_size=4) | st.dictionaries(
        st.sampled_from(["result", "is_error", "subtype", "structured_output", "usage",
                         "input_tokens", "output_tokens", "duration_ms", "x"]), inner, max_size=6),
    max_leaves=20)


@given(st.integers(-5, 300), st.text(max_size=300), st.text(max_size=100))
def test_interpret_raises_only_its_two_errors_on_arbitrary_text(code, out, err):
    try:
        res = brain.interpret(code, out, err)
    except (BrainError, BrainPaused):
        return
    assert isinstance(res.data, dict)


@given(st.integers(-5, 300), json_values)
def test_interpret_raises_only_its_two_errors_on_arbitrary_json(code, value):
    try:
        res = brain.interpret(code, json.dumps(value), "")
    except (BrainError, BrainPaused):
        return
    assert isinstance(res.data, dict) and code == 0
    assert res.input_tokens >= 0 and res.output_tokens >= 0 and res.duration_ms >= 0


def envelope(**kw) -> str:
    return json.dumps({"type": "result", "subtype": "success", "is_error": False} | kw)


def test_structured_output_is_preferred_and_tokens_are_summed():
    res = brain.interpret(0, envelope(structured_output={"a": 1}, result="ignored", duration_ms=9,
                                      usage={"input_tokens": 2, "cache_creation_input_tokens": 40,
                                             "cache_read_input_tokens": 8, "output_tokens": 5}), "")
    assert (res.data, res.input_tokens, res.output_tokens, res.duration_ms) == ({"a": 1}, 50, 5, 9)


@pytest.mark.parametrize("text", ['{"a": 1}', '```json\n{"a": 1}\n```', 'Here you go: {"a": 1} hope it helps'])
def test_json_wrapped_in_prose_or_a_fence_is_still_read(text):
    assert brain.interpret(0, envelope(result=text), "").data == {"a": 1}


@pytest.mark.parametrize("text", ["plain prose", "[1, 2]", "", "{broken"])
def test_output_that_is_not_an_object_is_a_brain_error(text):
    with pytest.raises(BrainError):
        brain.interpret(0, envelope(result=text), "")


@pytest.mark.parametrize("text,hours", [
    ("You've hit your session limit · resets 3pm", tuning.LLM_PAUSE_HOURS_LIMIT),
    ("You've hit your weekly limit", tuning.LLM_PAUSE_HOURS_LIMIT),
    ("API Error: Repeated 529 Overloaded errors", tuning.LLM_PAUSE_HOURS_LIMIT),
    ("Login expired · Please run /login", tuning.LLM_PAUSE_HOURS_AUTH),
    ("Not logged in · Please run /login", tuning.LLM_PAUSE_HOURS_AUTH),
])
def test_limit_and_login_messages_pause_even_when_the_cli_reports_success(text, hours):
    # Some CLI errors arrive as subtype "success", exit 0, is_error true.
    with pytest.raises(BrainPaused) as e:
        brain.interpret(0, envelope(is_error=True, result=text), "")
    assert e.value.hours == hours
    with pytest.raises(BrainPaused):
        brain.interpret(1, text, "")


def test_other_failures_do_not_pause():
    with pytest.raises(BrainError):
        brain.interpret(0, envelope(subtype="error_max_turns", result="ran out of turns"), "")
    with pytest.raises(BrainError):
        brain.interpret(1, envelope(structured_output={"a": 1}), "")


# --- sanitisers ------------------------------------------------------------

@given(json_values, st.integers(0, 50))
def test_as_str_is_bounded_single_spaced_text(value, limit):
    out = brain.as_str(value, limit)
    assert isinstance(out, str) and len(out) <= limit and "\n" not in out and "  " not in out


@given(json_values, st.integers(-5, 5), st.integers(6, 20), st.integers(6, 20))
def test_as_int_always_lands_in_range_or_on_the_default(value, lo, hi, default):
    out = brain.as_int(value, lo, hi, default)
    assert isinstance(out, int) and (lo <= out <= hi or out == default)


@given(json_values, st.integers(0, 5))
def test_as_enum_list_is_a_bounded_duplicate_free_subset(value, limit):
    allowed = ("a", "b", "c")
    out = brain.as_enum_list(value, allowed, limit)
    assert len(out) <= limit and len(set(out)) == len(out) and set(out) <= set(allowed)


@given(st.lists(st.sampled_from(["a", "b", "zzz", 3, None]), max_size=8))
def test_as_enum_list_keeps_allowed_values_in_first_seen_order(values):
    want = list(dict.fromkeys(v for v in values if v in ("a", "b")))
    assert brain.as_enum_list(values, ("a", "b"), 10) == want


@given(json_values, st.integers(0, 4), st.integers(0, 20))
def test_as_str_list_is_bounded_in_both_dimensions(value, items, length):
    out = brain.as_str_list(value, items, length)
    assert len(out) <= items and all(0 < len(s) <= length for s in out)


@given(json_values)
def test_as_dict_list_only_holds_dicts(value):
    assert all(isinstance(v, dict) for v in brain.as_dict_list(value, 5))


# --- queue -----------------------------------------------------------------

class Echo:
    """A handler that records what it applied."""
    model = "haiku"

    def __init__(self):
        self.applied = []

    def build(self, conn, payload):
        return None if payload.get("skip") else (f"prompt {payload['n']}", "system", {"type": "object"})

    def apply(self, conn, payload, data):
        if payload.get("explode"):
            raise ValueError("bad data")
        self.applied.append(payload["n"])


def ok_caller(prompt, system, schema, model):
    return BrainResult({"ok": True}, input_tokens=10, output_tokens=5, duration_ms=7)


def drain(conn, handlers, caller=ok_caller, now=NOW, limit=500):
    statuses = []
    for _ in range(limit):
        status = brain.run_next(conn, handlers, now, caller)
        if status is None:
            return statuses
        statuses.append(status)
        if status == "paused":
            return statuses
    raise AssertionError("queue did not drain")


@given(st.lists(st.tuples(st.sampled_from(["haiku", "sonnet"]), st.integers(0, 9)), max_size=120))
def test_the_daily_cap_is_never_exceeded_and_nothing_is_lost(jobs):
    conn, h = memory_db(), Echo()
    for n, (model, priority) in enumerate(jobs):
        brain.enqueue(conn, "echo", {"n": n}, model, priority, NOW)
    statuses = drain(conn, {"echo": h})
    for model in ("haiku", "sonnet"):
        wanted = sum(1 for m, _ in jobs if m == model)
        ran = brain.used_today(conn, model, NOW)
        assert ran == min(wanted, brain.daily_cap(model))
        assert brain.budget_left(conn, model, NOW) == brain.daily_cap(model) - ran
        left = conn.execute("SELECT count(*) FROM llm_jobs WHERE model = ? AND status = 'queued'",
                            (model,)).fetchone()[0]
        assert left == wanted - ran
    assert statuses.count("done") == len(h.applied) == len(set(h.applied))


@given(st.lists(st.integers(0, 9), min_size=1, max_size=40))
def test_jobs_run_in_priority_then_arrival_order(priorities):
    conn, h = memory_db(), Echo()
    for n, p in enumerate(priorities):
        brain.enqueue(conn, "echo", {"n": n}, "haiku", p, NOW)
    drain(conn, {"echo": h})
    assert h.applied == [n for _, n in sorted((p, n) for n, p in enumerate(priorities))]


def test_the_cap_resets_on_the_next_utc_day():
    conn, h = memory_db(), Echo()
    for n in range(brain.daily_cap("sonnet") + 2):
        brain.enqueue(conn, "echo", {"n": n}, "sonnet", 1, NOW)
    assert len(drain(conn, {"echo": h})) == brain.daily_cap("sonnet")
    assert len(drain(conn, {"echo": h}, now=NOW + timedelta(days=1))) == 2


def test_a_usage_limit_pauses_everything_and_keeps_the_job():
    conn, h = memory_db(), Echo()
    for n in range(3):
        brain.enqueue(conn, "echo", {"n": n}, "haiku", 1, NOW)

    def limited(*a):
        raise BrainPaused("usage limit: hit your session limit", 3.0)

    assert brain.run_next(conn, {"echo": h}, NOW, limited) == "paused"
    assert brain.paused_until(conn, NOW) == NOW + timedelta(hours=3)
    assert "session limit" in brain.pause_reason(conn)
    assert brain.run_next(conn, {"echo": h}, NOW + timedelta(hours=2, minutes=59), ok_caller) is None
    assert brain.used_today(conn, "haiku", NOW) == 0  # a refused call does not count
    assert drain(conn, {"echo": h}, now=NOW + timedelta(hours=3)) == ["done"] * 3


def test_a_failed_call_counts_against_the_budget_and_the_queue_carries_on():
    conn, h = memory_db(), Echo()
    brain.enqueue(conn, "echo", {"n": 0}, "haiku", 1, NOW)
    brain.enqueue(conn, "echo", {"n": 1}, "haiku", 2, NOW)
    calls = iter([BrainError("garbage"), None])

    def flaky(*a):
        err = next(calls)
        if err:
            raise err
        return ok_caller(*a)

    assert drain(conn, {"echo": h}, flaky) == ["failed", "done"]
    assert brain.used_today(conn, "haiku", NOW) == 2 and h.applied == [1]


def test_jobs_with_nothing_to_do_or_a_bad_result_never_crash_the_queue():
    conn, h = memory_db(), Echo()
    brain.enqueue(conn, "echo", {"n": 0, "skip": True}, "haiku", 1, NOW)
    brain.enqueue(conn, "echo", {"n": 1, "explode": True}, "haiku", 2, NOW)
    brain.enqueue(conn, "nope", {"n": 2}, "haiku", 3, NOW)
    brain.enqueue(conn, "echo", {}, "haiku", 4, NOW)  # build raises KeyError
    assert drain(conn, {"echo": h}) == ["skipped", "failed", "failed", "failed"]
    assert brain.used_today(conn, "haiku", NOW) == 1  # only the job that reached the model


def test_dedupe_blocks_a_second_queued_copy_but_not_a_later_one():
    conn, h = memory_db(), Echo()
    assert brain.enqueue(conn, "echo", {"n": 0}, "haiku", 1, NOW, dedupe="k") is not None
    assert brain.enqueue(conn, "echo", {"n": 1}, "haiku", 1, NOW, dedupe="k") is None
    drain(conn, {"echo": h})
    assert brain.enqueue(conn, "echo", {"n": 2}, "haiku", 1, NOW, dedupe="k") is not None


def test_unknown_models_have_no_budget():
    conn = memory_db()
    brain.enqueue(conn, "echo", {"n": 0}, "opus-max", 1, NOW)
    assert brain.run_next(conn, {"echo": Echo()}, NOW, ok_caller) is None


def test_an_oversized_prompt_is_refused_before_spawning():
    with pytest.raises(BrainError):
        brain.call("x" * (brain.MAX_PROMPT_CHARS + 1), "s", {}, "haiku")


@given(json_values, st.integers(0, 12))
def test_as_index_never_points_outside_the_list_and_never_clamps(value, length):
    out = brain.as_index(value, length)
    assert out == -1 or (0 <= out < length and out == value and not isinstance(value, bool))


def test_as_index_examples():
    assert [brain.as_index(v, 3) for v in (0, 2, 3, -1, 99, True, "1", 1.0, None)] == [0, 2, -1, -1, -1, -1, -1, -1, -1]
