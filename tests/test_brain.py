"""The model queue: output is untrusted, the daily cap is never exceeded, a pause stops everything."""
import json
from datetime import timedelta

import pytest
from hypothesis import given
from hypothesis import strategies as st

from mynews import brain, tuning
from mynews.brain import BrainError, BrainPaused, BrainResult

from mynews.timeutil import iso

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
    ("You've hit your 5-hour limit · resets 12:10am (UTC)", tuning.LLM_PAUSE_HOURS_LIMIT),  # seen live
    ("API Error: Repeated 529 Overloaded errors", tuning.LLM_PAUSE_HOURS_LIMIT),
    ("Login expired · Please run /login", tuning.LLM_PAUSE_HOURS_AUTH),
    ("Not logged in · Please run /login", tuning.LLM_PAUSE_HOURS_AUTH),
])
def test_limit_and_login_messages_pause_even_when_the_cli_reports_success(text, hours):
    # Some CLI errors arrive as subtype "success", exit 0, is_error true.
    with pytest.raises(BrainPaused) as e:
        brain.interpret(0, envelope(is_error=True, result=text), "")
    assert e.value.hours == hours
    assert e.value.auth == (hours == tuning.LLM_PAUSE_HOURS_AUTH)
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


@given(st.lists(st.tuples(st.sampled_from([tuning.LLM_FAST, tuning.LLM_STRONG]), st.integers(0, 9)), max_size=120))
def test_the_daily_cap_is_never_exceeded_and_nothing_is_lost(jobs):
    conn, h = memory_db(), Echo()
    for n, (model, priority) in enumerate(jobs):
        brain.enqueue(conn, "echo", {"n": n}, model, priority, NOW)
    statuses = drain(conn, {"echo": h})
    for model in (tuning.LLM_FAST, tuning.LLM_STRONG):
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
    for n in range(brain.daily_cap(tuning.LLM_STRONG) + 2):
        brain.enqueue(conn, "echo", {"n": n}, tuning.LLM_STRONG, 1, NOW)
    assert len(drain(conn, {"echo": h})) == brain.daily_cap(tuning.LLM_STRONG)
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


def test_unknown_models_have_no_budget():
    conn = memory_db()
    brain.enqueue(conn, "echo", {"n": 0}, "opus-max", 1, NOW)
    assert brain.run_next(conn, {"echo": Echo()}, NOW, ok_caller) is None


def test_an_oversized_prompt_is_refused_before_spawning():
    with pytest.raises(BrainError):
        brain.call("x" * (brain.MAX_PROMPT_BYTES + 1), "s", {}, "haiku")
    with pytest.raises(BrainError):  # the cap is in bytes: three-byte characters count as three
        brain.call("\u20ac" * (brain.MAX_PROMPT_BYTES // 3 + 1), "s", {}, "haiku")


def test_the_prompt_travels_on_stdin_and_tools_are_off_unless_asked(monkeypatch):
    seen = {}

    def fake_run(args, **kw):
        seen["args"], seen["input"], seen["cwd"] = args, kw.get("input"), kw.get("cwd")

        class Proc:
            returncode, stderr = 0, ""
            stdout = envelope(structured_output={"ok": True})
        return Proc()

    monkeypatch.setattr(brain.subprocess, "run", fake_run)
    brain.call("the prompt", "sys", {"type": "object"}, "haiku")
    args = seen["args"]
    assert seen["input"] == "the prompt" and "the prompt" not in args
    assert args[args.index("--tools") + 1] == "" and "--allowedTools" not in args and "--bare" not in args
    assert args[:2] == ["claude", "-p"] and "--no-session-persistence" in args
    assert "--fallback-model" not in args
    brain.call("p", "sys", {}, tuning.LLM_STRONG, "WebSearch", 9)
    args = seen["args"]
    assert args[args.index("--tools") + 1] == args[args.index("--allowedTools") + 1] == "WebSearch"
    assert args[args.index("--max-turns") + 1] == "9" and args[args.index("--permission-mode") + 1] == "dontAsk"
    assert args[args.index("--model") + 1] == tuning.LLM_STRONG
    assert args[args.index("--fallback-model") + 1] == tuning.LLM_FALLBACK[tuning.LLM_STRONG]


@pytest.mark.parametrize("error,pauses", [(FileNotFoundError("claude"), True), (PermissionError("x"), True),
                                          (OSError(7, "Argument list too long"), False)])
def test_only_a_missing_cli_pauses_other_launch_failures_fail_the_one_job(monkeypatch, error, pauses):
    def boom(*a, **kw):
        raise error

    monkeypatch.setattr(brain.subprocess, "run", boom)
    with pytest.raises(BrainPaused if pauses else BrainError):
        brain.call("p", "s", {}, "haiku")


def test_a_call_is_counted_before_it_is_made_so_a_crash_cannot_repeat_it_for_free():
    conn, h = memory_db(), Echo()
    brain.enqueue(conn, "echo", {"n": 0}, "haiku", 1, NOW)
    during = {}

    def crashing(prompt, system, schema, model):
        during["row"] = tuple(conn.execute("SELECT status, called FROM llm_jobs").fetchone())
        during["used"] = brain.used_today(conn, "haiku", NOW)
        raise KeyboardInterrupt  # the process dies mid-call

    with pytest.raises(KeyboardInterrupt):
        brain.run_next(conn, {"echo": h}, NOW, crashing)
    assert during == {"row": ("running", 1), "used": 1}
    # After the restart: counted, not queued, and not run again.
    assert brain.run_next(conn, {"echo": h}, NOW, ok_caller) is None
    assert brain.recover(conn, NOW) == 1 and brain.recover(conn, NOW) == 0
    assert tuple(conn.execute("SELECT status, called, error FROM llm_jobs").fetchone()) == ("failed", 1, "interrupted")
    assert brain.used_today(conn, "haiku", NOW) == 1 and h.applied == []


@given(st.lists(st.sampled_from(["ok", "fail", "pause", "tick"]), max_size=60), st.integers(1, 120), st.integers(1, 6))
def test_no_planner_can_outrun_its_gap_or_daily_cap_whatever_the_model_does(events, gap, cap):
    """Each event is one worker pass a minute apart: plan if allowed, then run one job."""
    conn, h = memory_db(), Echo()
    planned = []

    def caller(prompt, system, schema, model):
        kind = state["kind"]
        if kind == "fail":
            raise BrainError("garbage")
        if kind == "pause":
            raise BrainPaused("limit", 0.01)
        return ok_caller(prompt, system, schema, model)

    state = {}
    for minute, kind in enumerate(events):
        now = NOW.replace(hour=0, minute=0) + timedelta(minutes=minute)
        state["kind"] = kind
        if brain.may_plan(conn, "echo", now, gap, cap):
            brain.enqueue(conn, "echo", {"n": minute}, "haiku", 1, now)
            planned.append(minute)
        if kind != "tick":
            brain.run_next(conn, {"echo": h}, now, caller)
    assert len(planned) <= cap
    assert all(b - a >= gap for a, b in zip(planned, planned[1:]))
    assert conn.execute("SELECT count(*) FROM llm_jobs WHERE status IN ('queued', 'running')").fetchone()[0] <= 1


def test_a_refused_call_is_not_counted_and_keeps_its_place():
    conn, h = memory_db(), Echo()
    brain.enqueue(conn, "echo", {"n": 0}, "haiku", 1, NOW)

    def limited(*a):
        raise BrainPaused("usage limit", 1.0)

    assert brain.run_next(conn, {"echo": h}, NOW, limited) == "paused"
    assert tuple(conn.execute("SELECT status, called, started_at FROM llm_jobs").fetchone()) == ("queued", 0, None)
    assert brain.may_plan(conn, "echo", NOW + timedelta(hours=5), 1, 9) is False  # one is still waiting


@given(json_values, st.integers(0, 12))
def test_as_index_never_points_outside_the_list_and_never_clamps(value, length):
    out = brain.as_index(value, length)
    assert out == -1 or (0 <= out < length and out == value and not isinstance(value, bool))


def test_as_index_examples():
    assert [brain.as_index(v, 3) for v in (0, 2, 3, -1, 99, True, "1", 1.0, None)] == [0, 2, -1, -1, -1, -1, -1, -1, -1]


@given(st.text(alphabet=st.characters(), max_size=40), st.integers(0, 60))
def test_as_str_can_always_be_sent_as_utf8(value, limit):
    brain.as_str(value, limit).encode("utf-8")


def test_a_lone_surrogate_is_dropped_not_stored():
    assert brain.as_str("a\ud800b", 10) == "ab"


def test_the_cli_never_inherits_an_api_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-not-used")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "also-not-used")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "subscription")
    seen = {}

    def fake_run(args, **kw):
        seen.update(kw["env"])
        raise FileNotFoundError("claude")

    monkeypatch.setattr(brain.subprocess, "run", fake_run)
    with pytest.raises(brain.BrainPaused):
        brain.call("p", "s", {}, "haiku")
    assert "ANTHROPIC_API_KEY" not in seen and "ANTHROPIC_AUTH_TOKEN" not in seen
    assert seen["CLAUDE_CODE_OAUTH_TOKEN"] == "subscription" and "PATH" in seen


def test_one_job_cut_short_by_a_restart_does_not_use_up_its_kinds_cap_but_a_second_does():
    conn = memory_db()
    later = NOW + timedelta(hours=1)

    def cut_short():
        job = brain.enqueue(conn, "judge", {}, tuning.LLM_STRONG, priority=1, now=NOW)
        conn.execute("UPDATE llm_jobs SET status = 'running', called = 1, started_at = ? WHERE id = ?",
                     (iso(NOW), job))
        assert brain.recover(conn, NOW) == 1

    brain.enqueue(conn, "judge", {}, tuning.LLM_STRONG, priority=1, now=NOW)
    conn.execute("UPDATE llm_jobs SET status = 'done'")
    assert brain.may_plan(conn, "judge", later, 20, 2) and not brain.may_plan(conn, "judge", later, 20, 1)
    cut_short()
    assert brain.may_plan(conn, "judge", later, 20, 2)                         # forgiven: 1 done + 1 cut short
    assert not brain.may_plan(conn, "judge", NOW + timedelta(minutes=5), 20, 2)   # the gap still holds
    assert brain.budget_left(conn, tuning.LLM_STRONG, later) == tuning.LLM_DAILY_CAP[tuning.LLM_STRONG] - 1
    cut_short()
    assert not brain.may_plan(conn, "judge", later, 20, 2)                     # a second one is not: no crash loop
    conn.execute("UPDATE llm_jobs SET error = 'timed out' WHERE error = 'interrupted'")
    assert not brain.may_plan(conn, "judge", later, 20, 3)                     # an ordinary failure always counts


_words = st.lists(st.text("abcdefg'", min_size=1, max_size=9), min_size=1, max_size=60)


@given(_words, st.sets(st.integers(0, 59)), st.integers(0, 200))
def test_prose_is_never_cut_inside_a_word(words, stops, limit):
    text = " ".join(w + "." if i in stops else w for i, w in enumerate(words))
    out = brain.as_prose(text, limit)
    assert len(out) <= limit
    assert out == brain.as_prose(out, limit)
    if len(text) <= limit:
        assert out == text
        return
    body = out.removesuffix("…")
    assert text.startswith(body)
    # What follows the cut is a space, unless not even one word fitted.
    assert text[len(body)] == " " or " " not in text[:max(limit - 1, 0)]


def test_prose_prefers_whole_sentences_and_keeps_most_of_the_text():
    assert brain.as_prose("One two three. Four five six. Seven", 32) == "One two three. Four five six."
    assert brain.as_prose("Yes. " + "word " * 40, 60).endswith("word…")
    assert brain.as_prose('He said "no." Then he left the room', 20) == 'He said "no."'


@given(st.one_of(st.none(), st.integers(), st.text(), st.lists(st.text())), st.integers(0, 50))
def test_prose_survives_anything(value, limit):
    assert len(brain.as_prose(value, limit)) <= limit


# --- the strong tier's fallback ----------------------------------------------

STRONG, FALLBACK = tuning.LLM_STRONG, tuning.LLM_FALLBACK[tuning.LLM_STRONG]


def test_the_strong_tier_falls_back_and_the_fast_tier_does_not():
    assert STRONG != FALLBACK and FALLBACK not in tuning.LLM_FALLBACK
    assert tuning.LLM_FAST not in tuning.LLM_FALLBACK


def test_the_model_that_wrote_the_answer_is_recorded():
    usage = {"claude-haiku-5-5": {"outputTokens": 16}, "claude-opus-5-5": {"outputTokens": 53}}
    assert brain.interpret(0, envelope(structured_output={}, modelUsage=usage), "").served_by == "claude-opus-5-5"
    for junk in (None, [], "opus", {"x": None}, {"x": {"outputTokens": "9"}}):
        assert brain.interpret(0, envelope(structured_output={}, modelUsage=junk), "").served_by in ("", "x")


@given(json_values)
def test_any_model_usage_gives_a_short_string(value):
    res = brain.interpret(0, envelope(structured_output={}, modelUsage=value), "")
    assert isinstance(res.served_by, str) and len(res.served_by) <= 80
    asked = brain.interpret(0, envelope(structured_output={}, modelUsage=value), "", ("opus", ""))
    assert isinstance(asked.served_by, str) and len(asked.served_by) <= 80


def test_a_search_helper_that_writes_more_is_not_the_model_that_answered():
    # Job 779 on 2026-12-23: a review asked of Opus 5.6, whose web searches ran on Haiku.
    usage = {"claude-haiku-5-5": {"outputTokens": 9000}, "claude-opus-5-6": {"outputTokens": 3900}}
    out = envelope(structured_output={}, modelUsage=usage)
    assert brain.interpret(0, out, "", ("claude-opus-5-6", "sonnet")).served_by == "claude-opus-5-6"
    assert brain.interpret(0, out, "", ("opus", "sonnet")).served_by == "claude-opus-5-6"   # an alias
    # The model asked for wrote nothing and the fallback did: the fallback answered.
    usage = {"claude-haiku-5-5": {"outputTokens": 9000}, "claude-sonnet-5-5": {"outputTokens": 40},
             "claude-opus-5-6": {"outputTokens": 0}}
    out = envelope(structured_output={}, modelUsage=usage)
    assert brain.interpret(0, out, "", ("claude-opus-5-6", "sonnet")).served_by == "claude-sonnet-5-5"
    # Neither is there: as before, whoever wrote the most.
    assert brain.interpret(0, out, "", ("gpt", "")).served_by == "claude-haiku-5-5"


@given(st.dictionaries(st.sampled_from(["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-6", "x"]),
                       st.integers(0, 10**6), max_size=4),
       st.sampled_from(["claude-opus-5-6", "opus", "sonnet", "haiku"]))
def test_the_model_asked_for_is_named_whenever_it_wrote_anything(wrote, want):
    usage = {name: {"outputTokens": n} for name, n in wrote.items()}
    out = envelope(structured_output={}, modelUsage=usage)
    named = brain.interpret(0, out, "", (want, "")).served_by
    if any(want in name and n > 0 for name, n in wrote.items()):
        assert want in named
    else:   # without it, asking changes nothing
        assert named == brain.interpret(0, out, "").served_by


def test_call_tells_interpret_which_model_it_asked(monkeypatch):
    usage = {"claude-haiku-5-5": {"outputTokens": 900}, "claude-opus-5-6": {"outputTokens": 30}}

    class Proc:
        returncode, stderr = 0, ""
        stdout = envelope(structured_output={"a": 1}, modelUsage=usage)

    monkeypatch.setattr(brain.subprocess, "run", lambda *a, **k: Proc())
    assert brain.call("p", "sys", {}, "claude-opus-5-6").served_by == "claude-opus-5-6"
    assert brain.call("p", "sys", {}, tuning.LLM_FAST).served_by == "claude-haiku-5-5"


def scripted(outcomes, asked):
    """A caller that answers each call with the next outcome and records the model asked for."""
    def caller(prompt, system, schema, model):
        asked.append(model)
        kind = outcomes.pop(0) if outcomes else "ok"
        if kind == "limit":
            raise BrainPaused("usage limit: you've hit your limit", 3.0)
        if kind == "auth":
            raise BrainPaused("login problem", 12.0, auth=True)
        if kind == "fail":
            raise BrainError("garbage")
        return ok_caller(prompt, system, schema, model)
    return caller


def test_a_limited_strong_model_hands_the_job_to_its_fallback_in_the_same_pass():
    conn, h, asked = memory_db(), Echo(), []
    brain.enqueue(conn, "echo", {"n": 0}, STRONG, 1, NOW)
    brain.enqueue(conn, "echo", {"n": 1}, STRONG, 1, NOW)
    caller = scripted(["limit"], asked)
    assert brain.run_next(conn, {"echo": h}, NOW, caller) == "done"
    assert asked == [STRONG, FALLBACK] and brain.paused_until(conn, NOW) is None
    assert brain.used_today(conn, STRONG, NOW) == 1          # one call, on the queued model's budget
    assert conn.execute("SELECT served_by FROM llm_jobs WHERE id = 1").fetchone()[0] == FALLBACK
    # While the strong model is limited, its jobs go straight to the fallback...
    assert brain.run_next(conn, {"echo": h}, NOW + timedelta(hours=1), caller) == "done"
    assert asked == [STRONG, FALLBACK, FALLBACK]
    # ...and once the limit has passed, it is asked again.
    brain.enqueue(conn, "echo", {"n": 2}, STRONG, 1, NOW)
    assert brain.run_next(conn, {"echo": h}, NOW + timedelta(hours=3), caller) == "done"
    assert asked[-1] == STRONG and h.applied == [0, 1, 2]


def test_a_login_problem_pauses_without_trying_the_fallback():
    conn, h, asked = memory_db(), Echo(), []
    brain.enqueue(conn, "echo", {"n": 0}, STRONG, 1, NOW)
    assert brain.run_next(conn, {"echo": h}, NOW, scripted(["auth"], asked)) == "paused"
    assert asked == [STRONG] and brain.used_today(conn, STRONG, NOW) == 0
    assert brain.limited_until(conn, STRONG, NOW) is None


def test_when_the_fallback_is_limited_too_everything_pauses_and_nothing_is_counted():
    conn, h, asked = memory_db(), Echo(), []
    brain.enqueue(conn, "echo", {"n": 0}, STRONG, 1, NOW)
    assert brain.run_next(conn, {"echo": h}, NOW, scripted(["limit", "limit"], asked)) == "paused"
    assert asked == [STRONG, FALLBACK] and brain.paused_until(conn, NOW) is not None
    assert tuple(conn.execute("SELECT status, called FROM llm_jobs").fetchone()) == ("queued", 0)


@given(st.lists(st.sampled_from(["ok", "limit", "auth", "fail"]), max_size=40),
       st.lists(st.sampled_from([tuning.LLM_FAST, STRONG]), min_size=1, max_size=12))
def test_whatever_the_models_answer_a_job_tries_at_most_its_fallback_and_is_counted_once(outcomes, models):
    conn, h, asked = memory_db(), Echo(), []
    for n, model in enumerate(models):
        brain.enqueue(conn, "echo", {"n": n}, model, 1, NOW)
    caller = scripted(list(outcomes), asked)
    for minute in range(60):
        now = NOW + timedelta(minutes=minute)
        job = next((r for r in conn.execute("SELECT id, model FROM llm_jobs WHERE status = 'queued' "
                                            "ORDER BY priority, id") if brain.budget_left(conn, r["model"], now)),
                   None)
        before = len(asked)
        status = brain.run_next(conn, {"echo": h}, now, caller)
        if status is None:
            continue
        tried = asked[before:]
        allowed = [job["model"], tuning.LLM_FALLBACK.get(job["model"])]
        assert 1 <= len(tried) <= 2 and tried in (allowed[:1], allowed[1:2], allowed)
        row = conn.execute("SELECT status, called, served_by FROM llm_jobs WHERE id = ?", (job["id"],)).fetchone()
        if status == "paused":
            assert tuple(row) == ("queued", 0, "")
            conn.execute("DELETE FROM kv WHERE key = 'llm_paused_until'")
        else:
            assert row["called"] == 1 and row["status"] == status
            assert row["served_by"] == (tried[-1] if status == "done" else "")
    for model in (tuning.LLM_FAST, STRONG):
        assert brain.used_today(conn, model, NOW + timedelta(hours=1)) <= brain.daily_cap(model)
    assert FALLBACK not in {r[0] for r in conn.execute("SELECT model FROM llm_jobs")}
