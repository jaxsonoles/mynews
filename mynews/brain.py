"""The model, behind a budget. The only module that spawns `claude`.

Two layers:
- `call` runs one `claude -p` on subscription auth and returns sanitised JSON.
- `enqueue` / `run_next` are the queue and ledger every other module goes through.
  They enforce a daily cap per model and pause everything when the CLI reports a
  usage limit or a login problem, because these calls share the owner's own Claude limits.
  A model with a fallback (`tuning.LLM_FALLBACK`) is swapped for it before anything pauses.

Model output is untrusted: `interpret` turns anything the CLI can print into
either a dict or one of two exceptions, and never raises anything else.
"""
import json
import os
import re
import sqlite3
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Callable, Protocol

from . import tuning
from .timeutil import day_start, iso, parse

MAX_PROMPT_BYTES = 400_000
# Phrases the CLI prints when the subscription is limited or logged out. Matched only
# on failure paths, against the CLI's own error text.
_LIMIT_MARKERS = ("session limit", "weekly limit", "usage limit", "limit reached", "rate limit",
                  "rate_limit", "(429)", "overloaded", "temporarily limiting", "hour limit",
                  "you've hit your")
_AUTH_MARKERS = ("login expired", "not logged in", "token revoked", "run /login",
                 "invalid api key", "oauth")


class BrainError(Exception):
    """This call failed; the job is marked failed and the queue carries on."""


class BrainPaused(Exception):
    """The subscription is limited or logged out; stop calling for a while.
    `auth` marks a login problem, which no other model can get around."""

    def __init__(self, reason: str, hours: float, auth: bool = False) -> None:
        super().__init__(reason)
        self.hours = hours
        self.auth = auth


@dataclass
class BrainResult:
    data: dict
    input_tokens: int = 0
    output_tokens: int = 0
    duration_ms: int = 0
    served_by: str = ""   # the model that wrote the answer, as the CLI reports it


def _int(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def _classify(text: str) -> Exception:
    low = text.lower()
    if any(m in low for m in _AUTH_MARKERS):
        return BrainPaused(f"login problem: {text[:160]}", tuning.LLM_PAUSE_HOURS_AUTH, auth=True)
    if any(m in low for m in _LIMIT_MARKERS):
        return BrainPaused(f"usage limit: {text[:160]}", tuning.LLM_PAUSE_HOURS_LIMIT)
    return BrainError(text[:300] or "empty response")


def _loads_object(text: str) -> dict | None:
    """Parse a JSON object out of text that may wrap it in prose or a code fence."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        value = json.loads(text[start:end + 1])
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def _served_by(envelope: dict, asked: tuple[str, ...] = ()) -> str:
    """The model that did the work. `modelUsage` also lists the CLI's own side calls, and a
    web search runs on a small model that can out-write the reviewer (it did on the first
    Opus 5.6 review: 2026-12-23, job 779, recorded as Haiku). So it is the model that was
    asked for when that one wrote anything, then its fallback; only without either is it
    the entry that wrote the most."""
    usage = envelope.get("modelUsage")
    if not isinstance(usage, dict):
        return ""
    wrote = {name: _int(u.get("outputTokens")) if isinstance(u, dict) else 0 for name, u in usage.items()}
    for want in asked:
        for name, out in wrote.items():
            if want and want in name and out > 0:
                return as_str(name, 80)
    best, most = "", -1
    for name, out in wrote.items():
        if out > most:
            best, most = name, out
    return as_str(best, 80)


def interpret(returncode: int, stdout: str, stderr: str, asked: tuple[str, ...] = ()) -> BrainResult:
    """Turn whatever the CLI printed into a result. Raises only BrainError or BrainPaused.
    `asked` is the model the call named and then its fallback, for `served_by`."""
    envelope = _loads_object(stdout)
    if envelope is None:
        raise _classify(f"{stdout.strip()} {stderr.strip()}".strip() or f"exit {returncode}")
    result_text = envelope.get("result") if isinstance(envelope.get("result"), str) else ""
    failed = (returncode != 0 or envelope.get("is_error") is True
              or envelope.get("subtype") not in (None, "success"))
    if failed:
        raise _classify(result_text or str(envelope.get("subtype") or f"exit {returncode}"))
    data = envelope.get("structured_output")
    if not isinstance(data, dict):
        data = _loads_object(result_text)
    if data is None:
        raise _classify(result_text or "no structured output")
    usage = envelope.get("usage") if isinstance(envelope.get("usage"), dict) else {}
    return BrainResult(
        data=data,
        input_tokens=(_int(usage.get("input_tokens")) + _int(usage.get("cache_creation_input_tokens"))
                      + _int(usage.get("cache_read_input_tokens"))),
        output_tokens=_int(usage.get("output_tokens")),
        duration_ms=_int(envelope.get("duration_ms")),
        served_by=_served_by(envelope, asked),
    )


def _subscription_env() -> dict[str, str]:
    """The environment for the CLI, without anything that would switch it to API billing.
    Rule 1 in code: a key left in the unit's environment file must not be used."""
    return {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}


def call(prompt: str, system: str, schema: dict, model: str, tools: str = "",
         max_turns: int = 0, timeout: int = 420) -> BrainResult:
    """One lean `claude -p` call. See CLAUDE.md rule 1 for why each flag is there.

    The prompt goes in on stdin: no argument-length limit, and it stays out of the
    process list. `tools` is empty for almost every call; the idea judge passes
    "WebSearch" so it can look for prior art itself. A model with a fallback gets it as
    `--fallback-model`, which the CLI uses while the model is busy; a usage limit on the
    model is handled in `run_next`.
    """
    if len(prompt.encode()) > MAX_PROMPT_BYTES:
        raise BrainError("prompt too long")
    args = ["claude", "-p", "--model", model, "--output-format", "json",
            "--json-schema", json.dumps(schema), "--system-prompt", system, "--tools", tools,
            "--no-session-persistence", "--disable-slash-commands", "--strict-mcp-config",
            "--mcp-config", '{"mcpServers":{}}', "--setting-sources", "project"]
    if fallback := tuning.LLM_FALLBACK.get(model):
        args += ["--fallback-model", fallback]
    if tools:
        args += ["--allowedTools", tools, "--permission-mode", "dontAsk",
                 "--max-turns", str(max_turns or 12)]
    try:
        with tempfile.TemporaryDirectory() as cwd:  # empty: no project CLAUDE.md is loaded
            proc = subprocess.run(args, cwd=cwd, input=prompt, capture_output=True, text=True,
                                  timeout=timeout, env=_subscription_env())
    except subprocess.TimeoutExpired:
        raise BrainError("timed out") from None
    except (FileNotFoundError, PermissionError) as e:
        raise BrainPaused(f"cannot run claude: {e}", tuning.LLM_PAUSE_HOURS_AUTH, auth=True) from None
    except OSError as e:
        raise BrainError(f"could not start claude: {e}") from None
    return interpret(proc.returncode, proc.stdout, proc.stderr, (model, fallback or ""))


# --- queue and ledger ------------------------------------------------------

class Handler(Protocol):
    model: str
    # Optional: `tools` (e.g. "WebSearch"), `max_turns` and `timeout` for calls that
    # use them. Absent means a plain, tool-less call.

    def build(self, conn: sqlite3.Connection, payload: dict) -> tuple[str, str, dict] | None:
        """Return (prompt, system, schema), or None when there is nothing left to do."""

    def apply(self, conn: sqlite3.Connection, payload: dict, data: dict) -> None:
        """Store the sanitised result. Must tolerate any dict."""


Caller = Callable[..., BrainResult]  # (prompt, system, schema, model[, tools, max_turns, timeout])


def daily_cap(model: str) -> int:
    return tuning.LLM_DAILY_CAP.get(model, 0)


def used_today(conn: sqlite3.Connection, model: str, now: datetime) -> int:
    return conn.execute(
        "SELECT count(*) FROM llm_jobs WHERE model = ? AND started_at >= ? AND called = 1",
        (model, day_start(now))).fetchone()[0]


def budget_left(conn: sqlite3.Connection, model: str, now: datetime) -> int:
    return max(0, daily_cap(model) - used_today(conn, model, now))


def paused_until(conn: sqlite3.Connection, now: datetime) -> datetime | None:
    row = conn.execute("SELECT value FROM kv WHERE key = 'llm_paused_until'").fetchone()
    if not row:
        return None
    until = parse(row[0])
    return until if until > now else None


def limited_until(conn: sqlite3.Connection, model: str, now: datetime) -> datetime | None:
    """While a model with a fallback is refused for a usage limit, its jobs go straight to
    the fallback, so no call is spent asking it again."""
    row = conn.execute("SELECT value FROM kv WHERE key = ?", (f"llm_limited_until:{model}",)).fetchone()
    if not row:
        return None
    until = parse(row[0])
    return until if until > now else None


def pause_reason(conn: sqlite3.Connection) -> str:
    row = conn.execute("SELECT value FROM kv WHERE key = 'llm_pause_reason'").fetchone()
    return row[0] if row else ""


def _set(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute("INSERT INTO kv (key, value) VALUES (?, ?) "
                 "ON CONFLICT (key) DO UPDATE SET value = excluded.value", (key, value))


def enqueue(conn: sqlite3.Connection, kind: str, payload: dict, model: str, priority: int,
            now: datetime) -> int:
    """Queue a job. Planners call `may_plan` first; this only records it."""
    cur = conn.execute(
        "INSERT INTO llm_jobs (kind, payload, model, priority, status, created_at) "
        "VALUES (?, ?, ?, ?, 'queued', ?)", (kind, json.dumps(payload), model, priority, iso(now)))
    conn.commit()
    return cur.lastrowid


def may_plan(conn: sqlite3.Connection, kind: str, now: datetime, gap_minutes: float,
             daily_cap: int) -> bool:
    """Whether a planner may queue another job of this kind right now.

    Every planner goes through this, so no kind can queue faster than its gap, more
    often than its daily cap, or while one of its jobs is still waiting or running.
    A job that fails or comes back incomplete therefore cannot be re-asked in a loop.
    """
    if conn.execute("SELECT 1 FROM llm_jobs WHERE kind = ? AND status IN ('queued', 'running')",
                    (kind,)).fetchone():
        return False
    row = conn.execute("SELECT count(*) AS today, max(created_at) AS last, "
                       "coalesce(sum(status = 'failed' AND error = 'interrupted'), 0) AS cut_short "
                       "FROM llm_jobs WHERE kind = ? AND created_at >= ?", (kind, day_start(now))).fetchone()
    # One job a day that a restart cut short does not use up its kind's cap: a deploy must
    # not cost a day's review. Only one, so a crash loop is still bounded, and the call it
    # made still counts against the model's budget.
    if row["today"] - min(row["cut_short"], 1) >= daily_cap:
        return False
    return not (row["last"] and row["last"] > iso(now - timedelta(minutes=gap_minutes)))


def recover(conn: sqlite3.Connection, now: datetime) -> int:
    """At start-up: a job left 'running' means the process died mid-call. Its call was
    already counted; it is marked failed so it is neither lost nor silently repeated."""
    n = conn.execute("UPDATE llm_jobs SET status = 'failed', error = 'interrupted', finished_at = ? "
                     "WHERE status = 'running'", (iso(now),)).rowcount
    conn.commit()
    return n


def run_next(conn: sqlite3.Connection, handlers: dict[str, Handler], now: datetime,
             caller: Caller = call) -> str | None:
    """Run the most urgent job that fits the budget. Returns its final status, or None.

    Lower `priority` runs first. A job whose model has no budget left today is
    skipped over, not failed: it runs tomorrow. A job whose model is refused for a usage
    limit is run on the model's fallback in the same pass, and counts against the budget
    of the model it was queued for; only when no model is left does the queue pause.
    """
    if paused_until(conn, now) is not None:
        return None
    job = None
    for row in conn.execute("SELECT * FROM llm_jobs WHERE status = 'queued' ORDER BY priority, id"):
        if budget_left(conn, row["model"], now) > 0:
            job = row
            break
    if job is None:
        return None

    handler = handlers.get(job["kind"])

    def finish(status: str, error: str = "", res: BrainResult | None = None, called: int = 0) -> str:
        conn.execute(
            "UPDATE llm_jobs SET status = ?, error = ?, started_at = ?, finished_at = ?, "
            "called = ?, input_tokens = ?, output_tokens = ?, duration_ms = ?, served_by = ? "
            "WHERE id = ?",
            (status, error[:300], iso(now), iso(now), called,
             res.input_tokens if res else 0, res.output_tokens if res else 0,
             res.duration_ms if res else 0, res.served_by if res else "", job["id"]))
        conn.commit()
        return status

    try:
        payload = json.loads(job["payload"])
        payload["run_at"] = iso(now)   # when it runs, which can be long after it was planned
        built = handler.build(conn, payload) if handler else None
    except Exception as e:
        conn.rollback()
        return finish("failed", f"build: {type(e).__name__}: {e}")
    if handler is None:
        return finish("failed", "no handler")
    if built is None:
        return finish("skipped")

    prompt, system, schema = built
    # Count the call BEFORE making it. If this process dies mid-call, the ledger already
    # shows it and the job is not queued any more, so a crash cannot repeat it for free.
    conn.execute("UPDATE llm_jobs SET status = 'running', called = 1, started_at = ? WHERE id = ?",
                 (iso(now), job["id"]))
    conn.commit()
    extra = ()
    if getattr(handler, "tools", ""):
        extra = (handler.tools, getattr(handler, "max_turns", 12), getattr(handler, "timeout", 420))
    models = [job["model"]]
    if fallback := tuning.LLM_FALLBACK.get(job["model"]):
        models = [fallback] if limited_until(conn, job["model"], now) else [job["model"], fallback]
    for i, model in enumerate(models):
        try:
            res = caller(prompt, system, schema, model, *extra)
            res.served_by = res.served_by or model
            break
        except BrainPaused as e:
            if not e.auth and i + 1 < len(models):
                # This model is limited; the next one may not be. Remember it, and try that now.
                _set(conn, f"llm_limited_until:{model}", iso(now + timedelta(hours=e.hours)))
                conn.commit()
                continue
            # Refused before any work was done: not counted, and the job waits for the pause to end.
            conn.execute("UPDATE llm_jobs SET status = 'queued', called = 0, started_at = NULL "
                         "WHERE id = ?", (job["id"],))
            _set(conn, "llm_paused_until", iso(now + timedelta(hours=e.hours)))
            _set(conn, "llm_pause_reason", str(e)[:300])
            conn.commit()
            return "paused"
        except BrainError as e:
            return finish("failed", str(e), called=1)
        except Exception as e:  # a caller bug must not take the worker down
            return finish("failed", f"{type(e).__name__}: {e}", called=1)

    try:
        handler.apply(conn, payload, res.data)
        conn.commit()
    except Exception as e:
        conn.rollback()
        return finish("failed", f"apply: {type(e).__name__}: {e}", res, called=1)
    return finish("done", res=res, called=1)


# --- sanitisers for model output -------------------------------------------

def as_str(value: Any, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    # A lone surrogate (from a "\ud800" escape) cannot be encoded, and would break every
    # response that carries it.
    text = " ".join(value.split()).encode("utf-8", "ignore").decode("utf-8")
    return text[:limit]


# A sentence end: its punctuation, any closing quote or bracket, then a space.
_SENTENCE_END = re.compile(r"""[.!?]["'”’)]*(?= )""")


def as_prose(value: Any, limit: int) -> str:
    """Text to be read as sentences. If too long, it ends at the last whole sentence that
    fits, or failing that after a whole word."""
    text = as_str(value, 10_000)
    if len(text) <= limit:
        return text
    ends = [m.end() for m in _SENTENCE_END.finditer(text) if m.end() <= limit]
    # Stopping after a very short first sentence would lose more than an ellipsis does.
    if ends and ends[-1] >= limit // 2:
        return text[:ends[-1]]
    room = max(limit - 1, 0)
    head = text[:room]
    if not text[room].isspace() and " " in head:
        head = head.rsplit(" ", 1)[0]
    return (head.rstrip(" ,;:") + "…")[:limit]


def as_int(value: Any, lo: int, hi: int, default: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:
        return default
    if value in (float("inf"), float("-inf")):
        return default
    return max(lo, min(hi, int(value)))


def as_index(value: Any, length: int) -> int:
    """A valid position in a list of `length`, or -1. Unlike as_int this never clamps:
    an out-of-range index from the model must not silently point at a real entry."""
    if isinstance(value, bool) or not isinstance(value, int):
        return -1
    return value if 0 <= value < length else -1


def as_enum(value: Any, allowed: tuple[str, ...], default: str) -> str:
    return value if isinstance(value, str) and value in allowed else default


def as_enum_list(value: Any, allowed: tuple[str, ...], limit: int) -> list[str]:
    if not isinstance(value, list):
        return []
    out: list[str] = []
    for v in value:
        if isinstance(v, str) and v in allowed and v not in out:
            out.append(v)
    return out[:limit]


def as_str_list(value: Any, max_items: int, max_len: int) -> list[str]:
    if not isinstance(value, list):
        return []
    out: list[str] = []
    for v in value:
        text = as_str(v, max_len)
        if text and text not in out:
            out.append(text)
    return out[:max_items]


def as_dict_list(value: Any, limit: int) -> list[dict]:
    if not isinstance(value, list):
        return []
    return [v for v in value if isinstance(v, dict)][:limit]


def json_list(text: str | None) -> list:
    """A stored JSON list, or [] for anything damaged."""
    try:
        value = json.loads(text or "[]")
    except ValueError:
        return []
    return value if isinstance(value, list) else []


def json_dict(text: str | None) -> dict:
    """A stored JSON object, or {} for anything damaged."""
    try:
        value = json.loads(text or "{}")
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}
