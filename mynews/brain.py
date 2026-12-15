"""The model, behind a budget. The only module that spawns `claude`.

Two layers:
- `call` runs one `claude -p` on subscription auth and returns sanitised JSON.
- `enqueue` / `run_next` are the queue and ledger every other module goes through.
  They enforce a daily cap per model and pause everything when the CLI reports a
  usage limit or a login problem, because these calls share the owner's own limits.

Model output is untrusted: `interpret` turns anything the CLI can print into
either a dict or one of two exceptions, and never raises anything else.
"""
import json
import sqlite3
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Callable, Protocol

from . import tuning
from .timeutil import iso, parse

MAX_PROMPT_CHARS = 100_000
_LIMIT_MARKERS = ("session limit", "weekly limit", "usage limit", "rate limit", "rate_limit",
                  "(429)", "overloaded", "temporarily limiting", "quota")
_AUTH_MARKERS = ("login expired", "not logged in", "token revoked", "run /login",
                 "authentication", "unauthorized", "invalid api key")


class BrainError(Exception):
    """This call failed; the job is marked failed and the queue carries on."""


class BrainPaused(Exception):
    """The subscription is limited or logged out; stop calling for a while."""

    def __init__(self, reason: str, hours: float) -> None:
        super().__init__(reason)
        self.hours = hours


@dataclass
class BrainResult:
    data: dict
    input_tokens: int = 0
    output_tokens: int = 0
    duration_ms: int = 0


def _int(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def _classify(text: str) -> Exception:
    low = text.lower()
    if any(m in low for m in _AUTH_MARKERS):
        return BrainPaused(f"login problem: {text[:160]}", tuning.LLM_PAUSE_HOURS_AUTH)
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


def interpret(returncode: int, stdout: str, stderr: str) -> BrainResult:
    """Turn whatever the CLI printed into a result. Raises only BrainError or BrainPaused."""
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
    )


def call(prompt: str, system: str, schema: dict, model: str, timeout: int = 420) -> BrainResult:
    """One lean `claude -p` call. See CLAUDE.md rule 1 for why each flag is there."""
    if len(prompt) > MAX_PROMPT_CHARS:
        raise BrainError("prompt too long")
    args = ["claude", "-p", prompt, "--model", model, "--output-format", "json",
            "--json-schema", json.dumps(schema), "--system-prompt", system, "--tools", "",
            "--no-session-persistence", "--disable-slash-commands", "--strict-mcp-config",
            "--mcp-config", '{"mcpServers":{}}', "--setting-sources", "project"]
    try:
        with tempfile.TemporaryDirectory() as cwd:  # empty: no project CLAUDE.md is loaded
            proc = subprocess.run(args, cwd=cwd, stdin=subprocess.DEVNULL, capture_output=True,
                                  text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise BrainError("timed out") from None
    except OSError as e:
        raise BrainPaused(f"cannot run claude: {e}", tuning.LLM_PAUSE_HOURS_AUTH) from None
    return interpret(proc.returncode, proc.stdout, proc.stderr)


# --- queue and ledger ------------------------------------------------------

class Handler(Protocol):
    model: str

    def build(self, conn: sqlite3.Connection, payload: dict) -> tuple[str, str, dict] | None:
        """Return (prompt, system, schema), or None when there is nothing left to do."""

    def apply(self, conn: sqlite3.Connection, payload: dict, data: dict) -> None:
        """Store the sanitised result. Must tolerate any dict."""


Caller = Callable[[str, str, dict, str], BrainResult]


def daily_cap(model: str) -> int:
    return tuning.LLM_DAILY_CAP.get(model, 0)


def used_today(conn: sqlite3.Connection, model: str, now: datetime) -> int:
    day = iso(now)[:10]
    return conn.execute(
        "SELECT count(*) FROM llm_jobs WHERE model = ? AND started_at >= ? AND called = 1",
        (model, f"{day}T00:00:00Z")).fetchone()[0]


def budget_left(conn: sqlite3.Connection, model: str, now: datetime) -> int:
    return max(0, daily_cap(model) - used_today(conn, model, now))


def paused_until(conn: sqlite3.Connection, now: datetime) -> datetime | None:
    row = conn.execute("SELECT value FROM kv WHERE key = 'llm_paused_until'").fetchone()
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
            now: datetime, dedupe: str | None = None) -> int | None:
    """Queue a job. With `dedupe`, a job of that key that is still queued is not repeated."""
    if dedupe is not None and conn.execute(
            "SELECT 1 FROM llm_jobs WHERE dedupe = ? AND status = 'queued'", (dedupe,)).fetchone():
        return None
    cur = conn.execute(
        "INSERT INTO llm_jobs (kind, payload, model, priority, status, dedupe, created_at) "
        "VALUES (?, ?, ?, ?, 'queued', ?, ?)",
        (kind, json.dumps(payload), model, priority, dedupe, iso(now)))
    conn.commit()
    return cur.lastrowid


def run_next(conn: sqlite3.Connection, handlers: dict[str, Handler], now: datetime,
             caller: Caller = call) -> str | None:
    """Run the most urgent job that fits the budget. Returns its final status, or None.

    Lower `priority` runs first. A job whose model has no budget left today is
    skipped over, not failed: it runs tomorrow.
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
            "called = ?, input_tokens = ?, output_tokens = ?, duration_ms = ? WHERE id = ?",
            (status, error[:300], iso(now), iso(now), called,
             res.input_tokens if res else 0, res.output_tokens if res else 0,
             res.duration_ms if res else 0, job["id"]))
        conn.commit()
        return status

    try:
        payload = json.loads(job["payload"])
        built = handler.build(conn, payload) if handler else None
    except Exception as e:
        conn.rollback()
        return finish("failed", f"build: {type(e).__name__}: {e}")
    if handler is None:
        return finish("failed", "no handler")
    if built is None:
        return finish("skipped")

    prompt, system, schema = built
    try:
        res = caller(prompt, system, schema, job["model"])
    except BrainPaused as e:
        # The job stays queued; nothing runs until the pause expires.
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
    text = " ".join(value.split())
    return text[:limit]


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
