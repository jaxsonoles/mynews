"""Notifications to the phone: Web Push, decided without the model and sent by the worker.

What is worth a notification is read from what the worker has already worked out: a
big story that many outlets cover, a new story that closely matches an open problem,
today's idea, the daily brief, and the pipeline needing a human. Each becomes one row
in `notifications`, keyed so it is planned once. `schedule` (pure) decides what goes
out and when: never in quiet hours, at most so many a day, and whatever piles up
meanwhile goes out together as one notification.

The phone's push service (Google's or Apple's) relays the message over the internet,
so it arrives with the tailnet down. The payload is encrypted to the phone's own key
(RFC 8291) before it leaves the server: the push service sees only ciphertext. The API
never sends; it only records subscriptions and settings, and asks for a test.

Headlines are written by strangers. They are plain text here, cut to length, and never
pick where a tap leads: every link is built from an id.
"""
import json
import logging
import os
import re
import sqlite3
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import http_ece
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from py_vapid import Vapid02
from py_vapid.utils import b64urldecode, b64urlencode

from . import brain, learn, ranker, trust, tuning
from .timeutil import iso, parse

log = logging.getLogger("mynews.notify")

KINDS = ("big", "problem", "idea", "brief", "system")
TEST = "test"
TITLE_MAX = 90
BODY_MAX = 300
PAYLOAD_MAX = 3000                 # bytes of JSON; one encrypted record holds 4,079
# The push services browsers use. A subscription naming any other host is refused, so
# nothing written to the API can make the worker post to an address of its choosing.
PUSH_HOSTS = ("fcm.googleapis.com", "push.apple.com", "push.services.mozilla.com",
              "notify.windows.com")
_B64URL = re.compile(r"^[A-Za-z0-9_-]+={0,2}$")
# Text direction overrides can make a headline display as something else.
_KEEP_FORMAT = {"‍"}   # the zero-width joiner holds emoji sequences together


# --- text -------------------------------------------------------------------

def clean(value: object, limit: int) -> str:
    """Plain text for a notification: no control or format characters, whitespace
    collapsed, cut after a whole word. Anything that is not a string becomes ''."""
    if not isinstance(value, str):
        return ""
    kept = "".join(" " if unicodedata.category(c) == "Cc" else c for c in value
                   if unicodedata.category(c) != "Cf" or c in _KEEP_FORMAT)
    return brain.as_prose(kept, limit)


# --- settings ---------------------------------------------------------------

@dataclass(frozen=True)
class Prefs:
    kinds: frozenset[str] = frozenset(KINDS)
    quiet_start: int = tuning.NOTIFY_QUIET[0]   # local hour; equal hours mean no quiet time
    quiet_end: int = tuning.NOTIFY_QUIET[1]
    tz: str = "UTC"

    def as_json(self) -> dict:
        return {"kinds": {k: k in self.kinds for k in KINDS}, "quiet_start": self.quiet_start,
                "quiet_end": self.quiet_end, "tz": self.tz}


def valid_tz(name: object) -> str | None:
    if not isinstance(name, str) or not name or len(name) > 64 or name.startswith(("/", ".")):
        return None
    try:
        ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError, OSError):
        return None
    return name


def prefs_from(text: str | None) -> Prefs:
    """Settings from their stored JSON. Survives anything: a bad field keeps its default."""
    data = brain.json_dict(text)
    base = Prefs()
    kinds = data.get("kinds")
    chosen = base.kinds
    if isinstance(kinds, dict):
        chosen = frozenset(k for k in KINDS if kinds.get(k, True) is not False)

    def hour(v: object, default: int) -> int:
        return v if isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 23 else default

    return Prefs(chosen, hour(data.get("quiet_start"), base.quiet_start),
                 hour(data.get("quiet_end"), base.quiet_end), valid_tz(data.get("tz")) or base.tz)


def load_prefs(conn: sqlite3.Connection) -> Prefs:
    row = conn.execute("SELECT value FROM kv WHERE key = 'notify_prefs'").fetchone()
    return prefs_from(row[0] if row else None)


def save_prefs(conn: sqlite3.Connection, prefs: Prefs) -> None:
    conn.execute("INSERT INTO kv (key, value) VALUES ('notify_prefs', ?) ON CONFLICT (key) "
                 "DO UPDATE SET value = excluded.value", (json.dumps(prefs.as_json()),))


def in_quiet(hour: int, start: int, end: int) -> bool:
    """Whether a local hour falls in quiet time [start, end), which may run past midnight."""
    if start == end:
        return False
    return start <= hour < end if start < end else hour >= start or hour < end


# --- what goes out, and when (pure) ------------------------------------------

@dataclass(frozen=True)
class Pending:
    id: int
    kind: str
    created_at: datetime
    title: str
    body: str
    url: str


@dataclass(frozen=True)
class Plan:
    send: tuple[int, ...] = ()   # out now, as one notification
    drop: tuple[int, ...] = ()   # expired, or of a kind switched off


def schedule(pending: list[Pending], attempts: list[datetime], delivered: list[datetime],
             now: datetime, prefs: Prefs) -> Plan:
    """Which pending notifications go out now.

    `attempts` are the times of earlier pushes, `delivered` those that reached a phone;
    tests are in neither. A test goes out at once whatever the hour: the reader asked
    for it. Everything else waits out quiet hours, the gap after the last push and the
    daily cap, and is dropped once it is too old to be news.
    """
    expired = now - timedelta(hours=tuning.NOTIFY_EXPIRE_HOURS)
    drop = tuple(p.id for p in pending if p.kind != TEST
                 and (p.kind not in prefs.kinds or p.created_at < expired))
    live = [p for p in pending if p.id not in drop]
    tests = tuple(p.id for p in live if p.kind == TEST)
    if tests:
        return Plan(tests, drop)
    if not live or in_quiet(now.astimezone(ZoneInfo(prefs.tz)).hour, prefs.quiet_start, prefs.quiet_end):
        return Plan((), drop)
    day = now - timedelta(hours=24)
    if sum(1 for t in delivered if day < t <= now) >= tuning.NOTIFY_DAILY_CAP:
        return Plan((), drop)
    gap = now - timedelta(minutes=tuning.NOTIFY_MIN_GAP_MINUTES)
    if any(gap < t <= now for t in attempts):
        return Plan((), drop)
    order = {k: i for i, k in enumerate(KINDS)}
    live.sort(key=lambda p: (order.get(p.kind, len(KINDS)), p.created_at, p.id))
    return Plan(tuple(p.id for p in live), drop)


SHORT = {"big": "Big story", "problem": "Your problem", "idea": "Idea", "brief": "Brief",
         "system": "MyNews", TEST: "Test"}
PAGE = {"big": "/#top", "problem": "/#learn", "idea": "/#ideas", "brief": "/#top", "system": "/#profile"}


def compose(notes: list[Pending]) -> dict:
    """The one notification that carries these, in the order given. Several become a digest."""
    if len(notes) == 1:
        n = notes[0]
        return {"title": clean(n.title, TITLE_MAX) or "MyNews", "body": clean(n.body, BODY_MAX),
                "url": safe_url(n.url)}
    shown = notes[:tuning.NOTIFY_DIGEST_LINES]
    lines = [clean(f"{SHORT.get(n.kind, 'MyNews')}: {n.body or n.title}", 120) for n in shown]
    if len(notes) > len(shown):
        lines.append(f"and {len(notes) - len(shown)} more")
    kinds = {n.kind for n in notes}
    url = PAGE.get(next(iter(kinds)), "/#top") if len(kinds) == 1 else "/#top"
    return {"title": f"{len(notes)} new in MyNews", "body": "\n".join(lines)[:BODY_MAX * 2], "url": url}


def payload(message: dict, tag: str) -> bytes:
    """The message as sent: JSON within PAYLOAD_MAX bytes, the body shortened (after a whole
    word) until it fits. A push message holds about 4 KB once encrypted, and a headline of
    emoji is four bytes a character."""
    msg = dict(message, tag=tag)
    while True:
        data = json.dumps(msg, ensure_ascii=False).encode()
        if len(data) <= PAYLOAD_MAX or not msg["body"]:
            return data
        msg["body"] = clean(msg["body"], len(msg["body"]) * 2 // 3)


def safe_url(url: object) -> str:
    """A path in this app, or the front page. Never another site."""
    if isinstance(url, str) and url.startswith("/") and not url.startswith("//") and "\\" not in url \
            and len(url) <= 200 and not any(unicodedata.category(c) in ("Cc", "Cf", "Zs") for c in url):
        return url
    return "/"


# --- subscriptions ----------------------------------------------------------

def endpoint_ok(url: object) -> bool:
    """A push service's https address, and nothing else."""
    if not isinstance(url, str) or len(url) > 1000:
        return False
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return False
    host = (parts.hostname or "").lower()
    return (parts.scheme == "https" and port in (None, 443) and not parts.username
            and not parts.password and parts.netloc.lower() in (host, f"{host}:443")
            and any(host == h or host.endswith("." + h) for h in PUSH_HOSTS))


def key_ok(value: object, size: int) -> bool:
    if not isinstance(value, str) or not _B64URL.match(value) or len(value) > 200:
        return False
    try:
        raw = b64urldecode(value.encode())
    except ValueError:
        return False
    return len(raw) == size and (size != 65 or raw[0] == 4)


def device_name(user_agent: str) -> str:
    """A plain name for the device a subscription came from, to tell two apart."""
    ua = user_agent or ""
    for needle, name in (("iPhone", "iPhone"), ("iPad", "iPad"), ("Android", "Android"),
                         ("Macintosh", "Mac"), ("Windows", "Windows"), ("CrOS", "Chromebook"),
                         ("Linux", "Linux")):
        if needle in ua:
            return name
    return "Browser"


def subscribe(conn: sqlite3.Connection, endpoint: str, p256dh: str, auth: str, device: str,
              now: datetime) -> None:
    conn.execute(
        "INSERT INTO push_subscriptions (endpoint, p256dh, auth, device, created_at) VALUES (?, ?, ?, ?, ?) "
        "ON CONFLICT (endpoint) DO UPDATE SET p256dh = excluded.p256dh, auth = excluded.auth, "
        "device = excluded.device", (endpoint, p256dh, auth, device, iso(now)))


# --- keys and encryption ----------------------------------------------------

@dataclass(frozen=True)
class Sender:
    """This server's VAPID identity: what the push services check each request against."""
    vapid: Vapid02
    public_key: str    # base64url, uncompressed point: the browser's applicationServerKey
    contact: str


def contact_ok(contact: object) -> bool:
    """What the push services accept as `sub`: a mailto: address or an https URL."""
    return isinstance(contact, str) and re.fullmatch(r"mailto:[^@\s]+@[^@\s]+\.[^@\s]+|https://[^\s]+", contact) is not None


def try_sender(path: Path, contact: str) -> Sender | None:
    """The sender, or None with the reason logged. A broken key file or contact turns
    notifications off; it must never stop the feed."""
    try:
        if not contact_ok(contact):
            raise ValueError(f"MYNEWS_PUSH_CONTACT must be mailto:… or https://…, not {contact!r}")
        return load_sender(path, contact)
    except Exception:
        log.exception("notifications are off: cannot load the push key %s", path)
        return None


def load_sender(path: Path, contact: str) -> Sender:
    """The key pair, made on first use. The API and the worker may start together, so the
    file is written aside and linked into place: whoever links first wins, and both use it."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        pem = ec.generate_private_key(ec.SECP256R1()).private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.write(fd, pem)
            os.fsync(fd)       # never link an empty file into place after a power cut
        finally:
            os.close(fd)
        try:
            os.link(tmp, path)
        except FileExistsError:
            pass
        finally:
            tmp.unlink()
    key = serialization.load_pem_private_key(path.read_bytes(), password=None)
    if not isinstance(key, ec.EllipticCurvePrivateKey) or not isinstance(key.curve, ec.SECP256R1):
        raise ValueError(f"{path} is not a P-256 private key")
    public = key.public_key().public_bytes(serialization.Encoding.X962,
                                           serialization.PublicFormat.UncompressedPoint)
    return Sender(Vapid02(key), b64urlencode(public), contact)


def encrypt(payload: bytes, p256dh: str, auth: str) -> bytes:
    """RFC 8291: only the browser holding the subscription's private key can read it."""
    return http_ece.encrypt(payload, private_key=ec.generate_private_key(ec.SECP256R1()),
                            dh=b64urldecode(p256dh.encode()), auth_secret=b64urldecode(auth.encode()),
                            version="aes128gcm")


def headers(sender: Sender, endpoint: str, now: datetime, urgency: str = "normal") -> dict:
    parts = urlsplit(endpoint)
    # An hour is within every push service's limit (Apple's is the strictest).
    claims = {"aud": f"{parts.scheme}://{parts.hostname}", "sub": sender.contact,
              "exp": int(now.timestamp()) + 3600}
    return sender.vapid.sign(claims) | {
        "TTL": str(tuning.NOTIFY_TTL_HOURS * 3600), "Content-Encoding": "aes128gcm",
        "Content-Type": "application/octet-stream", "Urgency": urgency}


def outcome(status: int | None) -> str:
    """What a push service's answer means for the subscription and the notification."""
    if status is not None and 200 <= status < 300:
        return "ok"
    if status in (404, 410):
        return "gone"        # the phone unsubscribed, or the browser data was cleared
    if status is None or status == 429 or status >= 500:
        return "retry"
    return "error"           # 400, 403 (a bad VAPID token), 413: a fault at this end


# --- planning (reads the database, writes pending rows) -----------------------

_planned = {"at": None}


def _add(conn: sqlite3.Connection, key: str, kind: str, title: str, body: str, url: str,
         now: datetime, story_id: int | None = None) -> int:
    return conn.execute(
        "INSERT OR IGNORE INTO notifications (key, kind, title, body, url, story_id, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (key, kind, clean(title, TITLE_MAX), clean(body, BODY_MAX), safe_url(url), story_id, iso(now))).rowcount


def _headline(conn: sqlite3.Connection, story_id: int, fallback: str) -> str:
    """The headline the app shows: the most trusted outlet's."""
    rows = conn.execute("SELECT domain, title FROM items WHERE story_id = ? ORDER BY id", (story_id,)).fetchall()
    return max(rows, key=lambda r: trust.trust(r["domain"]))["title"] if rows else fallback


def _told(conn: sqlite3.Connection, story_ids: set[int]) -> bool:
    return conn.execute("SELECT 1 FROM notifications WHERE story_id IN (SELECT value FROM json_each(?))",
                        (json.dumps(sorted(story_ids)),)).fetchone() is not None


def plan(conn: sqlite3.Connection, now: datetime) -> int:
    """Record what is worth telling the reader, every few minutes. Nothing is planned
    while no device is subscribed, so turning notifications on does not release a
    backlog. Returns how many notifications were added."""
    if _planned["at"] and timedelta(0) <= now - _planned["at"] < timedelta(minutes=tuning.NOTIFY_PLAN_MINUTES):
        return 0
    _planned["at"] = now
    if not conn.execute("SELECT 1 FROM push_subscriptions").fetchone():
        return 0
    kinds = load_prefs(conn).kinds
    added = 0
    # Each kind on its own: one that fails (say, matching problems) must not cost the others.
    for kind, find in (("big", _plan_big), ("problem", _plan_problems), ("idea", _plan_ideas),
                       ("brief", _plan_brief), ("system", _plan_system)):
        if kind not in kinds:
            continue
        try:
            added += find(conn, now)
        except Exception:
            log.exception("planning %s notifications failed", kind)
    conn.commit()
    return added


def _fresh(now: datetime) -> str:
    return iso(now - timedelta(hours=tuning.NOTIFY_FRESH_HOURS))


def _plan_big(conn: sqlite3.Connection, now: datetime) -> int:
    fresh, added = _fresh(now), 0
    for sid in ranker.big(conn, now):
        s = conn.execute("SELECT id, title, thread, thread_outlets FROM stories WHERE id = ?", (sid,)).fetchone()
        if s is None or (s["thread_outlets"] or 0) < tuning.NOTIFY_BIG_MIN_OUTLETS:
            continue
        thread = {i for i in brain.json_list(s["thread"]) if isinstance(i, int)} | {sid}
        # The lead can be days old while the rest of its thread is still being written.
        latest = conn.execute("SELECT max(last_item_at) FROM stories WHERE id IN "
                              "(SELECT value FROM json_each(?))", (json.dumps(sorted(thread)),)).fetchone()[0]
        if (latest or "") < fresh or _told(conn, thread):
            continue
        added += _add(conn, f"big:{sid}", "big", f"Big story · {s['thread_outlets']} outlets",
                      _headline(conn, sid, s["title"]), f"/#read/{sid}", now, sid)
    return added


def _plan_problems(conn: sqlite3.Connection, now: datetime) -> int:
    fresh, added = _fresh(now), 0
    for p in learn.problem_matches(conn, now):
        for m in p["stories"]:
            s = conn.execute("SELECT first_seen_at FROM stories WHERE id = ?", (m["id"],)).fetchone()
            if not m["strong"] or s is None or s["first_seen_at"] < fresh or _told(conn, {m["id"]}):
                continue
            added += _add(conn, f"problem:{p['id']}:{m['id']}", "problem",
                          "On your open problem: " + clean(p["problem"], 60),
                          _headline(conn, m["id"], m["title"]), f"/#read/{m['id']}", now, m["id"])
    return added


def _plan_ideas(conn: sqlite3.Connection, now: datetime) -> int:
    """The ideas put forward today (a UTC day, as ideas.surface counts them)."""
    return sum(_add(conn, f"idea:{r['id']}", "idea", "Today's idea", f"{clean(r['title'], 80)}: {r['pitch']}",
                    "/#ideas", now)
               for r in conn.execute("SELECT id, title, pitch FROM ideas WHERE surfaced_on = ? AND status = 'spark'",
                                     (iso(now)[:10],)).fetchall())


def _plan_brief(conn: sqlite3.Connection, now: datetime) -> int:
    brief = learn.latest_brief(conn)
    if not brief or brief["created_at"] < _fresh(now):
        return 0
    return _add(conn, f"brief:{brief['day']}", "brief", "Today's brief",
                brief["headline"] or "The daily brief is ready.", "/#top", now)


def _plan_system(conn: sqlite3.Connection, now: datetime) -> int:
    """The pipeline needing a human. A usage-limit pause clears by itself and is left out."""
    added = 0
    until = brain.paused_until(conn, now)
    reason = brain.pause_reason(conn) if until else ""
    if until and reason.startswith(("login problem", "cannot run claude")):
        added += _add(conn, f"paused:{iso(until)}", "system", "Model calls are paused",
                      "The claude CLI on the server needs you to log in again. The feed keeps "
                      "working, without summaries or ideas, until you do.", "/#profile", now)
    down = iso(now - timedelta(hours=tuning.NOTIFY_SOURCE_DOWN_HOURS))
    # A source that has been down for longer than a few days is a known problem, not news.
    recent = iso(now - timedelta(hours=tuning.NOTIFY_SOURCE_DOWN_HOURS * 3))
    for r in conn.execute("SELECT id, last_ok_at, last_status FROM sources WHERE enabled = 1 "
                          "AND fail_count > 0 AND last_ok_at < ? AND last_ok_at >= ?", (down, recent)):
        added += _add(conn, f"source:{r['id']}:{r['last_ok_at']}", "system", "A source has stopped answering",
                      f"{r['id']} has failed for a day: {r['last_status'] or 'no answer'}", "/#profile", now)
    return added


def ask_for_test(conn: sqlite3.Connection, now: datetime) -> None:
    _add(conn, f"test:{iso(now)}:{os.urandom(4).hex()}", TEST, "MyNews",
         "Notifications are on. This is what one looks like.", "/#top", now)


# --- delivery (the only part that touches the network) -----------------------

def _times(conn: sqlite3.Connection, where: str, since: datetime) -> list[datetime]:
    return [parse(r[0]) for r in conn.execute(
        f"SELECT sent_at FROM pushes WHERE test = 0 AND sent_at >= ? {where}", (iso(since),))]


async def deliver(conn: sqlite3.Connection, fetcher, sender: Sender, now: datetime) -> str:
    """Send what `schedule` says is due to every subscribed device.

    The rows are marked sent and committed before the first request, and the results
    written after the last: the worker never waits on the network holding the write
    lock. If no device took it and the failures look temporary, the notifications go
    back to pending and are tried again after the usual gap.
    """
    subs = conn.execute("SELECT id, endpoint, p256dh, auth FROM push_subscriptions").fetchall()
    rows = conn.execute("SELECT id, kind, created_at, title, body, url FROM notifications "
                        "WHERE status = 'pending' ORDER BY id").fetchall()
    if not rows:
        return ""
    if not subs:
        conn.execute("UPDATE notifications SET status = 'dropped' WHERE status = 'pending'")
        conn.commit()
        return "no device"
    pending = [Pending(r["id"], r["kind"], parse(r["created_at"]), r["title"], r["body"], r["url"]) for r in rows]
    day = now - timedelta(hours=24)
    decision = schedule(pending, _times(conn, "", day), _times(conn, "AND delivered > 0", day),
                        now, load_prefs(conn))
    if decision.drop:
        conn.executemany("UPDATE notifications SET status = 'dropped' WHERE id = ?", [(i,) for i in decision.drop])
    if not decision.send:
        conn.commit()
        return ""
    by_id = {p.id: p for p in pending}
    chosen = [by_id[i] for i in decision.send]          # the schedule's order: most important first
    message = compose(chosen)
    is_test = all(p.kind == TEST for p in chosen)
    push_id = conn.execute("INSERT INTO pushes (sent_at, test, title, body) VALUES (?, ?, ?, ?)",
                           (iso(now), int(is_test), message["title"], message["body"])).lastrowid
    # 'sending' until the answers are in: a restart in between puts them back (recover).
    conn.executemany("UPDATE notifications SET status = 'sending', push_id = ? WHERE id = ?",
                     [(push_id, i) for i in decision.send])
    conn.commit()

    # Its own tag: a notification with the tag of one still unread would replace it unseen.
    data = payload(message, f"mynews-{push_id}")
    results = []
    for s in subs:
        try:
            body = encrypt(data, s["p256dh"], s["auth"])
            status, detail = await fetcher.push(s["endpoint"], body, headers(sender, s["endpoint"], now))
        except Exception as e:   # a malformed stored key must not stop the other devices
            status, detail = 400, f"{type(e).__name__}: {e}"
        results.append((s["id"], outcome(status), status, detail))

    for sub_id, verdict, status, detail in results:
        if verdict == "ok":
            conn.execute("UPDATE push_subscriptions SET last_ok_at = ?, last_error = '', fail_count = 0 "
                         "WHERE id = ?", (iso(now), sub_id))
        elif verdict == "gone":
            conn.execute("DELETE FROM push_subscriptions WHERE id = ?", (sub_id,))
        else:   # only a refusal counts toward forgetting the device; a timeout says nothing about it
            conn.execute("UPDATE push_subscriptions SET last_error = ?, fail_count = fail_count + ? "
                         "WHERE id = ?", (clean(f"{status or ''} {detail}", 200), int(verdict == "error"), sub_id))
    # A device refused this many times in a row (a key it no longer matches, say) is not
    # coming back: turning notifications on again makes a new subscription.
    conn.execute("DELETE FROM push_subscriptions WHERE fail_count >= ?", (tuning.NOTIFY_DEVICE_MAX_FAILS,))
    ok = sum(1 for r in results if r[1] == "ok")
    errors = "; ".join(clean(f"{r[2] or ''} {r[3]}", 80) for r in results if r[1] in ("retry", "error"))
    conn.execute("UPDATE pushes SET delivered = ?, failed = ?, error = ? WHERE id = ?",
                 (ok, len(results) - ok, errors[:300], push_id))
    retry = ok == 0 and any(r[1] == "retry" for r in results) and not is_test
    conn.execute("UPDATE notifications SET status = ?, push_id = ? WHERE push_id = ?",
                 ("pending", None, push_id) if retry else ("sent", push_id, push_id))
    conn.commit()
    if ok < len(results):
        log.warning("push %d: %d of %d devices took it: %s", push_id, ok, len(results), errors)
    return f"sent to {ok} of {len(results)}"


def recover(conn: sqlite3.Connection) -> int:
    """At startup: a push cut off by a restart is sent again. A phone may get it twice;
    losing it unseen would be worse."""
    ids = [r[0] for r in conn.execute("SELECT DISTINCT push_id FROM notifications WHERE status = 'sending'")]
    conn.executemany("UPDATE pushes SET error = 'interrupted by a restart' WHERE id = ?", [(i,) for i in ids])
    n = conn.execute("UPDATE notifications SET status = 'pending', push_id = NULL WHERE status = 'sending'").rowcount
    conn.commit()
    return n


def forget(conn: sqlite3.Connection, now: datetime) -> None:
    """The log keeps a month."""
    old = iso(now - timedelta(days=30))
    conn.execute("DELETE FROM notifications WHERE created_at < ?", (old,))
    conn.execute("DELETE FROM pushes WHERE sent_at < ? AND id NOT IN "
                 "(SELECT push_id FROM notifications WHERE push_id IS NOT NULL)", (old,))
