"""Notifications: the schedule's laws, the text and address checks, the encryption, and
delivery against a fake push service. No network."""
import asyncio
import json
import os
import stat
import unicodedata
from datetime import timedelta
from zoneinfo import ZoneInfo

import http_ece
import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature
from hypothesis import given
from hypothesis import strategies as st
from py_vapid.utils import b64urldecode, b64urlencode

from mynews import notify, tuning, worker
from mynews.fetch import FetchResult
from mynews.notify import KINDS, TEST, Pending, Prefs
from mynews.timeutil import iso

from .conftest import NOW, FakeEmbedder, memory_db

# --- quiet hours ------------------------------------------------------------

hours = st.integers(0, 23)


@given(hours, hours)
def test_quiet_time_lasts_exactly_from_start_to_end(start, end):
    quiet = sum(notify.in_quiet(h, start, end) for h in range(24))
    assert quiet == (end - start) % 24      # equal hours: no quiet time at all


@given(hours, hours, hours)
def test_swapping_start_and_end_gives_the_other_hours(h, start, end):
    if start != end:
        assert notify.in_quiet(h, start, end) != notify.in_quiet(h, end, start)


# --- the schedule -----------------------------------------------------------

def pending(i, kind="big", minutes_ago=0):
    return Pending(i, kind, NOW - timedelta(minutes=minutes_ago), f"Title {i}", f"Body {i}", f"/#read/{i}")


OPEN = Prefs(quiet_start=0, quiet_end=0)    # never quiet


prefs_st = st.builds(Prefs, kinds=st.frozensets(st.sampled_from(KINDS)), quiet_start=hours, quiet_end=hours,
                     tz=st.sampled_from(["UTC", "America/Chicago", "Asia/Kolkata", "Pacific/Chatham"]))


@given(
    arrivals=st.lists(st.tuples(st.integers(0, 3 * 24 * 60), st.sampled_from(KINDS + (TEST,))), max_size=60),
    failures=st.lists(st.booleans(), max_size=60),
    prefs=prefs_st,
    tick=st.integers(1, 30),
)
def test_the_schedule_keeps_every_promise_over_three_days(arrivals, failures, prefs, tick):
    """Simulate the worker: notifications arrive, the schedule runs every few minutes,
    some pushes fail and come back. Whatever happens: nothing goes out in quiet hours,
    never more than the cap a day, never two pushes within the gap, never a switched-off
    kind, nothing stale, and every notification ends exactly once."""
    tz = ZoneInfo(prefs.tz)
    arriving = sorted((NOW + timedelta(minutes=m), k, i) for i, (m, k) in enumerate(arrivals))
    waiting: dict[int, Pending] = {}
    sent, dropped = {}, set()
    attempts, delivered = [], []
    fail = iter(failures)
    t = NOW
    while t <= NOW + timedelta(days=3, hours=13):
        while arriving and arriving[0][0] <= t:
            at, kind, i = arriving.pop(0)
            waiting[i] = Pending(i, kind, at, "T", "B", "/#top")
        plan = notify.schedule(list(waiting.values()), attempts, delivered, t, prefs)
        assert not set(plan.send) & set(plan.drop)
        # Nothing in the way means something goes out: the schedule cannot just sit on it.
        # (A test waiting goes out alone first; the rest follow on the next pass.)
        sendable = [p for p in waiting.values() if p.kind in prefs.kinds
                    and t - p.created_at <= timedelta(hours=tuning.NOTIFY_EXPIRE_HOURS)]
        if (sendable and not any(p.kind == TEST for p in waiting.values()) and not notify.in_quiet(t.astimezone(tz).hour, prefs.quiet_start, prefs.quiet_end)
                and all(t - a >= timedelta(minutes=tuning.NOTIFY_MIN_GAP_MINUTES) for a in attempts)
                and sum(1 for d in delivered if t - d < timedelta(hours=24)) < tuning.NOTIFY_DAILY_CAP):
            assert {p.id for p in sendable} <= set(plan.send)
        for i in plan.drop:
            dropped.add(waiting.pop(i).id)
        if plan.send:
            out = [waiting.pop(i) for i in plan.send]
            test_only = all(p.kind == TEST for p in out)
            if not test_only:
                assert not notify.in_quiet(t.astimezone(tz).hour, prefs.quiet_start, prefs.quiet_end)
                assert all(t - a >= timedelta(minutes=tuning.NOTIFY_MIN_GAP_MINUTES) for a in attempts)
                assert all(p.kind in prefs.kinds for p in out)
                assert all(t - p.created_at <= timedelta(hours=tuning.NOTIFY_EXPIRE_HOURS) for p in out)
                attempts.append(t)
            if not test_only and next(fail, False):
                for p in out:        # no device took it: back to pending, as deliver() does
                    waiting[p.id] = p
            else:
                if not test_only:
                    delivered.append(t)
                for p in out:
                    assert p.id not in sent
                    sent[p.id] = t
        t += timedelta(minutes=tick)
    for d in delivered:
        assert sum(1 for e in delivered if d - timedelta(hours=24) < e <= d) <= tuning.NOTIFY_DAILY_CAP
    ids = {i for i, _ in enumerate(arrivals)}
    assert set(sent) | dropped | set(waiting) == ids
    assert not set(sent) & dropped and not set(sent) & set(waiting) and not dropped & set(waiting)
    assert not waiting or all(p.kind == TEST or t - p.created_at < timedelta(hours=tuning.NOTIFY_EXPIRE_HOURS + 1)
                              for p in waiting.values())


@given(st.lists(st.sampled_from(KINDS), min_size=1, max_size=10))
def test_with_nothing_in_the_way_everything_waiting_goes_out_together(kinds):
    notes = [pending(i, k) for i, k in enumerate(kinds)]
    assert set(notify.schedule(notes, [], [], NOW, OPEN).send) == {n.id for n in notes}


def test_each_reason_to_wait_holds_a_notification_back():
    notes = [pending(1)]
    assert notify.schedule(notes, [], [], NOW, Prefs(quiet_start=11, quiet_end=13)).send == ()    # NOW is 12:00 UTC
    recent = [NOW - timedelta(minutes=tuning.NOTIFY_MIN_GAP_MINUTES - 1)]
    assert notify.schedule(notes, recent, recent, NOW, OPEN).send == ()
    capped = [NOW - timedelta(hours=1, minutes=k * 30) for k in range(tuning.NOTIFY_DAILY_CAP)]
    assert notify.schedule(notes, capped, capped, NOW, OPEN).send == ()
    # A failed attempt holds the next one back for the gap, but does not use up the cap.
    assert notify.schedule(notes, capped, [], NOW, OPEN).send == (1,)


def test_a_test_goes_out_at_once_even_in_quiet_hours_and_over_the_cap():
    capped = [NOW - timedelta(minutes=k) for k in range(tuning.NOTIFY_DAILY_CAP)]
    plan = notify.schedule([pending(1, "big"), pending(2, TEST)], capped, capped, NOW,
                           Prefs(quiet_start=11, quiet_end=13))
    assert plan.send == (2,) and plan.drop == ()


def test_stale_and_switched_off_notifications_are_dropped():
    old = pending(1, minutes_ago=tuning.NOTIFY_EXPIRE_HOURS * 60 + 1)
    off = pending(2, "idea")
    plan = notify.schedule([old, off, pending(3)], [], [], NOW, Prefs(kinds=frozenset({"big"}), quiet_start=0, quiet_end=0))
    assert set(plan.drop) == {1, 2} and plan.send == (3,)


def test_the_time_zone_decides_what_quiet_hours_mean():
    # 12:00 UTC is 06:00 in Chicago: quiet there, not in London.
    quiet = dict(quiet_start=22, quiet_end=7)
    assert notify.schedule([pending(1)], [], [], NOW, Prefs(tz="America/Chicago", **quiet)).send == ()
    assert notify.schedule([pending(1)], [], [], NOW, Prefs(tz="Europe/London", **quiet)).send == (1,)


# --- what the notification says ---------------------------------------------

@given(st.lists(st.tuples(st.sampled_from(KINDS + (TEST,)), st.text(max_size=400), st.text(max_size=400)),
                min_size=1, max_size=12))
def test_a_composed_notification_is_short_plain_and_points_into_the_app(raw):
    notes = [Pending(i, k, NOW, title, body, "/#top") for i, (k, title, body) in enumerate(raw)]
    msg = notify.compose(notes)
    assert set(msg) == {"title", "body", "url"}
    assert 0 < len(msg["title"]) <= notify.TITLE_MAX
    assert len(msg["body"]) <= notify.BODY_MAX * 2
    assert notify.safe_url(msg["url"]) == msg["url"]
    assert len(notify.payload(msg, "mynews-1")) <= notify.PAYLOAD_MAX
    if len(notes) > 1:
        assert msg["title"].startswith(f"{len(notes)} new")


emoji = st.text(st.characters(min_codepoint=0x1F300, max_codepoint=0x1FAFF), min_size=200, max_size=400)


@given(st.lists(st.tuples(st.sampled_from(KINDS), emoji, emoji), min_size=1, max_size=6))
def test_a_message_fits_one_push_record_whatever_the_headlines_are_made_of(raw):
    """Emoji are four bytes each: a 300-character body of them would not fit in one push."""
    msg = notify.compose([Pending(i, k, NOW, t, b, "/#top") for i, (k, t, b) in enumerate(raw)])
    data = notify.payload(msg, "mynews-123")
    assert len(data) <= notify.PAYLOAD_MAX
    sent = json.loads(data)
    assert sent["tag"] == "mynews-123" and sent["title"] == msg["title"] and sent["url"] == msg["url"]
    assert msg["body"].startswith(sent["body"].rstrip("…"))


@given(st.text(max_size=500), st.integers(1, 300))
def test_clean_text_has_no_control_characters_fits_and_is_stable(text, limit):
    out = notify.clean(text, limit)
    assert len(out) <= limit
    assert not any(unicodedata.category(c) == "Cc" for c in out)
    assert not any(unicodedata.category(c) == "Cf" and c != "‍" for c in out)
    assert notify.clean(out, limit) == out


@given(st.one_of(st.none(), st.integers(), st.lists(st.text()), st.dictionaries(st.text(), st.text())))
def test_clean_text_turns_anything_else_into_nothing(value):
    assert notify.clean(value, 50) == ""


def test_a_right_to_left_override_cannot_disguise_a_headline():
    assert notify.clean("Bank ‮gnp.exe", 50) == "Bank gnp.exe"


@given(st.text(max_size=80))
def test_a_link_is_a_path_in_this_app_or_the_front_page(url):
    out = notify.safe_url(url)
    assert out.startswith("/") and not out.startswith("//") and notify.safe_url(out) == out


@pytest.mark.parametrize("url", ["//evil.example/x", "https://evil.example", "javascript:alert(1)",
                                 "/\\evil.example", "/#read/1\n", " /#top"])
def test_links_that_leave_the_app_become_the_front_page(url):
    assert notify.safe_url(url) == "/"


# --- subscriptions and settings ---------------------------------------------

@pytest.mark.parametrize("url", [
    "https://fcm.googleapis.com/fcm/send/abc:def",
    "https://web.push.apple.com/QGx5example",
    "https://updates.push.services.mozilla.com/wpush/v2/gAAA",
    "https://wns2-par02p.notify.windows.com/w/?token=x",
    "https://fcm.googleapis.com:443/wp/abc",
])
def test_push_services_are_accepted(url):
    assert notify.endpoint_ok(url)


@pytest.mark.parametrize("url", [
    "http://fcm.googleapis.com/fcm/send/x",            # not https
    "https://fcm.googleapis.com.evil.example/x",       # a lookalike host
    "https://evil.example/?h=fcm.googleapis.com",
    "https://user@fcm.googleapis.com/x",
    "https://fcm.googleapis.com:8443/x",
    "https://notfcm.googleapis.com/x",
    "https://100.64.0.1/x", "https://localhost/x", "fcm.googleapis.com/x", "https://[::1]/x", "",
])
def test_anything_else_is_refused(url):
    assert not notify.endpoint_ok(url)


@given(st.text(max_size=100))
def test_endpoint_check_never_raises_and_only_passes_push_hosts(url):
    if notify.endpoint_ok(url):
        host = url.split("//", 1)[1].split("/", 1)[0].split(":")[0].lower()
        assert any(host == h or host.endswith("." + h) for h in notify.PUSH_HOSTS)


def subscriber():
    """A browser's half of a subscription: its key pair and auth secret."""
    key = ec.generate_private_key(ec.SECP256R1())
    public = key.public_key().public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
    auth = os.urandom(16)
    return key, b64urlencode(public), b64urlencode(auth)


def test_subscription_keys_are_checked_for_shape():
    _, p256dh, auth = subscriber()
    assert notify.key_ok(p256dh, 65) and notify.key_ok(auth, 16)
    assert not notify.key_ok(auth, 65) and not notify.key_ok(p256dh, 16)
    assert not notify.key_ok("not base64!", 16) and not notify.key_ok(None, 16)
    assert not notify.key_ok(b64urlencode(b"\x05" + os.urandom(64)), 65)   # not an uncompressed point


@given(st.recursive(st.none() | st.booleans() | st.integers() | st.floats() | st.text(),
                    lambda c: st.lists(c) | st.dictionaries(st.text(), c), max_leaves=20))
def test_stored_settings_survive_anything(value):
    prefs = notify.prefs_from(json.dumps(value))
    assert prefs.kinds <= set(KINDS) and 0 <= prefs.quiet_start <= 23 and 0 <= prefs.quiet_end <= 23
    assert notify.valid_tz(prefs.tz) == prefs.tz


@given(prefs_st)
def test_settings_round_trip(prefs):
    assert notify.prefs_from(json.dumps(prefs.as_json())) == prefs


@pytest.mark.parametrize("tz", ["", "Nowhere/City", "../../etc/passwd", "/etc/localtime", "America", 5, None])
def test_unknown_time_zones_are_refused(tz):
    assert notify.valid_tz(tz) is None


@pytest.mark.parametrize("contact,ok", [
    ("mailto:me@example.com", True), ("https://example.com/contact", True),
    ("me@example.com", False), ("mailto:", False), ("http://example.com", False), ("", False),
])
def test_the_contact_must_be_something_a_push_service_accepts(contact, ok):
    assert notify.contact_ok(contact) is ok


def test_a_broken_key_file_or_contact_turns_notifications_off_instead_of_crashing(tmp_path):
    (tmp_path / "empty.pem").write_bytes(b"")
    assert notify.try_sender(tmp_path / "empty.pem", "mailto:t@example.com") is None
    assert notify.try_sender(tmp_path / "new.pem", "not a contact") is None
    assert notify.try_sender(tmp_path / "new.pem", "mailto:t@example.com") is not None


@given(st.integers(-1000, 1000) | st.none())
def test_every_answer_from_a_push_service_has_a_meaning(status):
    assert notify.outcome(status) in ("ok", "gone", "retry", "error")


def test_device_names():
    assert notify.device_name("Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X)") == "iPhone"
    assert notify.device_name("Mozilla/5.0 (Linux; Android 15; Pixel 9)") == "Android"
    assert notify.device_name("") == "Browser"


# --- keys and encryption ----------------------------------------------------

def test_the_key_pair_is_made_once_private_and_kept(tmp_path):
    path = tmp_path / "sub" / "vapid.pem"
    first = notify.load_sender(path, "mailto:t@example.com")
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert notify.load_sender(path, "mailto:t@example.com").public_key == first.public_key
    assert len(b64urldecode(first.public_key.encode())) == 65
    assert not list(path.parent.glob(".*.tmp"))


def test_a_key_file_someone_else_linked_first_wins(tmp_path, monkeypatch):
    """Two processes starting together: the second to link uses the first one's key."""
    path = tmp_path / "vapid.pem"
    theirs = notify.load_sender(tmp_path / "other.pem", "mailto:t@example.com")
    real_link = os.link

    def raced(src, dst):
        real_link(tmp_path / "other.pem", dst)
        raise FileExistsError(dst)

    monkeypatch.setattr(notify.os, "link", raced)
    assert notify.load_sender(path, "mailto:t@example.com").public_key == theirs.public_key


@given(st.binary(min_size=1, max_size=3000))
def test_only_the_subscribed_browser_can_read_a_message(payload):
    key, p256dh, auth = subscriber()
    sealed = notify.encrypt(payload, p256dh, auth)
    other, _, _ = subscriber()
    with pytest.raises(Exception):
        http_ece.decrypt(sealed, private_key=other, auth_secret=b64urldecode(auth.encode()), version="aes128gcm")
    assert http_ece.decrypt(sealed, private_key=key, auth_secret=b64urldecode(auth.encode()),
                            version="aes128gcm") == payload


def test_the_vapid_token_is_signed_by_this_server_for_that_push_service(tmp_path):
    sender = notify.load_sender(tmp_path / "k.pem", "mailto:t@example.com")
    h = notify.headers(sender, "https://web.push.apple.com/abc", NOW)
    scheme, rest = h["Authorization"].split(" ", 1)
    fields = dict(part.split("=", 1) for part in rest.split(","))
    assert scheme == "vapid" and fields["k"] == sender.public_key
    head, body, sig = fields["t"].split(".")
    claims = json.loads(b64urldecode(body.encode()))
    assert claims["aud"] == "https://web.push.apple.com" and claims["sub"] == "mailto:t@example.com"
    assert 0 < claims["exp"] - NOW.timestamp() <= 3600
    raw = b64urldecode(sig.encode())
    public = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), b64urldecode(sender.public_key.encode()))
    public.verify(encode_dss_signature(int.from_bytes(raw[:32]), int.from_bytes(raw[32:])),
                  f"{head}.{body}".encode(), ec.ECDSA(hashes.SHA256()))     # raises if forged
    assert h["Content-Encoding"] == "aes128gcm" and int(h["TTL"]) == tuning.NOTIFY_TTL_HOURS * 3600


# --- delivery ---------------------------------------------------------------

class PushService:
    """Answers each push with the next status given, and checks the write lock is free and
    the notifications are marked as being sent while it waits."""

    def __init__(self, conn, *statuses):
        self.conn, self.statuses, self.sent = conn, list(statuses), []

    async def push(self, url, body, headers):
        assert not self.conn.in_transaction, "waiting on a push service inside a write transaction"
        assert self.conn.execute("SELECT count(*) FROM notifications WHERE status = 'sending'").fetchone()[0] > 0
        self.sent.append((url, body, headers))
        status = self.statuses.pop(0) if self.statuses else 201
        return (status, "") if status is not None else (None, "timed out")


@pytest.fixture(scope="module")
def sender(tmp_path_factory):
    return notify.load_sender(tmp_path_factory.mktemp("keys") / "vapid.pem", "mailto:t@example.com")


def with_device(n=1):
    conn = memory_db()
    keys = []
    for i in range(n):
        key, p256dh, auth = subscriber()
        notify.subscribe(conn, f"https://fcm.googleapis.com/fcm/send/{i}", p256dh, auth, "Android", NOW)
        keys.append((key, auth))
    notify.save_prefs(conn, OPEN)
    conn.commit()
    return conn, keys


def note(conn, key, kind="big", at=NOW, title="Big story · 14 outlets", body="Something happened"):
    conn.execute("INSERT INTO notifications (key, kind, title, body, url, created_at) VALUES (?, ?, ?, ?, '/#top', ?)",
                 (key, kind, title, body, iso(at)))
    conn.commit()


def deliver(conn, service, sender, now=NOW):
    return asyncio.run(notify.deliver(conn, service, sender, now))


def test_a_notification_reaches_every_device_readable_only_by_each(sender):
    conn, keys = with_device(2)
    note(conn, "big:1")
    service = PushService(conn, 201, 201)
    assert deliver(conn, service, sender) == "sent to 2 of 2"
    assert len(service.sent) == 2 and not conn.in_transaction
    for (key, auth), (_, body, _) in zip(keys, service.sent):
        msg = json.loads(http_ece.decrypt(body, private_key=key, auth_secret=b64urldecode(auth.encode()),
                                          version="aes128gcm"))
        assert msg["body"] == "Something happened" and msg["url"] == "/#top"
    assert conn.execute("SELECT status FROM notifications").fetchone()[0] == "sent"
    assert conn.execute("SELECT delivered, failed FROM pushes").fetchone()[:] == (2, 0)
    assert conn.execute("SELECT count(*) FROM push_subscriptions WHERE last_ok_at = ?", (iso(NOW),)).fetchone()[0] == 2
    assert deliver(conn, PushService(conn), sender) == ""             # nothing is sent twice


def test_a_push_cut_off_by_a_restart_is_sent_again(sender):
    conn, _ = with_device()
    note(conn, "big:1")

    class Restarted(PushService):
        async def push(self, url, body, headers):
            raise asyncio.CancelledError     # the worker stopped while waiting

    with pytest.raises(asyncio.CancelledError):
        deliver(conn, Restarted(conn), sender)
    assert conn.execute("SELECT status FROM notifications").fetchone()[0] == "sending"
    assert notify.recover(conn) == 1
    assert conn.execute("SELECT status, push_id FROM notifications").fetchone()[:] == ("pending", None)
    assert conn.execute("SELECT error FROM pushes").fetchone()[0] == "interrupted by a restart"
    service = PushService(conn)
    deliver(conn, service, sender, NOW + timedelta(minutes=tuning.NOTIFY_MIN_GAP_MINUTES))
    assert len(service.sent) == 1


def test_a_device_refused_again_and_again_is_forgotten_but_not_one_that_timed_out(sender):
    conn, _ = with_device(2)
    for n in range(tuning.NOTIFY_DEVICE_MAX_FAILS):
        note(conn, f"test:{n}", kind=TEST)
        deliver(conn, PushService(conn, 403, None), sender, NOW + timedelta(minutes=n))
    left = conn.execute("SELECT endpoint, fail_count FROM push_subscriptions").fetchall()
    assert [r[0][-1] for r in left] == ["1"] and left[0][1] == 0


def test_each_push_has_its_own_tag_so_none_replaces_another_unread(sender):
    conn, keys = with_device()
    key, auth = keys[0]
    tags = []
    for n in range(2):
        note(conn, f"test:{n}", kind=TEST)
        service = PushService(conn)
        deliver(conn, service, sender)
        tags.append(json.loads(http_ece.decrypt(service.sent[0][1], private_key=key,
                                                auth_secret=b64urldecode(auth.encode()), version="aes128gcm"))["tag"])
    assert len(set(tags)) == 2


def test_a_device_that_unsubscribed_is_forgotten(sender):
    conn, _ = with_device(2)
    note(conn, "big:1")
    deliver(conn, PushService(conn, 410, 201), sender)
    assert conn.execute("SELECT count(*) FROM push_subscriptions").fetchone()[0] == 1


def test_when_no_device_answers_the_notification_is_tried_again_after_the_gap(sender):
    conn, _ = with_device()
    note(conn, "big:1")
    deliver(conn, PushService(conn, None), sender)
    assert conn.execute("SELECT status, push_id FROM notifications").fetchone()[:] == ("pending", None)
    service = PushService(conn)
    deliver(conn, service, sender, NOW + timedelta(minutes=1))
    assert service.sent == []                                          # not hammering a struggling service
    deliver(conn, service, sender, NOW + timedelta(minutes=tuning.NOTIFY_MIN_GAP_MINUTES))
    assert len(service.sent) == 1
    assert conn.execute("SELECT status FROM notifications").fetchone()[0] == "sent"


def test_a_refusal_at_this_end_is_recorded_and_not_retried(sender):
    conn, _ = with_device()
    note(conn, "big:1")
    deliver(conn, PushService(conn, 403), sender)
    assert conn.execute("SELECT status FROM notifications").fetchone()[0] == "sent"
    sub = conn.execute("SELECT last_error, fail_count FROM push_subscriptions").fetchone()
    assert sub["last_error"].startswith("403") and sub["fail_count"] == 1
    assert conn.execute("SELECT error FROM pushes").fetchone()[0].startswith("403")


def test_a_corrupt_stored_key_does_not_stop_the_other_devices(sender):
    conn, _ = with_device(2)
    conn.execute("UPDATE push_subscriptions SET p256dh = 'AAAA' WHERE id = 1")
    note(conn, "big:1")
    service = PushService(conn)
    assert deliver(conn, service, sender) == "sent to 1 of 2"
    assert len(service.sent) == 1


def test_several_waiting_go_out_as_one_digest(sender):
    conn, keys = with_device()
    for i in range(6):
        note(conn, f"big:{i}", body=f"Story {i}")
    service = PushService(conn)
    deliver(conn, service, sender)
    assert len(service.sent) == 1
    key, auth = keys[0]
    msg = json.loads(http_ece.decrypt(service.sent[0][1], private_key=key,
                                      auth_secret=b64urldecode(auth.encode()), version="aes128gcm"))
    assert msg["title"] == "6 new in MyNews" and "and 2 more" in msg["body"]
    assert msg["tag"].startswith("mynews-")


def test_a_digest_leads_with_what_matters_most(sender):
    conn, keys = with_device()
    note(conn, "brief:1", kind="brief", body="The brief")
    note(conn, "idea:1", kind="idea", body="An idea")
    note(conn, "big:1", kind="big", body="A big one")
    service = PushService(conn)
    deliver(conn, service, sender)
    key, auth = keys[0]
    msg = json.loads(http_ece.decrypt(service.sent[0][1], private_key=key,
                                      auth_secret=b64urldecode(auth.encode()), version="aes128gcm"))
    assert msg["body"].split("\n") == ["Big story: A big one", "Idea: An idea", "Brief: The brief"]
    assert conn.execute("SELECT count(DISTINCT push_id) FROM notifications").fetchone()[0] == 1


def test_with_no_device_left_waiting_notifications_are_dropped(sender):
    conn = memory_db()
    note(conn, "big:1")
    assert deliver(conn, PushService(conn), sender) == "no device"
    assert conn.execute("SELECT status FROM notifications").fetchone()[0] == "dropped"


# --- planning ---------------------------------------------------------------

def story(conn, sid, title="Something happened", outlets=0, thread=(), hours_ago=1, domain="reuters.com"):
    ts = iso(NOW - timedelta(hours=hours_ago))
    conn.execute("INSERT OR IGNORE INTO sources (id, lane, kind, url, every_min) VALUES ('s', 'ai', 'feed', 'u', 5)")
    conn.execute("INSERT INTO stories (id, title, lane, sort_ts, first_seen_at, last_item_at, n_items, n_domains, "
                 "thread, thread_outlets) VALUES (?, ?, 'ai', ?, ?, ?, 1, 1, ?, ?)",
                 (sid, title, ts, ts, ts, json.dumps(list(thread)), outlets))
    conn.execute("INSERT INTO items (source_id, ext_id, story_id, url, canonical_url, domain, title, title_key, "
                 "published_at, fetched_at) VALUES ('s', ?, ?, 'u', 'u', ?, ?, ?, ?, ?)",
                 (str(sid), sid, domain, title, str(sid), ts, ts))
    conn.commit()


def planned(conn):
    return [dict(r) for r in conn.execute("SELECT key, kind, title, body, url, story_id FROM notifications ORDER BY id")]


def test_a_big_story_is_told_once_per_thread(monkeypatch):
    conn, _ = with_device()
    story(conn, 1, "Huge launch", outlets=tuning.NOTIFY_BIG_MIN_OUTLETS, thread=[2])
    story(conn, 2, "Huge launch, again", outlets=tuning.NOTIFY_BIG_MIN_OUTLETS, thread=[1])
    story(conn, 3, "A smaller one", outlets=tuning.NOTIFY_BIG_MIN_OUTLETS - 1)
    monkeypatch.setattr(notify.ranker, "big", lambda c, now: [1, 3])
    assert notify.plan(conn, NOW) == 1
    assert planned(conn)[0] == {"key": "big:1", "kind": "big", "story_id": 1, "url": "/#read/1",
                                     "title": f"Big story · {tuning.NOTIFY_BIG_MIN_OUTLETS} outlets",
                                     "body": "Huge launch"}
    # Later the thread's lead changes to story 2: still the same event, still told once.
    monkeypatch.setattr(notify.ranker, "big", lambda c, now: [2])
    assert notify.plan(conn, NOW + timedelta(hours=1)) == 0
    assert not conn.in_transaction


def test_planning_is_idempotent_and_waits_its_turn(monkeypatch):
    conn, _ = with_device()
    story(conn, 1, outlets=20)
    monkeypatch.setattr(notify.ranker, "big", lambda c, now: [1])
    notify.plan(conn, NOW)
    assert notify.plan(conn, NOW + timedelta(minutes=1)) == 0         # not its turn yet
    notify._planned.update(at=None)
    assert notify.plan(conn, NOW) == 0                                 # its turn, but nothing new
    assert len(planned(conn)) == 1


def test_nothing_is_planned_without_a_device_or_for_a_kind_switched_off(monkeypatch):
    conn = memory_db()
    story(conn, 1, outlets=20)
    monkeypatch.setattr(notify.ranker, "big", lambda c, now: [1])
    assert notify.plan(conn, NOW) == 0
    conn, _ = with_device()
    story(conn, 1, outlets=20)
    notify.save_prefs(conn, Prefs(kinds=frozenset({"idea"})))
    assert notify.plan(conn, NOW) == 0


def test_a_thread_no_longer_covered_is_not_news_but_an_old_lead_in_a_live_thread_is(monkeypatch):
    conn, _ = with_device()
    story(conn, 1, outlets=20, hours_ago=tuning.NOTIFY_FRESH_HOURS + 1)
    monkeypatch.setattr(notify.ranker, "big", lambda c, now: [1])
    assert notify.plan(conn, NOW) == 0
    conn, _ = with_device()
    story(conn, 1, outlets=20, thread=[2], hours_ago=48)
    story(conn, 2, outlets=20, thread=[1], hours_ago=1)
    notify._planned.update(at=None)
    assert notify.plan(conn, NOW) == 1


def test_only_the_ideas_put_forward_today_are_told(monkeypatch):
    monkeypatch.setattr(notify.ranker, "big", lambda c, now: [])
    conn, _ = with_device()
    for title, day in (("Yesterday's", iso(NOW - timedelta(days=1))[:10]), ("Today's", iso(NOW)[:10]),
                       ("Never put forward", None)):
        conn.execute("INSERT INTO ideas (title, pitch, surfaced_on, created_at, updated_at) VALUES (?, 'P', ?, ?, ?)",
                     (title, day, iso(NOW), iso(NOW)))
    conn.commit()
    notify.plan(conn, NOW)
    assert [g["body"] for g in planned(conn)] == ["Today's: P"]


def test_one_kind_failing_to_plan_does_not_cost_the_others(monkeypatch):
    conn, _ = with_device()
    story(conn, 1, outlets=20)
    monkeypatch.setattr(notify.ranker, "big", lambda c, now: [1])

    def broken(c, now):
        raise RuntimeError("no vectors")

    monkeypatch.setattr(notify.learn, "problem_matches", broken)
    assert notify.plan(conn, NOW) == 1 and not conn.in_transaction


def test_a_strong_match_for_an_open_problem_is_told(monkeypatch):
    conn, _ = with_device()
    story(conn, 7, "Chapter dues by text message")
    monkeypatch.setattr(notify.ranker, "big", lambda c, now: [])
    monkeypatch.setattr(notify.learn, "problem_matches", lambda c, now: [
        {"id": 3, "problem": "Collecting dues from members", "stories": [
            {"id": 7, "title": "Chapter dues by text message", "similarity": 0.9, "strong": True}]}])
    notify.plan(conn, NOW)
    got = planned(conn)
    assert [(g["key"], g["url"]) for g in got] == [("problem:3:7", "/#read/7")]
    assert got[0]["title"] == "On your open problem: Collecting dues from members"


def test_only_a_login_problem_pauses_are_told_not_a_usage_limit(monkeypatch):
    monkeypatch.setattr(notify.ranker, "big", lambda c, now: [])
    for reason, told in (("usage limit: 5-hour limit reached", 0), ("login problem: run /login", 1)):
        conn, _ = with_device()
        until = iso(NOW + timedelta(hours=3))
        conn.execute("INSERT INTO kv (key, value) VALUES ('llm_paused_until', ?), ('llm_pause_reason', ?)",
                     (until, reason))
        conn.commit()
        notify._planned.update(at=None)
        notify.plan(conn, NOW)
        assert sum(1 for g in planned(conn) if g["kind"] == "system") == told


def test_a_source_down_for_a_day_is_told_once_per_outage(monkeypatch):
    monkeypatch.setattr(notify.ranker, "big", lambda c, now: [])
    conn, _ = with_device()
    conn.execute("INSERT INTO sources (id, lane, kind, url, every_min, fail_count, last_ok_at, last_status) "
                 "VALUES ('wire', 'world', 'feed', 'u', 15, 40, ?, 'HTTP 503')",
                 (iso(NOW - timedelta(hours=tuning.NOTIFY_SOURCE_DOWN_HOURS + 1)),))
    conn.execute("INSERT INTO sources (id, lane, kind, url, every_min, fail_count, last_ok_at, last_status) "
                 "VALUES ('dead', 'world', 'feed', 'u', 15, 400, ?, 'HTTP 404')",
                 (iso(NOW - timedelta(days=30)),))
    conn.commit()
    notify.plan(conn, NOW)
    notify._planned.update(at=None)
    notify.plan(conn, NOW + timedelta(hours=2))
    assert [g["body"] for g in planned(conn)] == ["wire has failed for a day: HTTP 503"]


def test_the_worker_plans_and_sends_without_holding_the_write_lock(sender, monkeypatch):
    conn, _ = with_device()
    story(conn, 1, outlets=20)
    monkeypatch.setattr(notify.ranker, "big", lambda c, now: [1])

    class Net(PushService):
        async def get(self, url, **kw):          # the reader fetching ahead, explainers
            return FetchResult("HTTP 404")

    net = Net(conn)
    asyncio.run(worker.maintain(conn, net, FakeEmbedder(), NOW, lambda *a, **k: None, sender=sender))
    assert len(net.sent) == 1 and not conn.in_transaction
