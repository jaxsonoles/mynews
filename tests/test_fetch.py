"""Polling schedule: backoff as a function of consecutive failures."""
from datetime import timedelta

from hypothesis import given
from hypothesis import strategies as st

from mynews import tuning
from mynews.fetch import next_due

from .conftest import NOW

every = st.integers(1, 3 * 24 * 60)
fails = st.integers(0, 1000)


@given(every)
def test_success_waits_exactly_the_interval(e):
    assert next_due(NOW, e, 0) == NOW + timedelta(minutes=e)


@given(every, fails)
def test_wait_is_at_least_the_interval_and_at_most_the_cap(e, f):
    wait = next_due(NOW, e, f) - NOW
    assert timedelta(minutes=e) <= wait <= timedelta(minutes=max(e, tuning.BACKOFF_CAP_MINUTES))


@given(every, fails)
def test_another_failure_never_shortens_the_wait(e, f):
    assert next_due(NOW, e, f + 1) >= next_due(NOW, e, f)


@given(every, st.integers(0, 6))
def test_wait_doubles_per_failure_until_the_cap(e, f):
    expected = min(e * 2 ** f, max(e, tuning.BACKOFF_CAP_MINUTES))
    assert next_due(NOW, e, f) - NOW == timedelta(minutes=expected)


# --- the fetcher against a fake network ------------------------------------

import asyncio  # noqa: E402
import random  # noqa: E402
import time  # noqa: E402

import httpx  # noqa: E402
import pytest  # noqa: E402

from mynews.fetch import Fetcher  # noqa: E402


class Drip(httpx.AsyncByteStream):
    """A body that arrives slowly, forever if allowed to."""

    def __init__(self, chunk: bytes, pause: float, chunks: int) -> None:
        self.chunk, self.pause, self.chunks = chunk, pause, chunks

    async def __aiter__(self):
        for _ in range(self.chunks):
            await asyncio.sleep(self.pause)
            yield self.chunk


def fetch(handler, monkeypatch, **limits):
    monkeypatch.setattr(tuning, "HOST_JITTER_SECONDS", (0.0, 0.0))
    for key, value in limits.items():
        monkeypatch.setattr(tuning, key, value)

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await Fetcher(client, random.Random(0)).get("https://slow.example/feed", "etag-1")

    return asyncio.run(go())


def test_a_dripping_server_is_cut_off_at_the_deadline(monkeypatch):
    started = time.monotonic()
    res = fetch(lambda req: httpx.Response(200, stream=Drip(b"x", 0.05, 10_000)), monkeypatch,
                FETCH_DEADLINE_SECONDS=0.3)
    assert res.status == "timed out" and res.body is None and not res.ok
    assert time.monotonic() - started < 2.0


def test_an_oversized_body_is_refused_without_being_read_to_the_end(monkeypatch):
    res = fetch(lambda req: httpx.Response(200, stream=Drip(b"x" * 1000, 0.0, 10_000)), monkeypatch,
                FETCH_MAX_BYTES=5000)
    assert res.status == "too large" and res.body is None


def test_ok_and_not_modified_carry_the_right_validators(monkeypatch):
    def handler(req):
        assert req.headers["if-none-match"] == "etag-1"
        return httpx.Response(200, content=b"body", headers={"etag": "etag-2"})

    res = fetch(handler, monkeypatch)
    assert (res.status, res.body, res.etag) == ("ok", b"body", "etag-2")
    res = fetch(lambda req: httpx.Response(304), monkeypatch)
    assert (res.status, res.body, res.etag, res.ok) == ("not modified", None, "etag-1", True)


@pytest.mark.parametrize("code", [403, 404, 429, 500, 503])
def test_http_errors_are_reported_not_raised(code, monkeypatch):
    res = fetch(lambda req: httpx.Response(code), monkeypatch)
    assert res.status == f"HTTP {code}" and not res.ok


def test_a_network_error_is_reported_not_raised(monkeypatch):
    def handler(req):
        raise httpx.ConnectError("no route")

    res = fetch(handler, monkeypatch)
    assert res.status.startswith("ConnectError") and not res.ok


# --- links from fetched content may only reach the public internet ----------

from hypothesis import given as _given  # noqa: E402
from hypothesis import strategies as _st  # noqa: E402

from mynews.fetch import public_address  # noqa: E402

PRIVATE = ["127.0.0.1", "10.1.2.3", "172.16.0.9", "192.168.1.1", "169.254.169.254", "100.101.102.103", "0.0.0.0",
           "::1", "fe80::1", "fd7a:115c:a1e0::1", "::ffff:10.0.0.1", "224.0.0.251", "240.0.0.1"]


@pytest.mark.parametrize("address", PRIVATE)
def test_private_loopback_link_local_and_tailnet_addresses_are_not_public(address):
    assert public_address("host.example", [address]) is False
    assert public_address("host.example", ["8.8.8.8", address]) is False   # one bad address is enough


def test_public_addresses_pass_and_unresolvable_hosts_do_not():
    assert public_address("example.com", ["93.184.216.34"]) and public_address("x", ["2606:4700:4700::1111"])
    assert not public_address("example.com", []) and not public_address("", ["8.8.8.8"])
    assert not public_address("example.com", ["not an address"])


@_given(_st.ip_addresses())
def test_only_globally_routable_addresses_count_as_public(ip):
    assert public_address("h", [str(ip)]) == (ip.is_global and not ip.is_multicast
                                              and not (getattr(ip, "ipv4_mapped", None) is not None
                                                       and not ip.ipv4_mapped.is_global))


def public_fetch(handler, resolve, monkeypatch):
    monkeypatch.setattr(tuning, "HOST_JITTER_SECONDS", (0.0, 0.0))
    seen = []

    def wrapped(req):
        seen.append(str(req.url))
        return handler(req)

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(wrapped), follow_redirects=True) as client:
            async def fake_resolve(host):
                return resolve.get(host, [])
            return await Fetcher(client, random.Random(0), fake_resolve).get(
                "https://news.example/article", public_only=True)

    return asyncio.run(go()), seen


def test_a_link_to_a_private_address_is_refused_without_any_request(monkeypatch):
    for host, addrs in (("news.example", ["192.168.1.1"]), ("news.example", ["127.0.0.1"]), ("news.example", [])):
        res, seen = public_fetch(lambda req: httpx.Response(200, content=b"secret"), {host: addrs}, monkeypatch)
        assert res.status == "refused: not a public address" and res.body is None and seen == []


def test_a_redirect_into_the_private_network_is_refused_at_that_hop(monkeypatch):
    """The review's repro: a public-looking link that redirects to loopback."""
    def handler(req):
        if req.url.host == "news.example":
            return httpx.Response(302, headers={"location": "http://router.internal/admin/secret"})
        return httpx.Response(200, content=b"router admin page")

    res, seen = public_fetch(handler, {"news.example": ["93.184.216.34"], "router.internal": ["192.168.1.1"]}, monkeypatch)
    assert res.status == "refused: not a public address" and res.body is None
    assert seen == ["https://news.example/article"]            # the private hop was never requested


def test_public_redirects_are_followed_and_loops_end(monkeypatch):
    def handler(req):
        if req.url.path == "/article":
            return httpx.Response(301, headers={"location": "/final"})
        return httpx.Response(200, content=b"the article")

    res, seen = public_fetch(handler, {"news.example": ["93.184.216.34"]}, monkeypatch)
    assert (res.status, res.body) == ("ok", b"the article") and len(seen) == 2
    res, seen = public_fetch(lambda req: httpx.Response(302, headers={"location": "/article"}),
                             {"news.example": ["93.184.216.34"]}, monkeypatch)
    assert res.status == "too many redirects" and len(seen) == tuning.FETCH_MAX_REDIRECTS + 1


def test_a_non_web_redirect_target_is_refused(monkeypatch):
    res, _ = public_fetch(lambda req: httpx.Response(302, headers={"location": "file:///etc/passwd"}),
                          {"news.example": ["93.184.216.34"]}, monkeypatch)
    assert res.status == "refused: not a public address"


@pytest.fixture
def loopback_server():
    """A real HTTP server on 127.0.0.1 that records the requests it receives."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    hits = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            self.send_response(200)
            self.send_header("Content-Length", "6")
            self.end_headers()
            self.wfile.write(b"secret")

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://localhost:{server.server_address[1]}/admin", hits
    server.shutdown()
    server.server_close()


def test_a_host_that_changes_its_address_after_the_check_is_refused_before_the_request(monkeypatch, loopback_server):
    """DNS rebinding: the check is told a public address, the connection then gets 127.0.0.1."""
    url, hits = loopback_server
    monkeypatch.setattr(tuning, "HOST_JITTER_SECONDS", (0.0, 0.0))

    async def go(**kw):
        async def resolve(host):
            return ["93.184.216.34"]
        async with httpx.AsyncClient() as client:
            return await Fetcher(client, random.Random(0), resolve).get(url, **kw)

    res = asyncio.run(go(public_only=True))
    assert res.status == "refused: not a public address" and res.body is None and hits == []
    assert asyncio.run(go()).body == b"secret" and hits == ["/admin"]   # a configured source may be local
