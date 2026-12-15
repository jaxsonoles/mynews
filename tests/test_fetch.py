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
