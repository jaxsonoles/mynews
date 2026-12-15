"""The polling cycle with a fake network: scheduling, failure isolation, conditional GET."""
import asyncio

import pytest
from datetime import timedelta

from mynews import tuning
from mynews.fetch import FetchResult
from mynews.sources import Source
from mynews.timeutil import iso, parse
from mynews.worker import due_sources, run_once, sync_sources

from .conftest import NOW, FakeEmbedder, memory_db

FEED = b"""<?xml version="1.0"?><rss version="2.0"><channel>
<item><title>%s</title><link>https://%s/post</link><guid>%s</guid></item></channel></rss>"""


def feed(title: str, host: str) -> bytes:
    return FEED % (title.encode(), host.encode(), host.encode())


class FakeFetcher:
    def __init__(self, responses: dict[str, FetchResult | Exception]) -> None:
        self.responses = responses
        self.calls: list[tuple[str, str | None]] = []

    async def get(self, url, etag=None, last_modified=None, **kw) -> FetchResult:
        self.calls.append((url, etag))
        res = self.responses[url]
        if isinstance(res, Exception):
            raise res
        return res

    async def page_title(self, url) -> str:
        return "Resolved title for the page"


def source(sid: str, **kw) -> Source:
    return Source(id=sid, lane="world", kind="feed", url=f"https://{sid}.example/feed", every=15, **kw)


def cycle(conn, sources, fetcher, now=NOW):
    return asyncio.run(run_once(conn, sources, fetcher, FakeEmbedder(), now))


def test_one_failing_source_does_not_stop_the_others():
    conn = memory_db()
    srcs = [source("good"), source("down"), source("broken"), source("crash")]
    sync_sources(conn, srcs)
    statuses = cycle(conn, srcs, FakeFetcher({
        srcs[0].url: FetchResult("ok", feed("a good story about trade", "good.example"), etag="v1"),
        srcs[1].url: FetchResult("HTTP 503"),
        srcs[2].url: FetchResult("ok", b"\x00\x01 not a feed"),
        srcs[3].url: RuntimeError("boom"),
    }))
    assert statuses["good"] == "ok" and statuses["down"] == "HTTP 503"
    assert statuses["broken"].startswith("parse error") and statuses["crash"].startswith("RuntimeError")
    assert conn.execute("SELECT count(*) FROM items").fetchone()[0] == 1
    rows = {r["id"]: r for r in conn.execute("SELECT * FROM sources")}
    assert rows["good"]["fail_count"] == 0 and rows["good"]["etag"] == "v1"
    assert all(rows[k]["fail_count"] == 1 and rows[k]["last_ok_at"] is None
               for k in ("down", "broken", "crash"))


def test_sources_are_polled_only_when_due_and_back_off_on_failure():
    conn = memory_db()
    src = source("s")
    sync_sources(conn, [src])
    fetcher = FakeFetcher({src.url: FetchResult("HTTP 500")})
    assert cycle(conn, [src], fetcher) == {"s": "HTTP 500"}
    assert cycle(conn, [src], fetcher, NOW + timedelta(minutes=29)) == {}
    assert cycle(conn, [src], fetcher, NOW + timedelta(minutes=30)) == {"s": "HTTP 500"}
    due = parse(conn.execute("SELECT next_due_at FROM sources").fetchone()[0])
    assert due == NOW + timedelta(minutes=30 + 60)  # second failure: 15 * 2**2


def test_conditional_get_sends_the_stored_etag_and_304_counts_as_success():
    conn = memory_db()
    src = source("s")
    sync_sources(conn, [src])
    fetcher = FakeFetcher({src.url: FetchResult("ok", feed("first story about ports", "s.example"), etag="abc")})
    cycle(conn, [src], fetcher)
    fetcher.responses[src.url] = FetchResult("not modified", etag="abc")
    assert cycle(conn, [src], fetcher, NOW + timedelta(minutes=15)) == {"s": "not modified"}
    assert fetcher.calls == [(src.url, None), (src.url, "abc")]
    row = conn.execute("SELECT fail_count, etag, last_ok_at FROM sources").fetchone()
    assert tuple(row) == (0, "abc", iso(NOW + timedelta(minutes=15)))


def test_disabled_and_removed_sources_are_not_due():
    conn = memory_db()
    a, b = source("a"), source("b", enabled=False)
    sync_sources(conn, [a, b, source("gone")])
    sync_sources(conn, [a, b])
    assert [s.id for s in due_sources(conn, [a, b], NOW)] == ["a"]
    assert conn.execute("SELECT enabled FROM sources WHERE id = 'gone'").fetchone()[0] == 0


def test_url_only_items_get_a_real_title_once():
    conn = memory_db()
    src = Source(id="map", lane="labs", kind="sitemap", url="https://a.example/sitemap.xml", every=30)
    sync_sources(conn, [src])
    body = (b"<urlset><url><loc>https://a.example/news/big-launch</loc>"
            b"<lastmod>2026-12-15</lastmod></url></urlset>")
    fetcher = FakeFetcher({src.url: FetchResult("ok", body)})
    cycle(conn, [src], fetcher)
    cycle(conn, [src], fetcher, NOW + timedelta(minutes=30))
    assert [r[0] for r in conn.execute("SELECT title FROM items")] == ["Resolved title for the page"]


def test_pages_left_for_later_are_not_hidden_behind_a_304():
    """More new pages than the per-run title budget: the rest must arrive on later runs,
    even from a server that answers 304 to a matching validator."""
    conn = memory_db()
    src = Source(id="map", lane="labs", kind="sitemap", url="https://a.example/sitemap.xml", every=30,
                 cluster="exact")
    sync_sources(conn, [src])
    pages = tuning.RESOLVE_TITLES_PER_RUN + 3
    body = b"<urlset>" + b"".join(
        b"<url><loc>https://a.example/news/post-%d</loc><lastmod>2026-12-15</lastmod></url>" % i
        for i in range(pages)) + b"</urlset>"

    class Honest(FakeFetcher):
        async def get(self, url, etag=None, last_modified=None, **kw):
            self.calls.append((url, etag))
            return FetchResult("not modified", etag=etag) if etag == "v1" else FetchResult("ok", body, etag="v1")

        async def page_title(self, url):
            return f"A real title for {url.rsplit('-', 1)[-1]} today"

    fetcher = Honest({})
    cycle(conn, [src], fetcher)
    assert conn.execute("SELECT count(*) FROM items").fetchone()[0] == tuning.RESOLVE_TITLES_PER_RUN
    cycle(conn, [src], fetcher, NOW + timedelta(minutes=30))
    assert conn.execute("SELECT count(*) FROM items").fetchone()[0] == pages
    cycle(conn, [src], fetcher, NOW + timedelta(minutes=60))
    assert [etag for _, etag in fetcher.calls] == [None, None, "v1"]


def test_a_failed_ingest_cannot_attach_later_items_to_the_wrong_story():
    """The review's repro: a rolled-back story's id is reused by an unrelated story."""
    conn = memory_db()
    a, b, c = source("a"), source("b"), source("c")
    sync_sources(conn, [a, b, c])

    class FailsOnce(FakeEmbedder):
        calls = 0

        def embed(self, texts):
            FailsOnce.calls += 1
            out = super().embed(texts)
            return out[:-1] if FailsOnce.calls == 1 else out  # first batch loses a vector

    two = (b"""<?xml version="1.0"?><rss version="2.0"><channel>
<item><title>Senate passes the farm bill after long debate</title><link>https://a.example/1</link><guid>1</guid></item>
<item><title>Completely different second headline here</title><link>https://a.example/2</link><guid>2</guid></item>
</channel></rss>""")
    fetcher = FakeFetcher({
        a.url: FetchResult("ok", two),
        b.url: FetchResult("ok", feed("Volcano erupts in Iceland overnight again", "b.example")),
        c.url: FetchResult("ok", feed("Senate passes the farm bill after long debate today", "c.example")),
    })
    statuses = asyncio.run(run_once(conn, [a, b, c], fetcher, FailsOnce(), NOW))
    assert statuses["a"].startswith("ingest error")
    rows = {r["title"]: r["story_id"] for r in conn.execute("SELECT title, story_id FROM items")}
    assert len(rows) == 2 and len(set(rows.values())) == 2  # farm bill is not in the volcano story


# --- when ranking runs -----------------------------------------------------

def test_ranking_runs_on_change_or_every_few_minutes_and_retries_after_a_failure(monkeypatch):
    from mynews import worker
    conn = memory_db()
    ticks = []
    state = {"fail": False}

    def tick(conn_, now):
        if state["fail"]:
            raise RuntimeError("boom")
        ticks.append(now)
        return 1

    monkeypatch.setattr(worker.ranker, "tick", tick)
    at = lambda s: NOW + timedelta(seconds=s)  # noqa: E731
    assert worker.rank_if_due(conn, at(0)) == 1                       # first pass always ranks
    assert worker.rank_if_due(conn, at(30)) == 0                      # nothing changed
    assert worker.rank_if_due(conn, at(tuning.RANK_MAX_GAP_SECONDS)) == 1   # time decay
    conn.execute("INSERT INTO kv (key, value) VALUES ('rank_dirty', '1')")   # a vote or a profile edit
    t = tuning.RANK_MAX_GAP_SECONDS
    assert worker.rank_if_due(conn, at(t + 20)) == 0                  # too soon after the last one
    assert worker.rank_if_due(conn, at(t + tuning.RANK_MIN_GAP_SECONDS)) == 1
    assert conn.execute("SELECT count(*) FROM kv WHERE key = 'rank_dirty'").fetchone()[0] == 0
    state["fail"] = True
    with pytest.raises(RuntimeError):
        worker.rank_if_due(conn, at(2 * t + 400))
    state["fail"] = False
    assert worker.rank_if_due(conn, at(2 * t + 430)) == 1             # a failure is retried on the next pass
    assert worker.rank_if_due(conn, at(-3600)) == 1                   # the clock stepped back: rank anyway
    assert worker.rank_if_due(conn, at(-3600 + 30), force=True) == 1  # a profile edit forces it


def test_a_request_raised_while_ranking_is_not_lost_and_an_empty_pass_leaves_no_open_transaction(monkeypatch):
    from mynews import worker
    conn = memory_db()
    conn.execute("INSERT INTO kv (key, value) VALUES ('rank_dirty', 'first')")
    conn.commit()

    def tick(conn_, now):
        conn_.execute("UPDATE kv SET value = 'second' WHERE key = 'rank_dirty'")   # a vote lands mid-pass
        return 0                                                                    # and nothing was scored

    monkeypatch.setattr(worker.ranker, "tick", tick)
    worker.rank_if_due(conn, NOW)
    assert conn.execute("SELECT value FROM kv WHERE key = 'rank_dirty'").fetchone()[0] == "second"
    assert conn.in_transaction is False
    monkeypatch.setattr(worker.ranker, "tick", lambda c, n: 0)
    worker.rank_if_due(conn, NOW + timedelta(seconds=tuning.RANK_MIN_GAP_SECONDS))
    assert conn.execute("SELECT count(*) FROM kv WHERE key = 'rank_dirty'").fetchone()[0] == 0
