"""The polling cycle with a fake network: scheduling, failure isolation, conditional GET."""
import asyncio
from datetime import timedelta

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

    async def get(self, url, etag=None, last_modified=None) -> FetchResult:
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
