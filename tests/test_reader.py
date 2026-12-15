"""The in-app reader: plain text blocks only, the most trusted readable outlet, a polite cache."""
import asyncio
import json
from datetime import timedelta

from hypothesis import given
from hypothesis import strategies as st

from mynews import reader, tuning
from mynews.fetch import FetchResult
from mynews.timeutil import iso

from .conftest import NOW, add_source, memory_db

ARTICLE = ("<html><head><title>Ports reopen after strike</title><meta name='author' content='A. Writer'></head>"
           "<body><nav>Home | World</nav><article><h1>Ports reopen after strike</h1>"
           + "".join(f"<p>Paragraph {i} of the report says the ports reopened on Tuesday after a nine day strike "
                     f"that delayed thousands of containers and left exporters counting the cost.</p>"
                     for i in range(8))
           + "<h2>What happens next</h2><ul><li>Talks resume on Friday</li><li>Backlog clears in a month</li></ul>"
           "<script>alert('x')</script></article><footer>Cookie settings</footer></body></html>")
TEASER = "<html><body><article><h1>Subscribe to read</h1><p>" + "word " * 60 + "</p></article></body></html>"


@given(st.text(max_size=600))
def test_blocks_are_plain_bounded_and_typed_whatever_the_text(text):
    blocks = reader.to_blocks(text)
    assert len(blocks) <= reader.MAX_BLOCKS
    for b in blocks:
        assert set(b) == {"t", "x"} and b["t"] in ("p", "h", "li", "q")
        assert b["x"] and b["x"] == b["x"].strip() and "\n" not in b["x"]


def test_blocks_keep_structure_and_stop_at_the_size_limit():
    blocks = reader.to_blocks("# Title\n\nFirst **bold** paragraph.\n- one\n- two\n> quoted\n\n\n## Sub")
    assert blocks == [{"t": "h", "x": "Title"}, {"t": "p", "x": "First bold paragraph."}, {"t": "li", "x": "one"},
                      {"t": "li", "x": "two"}, {"t": "q", "x": "quoted"}, {"t": "h", "x": "Sub"}]
    assert len(reader.to_blocks("\n".join(f"line {i}" for i in range(2000)))) == reader.MAX_BLOCKS
    assert sum(len(b["x"]) for b in reader.to_blocks("\n".join(["x" * 5000] * 40))) <= reader.MAX_CHARS


@given(st.one_of(st.binary(max_size=300), st.text(max_size=300)))
def test_extraction_never_raises(page):
    art = reader.extract(page, "https://ex.com/a")
    assert art.status in ("ok", "partial", "empty", "error") and art.words >= 0


def test_an_article_page_becomes_readable_blocks_without_page_furniture_or_script():
    art = reader.extract(ARTICLE, "https://ex.com/ports")
    text = " ".join(b["x"] for b in art.blocks)
    assert art.status == "ok" and art.words >= reader.FULL_WORDS and art.title == "Ports reopen after strike"
    assert "Paragraph 0" in text and "Paragraph 7" in text and "Talks resume on Friday" in text
    assert "alert" not in text and "Cookie settings" not in text and "<" not in text
    assert any(b["t"] == "li" for b in art.blocks)


def test_a_teaser_is_reported_as_partial_not_passed_off_as_the_article():
    assert reader.extract(TEASER, "https://ex.com/paywalled").status == "partial"
    assert reader.extract("<html><body></body></html>").status == "empty"


def test_redirect_and_non_article_links_are_not_readable():
    for url in ("https://news.google.com/rss/articles/abc", "https://news.ycombinator.com/item?id=1",
                "https://www.youtube.com/watch?v=x", "javascript:alert(1)", "ftp://ex.com/a", ""):
        assert not reader.readable(url)
    assert reader.readable("https://www.bbc.co.uk/news/a") and reader.readable("http://ex.com/a")


def story(conn, outlets):
    """One story with an item per (domain, url)."""
    add_source(conn)
    ts = iso(NOW)
    conn.execute("INSERT INTO stories (id, title, lane, sort_ts, first_seen_at, last_item_at) "
                 "VALUES (1, 'Ports reopen', 'world', ?, ?, ?)", (ts, ts, ts))
    for n, (domain, url) in enumerate(outlets, start=1):
        conn.execute("INSERT INTO items (id, source_id, ext_id, story_id, url, canonical_url, domain, title, "
                     "title_key, published_at, fetched_at) VALUES (?, 'src', ?, 1, ?, ?, ?, ?, 'k', ?, ?)",
                     (n, str(n), url, url, domain, f"Headline from {domain}", ts, ts))
    conn.commit()


class Pages:
    def __init__(self, pages):
        self.pages, self.fetched = pages, []

    async def get(self, url, etag=None, last_modified=None, **kw):
        self.fetched.append(url)
        body = self.pages.get(url)
        return FetchResult("ok", body.encode()) if body else FetchResult("HTTP 503")


OUTLETS = [("random-blog.biz", "https://random-blog.biz/p"), ("news.google.com", "https://news.google.com/rss/articles/x"),
           ("reuters.com", "https://reuters.com/a"), ("bbc.co.uk", "https://bbc.co.uk/a"),
           ("bbc.co.uk", "https://bbc.co.uk/b")]


def test_outlets_are_offered_most_trusted_first_one_per_outlet_and_only_readable_ones():
    conn = memory_db()
    story(conn, OUTLETS)
    assert [(r["domain"], r["url"]) for r in reader.candidates(conn, 1)] == [
        ("reuters.com", "https://reuters.com/a"), ("bbc.co.uk", "https://bbc.co.uk/a"),
        ("random-blog.biz", "https://random-blog.biz/p")]


def read(conn, pages, **kw):
    return asyncio.run(reader.read_story(conn, pages, 1, NOW, **kw))


def test_the_most_trusted_outlet_with_the_full_text_is_read_and_cached():
    conn = memory_db()
    story(conn, OUTLETS)
    pages = Pages({"https://reuters.com/a": TEASER, "https://bbc.co.uk/a": ARTICLE})
    used, art, options = read(conn, pages)
    assert (used["domain"], art.status, len(options)) == ("bbc.co.uk", "ok", 3)
    assert pages.fetched == ["https://reuters.com/a", "https://bbc.co.uk/a"]   # stopped at the first full text
    read(conn, pages)
    assert len(pages.fetched) == 2                                              # second open: all from cache


def test_with_no_full_text_the_longest_teaser_is_shown_as_partial():
    conn = memory_db()
    story(conn, OUTLETS)
    used, art, _ = read(conn, Pages({"https://reuters.com/a": TEASER}))
    assert (used["domain"], art.status) == ("reuters.com", "partial")
    used, art, _ = read(memory_db_with(OUTLETS), Pages({}))
    assert art.status == "unavailable" and art.blocks == []


def memory_db_with(outlets):
    conn = memory_db()
    story(conn, outlets)
    return conn


def test_a_chosen_outlet_is_read_even_if_another_is_more_trusted():
    conn = memory_db_with(OUTLETS)
    pages = Pages({"https://reuters.com/a": ARTICLE, "https://random-blog.biz/p": ARTICLE})
    used, art, _ = read(conn, pages, item_id=1)
    assert used["domain"] == "random-blog.biz" and pages.fetched == ["https://random-blog.biz/p"]
    assert read(conn, pages, item_id=2)[0] is None       # the Google News redirect cannot be read


def test_a_failed_fetch_is_retried_later_but_not_on_every_open():
    conn = memory_db_with(OUTLETS[2:3])
    pages = Pages({})
    read(conn, pages)
    read(conn, pages)
    assert len(pages.fetched) == 1
    pages.pages["https://reuters.com/a"] = ARTICLE
    later = NOW + timedelta(hours=reader.RETRY_UNAVAILABLE_HOURS + 1)
    assert asyncio.run(reader.read_story(conn, pages, 1, later))[1].status == "ok"


def test_prefetch_is_limited_and_skips_what_is_already_cached():
    conn = memory_db_with(OUTLETS[2:3])
    pages = Pages({"https://reuters.com/a": ARTICLE})
    assert asyncio.run(reader.prefetch(conn, pages, [1, 1, 99], NOW, limit=2)) == 1
    assert asyncio.run(reader.prefetch(conn, pages, [1], NOW)) == 0 and len(pages.fetched) == 1


def test_cached_articles_are_forgotten_after_their_keep_time_unless_the_story_is_saved():
    conn = memory_db_with(OUTLETS[2:4])
    old = iso(NOW - timedelta(days=tuning.ARTICLE_RETENTION_DAYS + 1))
    for item_id in (1, 2):
        conn.execute("INSERT INTO articles (item_id, url, status, fetched_at) VALUES (?, 'u', 'ok', ?)", (item_id, old))
    assert reader.forget(conn, NOW) == 2
    for item_id in (1, 2):
        conn.execute("INSERT INTO articles (item_id, url, status, fetched_at) VALUES (?, 'u', 'ok', ?)", (item_id, old))
    conn.execute("INSERT INTO saved (story_id, saved_at) VALUES (1, ?)", (iso(NOW),))
    assert reader.forget(conn, NOW) == 0


def test_stored_blocks_survive_damage():
    conn = memory_db_with(OUTLETS[2:3])
    conn.execute("INSERT INTO articles (item_id, url, status, blocks, fetched_at) VALUES (1, 'u', 'ok', 'not json', ?)",
                 (iso(NOW),))
    assert reader.cached(conn, 1).blocks == []
    conn.execute("UPDATE articles SET blocks = ?", (json.dumps({"a": 1}),))
    assert reader.cached(conn, 1).blocks == []


def test_page_furniture_before_the_article_is_dropped_but_real_lists_are_kept():
    blocks = reader.to_blocks("- Published\n- Share\n> Listen\nThe report begins here today.\n- a real point\n- Published")
    assert blocks == [{"t": "p", "x": "The report begins here today."}, {"t": "li", "x": "a real point"},
                      {"t": "li", "x": "Published"}]
    assert reader.to_blocks("# Title\n- Published")[0] == {"t": "h", "x": "Title"}


def test_an_oversized_or_tag_heavy_page_is_refused_before_parsing():
    import time
    huge = "<html><body>" + "<p>w</p>" * (tuning.READER_MAX_TAGS) + "</body></html>"
    started = time.monotonic()
    assert reader.extract(huge).status == "error" and reader.extract(huge.encode()).status == "error"
    assert reader.extract("x" * (tuning.READER_MAX_HTML_BYTES + 1)).status == "error"
    assert time.monotonic() - started < 1.0


def test_the_reader_only_asks_for_public_addresses_and_parses_off_the_event_loop():
    conn = memory_db_with(OUTLETS[2:3])
    asked = {}

    class Watching(Pages):
        async def get(self, url, etag=None, last_modified=None, **kw):
            asked.update(kw)
            return await super().get(url)

    read(conn, Watching({"https://reuters.com/a": ARTICLE}))
    assert asked == {"public_only": True, "deadline": tuning.READER_FETCH_SECONDS}
