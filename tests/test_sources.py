"""Parsers: correct on real shapes, and unable to raise anything but ParseError."""
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from mynews.sources import PARSERS, ParseError, Source, _dt, load_sources, parse

ROOT = Path(__file__).resolve().parent.parent


def src(parser: str, url: str = "https://example.com/x", match: str = "") -> Source:
    kind = parser if parser in ("feed", "sitemap") else "json"
    return Source(id="t", lane="ai", kind=kind, url=url, every=15,
                  parser="" if kind != "json" else parser, match=match)


json_values = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text(max_size=20),
    lambda inner: st.lists(inner, max_size=4) | st.dictionaries(
        st.sampled_from(["hits", "data", "results", "hackathons", "paper", "id", "title", "url",
                         "objectID", "short_id", "created", "created_at", "created_at_i",
                         "publishedAt", "themes", "document_number", "html_url", "name"]),
        inner, max_size=6),
    max_leaves=25)


@pytest.mark.parametrize("name", sorted(PARSERS))
@given(body=st.binary(max_size=400))
def test_no_parser_raises_on_arbitrary_bytes(name, body):
    try:
        items = parse(src(name), body)
    except ParseError:
        return
    assert isinstance(items, list)


@pytest.mark.parametrize("name", sorted(PARSERS))
@given(value=json_values)
def test_no_parser_raises_on_arbitrary_json(name, value):
    try:
        items = parse(src(name), json.dumps(value).encode())
    except ParseError:
        return
    for it in items:
        assert it.ext_id and it.url and it.title


def test_unknown_parser_is_a_parse_error():
    with pytest.raises(ParseError):
        parse(Source(id="t", lane="ai", kind="page", url="https://e.com", every=5), b"x")


@given(st.one_of(st.none(), st.booleans(), st.integers(), st.floats(), st.text(max_size=30),
                 st.lists(st.integers(), max_size=9), st.binary(max_size=8)))
def test_timestamp_helper_returns_aware_datetime_or_none(value):
    d = _dt(value)
    assert d is None or d.tzinfo is not None


RSS = b"""<?xml version="1.0"?><rss version="2.0"><channel><title>T</title>
<item><title>Rates &amp; jobs &lt;b&gt;fall&lt;/b&gt;</title><link>https://ex.com/a?utm_source=rss</link>
<guid>g-1</guid><description>&lt;p&gt;First  para.&lt;/p&gt;</description>
<pubDate>Tue, 15 Dec 2026 06:00:00 GMT</pubDate></item>
<item><title></title><link>https://ex.com/no-title</link></item>
<item><title>No link</title></item>
</channel></rss>"""


def test_feed_keeps_good_entries_and_cleans_them():
    items = parse(src("feed"), RSS)
    assert len(items) == 1
    it = items[0]
    assert (it.ext_id, it.url, it.title, it.summary) == (
        "g-1", "https://ex.com/a?utm_source=rss", "Rates & jobs fall", "First para.")
    assert it.published_at == datetime(2026, 12, 15, 6, 0, tzinfo=UTC)


GOOGLE_NEWS = b"""<?xml version="1.0"?><rss version="2.0"><channel>
<item><title>Quake kills 61 in China - Reuters</title>
<link>https://news.google.com/rss/articles/abc</link><guid>abc</guid>
<description>&lt;a href="x"&gt;Quake&lt;/a&gt;</description>
<source url="https://www.reuters.com">Reuters</source></item></channel></rss>"""


def test_google_news_title_loses_the_publisher_and_gains_a_domain():
    it = parse(src("feed", url="https://news.google.com/rss/search?q=x"), GOOGLE_NEWS)[0]
    assert (it.title, it.domain, it.summary) == ("Quake kills 61 in China", "reuters.com", "")


def test_hn_algolia_falls_back_to_the_discussion_url():
    body = json.dumps({"hits": [
        {"objectID": "1", "title": "Show HN: X", "url": None, "points": 5, "num_comments": 2,
         "created_at_i": 1797314400, "author": "a"},
        {"objectID": "2", "title": "Linked", "url": "https://ex.com/p"},
        {"title": "no id"}, "garbage"]}).encode()
    items = parse(src("hn_algolia"), body)
    assert [i.url for i in items] == ["https://news.ycombinator.com/item?id=1", "https://ex.com/p"]
    assert items[0].extra["points"] == 5


def test_hf_daily_papers_point_at_arxiv():
    body = json.dumps([{"paper": {"id": "2612.01234", "title": "A\n paper", "summary": "S"},
                        "publishedAt": "2026-12-14T00:00:00.000Z"}]).encode()
    it = parse(src("hf_daily_papers"), body)[0]
    assert (it.url, it.title) == ("https://arxiv.org/abs/2612.01234", "A paper")
    assert it.published_at == datetime(2026, 12, 14, tzinfo=UTC)


def test_sitemap_filters_by_pattern_and_asks_for_a_real_title():
    body = b"""<urlset><url><loc>https://a.com/news/big-launch</loc><lastmod>2026-12-14</lastmod></url>
    <url><loc>https://a.com/careers</loc><lastmod>2026-12-14</lastmod></url>
    <url><loc>https://a.com/news/undated</loc></url></urlset>"""
    items = parse(src("sitemap", match=r"/news/[^/]+$"), body)
    assert [(i.url, i.title, i.extra) for i in items] == [
        ("https://a.com/news/big-launch", "Big launch", {"resolve_title": True})]


def test_bad_sitemap_pattern_is_a_parse_error():
    with pytest.raises(ParseError):
        parse(src("sitemap", match="("), b"<urlset></urlset>")


def test_every_enabled_source_in_the_registry_has_a_parser():
    sources = load_sources(ROOT / "sources.yaml")
    assert len({s.id for s in sources}) == len(sources)
    for s in sources:
        assert s.every > 0 and s.url.startswith("https://")
        assert s.cluster in ("embed", "exact")
        if s.enabled:
            assert (s.parser or s.kind) in PARSERS, s.id


def test_techmeme_items_point_at_the_article_not_at_techmeme():
    body = b"""<?xml version="1.0"?><rss version="2.0"><channel><item><title>A headline</title>
<link>https://www.techmeme.com/261215/p9#a261215p9</link><guid>t9</guid>
<description>&lt;a href="https://thenewstack.io/muse-ember/"&gt;&lt;img src="http://www.techmeme.com/i9.jpg"/&gt;&lt;/a&gt;
&lt;a href="https://www.techmeme.com/261215/p9"&gt;permalink&lt;/a&gt; text</description></item>
<item><title>No outside link</title><link>https://www.techmeme.com/261215/p10</link><guid>t10</guid>
<description>plain</description></item></channel></rss>"""
    items = parse(src("feed", url="https://www.techmeme.com/feed.xml"), body)
    assert [i.url for i in items] == ["https://thenewstack.io/muse-ember/", "https://www.techmeme.com/261215/p10"]
    assert [i.ext_id for i in items] == ["t9", "t10"]
