"""URL canonicalisation and title normalisation, stated as algebraic laws."""
import time
from urllib.parse import urlencode

from hypothesis import given
from hypothesis import strategies as st

from mynews.text import canonical_url, clean_text, domain_of, title_key, tokens

label = st.text("abcdefghijklmnopqrstuvwxyz0123456789", min_size=1, max_size=10)
host = st.builds(lambda parts, tld: ".".join(parts + [tld]),
                 st.lists(label, min_size=1, max_size=3), st.sampled_from(["com", "org", "io", "ai"]))
segment = st.text("abcdefghijklmnopqrstuvwxyzABCDEF0123456789-_.~", min_size=1, max_size=12)
path = st.builds(lambda segs: "".join("/" + s for s in segs), st.lists(segment, max_size=4))
param = st.tuples(st.text("abcdefghijk", min_size=1, max_size=6).map(lambda k: "q" + k),
                  st.text("abcXYZ019 -_&=%+", max_size=8))
params = st.lists(param, max_size=4)


def build(scheme: str, host: str, path: str, pairs: list[tuple[str, str]]) -> str:
    return f"{scheme}://{host}{path}" + (f"?{urlencode(pairs)}" if pairs else "")


urls = st.builds(build, st.sampled_from(["http", "https", "HTTP", "Https"]), host, path, params)


@given(st.text())
def test_canonical_is_idempotent_on_arbitrary_text(s):
    once = canonical_url(s)
    assert canonical_url(once) == once


@given(urls)
def test_canonical_is_idempotent_on_urls(u):
    once = canonical_url(u)
    assert canonical_url(once) == once


@given(urls)
def test_canonical_output_is_https_without_fragment_or_www(u):
    out = canonical_url(u)
    assert out.startswith("https://")
    assert "#" not in out
    assert not out.startswith("https://www.")


@given(host, path, params, st.sampled_from(["http", "https"]), st.sampled_from(["", "www.", "WWW."]),
       st.booleans(), st.text("abcdef", max_size=6))
def test_cosmetic_variants_collapse_to_one_url(h, p, pairs, scheme, www, slash, frag):
    plain = build("https", h, p, pairs)
    variant = f"{scheme}://{www}{h.upper()}{p}{'/' if slash else ''}"
    variant += (f"?{urlencode(pairs)}" if pairs else "") + (f"#{frag}" if frag else "")
    assert canonical_url(variant) == canonical_url(plain)


@given(host, path, params, st.lists(st.tuples(
    st.sampled_from(["utm_source", "utm_medium", "utm_campaign", "fbclid", "gclid", "ref", "UTM_Term"]),
    st.text("abc123", max_size=6)), min_size=1, max_size=4), st.randoms())
def test_tracking_parameters_and_query_order_do_not_matter(h, p, pairs, tracking, rnd):
    mixed = pairs + tracking
    rnd.shuffle(mixed)
    assert canonical_url(build("https", h, p, mixed)) == canonical_url(build("https", h, p, pairs))


@given(host, path, params)
def test_distinct_real_parameters_are_kept(h, p, pairs):
    with_extra = pairs + [("zzkeep", "1")]
    assert canonical_url(build("https", h, p, with_extra)) != canonical_url(build("https", h, p, pairs))


@given(st.integers(1000, 2699), st.integers(1, 99999), st.integers(1, 12))
def test_arxiv_forms_are_one_paper(yymm, num, version):
    pid = f"{yymm:04d}.{num:05d}"
    forms = [f"https://arxiv.org/abs/{pid}", f"http://arxiv.org/abs/{pid}v{version}",
             f"https://arxiv.org/pdf/{pid}", f"https://arxiv.org/pdf/{pid}v{version}.pdf",
             f"https://export.arxiv.org/abs/{pid}", f"https://www.arxiv.org/abs/{pid}?utm_source=x"]
    assert {canonical_url(f) for f in forms} == {f"https://arxiv.org/abs/{pid}"}


def test_youtube_forms_are_one_video():
    forms = ["https://youtu.be/abc123XYZ", "https://www.youtube.com/watch?v=abc123XYZ&t=42s",
             "https://m.youtube.com/watch?feature=share&v=abc123XYZ"]
    assert {canonical_url(f) for f in forms} == {"https://youtube.com/watch?v=abc123XYZ"}


def test_non_urls_pass_through_stripped():
    assert canonical_url("  not a url ") == "not a url"
    assert canonical_url("mailto:a@b.co") == "mailto:a@b.co"
    assert canonical_url("http://[bad") == "http://[bad"


@given(urls)
def test_domain_has_no_www_and_is_lowercase(u):
    d = domain_of(canonical_url(u))
    assert d == d.lower() and not d.startswith("www.") and d


words = st.lists(st.text("abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=8), min_size=1, max_size=8)


@given(words, st.data())
def test_title_key_ignores_case_punctuation_and_spacing(ws, data):
    noisy = []
    for w in ws:
        w = data.draw(st.sampled_from([w, w.upper(), w.capitalize()]))
        noisy.append(w + data.draw(st.sampled_from(["", ",", ":", "!", " —", "  "])))
    assert title_key(" ".join(noisy)) == title_key(" ".join(ws))


@given(words, words)
def test_title_key_separates_different_word_sequences(a, b):
    assert (title_key(" ".join(a)) == title_key(" ".join(b))) == (a == b)


@given(st.text())
def test_tokens_are_normalised_words(s):
    for t in tokens(s):
        assert t and t == t.casefold() and not any(c.isspace() for c in t)


@given(st.text(), st.integers(1, 200))
def test_clean_text_is_single_spaced_and_bounded(s, limit):
    out = clean_text(s, limit)
    assert out == out.strip()
    assert "  " not in out and "\n" not in out and "\t" not in out
    assert len(out) <= limit + 1


def test_clean_text_strips_markup_and_entities():
    assert clean_text("<p>Rates &amp; <b>jobs</b></p>\n fall") == "Rates & jobs fall"
    assert clean_text(None) == ""


@given(host, path, params, st.integers(0, 3), st.sampled_from([None, 80, 443, 8080]),
       st.sampled_from(["http", "https"]))
def test_idempotent_with_repeated_www_and_explicit_ports(h, p, pairs, www, port, scheme):
    u = build(scheme, "www." * www + h + (f":{port}" if port else ""), p, pairs)
    once = canonical_url(u)
    assert canonical_url(once) == once


@given(host, path, params)
def test_default_ports_vanish_and_other_ports_stay(h, p, pairs):
    plain = canonical_url(build("https", h, p, pairs))
    assert canonical_url(build("http", f"{h}:80", p, pairs)) == plain
    assert canonical_url(build("https", f"{h}:443", p, pairs)) == plain
    assert canonical_url(build("http", f"{h}:443", p, pairs)) == plain
    assert canonical_url(build("https", f"{h}:8080", p, pairs)) != plain
    assert f"{h}:8080" in canonical_url(build("https", f"{h}:8080", p, pairs))


@given(st.text(max_size=60))
def test_is_web_url_never_raises_and_only_accepts_http(s):
    from mynews.text import is_web_url
    ok = is_web_url(s)
    assert isinstance(ok, bool)
    if ok:
        assert s.strip().lower().startswith(("http://", "https://"))


def test_is_web_url_examples():
    from mynews.text import is_web_url
    assert is_web_url("https://ex.com/a") and is_web_url(" HTTP://EX.com ")
    for bad in ("javascript:alert(1)", "data:text/html,x", "//ex.com", "https://", None, 7, ""):
        assert not is_web_url(bad)


def test_clean_text_takes_linear_time_on_unclosed_tags():
    """An article page may carry a million "&lt;". Rescanning to the end at each one held the
    whole process for minutes."""
    started = time.monotonic()
    assert clean_text("a <b>c</b> " + "<" * 300_000) == "a c " + "<" * 300_000
    assert time.monotonic() - started < 5
