"""Source reliability: bounded, inherited by subdomains, and monotone in who reports."""
from hypothesis import given
from hypothesis import strategies as st

from mynews import trust

hosts = st.one_of(st.sampled_from(sorted(trust.DOMAINS)), st.text("abcdefghij.-", max_size=20),
                  st.sampled_from(["", "nih.gov", "mit.edu", "random-blog.net", "WWW.Reuters.com."]))


@given(hosts)
def test_trust_is_one_of_the_tiers(host):
    assert trust.trust(host) in (trust.PRIMARY, trust.MAJOR, trust.SPECIALIST, trust.COMMUNITY, trust.UNKNOWN)


@given(st.sampled_from(sorted(trust.DOMAINS)), st.text("abcdefghij", min_size=1, max_size=8))
def test_subdomains_and_www_inherit(host, sub):
    assert trust.trust(f"{sub}.{host}") == trust.trust(f"www.{host}") == trust.trust(host.upper()) == trust.DOMAINS[host]


def test_tiers_examples():
    assert trust.trust("reuters.com") == trust.trust("cdc.gov") == trust.trust("ox.ac.uk") == trust.PRIMARY
    assert trust.trust("nytimes.com") == trust.MAJOR and trust.trust("arstechnica.com") == trust.SPECIALIST
    assert trust.trust("news.ycombinator.com") == trust.COMMUNITY
    # Anyone can publish a repository or a model page: first-hand, but not established reporting.
    assert trust.trust("github.com") == trust.trust("huggingface.co") == trust.COMMUNITY
    assert trust.trust("github.blog") == trust.PRIMARY and trust.trust("arxiv.org") == trust.SPECIALIST
    assert trust.label({"github.com"}) == "community"
    assert trust.trust("totally-real-news.biz") == trust.trust("") == trust.UNKNOWN
    assert trust.trust("notreuters.com") == trust.UNKNOWN  # a suffix match must be on a label boundary


@given(st.sets(hosts, max_size=8), hosts)
def test_another_outlet_never_lowers_coverage_or_the_label(domains, extra):
    order = ["unverified", "community", "specialist", "established"]
    assert trust.coverage(domains | {extra}) >= trust.coverage(domains)
    assert order.index(trust.label(domains | {extra})) >= order.index(trust.label(domains))


def test_trusted_outlets_outweigh_a_crowd_of_unknown_ones():
    assert trust.coverage({"reuters.com", "nytimes.com"}) > trust.coverage({"a.biz", "b.biz", "c.biz", "d.biz"})
    assert trust.label({"a.biz", "b.biz"}) == "unverified" and trust.label({"a.biz", "apnews.com"}) == "established"
