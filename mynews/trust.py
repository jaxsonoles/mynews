"""How much weight an outlet's reporting carries. An editable starting list, not a verdict.

Used three ways: a story's coverage counts trusted outlets more than unknown ones,
the most trusted outlet's headline leads the story, and a story carried only by
unknown outlets is labelled as such.

Tiers:
  1.0  primary sources and wire services: the organisation itself, government
       publications, AP, Reuters, public broadcasters with editorial standards
  0.9  major newsrooms with corrections policies
  0.8  established specialist press and long-running expert blogs
  0.5  community aggregators and launch platforms: good signal, unvetted content
  0.3  anything not listed (most of what Google News surfaces)
"""

PRIMARY, MAJOR, SPECIALIST, COMMUNITY, UNKNOWN = 1.0, 0.9, 0.8, 0.5, 0.3

DOMAINS: dict[str, float] = {
    # wire services and public broadcasters
    "reuters.com": PRIMARY, "apnews.com": PRIMARY, "bbc.com": PRIMARY, "bbc.co.uk": PRIMARY,
    "npr.org": PRIMARY, "pbs.org": PRIMARY, "dw.com": PRIMARY, "afp.com": PRIMARY,
    # the organisation itself, and official publications
    "openai.com": PRIMARY, "anthropic.com": PRIMARY, "deepmind.google": PRIMARY,
    "blog.google": PRIMARY, "research.google": PRIMARY, "mistral.ai": PRIMARY,
    "microsoft.com": PRIMARY, "machinelearning.apple.com": PRIMARY, "aws.amazon.com": PRIMARY,
    "cloud.google.com": PRIMARY, "github.blog": PRIMARY, "federalregister.gov": PRIMARY,
    "ec.europa.eu": PRIMARY, "openrouter.ai": PRIMARY, "nature.com": PRIMARY, "science.org": PRIMARY,
    # major newsrooms
    "nytimes.com": MAJOR, "theguardian.com": MAJOR, "washingtonpost.com": MAJOR, "wsj.com": MAJOR,
    "ft.com": MAJOR, "economist.com": MAJOR, "bloomberg.com": MAJOR, "aljazeera.com": MAJOR,
    "cnbc.com": MAJOR, "cnn.com": MAJOR, "abcnews.go.com": MAJOR, "cbsnews.com": MAJOR,
    "nbcnews.com": MAJOR, "politico.com": MAJOR, "axios.com": MAJOR, "theatlantic.com": MAJOR,
    "france24.com": MAJOR, "scmp.com": MAJOR, "latimes.com": MAJOR, "usatoday.com": MAJOR,
    "time.com": MAJOR, "propublica.org": MAJOR, "semafor.com": MAJOR, "fortune.com": MAJOR,
    # specialist press and expert blogs
    "arstechnica.com": SPECIALIST, "technologyreview.com": SPECIALIST, "techcrunch.com": SPECIALIST,
    "theverge.com": SPECIALIST, "wired.com": SPECIALIST, "404media.co": SPECIALIST,
    "the-decoder.com": SPECIALIST, "techmeme.com": SPECIALIST, "simonwillison.net": SPECIALIST,
    "importai.substack.com": SPECIALIST, "latent.space": SPECIALIST, "interconnects.ai": SPECIALIST,
    "thezvi.substack.com": SPECIALIST, "tldr.tech": SPECIALIST, "news.crunchbase.com": SPECIALIST,
    "theinformation.com": SPECIALIST, "ieee.org": SPECIALIST, "spectrum.ieee.org": SPECIALIST,
    "quantamagazine.org": SPECIALIST, "statnews.com": SPECIALIST, "lwn.net": SPECIALIST,
    "theregister.com": SPECIALIST, "venturebeat.com": SPECIALIST, "engadget.com": SPECIALIST,
    # preprints: the primary record of a claim, but not yet reviewed
    "arxiv.org": SPECIALIST,
    # community and launch platforms. Anyone can publish a repository or a model page:
    # it is a first-hand source for that project, not established reporting.
    "github.com": COMMUNITY, "huggingface.co": COMMUNITY,
    "news.ycombinator.com": COMMUNITY, "lobste.rs": COMMUNITY, "producthunt.com": COMMUNITY,
    "devpost.com": COMMUNITY, "reddit.com": COMMUNITY, "medium.com": COMMUNITY,
    "substack.com": COMMUNITY, "youtube.com": COMMUNITY, "x.com": COMMUNITY, "twitter.com": COMMUNITY,
}
_OFFICIAL_SUFFIXES = (".gov", ".edu", ".mil", ".int", ".europa.eu", ".gov.uk", ".ac.uk")


def trust(domain: str) -> float:
    """Weight in [0, 1] for a host name. Subdomains inherit from their parent."""
    host = (domain or "").strip().lower().rstrip(".")
    while host.startswith("www."):
        host = host[4:]
    if not host:
        return UNKNOWN
    if host.endswith(_OFFICIAL_SUFFIXES):
        return PRIMARY
    parts = host.split(".")
    for i in range(len(parts) - 1):
        hit = DOMAINS.get(".".join(parts[i:]))
        if hit is not None:
            return hit
    return UNKNOWN


def coverage(domains: set[str]) -> float:
    """Trust-weighted outlet count: three unknown outlets weigh less than one wire service
    plus one newsroom."""
    return sum(trust(d) for d in domains)


def label(domains: set[str]) -> str:
    """What a reader should know about who is reporting this."""
    best = max((trust(d) for d in domains), default=UNKNOWN)
    if best >= MAJOR:
        return "established"
    if best >= SPECIALIST:
        return "specialist"
    if best >= COMMUNITY:
        return "community"
    return "unverified"
