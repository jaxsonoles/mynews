"""Fetch every source in sources.yaml once and report what came back.

Run: ~/.local/bin/uv run python spikes/check_sources.py
"""
import asyncio
import json
import sys
import time
from pathlib import Path

import feedparser
import httpx
import yaml

UA = "MyNews/0.1 (personal feed reader)"
ROOT = Path(__file__).resolve().parent.parent


def summarise(kind: str, body: bytes) -> tuple[int, str]:
    """Return (item count, newest timestamp or note)."""
    if kind == "feed":
        d = feedparser.parse(body)
        newest = ""
        stamps = [e.get("published_parsed") or e.get("updated_parsed") for e in d.entries]
        stamps = [s for s in stamps if s]
        if stamps:
            newest = time.strftime("%Y-%m-%d %H:%M", max(stamps))
        return len(d.entries), newest
    if kind == "json":
        data = json.loads(body)
        if isinstance(data, list):
            return len(data), ""
        for key in ("hits", "data", "results", "hackathons", "clusters", "feed"):
            if isinstance(data.get(key), list):
                return len(data[key]), key
            if isinstance(data.get(key), dict) and isinstance(data[key].get("results"), list):
                return len(data[key]["results"]), key
        return len(data), "keys"
    if kind == "sitemap":
        return body.count(b"<loc>"), "locs"
    return len(body), "bytes"


async def check(client: httpx.AsyncClient, sem: asyncio.Semaphore, src: dict) -> dict:
    async with sem:
        t0 = time.monotonic()
        try:
            r = await client.get(src["url"])
            ms = int((time.monotonic() - t0) * 1000)
            if r.status_code != 200:
                return {**src, "ok": False, "note": f"HTTP {r.status_code}", "ms": ms}
            n, newest = summarise(src["kind"], r.content)
            cond = "etag" if "etag" in r.headers else ("lastmod" if "last-modified" in r.headers else "-")
            return {**src, "ok": n > 0, "n": n, "newest": newest, "ms": ms, "cond": cond,
                    "note": "" if n > 0 else "0 items"}
        except Exception as e:  # report, don't raise: one bad source must not stop the run
            return {**src, "ok": False, "note": f"{type(e).__name__}: {e}"[:80],
                    "ms": int((time.monotonic() - t0) * 1000)}


async def main() -> int:
    sources = yaml.safe_load((ROOT / "sources.yaml").read_text())
    sem = asyncio.Semaphore(8)
    async with httpx.AsyncClient(headers={"User-Agent": UA}, timeout=25,
                                 follow_redirects=True) as client:
        rows = await asyncio.gather(*(check(client, sem, s) for s in sources))
    bad = 0
    for r in rows:
        mark = "ok " if r["ok"] else "BAD"
        bad += not r["ok"]
        print(f"{mark} {r['id']:<16} {r['lane']:<8} n={r.get('n', '-')!s:<6} "
              f"{r.get('newest', ''):<16} {r.get('cond', ''):<7} {r['ms']:>5}ms  {r.get('note', '')}")
    print(f"\n{len(rows) - bad}/{len(rows)} sources ok")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
