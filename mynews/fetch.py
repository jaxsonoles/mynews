"""Polite HTTP: conditional GET, one request per host at a time, jitter, backoff."""
import asyncio
import random
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from urllib.parse import urlsplit

import httpx

from . import tuning
from .text import clean_text

_TITLE = re.compile(
    r'<meta[^>]+property=["\']og:title["\'][^>]+content=["\']([^"\']+)["\']|<title[^>]*>(.*?)</title>',
    re.I | re.S)


@dataclass
class FetchResult:
    status: str                 # "ok", "not modified", or a short error description
    body: bytes | None = None
    etag: str | None = None
    last_modified: str | None = None

    @property
    def ok(self) -> bool:
        return self.status in ("ok", "not modified")


def next_due(now: datetime, every_min: int, fail_count: int) -> datetime:
    """When to poll next. Each consecutive failure doubles the wait, up to a cap."""
    wait = every_min * (2 ** min(fail_count, 16))
    return now + timedelta(minutes=min(wait, max(every_min, tuning.BACKOFF_CAP_MINUTES)))


class Fetcher:
    def __init__(self, client: httpx.AsyncClient, rng: random.Random | None = None) -> None:
        self._client = client
        self._rng = rng or random.Random()
        self._locks: dict[str, asyncio.Lock] = {}

    async def get(self, url: str, etag: str | None = None,
                  last_modified: str | None = None) -> FetchResult:
        headers = {}
        if etag:
            headers["If-None-Match"] = etag
        if last_modified:
            headers["If-Modified-Since"] = last_modified
        host = urlsplit(url).hostname or ""
        async with self._locks.setdefault(host, asyncio.Lock()):
            await asyncio.sleep(self._rng.uniform(*tuning.HOST_JITTER_SECONDS))
            try:
                # httpx timeouts bound each read, not the request: a server dripping one
                # byte a second would hold the whole polling cycle without this.
                return await asyncio.wait_for(self._read(url, headers, etag, last_modified),
                                              tuning.FETCH_DEADLINE_SECONDS)
            except TimeoutError:
                return FetchResult("timed out")
            except httpx.HTTPError as e:
                return FetchResult(f"{type(e).__name__}: {e}"[:120])

    async def _read(self, url: str, headers: dict, etag: str | None,
                    last_modified: str | None) -> FetchResult:
        async with self._client.stream("GET", url, headers=headers) as r:
            if r.status_code == 304:
                return FetchResult("not modified", etag=etag, last_modified=last_modified)
            if r.status_code != 200:
                return FetchResult(f"HTTP {r.status_code}")
            chunks, size = [], 0
            async for chunk in r.aiter_bytes():
                size += len(chunk)
                if size > tuning.FETCH_MAX_BYTES:
                    return FetchResult("too large")
                chunks.append(chunk)
            return FetchResult("ok", b"".join(chunks), r.headers.get("etag"),
                               r.headers.get("last-modified"))

    async def page_title(self, url: str) -> str:
        """Best-effort title of a page, for sources that only list URLs."""
        res = await self.get(url)
        if res.body is None:
            return ""
        m = _TITLE.search(res.body[:200_000].decode("utf-8", "replace"))
        return clean_text(m.group(1) or m.group(2), 300) if m else ""
