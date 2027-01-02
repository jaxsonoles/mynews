"""Polite HTTP: conditional GET, one request per host at a time, jitter, backoff."""
import asyncio
import ipaddress
import random
import re
import socket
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


def public_address(host: str, addresses: list[str]) -> bool:
    """True when every address a host resolves to is a public internet address.

    Article links come from feeds written by strangers. Without this, a link to
    127.0.0.1, a LAN router, a tailnet machine or a cloud metadata address would be
    fetched from inside the network and its text shown in the reader.
    """
    if not host or not addresses:
        return False
    for raw in addresses:
        try:
            ip = ipaddress.ip_address(raw.split("%")[0])
        except ValueError:
            return False
        if getattr(ip, "ipv4_mapped", None):
            ip = ip.ipv4_mapped
        if not ip.is_global or ip.is_multicast:
            return False   # private, loopback, link-local, CGNAT (tailnet), reserved
    return True


async def _resolve(host: str) -> list[str]:
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError):
        return []
    return sorted({info[4][0] for info in infos})


class NotPublic(Exception):
    """A connection opened for a `public_only` fetch reached an address that is not public."""


def _check_peer(stream) -> None:
    peer = stream.get_extra_info("server_addr")
    if not peer or not public_address("peer", [str(peer[0])]):
        raise NotPublic


async def _check_connected(event: str, info: dict) -> None:
    """httpcore trace hook. The client looks the host up again after `public_address` has
    passed it, and a hostile name can answer differently the second time. So the address
    really connected to is checked too, before anything is sent."""
    if event == "connection.connect_tcp.complete":
        try:
            _check_peer(info["return_value"])
        except NotPublic:
            await info["return_value"].aclose()
            raise


class Fetcher:
    def __init__(self, client: httpx.AsyncClient, rng: random.Random | None = None,
                 resolve=_resolve) -> None:
        self._client = client
        self._rng = rng or random.Random()
        self._locks: dict[str, asyncio.Lock] = {}
        self._resolve = resolve

    async def get(self, url: str, etag: str | None = None, last_modified: str | None = None,
                  public_only: bool = False, deadline: float | None = None) -> FetchResult:
        """One polite GET. `public_only` is for links that came out of fetched content
        (article pages): every hop, including redirects, must resolve to a public address."""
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
                read = self._read_public(url, headers) if public_only \
                    else self._read(url, headers, etag, last_modified, follow=True)
                return await asyncio.wait_for(read, deadline or tuning.FETCH_DEADLINE_SECONDS)
            except TimeoutError:
                return FetchResult("timed out")
            except httpx.HTTPError as e:
                return FetchResult(f"{type(e).__name__}: {e}"[:120])

    async def _read_public(self, url: str, headers: dict) -> FetchResult:
        """Follow redirects by hand, refusing any hop that is not a public web address."""
        for _ in range(tuning.FETCH_MAX_REDIRECTS + 1):
            parts = urlsplit(url)
            host = parts.hostname or ""
            if parts.scheme not in ("http", "https") or not public_address(host, await self._resolve(host)):
                return FetchResult("refused: not a public address")
            try:
                res = await self._read(url, headers, None, None, follow=False)
            except NotPublic:
                return FetchResult("refused: not a public address")
            if not res.status.startswith("redirect "):
                return res
            url = res.status[len("redirect "):]
        return FetchResult("too many redirects")

    async def _read(self, url: str, headers: dict, etag: str | None, last_modified: str | None,
                    follow: bool) -> FetchResult:
        extensions = {} if follow else {"trace": _check_connected}
        async with self._client.stream("GET", url, headers=headers, follow_redirects=follow,
                                       extensions=extensions) as r:
            if not follow and "network_stream" in r.extensions:
                _check_peer(r.extensions["network_stream"])   # a connection kept open from before
            if r.status_code == 304:
                return FetchResult("not modified", etag=etag, last_modified=last_modified)
            if not follow and r.status_code in (301, 302, 303, 307, 308) and r.headers.get("location"):
                return FetchResult("redirect " + str(r.url.join(r.headers["location"])))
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

    async def push(self, url: str, body: bytes, headers: dict) -> tuple[int | None, str]:
        """One POST to a push service (mynews/notify.py checks the address first). Returns
        the status, or None when there was no answer, and a short description."""
        async def send() -> tuple[int, str]:
            r = await self._client.post(url, content=body, headers=headers, follow_redirects=False)
            # A push service explains a refusal in a short body; never read a long one.
            return r.status_code, r.text[:200] if r.status_code >= 300 else ""
        try:
            return await asyncio.wait_for(send(), tuning.PUSH_DEADLINE_SECONDS)
        except TimeoutError:
            return None, "timed out"
        except httpx.HTTPError as e:
            return None, f"{type(e).__name__}: {e}"[:120]

    async def page_title(self, url: str) -> str:
        """Best-effort title of a page, for sources that only list URLs."""
        res = await self.get(url, public_only=True)
        if res.body is None:
            return ""
        m = _TITLE.search(res.body[:200_000].decode("utf-8", "replace"))
        return clean_text(m.group(1) or m.group(2), 300) if m else ""
