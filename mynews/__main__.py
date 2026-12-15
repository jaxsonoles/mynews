"""python -m mynews api | worker | once | doctor"""
import asyncio
import logging
import sys

import httpx

from . import config
from .db import open_db


def _once(cfg: config.Config) -> int:
    from .embed import FastEmbedder
    from .fetch import Fetcher
    from .sources import load_sources
    from .worker import run_once, sync_sources

    async def go() -> dict[str, str]:
        conn = open_db(cfg.db_path)
        sources = load_sources(cfg.sources_path)
        sync_sources(conn, sources)
        async with httpx.AsyncClient(headers={"User-Agent": cfg.user_agent}, timeout=25,
                                     follow_redirects=True) as client:
            return await run_once(conn, sources, Fetcher(client), FastEmbedder(cfg.model_cache))

    statuses = asyncio.run(go())
    bad = {k: v for k, v in statuses.items() if v not in ("ok", "not modified")}
    print(f"polled {len(statuses)} sources, {len(bad)} failed")
    for k, v in bad.items():
        print(f"  {k}: {v}")
    return 1 if bad else 0


def _doctor(cfg: config.Config) -> int:
    conn = open_db(cfg.db_path)
    row = conn.execute("SELECT (SELECT count(*) FROM stories) AS stories, "
                       "(SELECT count(*) FROM items) AS items, "
                       "(SELECT count(*) FROM sources WHERE enabled = 1) AS sources, "
                       "(SELECT count(*) FROM sources WHERE enabled = 1 AND fail_count > 0) AS failing, "
                       "(SELECT max(last_ok_at) FROM sources) AS last_ok").fetchone()
    print(f"db: {cfg.db_path}")
    print(f"stories={row['stories']} items={row['items']} sources={row['sources']} "
          f"failing={row['failing']} last_ok={row['last_ok']}")
    print(f"frontend built: {(cfg.frontend_dist / 'index.html').is_file()}")
    return 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    cfg = config.load()
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "api":
        import uvicorn

        from .api import create_app
        uvicorn.run(create_app(cfg), host=cfg.host, port=cfg.port, log_level="warning",
                    timeout_graceful_shutdown=3)
        return 0
    if cmd == "worker":
        from .worker import run_forever
        asyncio.run(run_forever(cfg))
        return 0
    if cmd == "once":
        return _once(cfg)
    if cmd == "doctor":
        return _doctor(cfg)
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
