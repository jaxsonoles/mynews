"""Other websites cannot use the reader's browser to reach the API."""
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mynews.api import create_app
from mynews.config import Config


@pytest.fixture
def client(tmp_path):
    cfg = Config(db_path=tmp_path / "t.db", sources_path=Path("x"), profile_seed=Path("x"), model_cache=Path("x"),
                 frontend_dist=tmp_path / "none", host="127.0.0.1", port=0, user_agent="t",
                 push_key=tmp_path / "vapid.pem", push_contact="mailto:t@example.com",
                 allowed_hosts=("news.example",))
    client = TestClient(create_app(cfg))
    client.db = cfg.db_path
    return client


@pytest.mark.parametrize("host", ["evil.example", "evil.example:8940", "127.0.0.1.evil.example", "evilts.net",
                                  "news.example.evil.example", "evil.example.", ""])
def test_a_page_whose_name_was_re_pointed_at_this_server_gets_nothing(client, host):
    """DNS rebinding: the browser takes evil.example for the page's own server, so neither
    CORS nor Sec-Fetch-Site stops it. Only the Host header still names the attacker."""
    same = {"Host": host, "Sec-Fetch-Site": "same-origin"}
    assert client.get("/api/profile", headers=same).status_code == 403
    assert client.post("/api/ideas", json={"title": "t", "what": "w"}, headers=same).status_code == 403


@pytest.mark.parametrize("host", ["127.0.0.1:8940", "localhost:5173", "[::1]:8940", "100.101.102.103:8940", "server",
                                  "server.tail1234.ts.net:8444", "SERVER.tail1234.TS.net", "server.local", "news.example:8444"])
def test_the_names_the_app_is_served_under_work(client, host):
    assert client.get("/api/profile", headers={"Host": host}).status_code == 200


def test_another_site_cannot_write_through_the_readers_browser(client):
    def ring(**headers):
        return client.post("/api/notifications/test", headers=headers).status_code

    conn = sqlite3.connect(client.db)
    conn.execute("INSERT INTO push_subscriptions (endpoint, p256dh, auth, device, created_at) "
                 "VALUES ('https://fcm.googleapis.com/x', 'k', 'a', 'Mac', '2026-01-01T00:00:00Z')")
    conn.commit()
    # A POST with no body needs no CORS preflight: any page could ring the phone, day or night.
    assert ring(**{"Sec-Fetch-Site": "cross-site", "Origin": "https://evil.example"}) == 403
    assert ring(**{"Sec-Fetch-Site": "same-site", "Origin": "http://testserver:3000"}) == 403   # another local app
    assert ring(Origin="https://evil.example") == 403 and ring(Origin="null") == 403            # an older browser
    assert conn.execute("SELECT count(*) FROM notifications").fetchone()[0] == 0
    conn.close()
    # A JSON body sent without a content type needs no preflight either.
    assert client.post("/api/ideas", content=b'{"title": "t", "what": "w"}',
                       headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    # The app's own pages, and callers that are not browsers.
    assert ring(**{"Sec-Fetch-Site": "same-origin", "Origin": "http://testserver"}) == 202
    assert ring(Origin="http://testserver") == 202 and ring() == 202
