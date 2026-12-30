"""env -> Config. Nothing else reads settings from os.environ."""
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Config:
    db_path: Path
    sources_path: Path
    profile_seed: Path
    model_cache: Path
    frontend_dist: Path
    host: str
    port: int
    user_agent: str
    push_key: Path
    push_contact: str
    allowed_hosts: tuple[str, ...] = ()


def load() -> Config:
    data = Path(os.environ.get("MYNEWS_DATA", ROOT / "data"))
    return Config(
        db_path=Path(os.environ.get("MYNEWS_DB", data / "mynews.db")),
        sources_path=Path(os.environ.get("MYNEWS_SOURCES", ROOT / "sources.yaml")),
        profile_seed=Path(os.environ.get("MYNEWS_PROFILE_SEED", ROOT / "profile.seed.yaml")),
        model_cache=Path(os.environ.get("MYNEWS_MODEL_CACHE", data / "models")),
        frontend_dist=Path(os.environ.get("MYNEWS_FRONTEND", ROOT / "frontend" / "dist")),
        host=os.environ.get("MYNEWS_HOST", "127.0.0.1"),
        port=int(os.environ.get("MYNEWS_PORT", "8940")),
        user_agent=os.environ.get("MYNEWS_USER_AGENT", "MyNews/0.1 (personal feed reader)"),
        # The push key pair is made on first use. The contact goes to the push services in
        # each request, so a service can reach whoever runs this; set your own.
        push_key=Path(os.environ.get("MYNEWS_PUSH_KEY", data / "vapid.pem")),
        push_contact=os.environ.get("MYNEWS_PUSH_CONTACT", "mailto:mynews@example.com"),
        # Names the app is reached under besides localhost, an IP address, a bare or .local
        # name and *.ts.net, comma separated. Any other is refused (mynews/api.py, `guard`).
        allowed_hosts=tuple(h.strip().lower() for h in os.environ.get("MYNEWS_ALLOWED_HOSTS", "").split(",")
                            if h.strip()),
    )
