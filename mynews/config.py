"""env -> Config. Nothing else reads os.environ."""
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
    )
