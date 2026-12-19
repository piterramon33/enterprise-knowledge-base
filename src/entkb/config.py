"""Runtime settings, read once from the environment.

There is deliberately no default signing secret: a service that starts with a
well-known key lets anyone mint a token carrying any groups they like, which
defeats every other control in this project.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

MIN_SECRET_BYTES = 32


class ConfigError(RuntimeError):
    """The environment does not describe a safe configuration."""


def default_data_dir() -> Path:
    # Kept out of the project folder on purpose: cloud-synced folders (OneDrive,
    # Dropbox) lock and re-upload database files while they are being written.
    return Path.home() / ".entkb"


@dataclass(frozen=True)
class Settings:
    jwt_secret: str
    database_url: str
    qdrant_url: str | None = None
    qdrant_path: str | None = None  # None with no URL means in-memory
    qdrant_api_key: str | None = None
    jwt_issuer: str = "entkb"
    jwt_audience: str = "entkb-api"
    token_ttl_minutes: int = 30
    answerer: str = "auto"  # auto | extractive | claude | gemini
    model: str | None = None  # None means the chosen provider's default
    top_k: int = 5
    max_top_k: int = 20
    demo: bool = False

    def __post_init__(self) -> None:
        if len(self.jwt_secret.encode()) < MIN_SECRET_BYTES:
            raise ConfigError(
                f"ENTKB_JWT_SECRET must be at least {MIN_SECRET_BYTES} bytes. "
                'Generate one with: python -c "import secrets; print(secrets.token_urlsafe(48))"'
            )
        if self.token_ttl_minutes <= 0:
            raise ConfigError("ENTKB_TOKEN_TTL_MIN must be positive.")

    @classmethod
    def from_env(cls, *, jwt_secret: str | None = None) -> "Settings":
        data_dir = Path(os.environ.get("ENTKB_DATA_DIR") or default_data_dir())
        secret = jwt_secret or os.environ.get("ENTKB_JWT_SECRET", "")
        if not secret:
            raise ConfigError(
                "ENTKB_JWT_SECRET is not set. The service will not start with a default key."
            )
        qdrant_url = os.environ.get("ENTKB_QDRANT_URL") or None
        database_url = os.environ.get("ENTKB_DATABASE_URL")
        if not database_url or (not qdrant_url):
            data_dir.mkdir(parents=True, exist_ok=True)
        return cls(
            jwt_secret=secret,
            database_url=database_url or f"sqlite:///{(data_dir / 'entkb.db').as_posix()}",
            qdrant_url=qdrant_url,
            qdrant_path=None if qdrant_url else str(data_dir / "qdrant"),
            qdrant_api_key=os.environ.get("ENTKB_QDRANT_API_KEY") or None,
            token_ttl_minutes=int(os.environ.get("ENTKB_TOKEN_TTL_MIN", "30")),
            answerer=os.environ.get("ENTKB_ANSWERER", "auto"),
            model=os.environ.get("ENTKB_MODEL") or None,
            demo=os.environ.get("ENTKB_DEMO", "") == "1",
        )
