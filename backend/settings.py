from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    app_env: str = os.getenv("APP_ENV", "development")
    database_url: str = os.getenv("DATABASE_URL", f"sqlite:///{BASE_DIR / 'data' / 'app.db'}")
    redis_url: str = os.getenv("REDIS_URL", "")
    session_secret: str = os.getenv("SESSION_SECRET", "change-me")
    ml_url: str = os.getenv("ML_URL", "https://ml.fastclass.ru").rstrip("/")
    ml_api_key: str = os.getenv("ML_API_KEY", "")
    ml_schema_version: str = os.getenv("ML_SCHEMA_VERSION", "v1")
    upload_dir: Path = Path(os.getenv("UPLOAD_DIR", str(BASE_DIR / "data" / "uploads")))
    port: int = _env_int("PORT", 8090)
    max_inflight_ml: int = max(1, _env_int("MAX_INFLIGHT_ML", 4))

    @property
    def is_sqlite(self) -> bool:
        return self.database_url.startswith("sqlite")


settings = Settings()
settings.upload_dir.mkdir(parents=True, exist_ok=True)
(BASE_DIR / "data").mkdir(parents=True, exist_ok=True)

