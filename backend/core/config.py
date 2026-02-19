"""
Application configuration.

Loads environment variables via pydantic-settings.
A single `settings` singleton is imported everywhere;
route handlers receive it through Depends(get_settings).
"""

from functools import lru_cache
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All application settings resolved from environment variables / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── App ──────────────────────────────────────────────────────────────────
    app_name: str = Field(default="LorvenAI", description="Human-readable app name")
    app_version: str = Field(default="0.1.0")
    debug: bool = Field(default=False)
    environment: str = Field(default="production")  # production | development | test

    # ── Server ───────────────────────────────────────────────────────────────
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000)

    # ── CORS ─────────────────────────────────────────────────────────────────
    # Comma-separated origins in env: CORS_ORIGINS=http://localhost:3000,https://app.example.com
    cors_origins: List[str] = Field(default=["http://localhost:3000", "http://localhost:5173"])
    cors_allow_credentials: bool = Field(default=True)
    cors_allow_methods: List[str] = Field(default=["*"])
    cors_allow_headers: List[str] = Field(default=["*"])

    # ── AI / Gemini ───────────────────────────────────────────────────────────
    gemini_api_key: str = Field(default="")
    gemini_image_api_key: str = Field(default="")
    # Extra keys supplied as comma-separated lists for key-pool rotation
    gemini_key_pool: str = Field(default="")        # "key1,key2,key3"
    gemini_image_key_pool: str = Field(default="")

    # ── Models ────────────────────────────────────────────────────────────────
    text_model: str = Field(default="gemini-2.5-flash")
    image_model: str = Field(default="gemini-2.5-flash-image")

    # ── Storage ───────────────────────────────────────────────────────────────
    user_data_root: str = Field(default="")   # Falls back to utils.paths.get_user_data_root()
    generated_images_dir: str = Field(default="generated_images")
    upload_dir: str = Field(default="uploads")
    max_upload_size_mb: int = Field(default=20)

    # ── Security (future) ────────────────────────────────────────────────────
    api_secret_key: str = Field(default="change-me-in-production")
    access_token_expire_minutes: int = Field(default=60)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached Settings singleton. Use as FastAPI dependency: Depends(get_settings)."""
    return Settings()


# Module-level singleton for non-DI consumers (services, utils, etc.)
settings = get_settings()
