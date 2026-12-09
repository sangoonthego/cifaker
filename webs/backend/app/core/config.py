"""Application configuration loaded from environment variables and optional .env file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[2]
WEBS_ROOT = BACKEND_ROOT.parent


def _resolve_backend_path(raw: str | Path) -> Path:
    path = Path(raw)
    if path.is_absolute():
        return path.resolve()
    return (BACKEND_ROOT / path).resolve()


class Settings(BaseSettings):
    """Runtime settings for the Cifaker / ProofLens FastAPI backend."""

    model_config = SettingsConfigDict(
        env_prefix="CIFAKER_",
        env_file=str(BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Cifaker / ProofLens API"
    app_version: str = "0.1.0"
    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "INFO"

    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    # Persistence
    database_url: str = (
        f"sqlite:///{(WEBS_ROOT / 'runtime' / 'database' / 'cifaker.db').as_posix()}"
    )

    # Trusted artifact paths
    model_manifest: str = str(WEBS_ROOT / "model_artifacts" / "manifest.json")
    artifacts_root: str = str(WEBS_ROOT / "model_artifacts")
    fallback_manifest_example: str = str(WEBS_ROOT / "model_artifacts" / "manifest.example.json")

    # Execution & safety bounds
    device: str = "auto"
    model_cache_capacity: int = Field(default=2, ge=1, le=8)
    max_concurrent_inferences: int = Field(default=2, ge=1, le=16)
    max_image_bytes: int = Field(default=20 * 1024 * 1024, ge=1024)  # 20 MiB
    max_image_pixels: int = Field(default=40_000_000, ge=1024)  # 40 MP bomb guard
    max_image_dimension: int = Field(default=12_000, ge=64)

    # Explicit opt-in demo mode (NEVER silent fallback!)
    demo_mode: bool = False

    # Privacy defaults
    retain_uploaded_images: bool = False

    # Repository metadata
    github_repo_url: str = "https://github.com/sangoonthego/cifaker"

    @field_validator("device")
    @classmethod
    def _validate_device(cls, value: str) -> str:
        norm = value.strip().lower()
        if norm not in {"auto", "cpu", "cuda"} and not norm.startswith("cuda:"):
            raise ValueError("CIFAKER_DEVICE must be 'auto', 'cpu', 'cuda', or 'cuda:<index>'.")
        return norm

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def resolved_manifest_path(self) -> Path:
        return _resolve_backend_path(self.model_manifest)

    @property
    def resolved_fallback_manifest_path(self) -> Path:
        return _resolve_backend_path(self.fallback_manifest_example)

    @property
    def resolved_artifacts_root(self) -> Path:
        return _resolve_backend_path(self.artifacts_root)

    @property
    def resolved_database_url(self) -> str:
        if self.database_url.startswith("sqlite:///") and not self.database_url.startswith(
            "sqlite:///:memory:"
        ):
            raw_db_path = self.database_url[len("sqlite:///") :]
            db_path = _resolve_backend_path(raw_db_path)
            db_path.parent.mkdir(parents=True, exist_ok=True)
            return f"sqlite:///{db_path.as_posix()}"
        return self.database_url


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings."""
    return Settings()
