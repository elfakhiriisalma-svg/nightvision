"""Application settings, read from environment variables prefixed with ``NV_`` (or a .env file)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="NV_", env_file=".env", extra="ignore")

    # Storage
    data_dir: Path = Path("./data")
    database_url: str | None = Field(default=None, description="Defaults to a SQLite file in data_dir.")
    weights_dir: Path = Path("./weights")  # expects diffusion_a.pt / diffusion_b.pt / diffusion_c.pt
    benchmark_path: Path = Path("./results/benchmark.json")

    # Upload limits (defence against oversized or malicious files)
    max_upload_mb: int = Field(default=15, ge=1, le=200)
    max_image_pixels: int = Field(default=25_000_000, ge=1_000)
    max_side: int = Field(default=2048, ge=64, description="Larger images are downscaled to this side.")

    # HTTP
    cors_origins: list[str] = ["http://localhost:5173"]

    # Execution
    job_execution: Literal["thread", "inline"] = "thread"
    device: str = "cpu"  # e.g. "cuda" when a GPU is available

    # Detection (frozen COCO detector)
    detection_enabled: bool = True
    detection_score_threshold: float = Field(default=0.5, ge=0.0, le=1.0)

    log_level: str = "INFO"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def resolved_database_url(self) -> str:
        return self.database_url or f"sqlite:///{(self.data_dir / 'nightvision.db').resolve()}"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def results_dir(self) -> Path:
        return self.data_dir / "results"
