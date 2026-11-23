"""Schemas for the benchmark report (written by ml/nightvision_ml/evaluate.py) and job summary."""

from __future__ import annotations

from pydantic import BaseModel, Field


class BenchmarkEntry(BaseModel):
    method: str
    label: str
    family: str  # reference | classical | diffusion
    psnr: float
    ssim: float = Field(ge=0.0, le=1.0)
    lpips: float | None = None
    inference_ms: float = Field(ge=0.0)
    n_images: int = Field(ge=1)
    map: float | None = None
    map_50: float | None = None
    recall: float | None = None
    detection_images: int | None = None


class BenchmarkReport(BaseModel):
    generated_at: str
    lol_test_images: int
    ddim_steps: int
    notes: str = ""
    entries: list[BenchmarkEntry]


class BenchmarkResponse(BaseModel):
    available: bool
    report: BenchmarkReport | None = None


class MethodSummary(BaseModel):
    method: str
    count: int
    mean_duration_ms: float | None


class JobsSummary(BaseModel):
    total_jobs: int
    by_status: dict[str, int]
    by_method: list[MethodSummary]
    mean_luminance_gain: float | None
