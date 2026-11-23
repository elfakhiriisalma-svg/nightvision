"""API schemas for jobs and methods."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, field_serializer


def _as_utc_iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:  # SQLite returns naive datetimes; everything is stored in UTC
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


class ImageStats(BaseModel):
    mean_luminance: float
    contrast: float
    saturation_ratio: float


class JobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    status: str
    method: str
    params: dict[str, Any]
    run_detection: bool
    original_name: str
    width: int
    height: int
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    duration_ms: float | None
    stats_before: ImageStats | None
    stats_after: ImageStats | None
    method_info: dict[str, Any] | None
    detection: dict[str, Any] | None
    error: str | None
    original_url: str | None = None
    enhanced_url: str | None = None

    @field_serializer("created_at", "started_at", "finished_at")
    def _serialize_dt(self, value: datetime | None) -> str | None:
        return _as_utc_iso(value)


class JobList(BaseModel):
    items: list[JobOut]
    total: int
    limit: int
    offset: int


class ParamSpecOut(BaseModel):
    name: str
    label: str
    type: str
    default: float | int | None
    minimum: float
    maximum: float
    step: float
    description: str


class MethodOut(BaseModel):
    id: str
    label: str
    family: str
    description: str
    available: bool
    unavailable_reason: str | None
    params: list[ParamSpecOut]


class HealthOut(BaseModel):
    status: str
    version: str
    detection_enabled: bool
    available_methods: list[str]
