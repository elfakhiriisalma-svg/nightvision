from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.core.config import Settings
from app.main import create_app


@dataclass
class FakeDetection:
    label: str
    coco_id: int
    score: float
    box_xyxy: tuple[float, float, float, float]


class FakeDetector:
    """Deterministic stand-in for the COCO detector: 'sees' a person only in bright images."""

    def detect(self, image_rgb, only_ids=None):
        if image_rgb.mean() > 60:
            return [FakeDetection("person", 1, 0.91, (2.0, 3.0, 20.0, 30.0))]
        return []


def make_settings(tmp_path: Path, **overrides) -> Settings:
    base = dict(
        data_dir=tmp_path / "data",
        weights_dir=tmp_path / "weights",
        benchmark_path=tmp_path / "results" / "benchmark.json",
        job_execution="inline",
        max_upload_mb=1,
        max_image_pixels=1_000_000,
        max_side=256,
    )
    return Settings(_env_file=None, **{**base, **overrides})


def png_bytes(width=64, height=48, brightness=20, fmt="PNG") -> bytes:
    rng = np.random.default_rng(0)
    array = np.clip(rng.integers(0, brightness * 2, size=(height, width, 3)), 0, 255).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format=fmt)
    return buffer.getvalue()


@pytest.fixture()
def settings(tmp_path) -> Settings:
    return make_settings(tmp_path)


@pytest.fixture()
def client(settings):
    app = create_app(settings, detector_factory=FakeDetector)
    with TestClient(app) as test_client:
        yield test_client


def post_job(client: TestClient, data: bytes | None = None, method="gamma", params=None, detection=False, filename="photo.png"):
    import json

    return client.post(
        "/api/v1/jobs",
        files={"file": (filename, data if data is not None else png_bytes(), "image/png")},
        data={"method": method, "params": json.dumps(params or {}), "run_detection": str(detection).lower()},
    )
