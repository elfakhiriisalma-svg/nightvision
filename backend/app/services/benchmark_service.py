"""Reads the benchmark report written by ``python -m nightvision_ml.evaluate``."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from pydantic import ValidationError

from app.schemas.metrics import BenchmarkReport

LOGGER = logging.getLogger(__name__)


def load_benchmark(path: Path) -> BenchmarkReport | None:
    """Return the validated report, or None if no benchmark has been produced yet.

    A present but invalid file is an operator error and raises ``ValueError`` (HTTP 500
    with a clear log message) instead of being silently ignored.
    """
    if not path.is_file():
        return None
    try:
        return BenchmarkReport.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except (json.JSONDecodeError, ValidationError) as exc:
        LOGGER.error("invalid benchmark file %s: %s", path, exc)
        raise ValueError(f"benchmark file {path.name} is invalid: {exc}") from exc
