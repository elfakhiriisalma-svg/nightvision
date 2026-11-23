"""Frozen COCO detector wrapper: runs on the original and the enhanced image.

Detection is optional. If the detector cannot be loaded (no torch, no weights, offline),
the job still succeeds and the result carries ``status = "unavailable"`` with a message.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any, Protocol

import numpy as np

LOGGER = logging.getLogger(__name__)


class DetectorProtocol(Protocol):
    def detect(self, image_rgb: np.ndarray, only_ids: set[int] | None = None) -> list[Any]: ...


DetectorFactory = Callable[[], DetectorProtocol]


def default_detector_factory(device: str, score_threshold: float) -> DetectorFactory:
    def factory() -> DetectorProtocol:
        from nightvision_ml.detection import CocoDetector  # noqa: PLC0415

        return CocoDetector(device=device, score_threshold=score_threshold)

    return factory


def _serialise(detections: list[Any]) -> list[dict[str, Any]]:
    return [
        {
            "label": d.label,
            "score": round(float(d.score), 4),
            "box": [round(float(v), 1) for v in d.box_xyxy],  # x1, y1, x2, y2 in image pixels
        }
        for d in detections
    ]


class DetectionService:
    def __init__(self, factory: DetectorFactory, enabled: bool = True) -> None:
        self._factory = factory
        self._enabled = enabled
        self._detector: DetectorProtocol | None = None
        self._failure: str | None = None
        self._lock = threading.Lock()

    def _get_detector(self) -> DetectorProtocol:
        with self._lock:
            if self._detector is None:
                if self._failure is not None:
                    raise RuntimeError(self._failure)
                try:
                    self._detector = self._factory()
                except Exception as exc:
                    self._failure = str(exc) or exc.__class__.__name__
                    LOGGER.warning("detector unavailable: %s", self._failure)
                    raise RuntimeError(self._failure) from exc
            return self._detector

    def analyse(self, before: np.ndarray, after: np.ndarray) -> dict[str, Any]:
        if not self._enabled:
            return {"status": "disabled", "message": "Detection is disabled on this server."}
        try:
            detector = self._get_detector()
        except RuntimeError as exc:
            return {"status": "unavailable", "message": str(exc)}

        try:
            det_before = _serialise(detector.detect(before))
            det_after = _serialise(detector.detect(after))
        except Exception as exc:  # inference failure must not fail the whole job
            LOGGER.exception("detection failed")
            return {"status": "error", "message": f"Detection failed: {exc}"}
        return {
            "status": "ok",
            "before": det_before,
            "after": det_after,
            "summary": {"before_count": len(det_before), "after_count": len(det_after)},
        }
