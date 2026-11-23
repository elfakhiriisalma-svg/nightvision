"""Frozen COCO object detector (Faster R-CNN, torchvision) used for the application utility test.

The detector is a pretrained network used ONLY for evaluation/inspection; it is never
part of a training loss. Weights are downloaded by torchvision on first use
(set ``TORCH_HOME`` to control the cache directory).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ExDark class -> COCO category id (91-index scheme used by torchvision detection models).
EXDARK_TO_COCO_ID: dict[str, int] = {
    "Bicycle": 2,
    "Boat": 9,
    "Bottle": 44,
    "Bus": 6,
    "Car": 3,
    "Cat": 17,
    "Chair": 62,
    "Cup": 47,
    "Dog": 18,
    "Motorbike": 4,
    "People": 1,
    "Table": 67,  # COCO "dining table"
}


class DetectorUnavailable(RuntimeError):
    """Raised when torch/torchvision or the pretrained weights cannot be loaded."""


@dataclass(frozen=True)
class Detection:
    label: str
    coco_id: int
    score: float
    box_xyxy: tuple[float, float, float, float]  # pixels, original image coordinates


class CocoDetector:
    """Faster R-CNN ResNet-50 FPN with COCO weights, frozen, in eval mode."""

    def __init__(self, device: str = "cpu", score_threshold: float = 0.5) -> None:
        if not 0.0 <= score_threshold <= 1.0:
            raise ValueError("score_threshold must be in [0, 1]")
        try:
            import torch  # noqa: PLC0415
            from torchvision.models.detection import (  # noqa: PLC0415
                FasterRCNN_ResNet50_FPN_Weights,
                fasterrcnn_resnet50_fpn,
            )
        except ImportError as exc:
            raise DetectorUnavailable("torch and torchvision are required for detection") from exc

        weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
        try:
            model = fasterrcnn_resnet50_fpn(weights=weights)
        except Exception as exc:  # network failure, corrupted cache, ...
            raise DetectorUnavailable(f"could not load detector weights: {exc}") from exc

        self._torch = torch
        self._device = torch.device(device)
        self._model = model.to(self._device).eval().requires_grad_(False)
        self._categories: list[str] = list(weights.meta["categories"])
        self.score_threshold = score_threshold

    def detect(self, image_rgb: np.ndarray, only_ids: set[int] | None = None) -> list[Detection]:
        if image_rgb.dtype != np.uint8 or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("expected a uint8 HxWx3 RGB image")
        tensor = self._torch.from_numpy(image_rgb).permute(2, 0, 1).float().div(255.0).to(self._device)
        with self._torch.no_grad():
            output = self._model([tensor])[0]

        detections: list[Detection] = []
        for box, label, score in zip(output["boxes"].cpu(), output["labels"].cpu(), output["scores"].cpu()):
            coco_id, conf = int(label), float(score)
            if conf < self.score_threshold or (only_ids is not None and coco_id not in only_ids):
                continue
            detections.append(
                Detection(
                    label=self._categories[coco_id] if coco_id < len(self._categories) else str(coco_id),
                    coco_id=coco_id,
                    score=conf,
                    box_xyxy=tuple(float(v) for v in box.tolist()),
                )
            )
        return detections
