"""ExDark helpers: annotation parsing, stratified subset, detection benchmark (mAP / recall).

ExDark is used for DETECTION EVALUATION ONLY (never for training the enhancer).

Assumption to verify on your copy of the dataset: each ``<image>.<ext>.txt`` annotation file
holds one object per line as ``<ClassName> <left> <top> <width> <height> ...`` and header
lines start with ``%``. The parser is strict and raises on malformed lines rather than
silently skipping them.
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from nightvision_ml.detection import EXDARK_TO_COCO_ID, CocoDetector

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass(frozen=True)
class GroundTruthBox:
    class_name: str
    coco_id: int
    box_xyxy: tuple[float, float, float, float]


def parse_annotation(text: str) -> list[GroundTruthBox]:
    boxes: list[GroundTruthBox] = []
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("%"):
            continue
        parts = line.split()
        if len(parts) < 5:
            raise ValueError(f"line {line_no}: expected at least 5 fields, got {len(parts)}: {raw!r}")
        name = parts[0]
        if name not in EXDARK_TO_COCO_ID:
            raise ValueError(f"line {line_no}: unknown ExDark class {name!r}")
        left, top, width, height = (float(v) for v in parts[1:5])
        if width <= 0 or height <= 0:
            raise ValueError(f"line {line_no}: non-positive box size")
        boxes.append(GroundTruthBox(name, EXDARK_TO_COCO_ID[name], (left, top, left + width, top + height)))
    return boxes


def list_images_by_class(images_root: Path) -> dict[str, list[Path]]:
    """Images are expected under ``images_root/<ClassName>/``."""
    result: dict[str, list[Path]] = {}
    for class_name in EXDARK_TO_COCO_ID:
        folder = images_root / class_name
        if not folder.is_dir():
            raise FileNotFoundError(f"missing ExDark class folder: {folder}")
        result[class_name] = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    return result


def stratified_subset(by_class: dict[str, list[Path]], total: int, seed: int = 42) -> list[Path]:
    """Up to ``total`` images, spread evenly over the classes, reproducible."""
    if total < len(by_class):
        raise ValueError(f"total must be >= number of classes ({len(by_class)})")
    rng = random.Random(seed)
    per_class = total // len(by_class)
    chosen: list[Path] = []
    for name in sorted(by_class):
        files = by_class[name][:]
        rng.shuffle(files)
        chosen.extend(sorted(files[:per_class]))
    return chosen


def evaluate_detection(
    detector: CocoDetector,
    images: list[np.ndarray],
    ground_truths: list[list[GroundTruthBox]],
) -> dict[str, float]:
    """mAP@[.5:.95], mAP@.5 and mean recall (torchmetrics) on the 12 ExDark/COCO classes."""
    try:
        import torch  # noqa: PLC0415
        from torchmetrics.detection import MeanAveragePrecision  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("detection metrics need the 'eval' extra: pip install -e 'ml[eval]'") from exc
    if len(images) != len(ground_truths):
        raise ValueError("images and ground_truths must have the same length")

    ids = set(EXDARK_TO_COCO_ID.values())
    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")
    preds, targets = [], []
    for image, gts in zip(images, ground_truths):
        dets = detector.detect(image, only_ids=ids)
        preds.append(
            {
                "boxes": torch.tensor([d.box_xyxy for d in dets], dtype=torch.float32).reshape(-1, 4),
                "scores": torch.tensor([d.score for d in dets], dtype=torch.float32),
                "labels": torch.tensor([d.coco_id for d in dets], dtype=torch.int64),
            }
        )
        targets.append(
            {
                "boxes": torch.tensor([g.box_xyxy for g in gts], dtype=torch.float32).reshape(-1, 4),
                "labels": torch.tensor([g.coco_id for g in gts], dtype=torch.int64),
            }
        )
    metric.update(preds, targets)
    result = metric.compute()
    return {
        "map": float(result["map"]),
        "map_50": float(result["map_50"]),
        "recall": float(result["mar_100"]),
    }


def count_by_class(ground_truths: list[list[GroundTruthBox]]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for gts in ground_truths:
        for g in gts:
            counts[g.class_name] += 1
    return dict(counts)
