from pathlib import Path

import cv2
import numpy as np
import pytest


def _write(path: Path, image_rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))


def _scene(rng: np.random.Generator, h: int = 72, w: int = 96) -> np.ndarray:
    """Synthetic normal-light image: smooth gradient background plus bright rectangles."""
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.stack([(xx / w) * 200 + 30, (yy / h) * 180 + 40, np.full((h, w), 120.0)], axis=2)
    for _ in range(3):
        y, x = rng.integers(0, h - 20), rng.integers(0, w - 20)
        base[y : y + 18, x : x + 18] = rng.integers(150, 255, size=3)
    return np.clip(base, 0, 255).astype(np.uint8)


@pytest.fixture()
def lol_like_dataset(tmp_path: Path) -> Path:
    """Tiny LOL-v2-like dataset: Train/Low, Train/Normal, Test/Low, Test/Normal."""
    rng = np.random.default_rng(0)
    for split, count in (("Train", 12), ("Test", 4)):
        for i in range(1, count + 1):
            normal = _scene(rng)
            dark = (normal.astype(np.float32) * 0.15).astype(np.uint8)
            _write(tmp_path / split / "Low" / f"low{i:05d}.png", dark)
            _write(tmp_path / split / "Normal" / f"normal{i:05d}.png", normal)
    return tmp_path
