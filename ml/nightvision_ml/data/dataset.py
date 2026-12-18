"""PyTorch datasets for paired low-light enhancement.

Images are returned in [-1, 1]. The illumination map is estimated on the *full* dark
image and then cropped together with it, so the map matches what the tiled inference
computes (one map for the whole image).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from nightvision_ml.classical import gamma_correction
from nightvision_ml.data.splits import Pair
from nightvision_ml.illumination import DEFAULT_SIGMA, estimate_illumination


def read_rgb(path: Path) -> np.ndarray:
    """Read an image as uint8 RGB; raises if the file cannot be decoded."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"cannot read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def to_tensor(image_rgb_uint8: np.ndarray) -> torch.Tensor:
    """HxWx3 uint8 -> 3xHxW float in [-1, 1]."""
    return torch.from_numpy(image_rgb_uint8).permute(2, 0, 1).float() / 127.5 - 1.0


def illumination_to_tensor(illum: np.ndarray) -> torch.Tensor:
    """HxW float in [0, 1] -> 1xHxW float in [-1, 1]."""
    return torch.from_numpy(illum).unsqueeze(0).float() * 2.0 - 1.0


def _pad_to_min(image: np.ndarray, min_size: int) -> np.ndarray:
    h, w = image.shape[:2]
    pad_h, pad_w = max(0, min_size - h), max(0, min_size - w)
    if pad_h == 0 and pad_w == 0:
        return image
    return cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)


class PairedPatchDataset(Dataset):
    """Random aligned patches (training) or a deterministic center crop (validation)."""

    def __init__(
        self,
        root: Path,
        pairs: list[Pair],
        patch_size: int = 128,
        train: bool = True,
        illumination_sigma: float = DEFAULT_SIGMA,
        with_base: bool = False,
    ) -> None:
        if not pairs:
            raise ValueError("pairs must not be empty")
        if patch_size < 8:
            raise ValueError("patch_size must be >= 8")
        self.root = Path(root)
        self.pairs = pairs
        self.patch_size = patch_size
        self.train = train
        self.sigma = illumination_sigma
        self.with_base = with_base  # also return the automatic-gamma image (for residual models)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        pair = self.pairs[index]
        dark = read_rgb(self.root / pair.low)
        target = read_rgb(self.root / pair.normal)
        if dark.shape != target.shape:
            raise ValueError(f"pair {pair.pair_id}: shape mismatch {dark.shape} vs {target.shape}")

        illum = estimate_illumination(dark, self.sigma)
        base = gamma_correction(dark)[0] if self.with_base else None  # global gamma, like at inference
        dark = _pad_to_min(dark, self.patch_size)
        if base is not None:
            base = _pad_to_min(base, self.patch_size)
        target = _pad_to_min(target, self.patch_size)
        illum = _pad_to_min(illum, self.patch_size)

        h, w = dark.shape[:2]
        p = self.patch_size
        if self.train:
            top = int(np.random.randint(0, h - p + 1))
            left = int(np.random.randint(0, w - p + 1))
        else:
            top, left = (h - p) // 2, (w - p) // 2
        window = (slice(top, top + p), slice(left, left + p))
        dark, target, illum = dark[window], target[window], illum[window]
        if base is not None:
            base = base[window]

        if self.train and np.random.rand() < 0.5:
            dark, target, illum = dark[:, ::-1], target[:, ::-1], illum[:, ::-1]
            if base is not None:
                base = base[:, ::-1]

        item = {
            "dark": to_tensor(np.ascontiguousarray(dark)),
            "target": to_tensor(np.ascontiguousarray(target)),
            "illum": illumination_to_tensor(np.ascontiguousarray(illum)),
        }
        if base is not None:
            item["base"] = to_tensor(np.ascontiguousarray(base))
        return item
