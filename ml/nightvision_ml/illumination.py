"""Training-free illumination estimation (Retinex principle).

The illumination map L is estimated as the per-pixel maximum over the RGB channels,
smoothed with a Gaussian filter. It is used as an extra conditioning channel for the
diffusion model (variants B and C). Retinex is a *guide*, not a generator.

This module is shared by training, evaluation and the backend, so the map seen at
inference is computed exactly as during training.
"""

from __future__ import annotations

import cv2
import numpy as np

DEFAULT_SIGMA = 5.0


def estimate_illumination(image_rgb: np.ndarray, sigma: float = DEFAULT_SIGMA) -> np.ndarray:
    """Return an HxW float32 illumination map in [0, 1].

    Args:
        image_rgb: HxWx3 array, ``uint8`` (0-255) or float (0-1).
        sigma: standard deviation of the Gaussian smoothing, in pixels. ``0`` disables smoothing.
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"expected an HxWx3 image, got shape {image_rgb.shape}")
    if sigma < 0:
        raise ValueError("sigma must be >= 0")

    if image_rgb.dtype == np.uint8:
        img = image_rgb.astype(np.float32) / 255.0
    else:
        img = np.clip(image_rgb.astype(np.float32), 0.0, 1.0)

    max_channel = img.max(axis=2)
    if sigma > 0:
        max_channel = cv2.GaussianBlur(max_channel, ksize=(0, 0), sigmaX=sigma, sigmaY=sigma)
    return np.clip(max_channel, 0.0, 1.0).astype(np.float32)
