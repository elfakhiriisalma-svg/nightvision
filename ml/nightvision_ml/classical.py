"""Classical (non-learned) low-light enhancement baselines: gamma correction and CLAHE.

All functions take and return ``uint8`` RGB images (HxWx3). They are shared by the
evaluation script and the backend so that the baselines in the benchmark are exactly
the ones users can run in the application.
"""

from __future__ import annotations

import cv2
import numpy as np

DEFAULT_TARGET_BRIGHTNESS = 0.45


def _check_uint8_rgb(image_rgb: np.ndarray) -> None:
    if image_rgb.dtype != np.uint8 or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("expected a uint8 HxWx3 RGB image")


def auto_gamma(image_rgb: np.ndarray, target: float = DEFAULT_TARGET_BRIGHTNESS) -> float:
    """Gamma that maps the mean luminance of the image to ``target`` (both in [0, 1]).

    Solves ``mean ** gamma = target``. Returns 1.0 for degenerate (black or white) images.
    """
    _check_uint8_rgb(image_rgb)
    if not 0.0 < target < 1.0:
        raise ValueError("target must be in (0, 1)")
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64) / 255.0
    mean = float(gray.mean())
    if mean <= 1e-4 or mean >= 1.0 - 1e-4:
        return 1.0
    return float(np.log(target) / np.log(mean))


def gamma_correction(image_rgb: np.ndarray, gamma: float | None = None) -> tuple[np.ndarray, float]:
    """Apply ``out = in ** gamma``. If ``gamma`` is None it is chosen automatically.

    Returns the enhanced image and the gamma actually used. ``gamma < 1`` brightens.
    """
    _check_uint8_rgb(image_rgb)
    if gamma is None:
        gamma = auto_gamma(image_rgb)
    if gamma <= 0:
        raise ValueError("gamma must be > 0")
    lut = (np.power(np.arange(256, dtype=np.float64) / 255.0, gamma) * 255.0).round()
    lut = np.clip(lut, 0, 255).astype(np.uint8)
    return lut[image_rgb], float(gamma)


def clahe(
    image_rgb: np.ndarray,
    clip_limit: float = 3.0,
    tile_grid_size: int = 8,
) -> np.ndarray:
    """CLAHE applied on the lightness channel of the LAB representation."""
    _check_uint8_rgb(image_rgb)
    if clip_limit <= 0:
        raise ValueError("clip_limit must be > 0")
    if tile_grid_size < 1:
        raise ValueError("tile_grid_size must be >= 1")
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    engine = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(tile_grid_size, tile_grid_size))
    lab[:, :, 0] = engine.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)



def gray_world_balance(image_rgb: np.ndarray, strength: float = 0.5, max_gain: float = 1.5) -> np.ndarray:
    """Partial gray-world white balance (post-processing, not learned).

    Each channel is scaled towards the common channel mean. ``strength`` in [0, 1]: 0 leaves the
    image unchanged, 1 equalises the three channel means. Gains are clipped to
    ``[1/max_gain, max_gain]``. It assumes the scene is gray on average, which is false for scenes
    dominated by one colour, so it can over-correct (e.g. warm street lamps).
    """
    _check_uint8_rgb(image_rgb)
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be in [0, 1]")
    if max_gain < 1.0:
        raise ValueError("max_gain must be >= 1")
    if strength == 0.0:
        return image_rgb.copy()
    means = image_rgb.reshape(-1, 3).astype(np.float64).mean(axis=0)
    if np.any(means <= 1e-6):
        return image_rgb.copy()
    gains = np.clip((means.mean() / means) ** strength, 1.0 / max_gain, max_gain)
    return np.clip(image_rgb.astype(np.float64) * gains, 0, 255).round().astype(np.uint8)
