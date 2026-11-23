"""Classical baselines, delegating to the shared ``nightvision_ml.classical`` module."""

from __future__ import annotations

from typing import Any

import numpy as np
from nightvision_ml.classical import clahe, gamma_correction

from app.services.enhancers.base import EnhanceResult, Enhancer, ParamSpec


class GammaEnhancer(Enhancer):
    id = "gamma"
    label = "Gamma correction"
    family = "classical"
    description = "Power-law brightening. Gamma is chosen automatically to reach a mean luminance of 0.45, or set manually."
    params = (
        ParamSpec("gamma", "Gamma (empty = auto)", "float", None, 0.1, 3.0, 0.05, "Values below 1 brighten the image."),
    )

    def enhance(self, image_rgb: np.ndarray, params: dict[str, Any]) -> EnhanceResult:
        out, gamma = gamma_correction(image_rgb, params["gamma"])
        return EnhanceResult(out, {"gamma": round(gamma, 4)})


class ClaheEnhancer(Enhancer):
    id = "clahe"
    label = "CLAHE"
    family = "classical"
    description = "Contrast-limited adaptive histogram equalisation on the lightness channel."
    params = (
        ParamSpec("clip_limit", "Clip limit", "float", 3.0, 1.0, 10.0, 0.5, "Higher values give more contrast and more noise."),
        ParamSpec("tile_grid_size", "Tile grid", "int", 8, 2, 16, 1, "Number of tiles per side."),
    )

    def enhance(self, image_rgb: np.ndarray, params: dict[str, Any]) -> EnhanceResult:
        out = clahe(image_rgb, clip_limit=params["clip_limit"], tile_grid_size=params["tile_grid_size"])
        return EnhanceResult(out, {"clip_limit": params["clip_limit"], "tile_grid_size": params["tile_grid_size"]})
