"""Diffusion enhancers (variants A/B/C). Weights are produced by the training pipeline in ``ml/``.

The model is loaded lazily on first use and cached; inference is serialised with a lock
because a single model instance is shared by all requests.
"""

from __future__ import annotations

import importlib.util
import threading
from pathlib import Path
from typing import Any

import numpy as np

from nightvision_ml.classical import gray_world_balance

from app.services.enhancers.base import EnhanceResult, Enhancer, ParamSpec

_VARIANT_TEXT = {
    "A": ("Diffusion A", "Conditional DDPM (reference): dark image -> enhanced image."),
    "B": ("Diffusion B", "A + Retinex-style illumination map as an extra condition."),
    "C": ("Diffusion C", "B + edge-preservation loss during training."),
}
TILE = 128
OVERLAP = 32


class DiffusionEnhancer(Enhancer):
    family = "diffusion"
    params = (
        ParamSpec("steps", "DDIM steps", "int", 25, 1, 100, 1, "More steps are slower and usually sharper."),
        ParamSpec("seed", "Seed", "int", 0, 0, 2**31 - 1, 1, "Same seed + same image = same output."),
        ParamSpec(
            "guide_strength", "Gamma guidance", "float", 0.8, 0.1, 1.0, 0.05,
            "Sampling starts from a noised gamma-corrected copy of the photo. Lower stays closer to gamma; "
            "1.0 is almost pure diffusion, which shows colour blotches with the current weights.",
        ),
        ParamSpec(
            "white_balance", "White balance", "float", 0.0, 0.0, 1.0, 0.05,
            "Optional gray-world colour correction applied after the model (0 = off). "
            "Not learned; it can over-correct scenes dominated by one colour.",
        ),
    )

    def __init__(self, variant: str, weights_dir: Path, device: str = "cpu", suffix: str = "") -> None:
        """``suffix`` names an extra checkpoint of the same variant, e.g. ``"_v2"`` -> ``diffusion_b_v2.pt``."""
        self.variant = variant
        self.id = f"diffusion_{variant.lower()}{suffix}"
        self.label, self.description = _VARIANT_TEXT[variant]
        if suffix:
            self.label = f"{self.label} ({suffix.strip('_')})"
            self.description += " Extra checkpoint; training settings (e.g. v-prediction, residual) are read from the file."
        self._weights_path = Path(weights_dir) / f"{self.id}.pt"
        self._device = device
        self._model = None
        self._lock = threading.Lock()

    def availability(self) -> tuple[bool, str | None]:
        if importlib.util.find_spec("torch") is None:
            return False, "PyTorch is not installed in this deployment (install the 'ml' extra)."
        if not self._weights_path.is_file():
            return False, f"Trained weights not found: expected '{self._weights_path.name}' in the weights directory."
        return True, None

    def _get_model(self):
        if self._model is None:
            from nightvision_ml.inference import load_checkpoint  # noqa: PLC0415

            model = load_checkpoint(self._weights_path, self._device)
            if model.config.variant != self.variant:
                raise RuntimeError(f"{self._weights_path.name} contains variant {model.config.variant}, expected {self.variant}")
            self._model = model
        return self._model

    def enhance(self, image_rgb: np.ndarray, params: dict[str, Any]) -> EnhanceResult:
        from nightvision_ml.inference import enhance_image  # noqa: PLC0415

        with self._lock:
            model = self._get_model()
            out = enhance_image(
                model, image_rgb, steps=params["steps"], tile=TILE, overlap=OVERLAP, seed=params["seed"],
                guide_strength=params["guide_strength"],
            )
        out = gray_world_balance(out, params["white_balance"])
        return EnhanceResult(
            out,
            {
                "ddim_steps": params["steps"], "seed": params["seed"], "guide_strength": params["guide_strength"],
                "white_balance": params["white_balance"], "device": self._device,
            },
        )
