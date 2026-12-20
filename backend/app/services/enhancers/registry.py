"""Registry of available enhancement methods."""

from __future__ import annotations

from pathlib import Path

from app.core.config import Settings
from app.core.errors import MethodUnavailableError, UnknownMethodError
from app.services.enhancers.base import Enhancer
from app.services.enhancers.classical import ClaheEnhancer, GammaEnhancer
from app.services.enhancers.diffusion import DiffusionEnhancer


class EnhancerRegistry:
    def __init__(self, enhancers: list[Enhancer]) -> None:
        self._by_id = {e.id: e for e in enhancers}
        if len(self._by_id) != len(enhancers):
            raise ValueError("duplicate enhancer ids")

    def all(self) -> list[Enhancer]:
        return list(self._by_id.values())

    def get_usable(self, method_id: str) -> Enhancer:
        """Return the enhancer, or raise if the id is unknown or the method is not available."""
        enhancer = self._by_id.get(method_id)
        if enhancer is None:
            raise UnknownMethodError(f"Unknown method '{method_id}'. Available ids: {', '.join(self._by_id)}.")
        available, reason = enhancer.availability()
        if not available:
            raise MethodUnavailableError(f"Method '{method_id}' is not available: {reason}")
        return enhancer


def build_registry(settings: Settings) -> EnhancerRegistry:
    enhancers: list[Enhancer] = [
        GammaEnhancer(),
        ClaheEnhancer(),
        *(DiffusionEnhancer(v, settings.weights_dir, settings.device) for v in ("A", "B", "C")),
    ]
    # Optional extra checkpoint (v-prediction retrain): listed only when its file is present.
    if (Path(settings.weights_dir) / "diffusion_b_v2.pt").is_file():
        enhancers.append(DiffusionEnhancer("B", settings.weights_dir, settings.device, suffix="_v2"))
    return EnhancerRegistry(enhancers)
