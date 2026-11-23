"""Enhancer abstraction (Strategy pattern) with declarative, validated parameters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.core.errors import InvalidParamsError


@dataclass(frozen=True)
class ParamSpec:
    name: str
    label: str
    type: str  # "float" | "int"
    default: float | int | None  # None means "automatic"
    minimum: float
    maximum: float
    step: float = 1.0
    description: str = ""


@dataclass
class EnhanceResult:
    image: np.ndarray
    info: dict[str, Any] = field(default_factory=dict)


class Enhancer(ABC):
    id: str
    label: str
    family: str  # "classical" | "diffusion"
    description: str
    params: tuple[ParamSpec, ...] = ()

    def availability(self) -> tuple[bool, str | None]:
        """(available, reason-if-not)."""
        return True, None

    def validate_params(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Return the parameters with defaults filled in; reject unknown names and out-of-range values."""
        specs = {spec.name: spec for spec in self.params}
        unknown = set(raw) - set(specs)
        if unknown:
            raise InvalidParamsError(f"Unknown parameter(s) for '{self.id}': {', '.join(sorted(unknown))}.")

        clean: dict[str, Any] = {}
        for name, spec in specs.items():
            value = raw.get(name, spec.default)
            if value is None:
                clean[name] = None
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise InvalidParamsError(f"Parameter '{name}' must be a number.")
            if spec.type == "int":
                if float(value) != int(value):
                    raise InvalidParamsError(f"Parameter '{name}' must be an integer.")
                value = int(value)
            else:
                value = float(value)
            if not spec.minimum <= value <= spec.maximum:
                raise InvalidParamsError(f"Parameter '{name}' must be between {spec.minimum} and {spec.maximum}.")
            clean[name] = value
        return clean

    @abstractmethod
    def enhance(self, image_rgb: np.ndarray, params: dict[str, Any]) -> EnhanceResult:
        """Enhance a uint8 RGB image. ``params`` has already been validated."""
