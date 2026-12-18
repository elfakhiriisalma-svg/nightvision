"""Checkpoint loading and tiled inference for arbitrary-size images.

The illumination map is computed once on the whole image, then the image is processed
in overlapping tiles blended with a triangular window. Tiles are denoised independently,
so faint seams are possible; overlap reduces them (documented limitation).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from nightvision_ml.classical import gamma_correction
from nightvision_ml.data.dataset import illumination_to_tensor, to_tensor
from nightvision_ml.illumination import estimate_illumination
from nightvision_ml.models.diffusion import ConditionalDDPM, ModelConfig


def load_checkpoint(path: Path, device: str | torch.device = "cpu") -> ConditionalDDPM:
    """Load an exported weights file (``weights.pt``) or a training checkpoint (EMA weights)."""
    payload = torch.load(Path(path), map_location=device, weights_only=True)
    if "config_json" not in payload:
        raise ValueError(f"{path} is not a NightVision checkpoint (missing 'config_json')")
    config = ModelConfig.from_json(payload["config_json"])
    model = ConditionalDDPM(config)
    state = payload.get("ema_state") or payload.get("model_state")
    if state is None:
        raise ValueError(f"{path} contains no model weights")
    model.load_state_dict(state)
    return model.to(device).eval()


def _tile_starts(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def _blend_window(tile: int, overlap: int) -> np.ndarray:
    """Weights that ramp linearly over ``overlap`` pixels at every border, never reaching 0."""
    ramp = np.ones(tile, dtype=np.float32)
    n = max(1, min(overlap, tile // 2))
    edge = (np.arange(1, n + 1, dtype=np.float32)) / (n + 1)
    ramp[:n] = edge
    ramp[-n:] = edge[::-1]
    return np.outer(ramp, ramp)


@torch.no_grad()
def enhance_image(
    model: ConditionalDDPM,
    image_rgb: np.ndarray,
    steps: int = 25,
    tile: int = 128,
    overlap: int = 32,
    batch_size: int = 8,
    eta: float = 0.0,
    seed: int | None = 0,
    guide_strength: float | None = None,
) -> np.ndarray:
    """Enhance a uint8 RGB image of any size; returns uint8 RGB of the same size.

    ``guide_strength=None`` (default): pure conditional sampling from noise.
    ``guide_strength=s`` in (0, 1]: guided sampling. The sampler starts from the automatic
    gamma-corrected image (noised to timestep s*(T-1)) instead of pure noise, which fixes the
    per-tile colour casts of pure sampling. The result then partly inherits gamma's global
    colour and brightness: report it as "gamma-guided diffusion".
    """
    if image_rgb.dtype != np.uint8 or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("expected a uint8 HxWx3 RGB image")
    if tile % model.downsample_factor != 0:
        raise ValueError(f"tile must be a multiple of {model.downsample_factor}")
    if not 0 <= overlap < tile:
        raise ValueError("overlap must be in [0, tile)")

    device = next(model.parameters()).device
    h0, w0 = image_rgb.shape[:2]
    pad_h, pad_w = max(0, tile - h0), max(0, tile - w0)
    padded = np.pad(image_rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect") if (pad_h or pad_w) else image_rgb
    h, w = padded.shape[:2]

    dark = to_tensor(padded).to(device)
    illum = illumination_to_tensor(estimate_illumination(padded, model.config.illumination_sigma)).to(device)
    residual = model.config.residual
    base_full = to_tensor(gamma_correction(padded)[0]).to(device) if (residual or guide_strength is not None) else None
    condition_full = model.build_condition(
        dark[None],
        illum[None] if model.config.uses_illumination else None,
        base_full[None] if residual else None,
    )[0]
    # Guided start: the gamma image, or "no correction" (zero residual) for residual models.
    init_full = (torch.zeros_like(base_full) if residual else base_full) if guide_strength is not None else None

    stride = max(1, tile - overlap)
    positions = [(y, x) for y in _tile_starts(h, tile, stride) for x in _tile_starts(w, tile, stride)]
    window = _blend_window(tile, overlap)

    accumulator = np.zeros((h, w, 3), dtype=np.float32)
    weights = np.zeros((h, w, 1), dtype=np.float32)
    generator = None
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)

    for start in range(0, len(positions), batch_size):
        chunk = positions[start : start + batch_size]
        condition = torch.stack([condition_full[:, y : y + tile, x : x + tile] for y, x in chunk])
        init = torch.stack([init_full[:, y : y + tile, x : x + tile] for y, x in chunk]) if init_full is not None else None
        out = model.ddim_sample(
            condition, steps=steps, eta=eta, generator=generator, init=init, strength=guide_strength or 1.0
        )
        if residual:
            out = model.decode(out, torch.stack([base_full[:, y : y + tile, x : x + tile] for y, x in chunk]))
        out = ((out.cpu().permute(0, 2, 3, 1).numpy() + 1.0) * 127.5).astype(np.float32)
        for (y, x), tile_img in zip(chunk, out):
            accumulator[y : y + tile, x : x + tile] += tile_img * window[..., None]
            weights[y : y + tile, x : x + tile] += window[..., None]

    result = accumulator / np.maximum(weights, 1e-6)
    return np.clip(result.round(), 0, 255).astype(np.uint8)[:h0, :w0]
