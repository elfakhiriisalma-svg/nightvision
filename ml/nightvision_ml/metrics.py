"""Image-quality metrics. PSNR/SSIM are always available; LPIPS and NIQE are optional."""

from __future__ import annotations

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def _check_pair(a: np.ndarray, b: np.ndarray) -> None:
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    if a.dtype != np.uint8 or b.dtype != np.uint8:
        raise ValueError("images must be uint8")


PSNR_CAP_DB = 100.0  # identical images give +inf, which is not valid JSON


def psnr(pred: np.ndarray, reference: np.ndarray) -> float:
    _check_pair(pred, reference)
    if np.array_equal(pred, reference):
        return PSNR_CAP_DB
    return min(float(peak_signal_noise_ratio(reference, pred, data_range=255)), PSNR_CAP_DB)


def ssim(pred: np.ndarray, reference: np.ndarray) -> float:
    _check_pair(pred, reference)
    return float(structural_similarity(reference, pred, channel_axis=2, data_range=255))


class LpipsMetric:
    """LPIPS (AlexNet). Requires the optional ``lpips`` package; its pretrained
    weights are fetched on first use. Used ONLY for evaluation, never in a training loss."""

    def __init__(self, device: str = "cpu") -> None:
        try:
            import lpips  # noqa: PLC0415
            import torch  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover - depends on optional install
            raise RuntimeError("LPIPS needs the 'eval' extra: pip install -e 'ml[eval]'") from exc
        self._torch = torch
        self._net = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        self._device = device

    def __call__(self, pred: np.ndarray, reference: np.ndarray) -> float:
        _check_pair(pred, reference)

        def prep(img: np.ndarray):
            return self._torch.from_numpy(img).permute(2, 0, 1)[None].float().div(127.5).sub(1.0).to(self._device)

        with self._torch.no_grad():
            return float(self._net(prep(pred), prep(reference)).item())


def brightness_stats(image_rgb: np.ndarray) -> dict[str, float]:
    """Simple no-reference statistics: mean luminance, contrast and saturated-pixel ratio."""
    if image_rgb.dtype != np.uint8 or image_rgb.ndim != 3:
        raise ValueError("expected a uint8 HxWx3 image")
    luma = (0.299 * image_rgb[..., 0] + 0.587 * image_rgb[..., 1] + 0.114 * image_rgb[..., 2]) / 255.0
    return {
        "mean_luminance": float(luma.mean()),
        "contrast": float(luma.std()),
        "saturation_ratio": float((image_rgb.max(axis=2) >= 250).mean()),
    }
