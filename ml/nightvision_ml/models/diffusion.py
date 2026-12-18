"""Conditional DDPM for low-light enhancement, trained from scratch.

Three variants matching the project brief:

* **A** - conditional diffusion: dark image -> reference image (condition = dark image).
* **B** - A + illumination conditioning (Retinex-style map as an extra condition channel).
* **C** - B + edge-preservation loss on the predicted clean image.

The network predicts the noise ``eps``. Sampling uses deterministic/stochastic DDIM
with a configurable (small) number of steps to keep inference cost manageable.
All images live in [-1, 1].
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from nightvision_ml.models.unet import UNet

VARIANTS = ("A", "B", "C")


@dataclass
class ModelConfig:
    """Everything needed to rebuild a model from a checkpoint (JSON-serialisable)."""

    variant: str = "A"
    base_channels: int = 64
    channel_mults: list[int] = field(default_factory=lambda: [1, 2, 3, 4])
    num_res_blocks: int = 2
    attn_levels: list[int] = field(default_factory=lambda: [3])
    dropout: float = 0.0
    timesteps: int = 1000
    beta_schedule: str = "cosine"
    illumination_sigma: float = 5.0
    edge_weight: float = 0.0  # only used by variant C during training
    # What the network predicts: "eps" (noise, original) or "v" (velocity; well-posed at the noisiest steps).
    prediction: str = "eps"
    # If True the diffusion models the residual (target - gamma(dark)) / 2 and the gamma image is a condition.
    residual: bool = False

    def __post_init__(self) -> None:
        if self.variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {self.variant!r}")
        if self.timesteps < 2:
            raise ValueError("timesteps must be >= 2")
        if self.beta_schedule not in ("cosine", "linear"):
            raise ValueError("beta_schedule must be 'cosine' or 'linear'")
        if self.edge_weight < 0:
            raise ValueError("edge_weight must be >= 0")
        if self.prediction not in ("eps", "v"):
            raise ValueError("prediction must be 'eps' or 'v'")

    @property
    def uses_illumination(self) -> bool:
        return self.variant in ("B", "C")

    @property
    def condition_channels(self) -> int:
        return (4 if self.uses_illumination else 3) + (3 if self.residual else 0)

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, payload: str) -> ModelConfig:
        return cls(**json.loads(payload))


def make_betas(timesteps: int, schedule: str) -> torch.Tensor:
    if schedule == "linear":
        scale = 1000 / timesteps
        return torch.linspace(scale * 1e-4, scale * 0.02, timesteps, dtype=torch.float64).clamp(max=0.999)
    # Cosine schedule (Nichol & Dhariwal, 2021).
    s = 0.008
    steps = torch.arange(timesteps + 1, dtype=torch.float64)
    f = torch.cos(((steps / timesteps) + s) / (1 + s) * math.pi / 2) ** 2
    alphas_cumprod = f / f[0]
    betas = 1 - alphas_cumprod[1:] / alphas_cumprod[:-1]
    return betas.clamp(1e-5, 0.999)


class SobelEdges(nn.Module):
    """Fixed Sobel gradient magnitude, applied per channel then averaged."""

    def __init__(self) -> None:
        super().__init__()
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
        self.register_buffer("kernel", torch.stack([kx, kx.t()]).unsqueeze(1))  # 2,1,3,3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        grads = F.conv2d(x.reshape(b * c, 1, h, w), self.kernel, padding=1)
        magnitude = torch.sqrt(grads.pow(2).sum(dim=1, keepdim=True) + 1e-6)
        return magnitude.reshape(b, c, h, w).mean(dim=1, keepdim=True)


class ConditionalDDPM(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.unet = UNet(
            in_channels=3 + config.condition_channels,
            out_channels=3,
            base_channels=config.base_channels,
            channel_mults=tuple(config.channel_mults),
            num_res_blocks=config.num_res_blocks,
            attn_levels=tuple(config.attn_levels),
            dropout=config.dropout,
        )
        self.edges = SobelEdges()

        betas = make_betas(config.timesteps, config.beta_schedule)
        alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)
        self.register_buffer("alphas_cumprod", alphas_cumprod.float())

    # ------------------------------------------------------------------ helpers
    @property
    def downsample_factor(self) -> int:
        return self.unet.downsample_factor

    def build_condition(
        self, dark: torch.Tensor, illum: torch.Tensor | None, base: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Concatenate the dark image, the illumination map (variants B/C) and the gamma image (residual models)."""
        parts = [dark]
        if self.config.uses_illumination:
            if illum is None:
                raise ValueError(f"variant {self.config.variant} requires an illumination map")
            parts.append(illum)
        if self.config.residual:
            if base is None:
                raise ValueError("a residual model requires the gamma-corrected base image")
            parts.append(base)
        return torch.cat(parts, dim=1)

    # Residual modelling: the network sees/produces (target - base) / 2, which lies in [-1, 1].
    @staticmethod
    def to_residual(target: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
        return ((target - base) / 2.0).clamp(-1.0, 1.0)

    def decode(self, sample: torch.Tensor, base: torch.Tensor | None) -> torch.Tensor:
        """Turn a sampled tensor into an image in [-1, 1] (adds the base back for residual models)."""
        if not self.config.residual:
            return sample
        if base is None:
            raise ValueError("a residual model requires the gamma-corrected base image")
        return (base + 2.0 * sample).clamp(-1.0, 1.0)

    def _gather(self, values: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return values[t].view(-1, 1, 1, 1)

    def predict_x0(self, x_t: torch.Tensor, t: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """x0 from the network output (``eps`` or ``v`` depending on ``config.prediction``)."""
        a = self._gather(self.alphas_cumprod, t)
        if self.config.prediction == "v":
            return a.sqrt() * x_t - (1 - a).sqrt() * out
        return (x_t - (1 - a).sqrt() * out) / a.sqrt()

    # ----------------------------------------------------------------- training
    def training_loss(
        self,
        target: torch.Tensor,
        condition: torch.Tensor,
        t: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
        base: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Prediction MSE (eps or v), plus the edge loss when the config enables it (variant C).

        ``target`` is the clean image in [-1, 1]; ``base`` (gamma image) is required for residual models.
        """
        b = target.shape[0]
        if t is None:
            t = torch.randint(0, self.config.timesteps, (b,), device=target.device)
        if noise is None:
            noise = torch.randn_like(target)
        if self.config.residual:
            if base is None:
                raise ValueError("a residual model requires the gamma-corrected base image")
            x0_target = self.to_residual(target, base)
        else:
            x0_target = target

        a = self._gather(self.alphas_cumprod, t)
        x_t = a.sqrt() * x0_target + (1 - a).sqrt() * noise
        out = self.unet(torch.cat([x_t, condition], dim=1), t)
        if self.config.prediction == "v":
            net_target = a.sqrt() * noise - (1 - a).sqrt() * x0_target
        else:
            net_target = noise
        mse = F.mse_loss(out.float(), net_target.float())

        total = mse
        edge = torch.zeros((), device=target.device)
        if self.config.variant == "C" and self.config.edge_weight > 0:
            x0 = self.predict_x0(x_t.float(), t, out.float()).clamp(-1.0, 1.0)
            image = self.decode(x0, base.float() if base is not None else None)
            per_sample = (self.edges(image) - self.edges(target.float())).abs().mean(dim=(1, 2, 3))
            # Weight by alpha_bar_t: x0 predicted from very noisy x_t is unreliable.
            weights = self.alphas_cumprod[t]
            edge = (per_sample * weights).mean()
            total = mse + self.config.edge_weight * edge
        return {"loss": total, "mse": mse.detach(), "edge": edge.detach()}

    # ----------------------------------------------------------------- sampling
    @torch.no_grad()
    def ddim_sample(
        self,
        condition: torch.Tensor,
        steps: int = 50,
        eta: float = 0.0,
        generator: torch.Generator | None = None,
        init: torch.Tensor | None = None,
        strength: float = 1.0,
    ) -> torch.Tensor:
        """DDIM sampling. ``eta=0`` is deterministic given the initial noise.

        Optional guided start (SDEdit-style): when ``init`` (a 3-channel image in [-1, 1], same
        shape as the output) is given, sampling starts from ``init`` noised to the timestep
        ``round(strength * (T - 1))`` instead of from pure noise. ``strength=1`` is close to
        pure noise; smaller values stay closer to ``init``.
        """
        if steps < 1 or steps > self.config.timesteps:
            raise ValueError(f"steps must be in [1, {self.config.timesteps}]")
        if not 0.0 < strength <= 1.0:
            raise ValueError("strength must be in (0, 1]")
        b, _, h, w = condition.shape
        device = condition.device
        noise0 = torch.randn((b, 3, h, w), device=device, generator=generator, dtype=condition.dtype)
        start = self.config.timesteps - 1
        if init is None:
            x = noise0
        else:
            if init.shape != noise0.shape:
                raise ValueError(f"init must have shape {tuple(noise0.shape)}, got {tuple(init.shape)}")
            start = int(round(strength * (self.config.timesteps - 1)))
            a_start = self.alphas_cumprod[start]
            x = a_start.sqrt() * init.to(condition.dtype) + (1 - a_start).sqrt() * noise0

        timesteps = torch.linspace(start, 0, steps, device=device).round().long()
        timesteps = torch.unique_consecutive(timesteps)
        for i, step in enumerate(timesteps):
            t = step.expand(b)
            out = self.unet(torch.cat([x, condition], dim=1), t)
            a_t = self.alphas_cumprod[step]
            a_prev = self.alphas_cumprod[timesteps[i + 1]] if i + 1 < len(timesteps) else torch.ones_like(a_t)

            x0 = self.predict_x0(x, t, out).clamp(-1.0, 1.0)
            eps = (x - a_t.sqrt() * x0) / (1 - a_t).sqrt()  # keep eps consistent with the clipped x0
            sigma = eta * ((1 - a_prev) / (1 - a_t)).sqrt() * (1 - a_t / a_prev).sqrt()
            direction = (1 - a_prev - sigma**2).clamp(min=0).sqrt() * eps
            noise = torch.randn(x.shape, device=device, generator=generator, dtype=x.dtype) if eta > 0 else 0.0
            x = a_prev.sqrt() * x0 + direction + sigma * noise
        return x.clamp(-1.0, 1.0)
