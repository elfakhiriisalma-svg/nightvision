"""Training script for the conditional diffusion model (variants A, B, C).

Designed for interrupted free-GPU sessions (Kaggle/Colab):
* checkpoint written atomically every ``--ckpt-minutes`` and at the end;
* ``--resume`` restarts from ``last.pt`` in the output directory;
* the EMA copy of the weights is what gets validated, exported and used for sampling.

Example:
    python -m nightvision_ml.train --variant B --data-root /kaggle/input/lol-v2 \
        --splits splits.json --out runs/B --max-steps 100000 --amp
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from nightvision_ml.data.dataset import PairedPatchDataset
from nightvision_ml.data.splits import load_splits, pairs_of
from nightvision_ml.models.diffusion import VARIANTS, ConditionalDDPM, ModelConfig

LOGGER = logging.getLogger("nightvision.train")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _worker_init(worker_id: int) -> None:
    # numpy RNG is used for random crops: give each worker its own stream.
    np.random.seed((torch.initial_seed() + worker_id) % 2**32)


@torch.no_grad()
def update_ema(ema: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for e, p in zip(ema.parameters(), model.parameters()):
        e.mul_(decay).add_(p.detach(), alpha=1.0 - decay)
    for e, b in zip(ema.buffers(), model.buffers()):
        e.copy_(b)


def atomic_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def build_condition(
    model: ConditionalDDPM, batch: dict, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Returns (target, condition, base); ``base`` (gamma image) is None unless the model is residual."""
    dark = batch["dark"].to(device, non_blocking=True)
    target = batch["target"].to(device, non_blocking=True)
    illum = batch["illum"].to(device, non_blocking=True) if model.config.uses_illumination else None
    base = batch["base"].to(device, non_blocking=True) if model.config.residual else None
    return target, model.build_condition(dark, illum, base), base


@torch.no_grad()
def validate(ema: ConditionalDDPM, loader: DataLoader, device: torch.device, seed: int = 1234) -> float:
    """Validation noise-prediction loss with fixed noise/timesteps (comparable across runs)."""
    ema.eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    total, count = 0.0, 0
    for batch in loader:
        target, condition, base = build_condition(ema, batch, device)
        t = torch.randint(0, ema.config.timesteps, (target.shape[0],), device=device, generator=generator)
        noise = torch.randn(target.shape, device=device, generator=generator)
        total += ema.training_loss(target, condition, t=t, noise=noise, base=base)["mse"].item() * target.shape[0]
        count += target.shape[0]
    return total / max(count, 1)


def export_weights(ema: ConditionalDDPM, path: Path, step: int, extra: dict | None = None) -> None:
    atomic_save(
        {
            "config_json": ema.config.to_json(),
            "ema_state": ema.state_dict(),
            "step": step,
            "meta": extra or {},
        },
        path,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", choices=VARIANTS, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--splits", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--patch-size", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-steps", type=int, default=100_000)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--edge-weight", type=float, default=0.1, help="variant C only")
    p.add_argument("--prediction", choices=["eps", "v"], default="eps", help="what the network predicts (v is well-posed at the noisiest steps)")
    p.add_argument("--residual", action="store_true", help="model (target - gamma(dark)) instead of the target itself")
    p.add_argument("--base-channels", type=int, default=64)
    p.add_argument("--timesteps", type=int, default=1000)
    p.add_argument("--val-every", type=int, default=2000)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--ckpt-minutes", type=float, default=30.0)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--amp", action="store_true", help="mixed precision (CUDA only)")
    p.add_argument("--resume", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = args.amp and device.type == "cuda"
    args.out.mkdir(parents=True, exist_ok=True)

    config = ModelConfig(
        variant=args.variant,
        base_channels=args.base_channels,
        timesteps=args.timesteps,
        edge_weight=args.edge_weight if args.variant == "C" else 0.0,
        prediction=args.prediction,
        residual=args.residual,
    )
    splits = load_splits(args.splits)  # verifies hashes and absence of overlap
    train_ds = PairedPatchDataset(args.data_root, pairs_of(splits, "train"), args.patch_size, True, config.illumination_sigma, config.residual)
    val_ds = PairedPatchDataset(args.data_root, pairs_of(splits, "val"), args.patch_size, False, config.illumination_sigma, config.residual)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        drop_last=True, pin_memory=device.type == "cuda", worker_init_fn=_worker_init, persistent_workers=args.workers > 0,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = ConditionalDDPM(config).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    step, best_val = 0, float("inf")
    last_path = args.out / "last.pt"
    if args.resume and last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=True)
        if ModelConfig.from_json(state["config_json"]) != config:
            raise ValueError("checkpoint config differs from the current arguments; refusing to resume")
        model.load_state_dict(state["model_state"])
        ema.load_state_dict(state["ema_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        scaler.load_state_dict(state["scaler_state"])
        step, best_val = state["step"], state["best_val"]
        LOGGER.info("resumed from %s at step %d", last_path, step)

    n_params = sum(p.numel() for p in model.parameters())
    LOGGER.info("variant=%s device=%s params=%.1fM train=%d val=%d", config.variant, device, n_params / 1e6, len(train_ds), len(val_ds))
    (args.out / "config.json").write_text(json.dumps({"model": asdict(config), "args": {k: str(v) for k, v in vars(args).items()}}, indent=2))

    def save_last() -> None:
        atomic_save(
            {
                "config_json": config.to_json(), "model_state": model.state_dict(), "ema_state": ema.state_dict(),
                "optimizer_state": optimizer.state_dict(), "scaler_state": scaler.state_dict(),
                "step": step, "best_val": best_val,
            },
            last_path,
        )

    log_file = (args.out / "train_log.jsonl").open("a", encoding="utf-8")
    last_ckpt_time, started = time.monotonic(), time.monotonic()
    model.train()
    try:
        while step < args.max_steps:
            for batch in train_loader:
                target, condition, base = build_condition(model, batch, device)
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    losses = model.training_loss(target, condition, base=base)
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(losses["loss"]).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                update_ema(ema, model, args.ema_decay)
                step += 1

                if step % args.log_every == 0:
                    record = {"step": step, "loss": losses["loss"].item(), "mse": losses["mse"].item(), "edge": losses["edge"].item(), "elapsed_s": round(time.monotonic() - started)}
                    log_file.write(json.dumps(record) + "\n")
                    log_file.flush()
                    LOGGER.info("step %d loss %.4f mse %.4f edge %.4f", step, record["loss"], record["mse"], record["edge"])
                if step % args.val_every == 0 or step == args.max_steps:
                    val = validate(ema, val_loader, device)
                    LOGGER.info("step %d val_mse %.4f (best %.4f)", step, val, best_val)
                    log_file.write(json.dumps({"step": step, "val_mse": val}) + "\n")
                    if val < best_val:
                        best_val = val
                        export_weights(ema, args.out / "best.pt", step, {"val_mse": val})
                if (time.monotonic() - last_ckpt_time) / 60 >= args.ckpt_minutes:
                    save_last()
                    last_ckpt_time = time.monotonic()
                if step >= args.max_steps:
                    break
    finally:
        save_last()
        log_file.close()
    export_weights(ema, args.out / "weights.pt", step, {"best_val_mse": best_val})
    LOGGER.info("done: %d steps; exported %s", step, args.out / "weights.pt")


if __name__ == "__main__":
    main()
