"""Benchmark all enhancement methods and write ``benchmark.json`` (read by the backend).

Reference-based metrics (PSNR/SSIM/LPIPS) are computed on the LOL test partition frozen
in ``splits.json``. Detection metrics (mAP/recall) are computed on a stratified ExDark
subset with a frozen COCO detector, on the original and on each enhanced version.

Example:
    python -m nightvision_ml.evaluate --data-root data/lol_v2 --splits splits.json \
        --ckpt A=runs/A/weights.pt --ckpt B=runs/B/weights.pt --ckpt C=runs/C/weights.pt \
        --exdark-images data/exdark/images --exdark-annotations data/exdark/annotations \
        --out results/benchmark.json
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from nightvision_ml.classical import clahe, gamma_correction
from nightvision_ml.data.dataset import read_rgb
from nightvision_ml.data.splits import load_splits, pairs_of
from nightvision_ml.metrics import LpipsMetric, psnr, ssim

LOGGER = logging.getLogger("nightvision.evaluate")
Enhancer = Callable[[np.ndarray], np.ndarray]


def build_methods(
    checkpoints: dict[str, Path], steps: int, device: str, guide_strength: float | None = None, skip_pure: bool = False,
) -> dict[str, tuple[str, str, Enhancer]]:
    """name -> (label, family, function). The raw input is included as the lower bound."""
    methods: dict[str, tuple[str, str, Enhancer]] = {
        "input": ("Low-light input", "reference", lambda img: img),
        "gamma": ("Gamma (auto)", "classical", lambda img: gamma_correction(img)[0]),
        "clahe": ("CLAHE", "classical", clahe),
    }
    if checkpoints:
        from nightvision_ml.inference import enhance_image, load_checkpoint  # noqa: PLC0415

        labels = {"A": "Diffusion A (conditional)", "B": "Diffusion B (+ illumination)", "C": "Diffusion C (+ edge loss)"}
        for key, path in sorted(checkpoints.items()):
            variant = key.split("_")[0]  # keys: "A", "B", "C" or e.g. "B_v2" for a retrained variant
            model = load_checkpoint(path, device)
            if model.config.variant != variant:
                raise ValueError(f"checkpoint {path} is variant {model.config.variant}, expected {variant}")
            tags = [t for t, on in (("v-pred", model.config.prediction == "v"), ("residual", model.config.residual)) if on]
            label = labels[variant] + (f" [{', '.join(tags)}]" if tags else "")
            if not skip_pure:
                methods[f"diffusion_{key.lower()}"] = (
                    label, "diffusion",
                    lambda img, m=model: enhance_image(m, img, steps=steps),
                )
            if guide_strength is not None:
                methods[f"diffusion_{key.lower()}_guided"] = (
                    f"{label}, gamma-guided (s={guide_strength:g})", "diffusion",
                    lambda img, m=model: enhance_image(m, img, steps=steps, guide_strength=guide_strength),
                )
    return methods


def evaluate_reference_metrics(
    methods: dict[str, tuple[str, str, Enhancer]], pairs: list, data_root: Path, use_lpips: bool, device: str,
) -> dict[str, dict]:
    lpips_metric = LpipsMetric(device) if use_lpips else None
    results: dict[str, dict] = {}
    for name, (_, _, fn) in methods.items():
        p, s, lp, times = [], [], [], []
        for pair in pairs:
            dark, ref = read_rgb(data_root / pair.low), read_rgb(data_root / pair.normal)
            start = time.perf_counter()
            out = fn(dark)
            times.append((time.perf_counter() - start) * 1000)
            p.append(psnr(out, ref))
            s.append(ssim(out, ref))
            if lpips_metric:
                lp.append(lpips_metric(out, ref))
        results[name] = {
            "per_image": {"psnr": p, "ssim": s, "lpips": lp or None},
            "psnr": float(np.mean(p)), "ssim": float(np.mean(s)),
            "lpips": float(np.mean(lp)) if lp else None,
            "inference_ms": float(np.mean(times)), "n_images": len(pairs),
        }
        LOGGER.info("%s: PSNR %.2f SSIM %.3f", name, results[name]["psnr"], results[name]["ssim"])
    return results


def evaluate_exdark(
    methods: dict[str, tuple[str, str, Enhancer]], images_root: Path, annotations_root: Path, total: int, device: str, seed: int,
) -> dict[str, dict]:
    from nightvision_ml.detection import CocoDetector  # noqa: PLC0415
    from nightvision_ml.exdark import evaluate_detection, list_images_by_class, parse_annotation, stratified_subset  # noqa: PLC0415

    paths = stratified_subset(list_images_by_class(images_root), total, seed)
    originals, truths = [], []
    for path in paths:
        # Assumption: annotations/<Class>/<image file name>.txt - verify on your copy.
        ann = annotations_root / path.parent.name / f"{path.name}.txt"
        if not ann.exists():
            raise FileNotFoundError(f"annotation not found for {path.name}: expected {ann}")
        originals.append(read_rgb(path))
        truths.append(parse_annotation(ann.read_text(encoding="utf-8")))

    detector = CocoDetector(device=device)
    out: dict[str, dict] = {}
    for name, (_, _, fn) in methods.items():
        enhanced = [fn(img) for img in originals]
        out[name] = evaluate_detection(detector, enhanced, truths) | {"detection_images": len(paths)}
        LOGGER.info("%s detection: %s", name, out[name])
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--splits", type=Path, required=True)
    p.add_argument("--ckpt", action="append", default=[], metavar="KEY=PATH", help="e.g. B=runs/B/weights.pt, or B_v2=... for a retrained model (repeatable)")
    p.add_argument("--steps", type=int, default=25, help="DDIM steps")
    p.add_argument("--guide-strength", type=float, default=None,
                   help="also evaluate gamma-guided sampling for each checkpoint (value in (0, 1]; choose it on the VALIDATION split)")
    p.add_argument("--skip-pure", action="store_true", help="with --guide-strength: evaluate only the guided variants (faster)")
    p.add_argument("--per-image-out", type=Path, help="also write the per-image scores (input of nightvision_ml.stats)")
    p.add_argument("--split", choices=["val", "test"], default="test", help="which partition to evaluate (default: test)")
    p.add_argument("--lpips", action="store_true")
    p.add_argument("--max-images", type=int, default=None, help="limit the LOL test images (debug)")
    p.add_argument("--exdark-images", type=Path)
    p.add_argument("--exdark-annotations", type=Path)
    p.add_argument("--exdark-total", type=int, default=1000)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    checkpoints: dict[str, Path] = {}
    for item in args.ckpt:
        key, _, path = item.partition("=")
        if key.split("_")[0] not in ("A", "B", "C") or not path:
            p.error(f"--ckpt expects KEY=PATH with KEY in A, B, C (optionally with a suffix, e.g. B_v2); got {item!r}")
        checkpoints[key] = Path(path)
    if bool(args.exdark_images) != bool(args.exdark_annotations):
        p.error("--exdark-images and --exdark-annotations must be given together")

    if args.skip_pure and args.guide_strength is None:
        p.error("--skip-pure needs --guide-strength")
    methods = build_methods(checkpoints, args.steps, args.device, args.guide_strength, args.skip_pure)
    splits = load_splits(args.splits)
    test_pairs = pairs_of(splits, args.split)[: args.max_images]
    reference = evaluate_reference_metrics(methods, test_pairs, args.data_root, args.lpips, args.device)
    detection = evaluate_exdark(methods, args.exdark_images, args.exdark_annotations, args.exdark_total, args.device, args.seed) if args.exdark_images else {}

    per_image = {name: values.pop("per_image") for name, values in reference.items()}
    if args.per_image_out:
        args.per_image_out.parent.mkdir(parents=True, exist_ok=True)
        args.per_image_out.write_text(
            json.dumps({"split": args.split, "pair_ids": [pair.pair_id for pair in test_pairs], "methods": per_image}), encoding="utf-8"
        )
    entries = []
    for name, (label, family, _) in methods.items():
        entry = {"method": name, "label": label, "family": family, **reference[name]}
        entry.update({"map": None, "map_50": None, "recall": None, "detection_images": None})
        entry.update(detection.get(name, {}))
        entries.append(entry)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "lol_test_images": len(test_pairs),
        "ddim_steps": args.steps,
        "split": args.split,
        "guide_strength": args.guide_strength,
        "notes": "Single training seed per variant; see docs/DATA_CARD.md for limitations.",
        "entries": entries,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    LOGGER.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
