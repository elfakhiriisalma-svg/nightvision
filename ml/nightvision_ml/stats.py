"""Paired bootstrap confidence intervals on per-image scores (input: ``evaluate --per-image-out``).

The test set is small (100 images), so a difference of a few hundredths of a dB can be noise.
This tool resamples the *images* (paired across methods) and reports, for each metric, the mean
with a 95 % percentile interval and the mean paired difference between selected methods. A
difference whose interval contains 0 must not be reported as an improvement.

    python -m nightvision_ml.stats per_image.json --out stats.json
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

METRICS = ("psnr", "ssim", "lpips")
LOWER_IS_BETTER = {"lpips"}


def bootstrap_indices(n: int, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, n) resampled image indices; shared by every method so comparisons stay paired."""
    if n < 2:
        raise ValueError("need at least 2 images for a bootstrap")
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def mean_ci(values: np.ndarray, idx: np.ndarray, level: float = 0.95) -> dict[str, float]:
    means = values[idx].mean(axis=1)
    lo, hi = np.percentile(means, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return {"mean": float(values.mean()), "ci_low": float(lo), "ci_high": float(hi)}


def paired_difference(a: np.ndarray, b: np.ndarray, idx: np.ndarray, level: float = 0.95) -> dict[str, float | bool]:
    """Mean of (a - b) over images, its percentile CI, and whether the CI excludes 0."""
    diff = a - b
    result = mean_ci(diff, idx, level)
    result["excludes_zero"] = bool(result["ci_low"] > 0 or result["ci_high"] < 0)
    return result


def analyse(report: dict, n_boot: int = 10_000, seed: int = 42, level: float = 0.95, pairs: list[tuple[str, str]] | None = None) -> dict:
    methods = report["methods"]
    n = len(report["pair_ids"])
    idx = bootstrap_indices(n, n_boot, seed)
    out: dict = {"n_images": n, "n_boot": n_boot, "level": level, "seed": seed, "means": {}, "differences": []}
    for name, scores in methods.items():
        out["means"][name] = {
            m: mean_ci(np.asarray(scores[m], dtype=float), idx, level) for m in METRICS if scores.get(m) is not None
        }
    names = list(methods)
    if pairs is None:
        pairs = list(combinations(names, 2))
    for a, b in pairs:
        if a not in methods or b not in methods:
            raise ValueError(f"unknown method in pair: {a!r} vs {b!r}")
        entry = {"a": a, "b": b}
        for m in METRICS:
            if methods[a].get(m) is not None and methods[b].get(m) is not None:
                entry[m] = paired_difference(np.asarray(methods[a][m], float), np.asarray(methods[b][m], float), idx, level)
        out["differences"].append(entry)
    return out


def to_markdown(result: dict) -> str:
    lines = [f"Paired bootstrap, {result['n_images']} images, {result['n_boot']} resamples, {int(result['level'] * 100)} % intervals.", ""]
    lines += ["| Method | PSNR | SSIM | LPIPS |", "|---|---|---|---|"]
    for name, metrics in result["means"].items():
        cells = []
        for m in METRICS:
            c = metrics.get(m)
            cells.append(f"{c['mean']:.3f} [{c['ci_low']:.3f}, {c['ci_high']:.3f}]" if c else "-")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "Mean paired difference a - b (PSNR/SSIM: positive favours a; LPIPS: negative favours a). `*` = interval excludes 0.", ""]
    lines += ["| a vs b | PSNR | SSIM | LPIPS |", "|---|---|---|---|"]
    for d in result["differences"]:
        cells = []
        for m in METRICS:
            c = d.get(m)
            cells.append(f"{c['mean']:+.3f} [{c['ci_low']:+.3f}, {c['ci_high']:+.3f}]{'*' if c['excludes_zero'] else ''}" if c else "-")
        lines.append(f"| {d['a']} vs {d['b']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("per_image", type=Path)
    p.add_argument("--n-boot", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pair", action="append", default=[], metavar="A:B", help="restrict the comparisons (repeatable); default: all pairs")
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    report = json.loads(args.per_image.read_text(encoding="utf-8"))
    pairs = [tuple(item.split(":", 1)) for item in args.pair] or None
    result = analyse(report, args.n_boot, args.seed, pairs=pairs)
    if args.out:
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(to_markdown(result))


if __name__ == "__main__":
    main()
