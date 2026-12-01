"""Pairing of low/normal images and frozen train/val/test partitions.

Rules enforced here (see the project brief):
* partitions are defined once, before any training, and stored as a versioned JSON file;
* the official test set is never used for training or model selection;
* the validation set is carved out of the official train set only.

Limitation: the pairing is by filename id. Scene-level leakage between train and val
(several captures of the same scene) cannot be detected from filenames alone.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}
SPLITS_VERSION = 1
_ID_PATTERN = re.compile(r"(\d+)")


@dataclass(frozen=True)
class Pair:
    """A (low-light, reference) image pair, with paths relative to the dataset root."""

    pair_id: str
    low: str
    normal: str


def _extract_id(path: Path) -> str:
    """Numeric id of a file: the last run of digits in its stem, without leading zeros."""
    matches = _ID_PATTERN.findall(path.stem)
    if not matches:
        raise ValueError(f"no numeric id found in file name: {path.name}")
    return str(int(matches[-1]))


def _index_directory(directory: Path) -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"directory not found: {directory}")
    index: dict[str, Path] = {}
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        key = _extract_id(path)
        if key in index:
            raise ValueError(f"duplicate id {key} in {directory}: {index[key].name} and {path.name}")
        index[key] = path
    if not index:
        raise ValueError(f"no images found in {directory}")
    return index


def find_pairs(root: Path, low_dir: str, normal_dir: str, allow_unmatched: bool = False) -> list[Pair]:
    """Pair images of ``root/low_dir`` and ``root/normal_dir`` by numeric id.

    Raises if some images have no counterpart, unless ``allow_unmatched`` is set.
    """
    root = Path(root)
    low = _index_directory(root / low_dir)
    normal = _index_directory(root / normal_dir)
    common = sorted(set(low) & set(normal), key=int)
    unmatched = (set(low) | set(normal)) - set(common)
    if unmatched and not allow_unmatched:
        raise ValueError(
            f"{len(unmatched)} image id(s) have no counterpart (e.g. {sorted(unmatched, key=int)[:5]}). "
            "Check the directories or pass allow_unmatched=True."
        )
    if not common:
        raise ValueError("no matching low/normal pairs found")
    return [
        Pair(
            pair_id=key,
            low=low[key].relative_to(root).as_posix(),
            normal=normal[key].relative_to(root).as_posix(),
        )
        for key in common
    ]


def _digest(pairs: list[Pair]) -> str:
    payload = json.dumps([[p.pair_id, p.low, p.normal] for p in pairs], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def make_splits(
    train_pairs: list[Pair],
    test_pairs: list[Pair],
    val_fraction: float = 0.1,
    seed: int = 42,
) -> dict:
    """Carve a validation set out of the official train pairs; keep the official test untouched."""
    if not 0.0 < val_fraction < 0.5:
        raise ValueError("val_fraction must be in (0, 0.5)")
    if len(train_pairs) < 2:
        raise ValueError("need at least 2 training pairs to create a validation split")

    ordered = sorted(train_pairs, key=lambda p: int(p.pair_id))
    rng = random.Random(seed)
    shuffled = ordered[:]
    rng.shuffle(shuffled)
    n_val = max(1, round(len(shuffled) * val_fraction))
    val = sorted(shuffled[:n_val], key=lambda p: int(p.pair_id))
    train = sorted(shuffled[n_val:], key=lambda p: int(p.pair_id))
    test = sorted(test_pairs, key=lambda p: int(p.pair_id))

    splits = {
        "version": SPLITS_VERSION,
        "seed": seed,
        "val_fraction": val_fraction,
        "counts": {"train": len(train), "val": len(val), "test": len(test)},
        "sha256": {"train": _digest(train), "val": _digest(val), "test": _digest(test)},
        "train": [vars(p) for p in train],
        "val": [vars(p) for p in val],
        "test": [vars(p) for p in test],
    }
    verify_no_overlap(splits)
    return splits


def verify_no_overlap(splits: dict) -> None:
    """Raise if any image path appears in more than one partition."""
    seen: dict[str, str] = {}
    for name in ("train", "val", "test"):
        for item in splits[name]:
            for path in (item["low"], item["normal"]):
                if path in seen and seen[path] != name:
                    raise ValueError(f"data leakage: {path} is in both '{seen[path]}' and '{name}'")
                seen[path] = name


def save_splits(splits: dict, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(splits, indent=2), encoding="utf-8")


def load_splits(path: Path) -> dict:
    """Load a splits file and check its version, hashes and absence of overlap."""
    splits = json.loads(Path(path).read_text(encoding="utf-8"))
    if splits.get("version") != SPLITS_VERSION:
        raise ValueError(f"unsupported splits version: {splits.get('version')}")
    for name in ("train", "val", "test"):
        pairs = [Pair(**item) for item in splits[name]]
        if _digest(pairs) != splits["sha256"][name]:
            raise ValueError(f"splits file was modified: hash mismatch for '{name}'")
    verify_no_overlap(splits)
    return splits


def pairs_of(splits: dict, name: str) -> list[Pair]:
    return [Pair(**item) for item in splits[name]]
