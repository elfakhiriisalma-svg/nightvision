"""Create the frozen train/val/test split file from a LOL-style dataset folder.

Example (LOL-v2 "Real_captured" layout - check the folder names of your copy):
    python -m nightvision_ml.prepare_splits --data-root data/LOL-v2/Real_captured \
        --train-low Train/Low --train-normal Train/Normal \
        --test-low Test/Low --test-normal Test/Normal --out splits.json

Commit the resulting ``splits.json``: it is the single source of truth for partitions.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from nightvision_ml.data.splits import find_pairs, make_splits, save_splits


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--train-low", required=True)
    p.add_argument("--train-normal", required=True)
    p.add_argument("--test-low", required=True)
    p.add_argument("--test-normal", required=True)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    train = find_pairs(args.data_root, args.train_low, args.train_normal)
    test = find_pairs(args.data_root, args.test_low, args.test_normal)
    splits = make_splits(train, test, args.val_fraction, args.seed)
    save_splits(splits, args.out)
    print(f"wrote {args.out}: {splits['counts']}")


if __name__ == "__main__":
    main()
