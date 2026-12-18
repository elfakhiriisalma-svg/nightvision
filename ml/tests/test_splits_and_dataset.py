import json

import pytest
import torch

from nightvision_ml.data.dataset import PairedPatchDataset
from nightvision_ml.data.splits import (
    Pair,
    find_pairs,
    load_splits,
    make_splits,
    pairs_of,
    save_splits,
    verify_no_overlap,
)


def make(lol_like_dataset):
    train = find_pairs(lol_like_dataset, "Train/Low", "Train/Normal")
    test = find_pairs(lol_like_dataset, "Test/Low", "Test/Normal")
    return train, test


def test_find_pairs_matches_by_numeric_id(lol_like_dataset):
    train, test = make(lol_like_dataset)
    assert len(train) == 12 and len(test) == 4
    assert train[0].pair_id == "1" and train[0].low.endswith("low00001.png") and train[0].normal.endswith("normal00001.png")


def test_find_pairs_raises_on_unmatched(lol_like_dataset):
    (lol_like_dataset / "Train" / "Normal" / "normal00003.png").unlink()
    with pytest.raises(ValueError, match="no counterpart"):
        find_pairs(lol_like_dataset, "Train/Low", "Train/Normal")
    assert len(find_pairs(lol_like_dataset, "Train/Low", "Train/Normal", allow_unmatched=True)) == 11


def test_find_pairs_missing_directory(lol_like_dataset):
    with pytest.raises(FileNotFoundError):
        find_pairs(lol_like_dataset, "Nope/Low", "Nope/Normal")


def test_splits_are_disjoint_deterministic_and_complete(lol_like_dataset):
    train, test = make(lol_like_dataset)
    a = make_splits(train, test, val_fraction=0.25, seed=7)
    b = make_splits(train, test, val_fraction=0.25, seed=7)
    assert a == b
    ids = lambda name: {p["pair_id"] for p in a[name]}  # noqa: E731
    assert ids("train").isdisjoint(ids("val"))
    assert ids("train") | ids("val") == {p.pair_id for p in train}
    assert a["counts"] == {"train": 9, "val": 3, "test": 4}
    assert make_splits(train, test, val_fraction=0.25, seed=8) != a


def test_save_load_roundtrip_and_tamper_detection(lol_like_dataset, tmp_path):
    train, test = make(lol_like_dataset)
    path = tmp_path / "splits.json"
    save_splits(make_splits(train, test), path)
    loaded = load_splits(path)
    assert len(pairs_of(loaded, "test")) == 4

    data = json.loads(path.read_text())
    data["train"] = data["train"][1:]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="hash mismatch"):
        load_splits(path)


def test_overlap_between_partitions_is_detected():
    p = Pair("1", "a_low.png", "a_norm.png")
    splits = {"train": [vars(p)], "val": [], "test": [vars(p)]}
    with pytest.raises(ValueError, match="leakage"):
        verify_no_overlap(splits)


def test_invalid_val_fraction(lol_like_dataset):
    train, test = make(lol_like_dataset)
    with pytest.raises(ValueError):
        make_splits(train, test, val_fraction=0.9)


def test_dataset_item_shapes_ranges_and_alignment(lol_like_dataset):
    train, _ = make(lol_like_dataset)
    ds = PairedPatchDataset(lol_like_dataset, train, patch_size=32, train=True)
    item = ds[0]
    assert item["dark"].shape == (3, 32, 32) and item["target"].shape == (3, 32, 32) and item["illum"].shape == (1, 32, 32)
    for key in ("dark", "target", "illum"):
        assert item[key].min() >= -1.0 and item[key].max() <= 1.0
    # The dark image is a darkened copy of the target, so it must be darker on average.
    assert item["dark"].mean() < item["target"].mean()


def test_dataset_pads_small_images_and_validation_is_deterministic(lol_like_dataset):
    train, _ = make(lol_like_dataset)
    ds = PairedPatchDataset(lol_like_dataset, train, patch_size=128, train=False)  # images are 72x96
    a, b = ds[2], ds[2]
    assert a["dark"].shape == (3, 128, 128)
    assert torch.equal(a["dark"], b["dark"])


def test_dataset_rejects_bad_arguments(lol_like_dataset):
    with pytest.raises(ValueError):
        PairedPatchDataset(lol_like_dataset, [], 32)


def test_dataset_returns_aligned_gamma_base_when_requested(lol_like_dataset):
    train, _ = make(lol_like_dataset)
    assert "base" not in PairedPatchDataset(lol_like_dataset, train, patch_size=32, train=False)[0]
    ds = PairedPatchDataset(lol_like_dataset, train, patch_size=32, train=False, with_base=True)
    item = ds[0]
    assert item["base"].shape == (3, 32, 32) and item["base"].min() >= -1.0 and item["base"].max() <= 1.0
    assert item["base"].mean() > item["dark"].mean()  # gamma brightens the dark image
    small = PairedPatchDataset(lol_like_dataset, train, patch_size=128, train=False, with_base=True)[0]
    assert small["base"].shape == (3, 128, 128)  # padded like the other tensors
