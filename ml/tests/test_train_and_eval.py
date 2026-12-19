import json

import numpy as np
import pytest
import torch

from nightvision_ml import evaluate, prepare_splits, train
from nightvision_ml.exdark import parse_annotation, stratified_subset
from nightvision_ml.metrics import brightness_stats, psnr, ssim


def test_metrics_basic():
    a = np.full((16, 16, 3), 100, np.uint8)
    assert ssim(a, a) == pytest.approx(1.0)
    assert psnr(a, a) == 100.0
    b = a.copy()
    b[:, :8] = 140
    assert psnr(b, a) < 40 and ssim(b, a) < 1.0
    with pytest.raises(ValueError):
        psnr(a, a[:8])
    stats = brightness_stats(a)
    assert stats["mean_luminance"] == pytest.approx(100 / 255, abs=1e-3)


def test_parse_annotation():
    text = "% bbGt version=3\nPeople 10 20 30 40 0 0 0 0 0 0 0\nCar 1 2 3 4 0\n"
    boxes = parse_annotation(text)
    assert len(boxes) == 2 and boxes[0].coco_id == 1 and boxes[0].box_xyxy == (10, 20, 40, 60)
    with pytest.raises(ValueError, match="unknown"):
        parse_annotation("Spaceship 1 2 3 4")
    with pytest.raises(ValueError, match="at least 5"):
        parse_annotation("Car 1 2")
    with pytest.raises(ValueError, match="non-positive"):
        parse_annotation("Car 1 2 0 4")


def test_stratified_subset_is_reproducible(tmp_path):
    from pathlib import Path

    by_class = {c: [Path(f"{c}_{i}.jpg") for i in range(20)] for c in ["A", "B", "C"]}
    one = stratified_subset(by_class, 9, seed=1)
    assert len(one) == 9 and one == stratified_subset(by_class, 9, seed=1)
    assert {p.name[0] for p in one} == {"A", "B", "C"}
    with pytest.raises(ValueError):
        stratified_subset(by_class, 2)


def test_end_to_end_train_resume_and_benchmark(lol_like_dataset, tmp_path):
    splits = tmp_path / "splits.json"
    prepare_splits.main([
        "--data-root", str(lol_like_dataset), "--train-low", "Train/Low", "--train-normal", "Train/Normal",
        "--test-low", "Test/Low", "--test-normal", "Test/Normal", "--val-fraction", "0.25", "--out", str(splits),
    ])
    out = tmp_path / "run_c"
    common = [
        "--variant", "C", "--data-root", str(lol_like_dataset), "--splits", str(splits), "--out", str(out),
        "--patch-size", "32", "--batch-size", "4", "--base-channels", "16", "--timesteps", "20",
        "--val-every", "4", "--log-every", "2", "--workers", "0", "--ckpt-minutes", "0.0001",
    ]
    train.main(common + ["--max-steps", "4"])
    assert (out / "weights.pt").exists() and (out / "best.pt").exists() and (out / "last.pt").exists()
    first = torch.load(out / "last.pt", weights_only=True)
    assert first["step"] == 4

    train.main(common + ["--max-steps", "8", "--resume"])
    assert torch.load(out / "last.pt", weights_only=True)["step"] == 8
    lines = [json.loads(line) for line in (out / "train_log.jsonl").read_text().splitlines()]
    assert any("val_mse" in rec for rec in lines) and all(np.isfinite(rec.get("loss", 0.0)) for rec in lines)

    # Resuming with a different config must be refused.
    with pytest.raises(ValueError, match="differs"):
        train.main([*common[:-0 or None], "--max-steps", "12", "--resume", "--timesteps", "30"])

    report = tmp_path / "bench.json"
    evaluate.main([
        "--data-root", str(lol_like_dataset), "--splits", str(splits), "--ckpt", f"C={out / 'weights.pt'}",
        "--steps", "2", "--out", str(report),
    ])
    data = json.loads(report.read_text())
    names = [e["method"] for e in data["entries"]]
    assert names == ["input", "gamma", "clahe", "diffusion_c"]
    assert all(e["psnr"] > 0 and 0 < e["ssim"] <= 1 for e in data["entries"])
    gamma = next(e for e in data["entries"] if e["method"] == "gamma")
    raw = next(e for e in data["entries"] if e["method"] == "input")
    assert gamma["psnr"] > raw["psnr"]  # gamma must improve on a darkened input


def test_evaluate_rejects_wrong_variant_checkpoint(lol_like_dataset, tmp_path):
    from nightvision_ml.models.diffusion import ConditionalDDPM, ModelConfig

    path = tmp_path / "w.pt"
    train.export_weights(ConditionalDDPM(ModelConfig(variant="A", base_channels=16, channel_mults=[1, 2], attn_levels=[1], timesteps=10)), path, 0)
    with pytest.raises(ValueError, match="expected B"):
        evaluate.build_methods({"B": path}, steps=2, device="cpu")


def test_train_and_evaluate_v_prediction_residual_model(lol_like_dataset, tmp_path):
    splits = tmp_path / "splits.json"
    prepare_splits.main([
        "--data-root", str(lol_like_dataset), "--train-low", "Train/Low", "--train-normal", "Train/Normal",
        "--test-low", "Test/Low", "--test-normal", "Test/Normal", "--val-fraction", "0.25", "--out", str(splits),
    ])
    out = tmp_path / "run_b_v2"
    train.main([
        "--variant", "B", "--prediction", "v", "--residual", "--data-root", str(lol_like_dataset),
        "--splits", str(splits), "--out", str(out), "--patch-size", "32", "--batch-size", "4",
        "--base-channels", "16", "--timesteps", "20", "--val-every", "2", "--log-every", "2",
        "--workers", "0", "--max-steps", "4",
    ])
    payload = torch.load(out / "weights.pt", weights_only=True)
    assert '"residual": true' in payload["config_json"] and '"prediction": "v"' in payload["config_json"]
    report = tmp_path / "bench.json"
    evaluate.main([
        "--data-root", str(lol_like_dataset), "--splits", str(splits), "--ckpt", f"B_v2={out / 'weights.pt'}",
        "--steps", "2", "--max-images", "2", "--guide-strength", "0.8", "--out", str(report),
    ])
    entries = json.loads(report.read_text())["entries"]
    assert [e["method"] for e in entries] == ["input", "gamma", "clahe", "diffusion_b_v2", "diffusion_b_v2_guided"]
    assert "v-pred, residual" in entries[3]["label"]
    assert all("per_image" not in e for e in entries)  # per-image scores never leak into the report

    # Guided-only run that also writes per-image scores, then the bootstrap on them.
    per_image = tmp_path / "per_image.json"
    evaluate.main([
        "--data-root", str(lol_like_dataset), "--splits", str(splits), "--ckpt", f"B_v2={out / 'weights.pt'}",
        "--steps", "2", "--max-images", "3", "--guide-strength", "0.8", "--skip-pure", "--per-image-out", str(per_image),
        "--out", str(tmp_path / "bench2.json"),
    ])
    data = json.loads(per_image.read_text())
    assert list(data["methods"]) == ["input", "gamma", "clahe", "diffusion_b_v2_guided"]
    assert len(data["pair_ids"]) == 3 and all(len(v["psnr"]) == 3 for v in data["methods"].values())
    from nightvision_ml import stats
    assert stats.analyse(data, n_boot=100)["n_images"] == 3
