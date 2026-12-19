import json

import numpy as np
import pytest

from nightvision_ml import stats


def report(a_shift=1.0, n=60, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(20, 3, n)
    return {
        "pair_ids": [str(i) for i in range(n)],
        "methods": {
            "gamma": {"psnr": base.tolist(), "ssim": (base / 40).tolist(), "lpips": None},
            "model": {"psnr": (base + a_shift + rng.normal(0, 0.3, n)).tolist(), "ssim": (base / 40 + 0.1).tolist(), "lpips": (0.5 - base / 100).tolist()},
        },
    }


def test_bootstrap_indices_are_reproducible_and_validated():
    a, b = stats.bootstrap_indices(10, 50, seed=1), stats.bootstrap_indices(10, 50, seed=1)
    assert a.shape == (50, 10) and np.array_equal(a, b) and a.min() >= 0 and a.max() < 10
    with pytest.raises(ValueError):
        stats.bootstrap_indices(1, 10, seed=1)


def test_clear_improvement_excludes_zero_and_noise_does_not():
    res = stats.analyse(report(a_shift=1.0), n_boot=2000)
    diff = res["differences"][0]
    assert diff["a"] == "gamma" and diff["b"] == "model"
    assert diff["psnr"]["excludes_zero"] and diff["psnr"]["mean"] < 0  # gamma - model is negative
    assert "lpips" not in diff  # gamma has no LPIPS: skipped rather than invented
    noise = stats.analyse(report(a_shift=0.0), n_boot=2000)["differences"][0]["psnr"]
    assert not noise["excludes_zero"]


def test_means_contain_their_interval_and_markdown_renders():
    res = stats.analyse(report(), n_boot=1000)
    for metrics in res["means"].values():
        for c in metrics.values():
            assert c["ci_low"] <= c["mean"] <= c["ci_high"]
    text = stats.to_markdown(res)
    assert "| gamma |" in text and "gamma vs model" in text and "*" in text


def test_unknown_pair_and_cli(tmp_path, capsys):
    with pytest.raises(ValueError, match="unknown method"):
        stats.analyse(report(), n_boot=100, pairs=[("gamma", "nope")])
    src = tmp_path / "pi.json"
    src.write_text(json.dumps(report()))
    out = tmp_path / "stats.json"
    stats.main([str(src), "--n-boot", "200", "--pair", "gamma:model", "--out", str(out)])
    assert json.loads(out.read_text())["n_images"] == 60
    assert "gamma vs model" in capsys.readouterr().out
