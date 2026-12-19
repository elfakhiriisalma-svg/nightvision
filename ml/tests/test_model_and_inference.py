import numpy as np
import pytest
import torch

from nightvision_ml.inference import enhance_image, load_checkpoint
from nightvision_ml.models.diffusion import ConditionalDDPM, ModelConfig, SobelEdges, make_betas
from nightvision_ml.models.unet import UNet
from nightvision_ml.train import export_weights

TINY = dict(base_channels=16, channel_mults=[1, 2], attn_levels=[1], num_res_blocks=1, timesteps=50)


def tiny(variant: str, **kw) -> ConditionalDDPM:
    return ConditionalDDPM(ModelConfig(variant=variant, **{**TINY, **kw}))


def batch(b=2, size=16):
    g = torch.Generator().manual_seed(0)
    return (
        torch.rand(b, 3, size, size, generator=g) * 2 - 1,
        torch.rand(b, 3, size, size, generator=g) * 2 - 1,
        torch.rand(b, 1, size, size, generator=g) * 2 - 1,
    )


def test_unet_output_shape_and_size_validation():
    net = UNet(in_channels=6, base_channels=16, channel_mults=(1, 2, 2), num_res_blocks=1, attn_levels=(2,))
    out = net(torch.randn(2, 6, 16, 16), torch.tensor([0, 10]))
    assert out.shape == (2, 3, 16, 16)
    with pytest.raises(ValueError, match="divisible"):
        net(torch.randn(1, 6, 18, 18), torch.tensor([0]))
    with pytest.raises(ValueError):
        UNet(in_channels=6, base_channels=12)


def test_config_validation_and_roundtrip():
    cfg = ModelConfig(variant="C", edge_weight=0.2)
    assert ModelConfig.from_json(cfg.to_json()) == cfg
    assert cfg.condition_channels == 4 and ModelConfig(variant="A").condition_channels == 3
    with pytest.raises(ValueError):
        ModelConfig(variant="Z")
    with pytest.raises(ValueError):
        ModelConfig(beta_schedule="weird")


@pytest.mark.parametrize("schedule", ["cosine", "linear"])
def test_betas_valid(schedule):
    betas = make_betas(200, schedule)
    assert betas.shape == (200,) and (betas > 0).all() and (betas < 1).all()


def test_variant_a_ignores_illumination_and_b_requires_it():
    dark, _, illum = batch()
    assert tiny("A").build_condition(dark, None).shape[1] == 3
    assert tiny("B").build_condition(dark, illum).shape[1] == 4
    with pytest.raises(ValueError):
        tiny("B").build_condition(dark, None)


@pytest.mark.parametrize("variant", ["A", "B", "C"])
def test_training_loss_backward_and_edge_term(variant):
    torch.manual_seed(0)
    model = tiny(variant, edge_weight=0.5)
    dark, target, illum = batch()
    cond = model.build_condition(dark, illum if variant != "A" else None)
    losses = model.training_loss(target, cond)
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.unet.parameters())
    if variant == "C":
        assert losses["edge"] > 0 and losses["loss"] > losses["mse"]
    else:
        assert losses["edge"] == 0 and torch.isclose(losses["loss"], losses["mse"])


def test_sobel_detects_edges_and_ignores_flat():
    sobel = SobelEdges()
    flat = torch.zeros(1, 3, 16, 16)
    step = flat.clone()
    step[..., 8:] = 1.0
    assert sobel(flat).max() < 1e-2
    assert sobel(step).max() > 1.0


def test_ddim_sampling_range_determinism_and_validation():
    model = tiny("B").eval()
    dark, _, illum = batch(1)
    cond = model.build_condition(dark, illum)
    g1, g2 = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
    a = model.ddim_sample(cond, steps=5, generator=g1)
    b = model.ddim_sample(cond, steps=5, generator=g2)
    assert a.shape == (1, 3, 16, 16) and a.min() >= -1 and a.max() <= 1
    assert torch.equal(a, b)
    with pytest.raises(ValueError):
        model.ddim_sample(cond, steps=0)
    assert model.ddim_sample(cond, steps=3, eta=1.0, generator=torch.Generator().manual_seed(1)).shape == a.shape


def test_overfits_single_batch_loss_decreases():
    """Sanity check that the model can learn: loss on a fixed batch/noise must drop."""
    torch.manual_seed(0)
    model = tiny("A", timesteps=20)
    dark, target, _ = batch(4)
    t = torch.randint(0, 20, (4,))
    noise = torch.randn_like(target)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    first = model.training_loss(target, dark, t=t, noise=noise)["mse"].item()
    for _ in range(60):
        opt.zero_grad()
        model.training_loss(target, dark, t=t, noise=noise)["loss"].backward()
        opt.step()
    last = model.training_loss(target, dark, t=t, noise=noise)["mse"].item()
    assert last < first * 0.7


@pytest.mark.parametrize("variant", ["A", "B"])
def test_export_load_and_tiled_inference(tmp_path, variant):
    model = tiny(variant).eval()
    path = tmp_path / "weights.pt"
    export_weights(model, path, step=1)
    loaded = load_checkpoint(path)
    assert loaded.config == model.config

    rng = np.random.default_rng(0)
    image = rng.integers(0, 60, size=(40, 52, 3), dtype=np.uint8)  # smaller than the tile -> padded
    out = enhance_image(loaded, image, steps=3, tile=16, overlap=4, batch_size=4, seed=1)
    assert out.shape == image.shape and out.dtype == np.uint8
    again = enhance_image(loaded, image, steps=3, tile=16, overlap=4, batch_size=4, seed=1)
    assert np.array_equal(out, again)

    small = rng.integers(0, 60, size=(10, 12, 3), dtype=np.uint8)
    assert enhance_image(loaded, small, steps=2, tile=16, overlap=4).shape == small.shape


def test_inference_argument_validation(tmp_path):
    model = tiny("A").eval()
    image = np.zeros((16, 16, 3), np.uint8)
    with pytest.raises(ValueError):
        enhance_image(model, image.astype(np.float32))
    with pytest.raises(ValueError):
        enhance_image(model, image, tile=15)
    with pytest.raises(ValueError):
        enhance_image(model, image, tile=16, overlap=16)
    bad = tmp_path / "bad.pt"
    torch.save({"foo": 1}, bad)
    with pytest.raises(ValueError, match="not a NightVision checkpoint"):
        load_checkpoint(bad)


def test_guided_sampling_starts_from_init_and_validates_arguments():
    model = tiny("B").eval()
    cond = torch.randn(2, 4, 16, 16)
    init = torch.zeros(2, 3, 16, 16)

    def run(**kw):
        g = torch.Generator().manual_seed(3)
        return model.ddim_sample(cond, steps=3, generator=g, **kw)

    out = run(init=init, strength=0.5)
    assert out.shape == (2, 3, 16, 16) and out.min() >= -1 and out.max() <= 1
    assert torch.equal(out, run(init=init, strength=0.5))  # deterministic
    assert not torch.equal(out, run())  # differs from pure sampling
    with pytest.raises(ValueError, match="strength"):
        run(init=init, strength=0.0)
    with pytest.raises(ValueError, match="init must have shape"):
        run(init=torch.zeros(2, 3, 8, 8), strength=0.5)


def test_guided_tiled_inference_runs_and_keeps_default_behaviour():
    model = tiny("A").eval()
    rng = np.random.default_rng(1)
    image = rng.integers(0, 50, size=(30, 40, 3), dtype=np.uint8)
    pure = enhance_image(model, image, steps=3, tile=16, overlap=4, seed=2)
    pure_again = enhance_image(model, image, steps=3, tile=16, overlap=4, seed=2, guide_strength=None)
    assert np.array_equal(pure, pure_again)
    guided = enhance_image(model, image, steps=3, tile=16, overlap=4, seed=2, guide_strength=0.6)
    assert guided.shape == image.shape and guided.dtype == np.uint8
    assert not np.array_equal(guided, pure)
    with pytest.raises(ValueError, match="strength"):
        enhance_image(model, image, steps=3, tile=16, overlap=4, guide_strength=1.5)


# ------------------------------------------------------ v-prediction and residual (gamma) modelling
def test_config_prediction_and_residual_fields():
    cfg = ModelConfig(variant="B", prediction="v", residual=True)
    assert ModelConfig.from_json(cfg.to_json()) == cfg
    assert cfg.condition_channels == 7 and ModelConfig(variant="A", residual=True).condition_channels == 6
    # Old checkpoints (config without the new keys) must still load with the original behaviour.
    legacy = ModelConfig.from_json('{"variant": "B", "base_channels": 16}')
    assert legacy.prediction == "eps" and legacy.residual is False
    with pytest.raises(ValueError, match="prediction"):
        ModelConfig(prediction="x0")


@pytest.mark.parametrize("variant", ["A", "C"])
@pytest.mark.parametrize("prediction", ["eps", "v"])
def test_residual_training_loss_and_decode(variant, prediction):
    model = tiny(variant, prediction=prediction, residual=True, edge_weight=0.1 if variant == "C" else 0.0)
    dark, target, illum = batch()
    base = torch.rand_like(target) * 2 - 1
    cond = model.build_condition(dark, illum if variant != "A" else None, base)
    assert cond.shape[1] == model.config.condition_channels
    losses = model.training_loss(target, cond, base=base)
    losses["loss"].backward()
    assert torch.isfinite(losses["loss"])
    with pytest.raises(ValueError, match="base"):
        model.training_loss(target, cond)
    with pytest.raises(ValueError, match="base"):
        model.build_condition(dark, illum if variant != "A" else None)
    # decode: base + 2*residual, clamped; a zero residual returns the base image unchanged.
    assert torch.allclose(model.decode(torch.zeros_like(base), base), base)
    assert model.decode(torch.ones_like(base), base).max() <= 1.0


def test_v_prediction_x0_roundtrip():
    """With the exact v, predict_x0 must recover x0 (checks the v-parameterisation algebra)."""
    model = tiny("A", prediction="v")
    x0 = torch.rand(2, 3, 8, 8) * 2 - 1
    noise = torch.randn_like(x0)
    t = torch.tensor([3, 40])
    a = model._gather(model.alphas_cumprod, t)
    x_t = a.sqrt() * x0 + (1 - a).sqrt() * noise
    v = a.sqrt() * noise - (1 - a).sqrt() * x0
    assert torch.allclose(model.predict_x0(x_t, t, v), x0, atol=1e-4)


@pytest.mark.parametrize("guide", [None, 0.6])
def test_residual_tiled_inference_runs(guide):
    model = tiny("B", prediction="v", residual=True).eval()
    image = np.random.default_rng(3).integers(0, 40, size=(30, 40, 3), dtype=np.uint8)
    out = enhance_image(model, image, steps=3, tile=16, overlap=4, seed=1, guide_strength=guide)
    assert out.shape == image.shape and out.dtype == np.uint8
    assert np.array_equal(out, enhance_image(model, image, steps=3, tile=16, overlap=4, seed=1, guide_strength=guide))


def test_gray_world_balance():
    import numpy as np
    import pytest
    from nightvision_ml.classical import gray_world_balance

    img = np.zeros((8, 8, 3), np.uint8)
    img[..., 0], img[..., 1], img[..., 2] = 80, 100, 120
    assert np.array_equal(gray_world_balance(img, 0.0), img)
    full = gray_world_balance(img, 1.0).reshape(-1, 3).mean(0)
    assert full.max() - full.min() < 2
    half = gray_world_balance(img, 0.5).reshape(-1, 3).mean(0)
    assert full.max() - full.min() < half.max() - half.min() < 40
    assert gray_world_balance(np.zeros((4, 4, 3), np.uint8), 1.0).sum() == 0
    with pytest.raises(ValueError):
        gray_world_balance(img, 1.5)
    with pytest.raises(ValueError):
        gray_world_balance(img.astype(np.float32), 0.5)
