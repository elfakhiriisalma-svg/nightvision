"""End-to-end test of the diffusion method with real (tiny, untrained) weights exported by the ML package."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

torch = pytest.importorskip("torch")

from nightvision_ml.models.diffusion import ConditionalDDPM, ModelConfig  # noqa: E402
from nightvision_ml.train import export_weights  # noqa: E402

from app.main import create_app  # noqa: E402
from tests.conftest import FakeDetector, make_settings, png_bytes, post_job  # noqa: E402

TINY = dict(base_channels=16, channel_mults=[1, 2], attn_levels=[1], num_res_blocks=1, timesteps=20)


@pytest.fixture()
def diffusion_client(tmp_path):
    settings = make_settings(tmp_path)
    settings.weights_dir.mkdir(parents=True)
    export_weights(ConditionalDDPM(ModelConfig(variant="B", **TINY)).eval(), settings.weights_dir / "diffusion_b.pt", step=0)
    # A checkpoint of the wrong variant stored under the C name must fail cleanly.
    export_weights(ConditionalDDPM(ModelConfig(variant="A", **TINY)).eval(), settings.weights_dir / "diffusion_c.pt", step=0)
    with TestClient(create_app(settings, detector_factory=FakeDetector)) as c:
        yield c


def test_diffusion_method_available_and_runs(diffusion_client):
    methods = {m["id"]: m for m in diffusion_client.get("/api/v1/methods").json()}
    assert methods["diffusion_b"]["available"] is True and methods["diffusion_a"]["available"] is False

    job = post_job(diffusion_client, method="diffusion_b", params={"steps": 2, "seed": 5}).json()
    assert job["status"] == "done", job["error"]
    assert job["method_info"]["guide_strength"] == 0.8  # default: gamma-guided sampling
    assert job["method_info"]["white_balance"] == 0.0  # off by default
    assert job["method_info"]["ddim_steps"] == 2 and (job["width"], job["height"]) == (64, 48)
    assert diffusion_client.get(job["enhanced_url"]).status_code == 200

    again = post_job(diffusion_client, method="diffusion_b", params={"steps": 2, "seed": 5}).json()
    a = diffusion_client.get(job["enhanced_url"]).content
    b = diffusion_client.get(again["enhanced_url"]).content
    assert a == b  # same seed and image -> identical output

    wb = post_job(diffusion_client, method="diffusion_b", params={"steps": 2, "seed": 5, "white_balance": 0.5}).json()
    assert wb["status"] == "done", wb["error"]
    assert wb["method_info"]["white_balance"] == 0.5


def test_diffusion_param_validation(diffusion_client):
    assert post_job(diffusion_client, method="diffusion_b", params={"steps": 0}).status_code == 422
    assert post_job(diffusion_client, method="diffusion_b", params={"steps": 1000}).status_code == 422
    assert post_job(diffusion_client, method="diffusion_b", params={"steps": 2, "guide_strength": 0.0}).status_code == 422
    assert post_job(diffusion_client, method="diffusion_b", params={"steps": 2, "guide_strength": 1.5}).status_code == 422


def test_wrong_variant_checkpoint_fails_the_job_cleanly(diffusion_client):
    job = post_job(diffusion_client, method="diffusion_c", params={"steps": 2}).json()
    assert job["status"] == "failed" and "expected C" in job["error"]
    assert post_job(diffusion_client, method="diffusion_b", params={"steps": 2, "white_balance": 1.5}).status_code == 422
    assert post_job(diffusion_client, method="diffusion_b", params={"steps": 2, "white_balance": -0.1}).status_code == 422


def test_extra_v2_checkpoint_listed_only_when_present_and_runs(tmp_path):
    settings = make_settings(tmp_path)
    settings.weights_dir.mkdir(parents=True)
    with TestClient(create_app(settings, detector_factory=FakeDetector)) as c:
        assert "diffusion_b_v2" not in {m["id"] for m in c.get("/api/v1/methods").json()}

    config = ModelConfig(variant="B", prediction="v", residual=True, **TINY)
    export_weights(ConditionalDDPM(config).eval(), settings.weights_dir / "diffusion_b_v2.pt", step=0)
    with TestClient(create_app(settings, detector_factory=FakeDetector)) as c:
        methods = {m["id"]: m for m in c.get("/api/v1/methods").json()}
        assert methods["diffusion_b_v2"]["available"] is True and methods["diffusion_b_v2"]["label"].endswith("(v2)")
        job = post_job(c, method="diffusion_b_v2", params={"steps": 2, "seed": 1}).json()
        assert job["status"] == "done", job["error"]
        assert c.get(job["enhanced_url"]).status_code == 200
