from __future__ import annotations

import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import create_app
from tests.conftest import FakeDetector, make_settings, png_bytes, post_job


def test_health_and_methods(client):
    health = client.get("/api/v1/health").json()
    assert health["status"] == "ok" and {"gamma", "clahe"} <= set(health["available_methods"])

    methods = {m["id"]: m for m in client.get("/api/v1/methods").json()}
    assert set(methods) == {"gamma", "clahe", "diffusion_a", "diffusion_b", "diffusion_c"}
    assert methods["gamma"]["available"] is True and methods["clahe"]["params"][0]["name"] == "clip_limit"
    # No weights in the test environment: diffusion must be reported unavailable with a reason.
    assert methods["diffusion_b"]["available"] is False and "weights" in methods["diffusion_b"]["unavailable_reason"].lower()


def test_enhance_job_full_flow(client):
    response = post_job(client, method="gamma")
    assert response.status_code == 202
    job = response.json()
    assert job["status"] == "done" and job["method"] == "gamma" and job["width"] == 64 and job["height"] == 48
    assert job["stats_after"]["mean_luminance"] > job["stats_before"]["mean_luminance"] * 1.5
    assert job["method_info"]["gamma"] < 1.0 and job["created_at"].endswith("Z")

    original = client.get(job["original_url"])
    enhanced = client.get(job["enhanced_url"])
    assert original.status_code == enhanced.status_code == 200
    assert original.headers["content-type"] == "image/png"
    assert Image.open(io.BytesIO(enhanced.content)).size == (64, 48)
    assert np.asarray(Image.open(io.BytesIO(enhanced.content))).mean() > np.asarray(Image.open(io.BytesIO(original.content))).mean()

    fetched = client.get(f"/api/v1/jobs/{job['id']}").json()
    assert fetched["id"] == job["id"]


def test_clahe_with_params_and_detection(client):
    job = post_job(client, method="clahe", params={"clip_limit": 4.0, "tile_grid_size": 4}, detection=True).json()
    assert job["status"] == "done" and job["params"] == {"clip_limit": 4.0, "tile_grid_size": 4}
    det = job["detection"]
    assert det["status"] == "ok" and det["summary"] == {"before_count": 0, "after_count": 1}
    assert det["after"][0]["label"] == "person" and det["after"][0]["box"] == [2.0, 3.0, 20.0, 30.0]


def test_detection_unavailable_does_not_fail_job(settings):
    def broken():
        raise RuntimeError("no weights offline")

    with TestClient(create_app(settings, detector_factory=broken)) as c:
        job = post_job(c, detection=True).json()
        assert job["status"] == "done" and job["detection"] == {"status": "unavailable", "message": "no weights offline"}


def test_detection_disabled(tmp_path):
    with TestClient(create_app(make_settings(tmp_path, detection_enabled=False), detector_factory=FakeDetector)) as c:
        assert post_job(c, detection=True).json()["detection"]["status"] == "disabled"


def test_detection_not_run_unless_requested(client):
    assert post_job(client, detection=False).json()["detection"] is None


@pytest.mark.parametrize(
    ("kwargs", "status"),
    [
        ({"method": "nope"}, 422),
        ({"method": "diffusion_b"}, 409),
        ({"method": "clahe", "params": {"clip_limit": 99}}, 422),
        ({"method": "clahe", "params": {"tile_grid_size": 4.5}}, 422),
        ({"method": "clahe", "params": {"bogus": 1}}, 422),
        ({"method": "gamma", "params": {"gamma": "bright"}}, 422),
        ({"method": "gamma", "params": {"gamma": True}}, 422),
    ],
)
def test_invalid_requests(client, kwargs, status):
    assert post_job(client, **kwargs).status_code == status


def test_invalid_params_json(client):
    r = client.post("/api/v1/jobs", files={"file": ("a.png", png_bytes(), "image/png")}, data={"method": "gamma", "params": "{not json"})
    assert r.status_code == 422
    r = client.post("/api/v1/jobs", files={"file": ("a.png", png_bytes(), "image/png")}, data={"method": "gamma", "params": "[1]"})
    assert r.status_code == 422


def flat_png(width: int, height: int) -> bytes:
    """Highly compressible image: many pixels, few bytes (stays under the upload size limit)."""
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (10, 10, 10)).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.mark.parametrize(
    ("data", "status"),
    [
        pytest.param(b"", 422, id="empty"),
        pytest.param(b"this is not an image", 422, id="garbage"),
        pytest.param(b"GIF89a" + b"\x00" * 50, 422, id="truncated-gif"),
        pytest.param(png_bytes(8, 8), 422, id="too-small"),
        pytest.param(flat_png(2000, 2000), 422, id="too-many-pixels"),  # 4,000,000 px > 1,000,000 limit
        pytest.param(b"x" * (1024 * 1024 + 1), 413, id="too-large"),  # over the 1 MB test limit
    ],
)
def test_bad_uploads_are_rejected(client, data, status):
    assert post_job(client, data=data).status_code == status


def test_unsupported_but_valid_image_format_is_rejected(client):
    assert post_job(client, data=png_bytes(fmt="GIF")).status_code == 422


def test_large_image_is_downscaled(tmp_path):
    with TestClient(create_app(make_settings(tmp_path, max_side=64), detector_factory=FakeDetector)) as c:
        job = post_job(c, data=png_bytes(160, 80)).json()
        assert (job["width"], job["height"]) == (64, 32)


def test_filename_is_sanitised_and_never_used_as_path(client):
    job = post_job(client, filename="../../etc/pass<wd>.png").json()
    assert job["original_name"] == "pass_wd_.png" and "/" not in job["original_name"]


def test_list_filter_paginate_and_summary(client):
    for method in ("gamma", "gamma", "clahe"):
        post_job(client, method=method)
    listing = client.get("/api/v1/jobs", params={"limit": 2}).json()
    assert listing["total"] == 3 and len(listing["items"]) == 2 and listing["limit"] == 2
    assert [j["method"] for j in client.get("/api/v1/jobs", params={"method": "clahe"}).json()["items"]] == ["clahe"]
    assert client.get("/api/v1/jobs", params={"status": "failed"}).json()["total"] == 0
    assert client.get("/api/v1/jobs", params={"status": "weird"}).status_code == 422
    assert client.get("/api/v1/jobs", params={"limit": 1000}).status_code == 422
    newest_first = client.get("/api/v1/jobs").json()["items"]
    assert [j["created_at"] for j in newest_first] == sorted((j["created_at"] for j in newest_first), reverse=True)

    summary = client.get("/api/v1/metrics/summary").json()
    assert summary["total_jobs"] == 3 and summary["by_status"] == {"done": 3}
    assert {m["method"]: m["count"] for m in summary["by_method"]} == {"gamma": 2, "clahe": 1}
    assert summary["mean_luminance_gain"] > 0


def test_summary_empty(client):
    assert client.get("/api/v1/metrics/summary").json() == {"total_jobs": 0, "by_status": {}, "by_method": [], "mean_luminance_gain": None}


def test_delete_removes_files_and_row(client, settings):
    job = post_job(client).json()
    assert len(list(settings.uploads_dir.iterdir())) == 1 and len(list(settings.results_dir.iterdir())) == 1
    assert client.delete(f"/api/v1/jobs/{job['id']}").status_code == 204
    assert list(settings.uploads_dir.iterdir()) == [] and list(settings.results_dir.iterdir()) == []
    assert client.get(f"/api/v1/jobs/{job['id']}").status_code == 404
    assert client.delete(f"/api/v1/jobs/{job['id']}").status_code == 404


def test_not_found_and_id_format_validation(client):
    assert client.get("/api/v1/jobs/" + "0" * 32).status_code == 404
    assert client.get("/api/v1/jobs/..%2F..%2Fetc").status_code in (404, 422)
    assert client.get("/api/v1/jobs/not-a-valid-id").status_code == 422
    assert client.get("/api/v1/jobs/" + "0" * 32 + "/images/secret").status_code == 422


def test_failed_job_is_recorded(settings, monkeypatch):
    app = create_app(settings, detector_factory=FakeDetector)
    enhancer = app.state.registry.get_usable("gamma")

    def boom(*_a, **_k):
        raise RuntimeError("enhancer exploded")

    monkeypatch.setattr(enhancer, "enhance", boom)
    with TestClient(app) as c:
        job = post_job(c).json()
        assert job["status"] == "failed" and job["error"] == "enhancer exploded" and job["enhanced_url"] is None
        assert c.get(f"/api/v1/jobs/{job['id']}/images/enhanced").status_code == 404
        assert c.get(job["original_url"]).status_code == 200


def test_benchmark_absent_valid_and_invalid(client, settings):
    assert client.get("/api/v1/metrics/benchmark").json() == {"available": False, "report": None}

    settings.benchmark_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "generated_at": "2026-11-23T10:00:00+00:00", "lol_test_images": 100, "ddim_steps": 25, "notes": "",
        "entries": [{"method": "gamma", "label": "Gamma (auto)", "family": "classical", "psnr": 18.5, "ssim": 0.7,
                     "lpips": None, "inference_ms": 3.0, "n_images": 100, "map": None, "map_50": None, "recall": None, "detection_images": None}],
    }
    settings.benchmark_path.write_text(json.dumps(report))
    body = client.get("/api/v1/metrics/benchmark").json()
    assert body["available"] is True and body["report"]["entries"][0]["psnr"] == 18.5

    settings.benchmark_path.write_text('{"entries": "wrong"}')
    with pytest.raises(ValueError, match="invalid"):
        client.get("/api/v1/metrics/benchmark")


def test_cors_allows_only_configured_origin(client):
    ok = client.options("/api/v1/health", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    bad = client.options("/api/v1/health", headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "GET"})
    assert "access-control-allow-origin" not in bad.headers


def test_thread_mode_job_completes_asynchronously(tmp_path):
    import time

    with TestClient(create_app(make_settings(tmp_path, job_execution="thread"), detector_factory=FakeDetector)) as c:
        job = post_job(c).json()
        assert job["status"] in {"pending", "running", "done"}
        for _ in range(100):
            current = c.get(f"/api/v1/jobs/{job['id']}").json()
            if current["status"] == "done":
                break
            time.sleep(0.05)
        assert current["status"] == "done" and current["enhanced_url"]


def test_cannot_delete_active_job_and_interrupted_jobs_are_recovered(tmp_path):
    from app.db.models import Job, JobStatus
    from app.db.session import session_scope

    settings = make_settings(tmp_path)
    app = create_app(settings, detector_factory=FakeDetector)
    with TestClient(app) as c:
        job_id = post_job(c).json()["id"]
        with session_scope(app.state.session_factory) as db:  # simulate a job that is mid-processing
            db.get(Job, job_id).status = JobStatus.RUNNING.value
        busy = c.delete(f"/api/v1/jobs/{job_id}")
        assert busy.status_code == 409 and "still being processed" in busy.json()["detail"]
        assert c.get(f"/api/v1/jobs/{job_id}").status_code == 200

    # A new process starting on the same database must not leave the job running forever.
    with TestClient(create_app(settings, detector_factory=FakeDetector)) as c2:
        job = c2.get(f"/api/v1/jobs/{job_id}").json()
        assert job["status"] == "failed" and "restart" in job["error"]
        assert c2.delete(f"/api/v1/jobs/{job_id}").status_code == 204
