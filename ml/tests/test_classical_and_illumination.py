import numpy as np
import pytest

from nightvision_ml.classical import auto_gamma, clahe, gamma_correction
from nightvision_ml.illumination import estimate_illumination


def dark_image() -> np.ndarray:
    rng = np.random.default_rng(1)
    return rng.integers(0, 40, size=(48, 64, 3), dtype=np.uint8)


def test_gamma_brightens_dark_image():
    img = dark_image()
    out, gamma = gamma_correction(img)
    assert gamma < 1.0
    assert out.dtype == np.uint8 and out.shape == img.shape
    assert out.mean() > img.mean() * 2


def test_auto_gamma_degenerate_images_return_one():
    assert auto_gamma(np.zeros((8, 8, 3), np.uint8)) == 1.0
    assert auto_gamma(np.full((8, 8, 3), 255, np.uint8)) == 1.0


def test_gamma_identity():
    img = dark_image()
    out, _ = gamma_correction(img, gamma=1.0)
    assert np.array_equal(out, img)


@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_gamma_rejects_non_positive(bad):
    with pytest.raises(ValueError):
        gamma_correction(dark_image(), gamma=bad)


def test_clahe_shape_dtype_and_contrast():
    img = dark_image()
    out = clahe(img)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert out.std() > img.std()


def test_rejects_wrong_dtype_or_shape():
    with pytest.raises(ValueError):
        clahe(np.zeros((8, 8), np.uint8))
    with pytest.raises(ValueError):
        gamma_correction(np.zeros((8, 8, 3), np.float32))


def test_illumination_is_max_channel_when_unsmoothed():
    img = np.zeros((4, 4, 3), np.uint8)
    img[1, 1] = (10, 200, 50)
    illum = estimate_illumination(img, sigma=0)
    assert illum.shape == (4, 4) and illum.dtype == np.float32
    assert illum[1, 1] == pytest.approx(200 / 255)
    assert illum[0, 0] == 0.0


def test_illumination_smoothing_and_range():
    img = np.zeros((32, 32, 3), np.uint8)
    img[16, 16] = 255
    illum = estimate_illumination(img, sigma=3)
    assert 0.0 <= illum.min() and illum.max() <= 1.0
    assert 0 < illum[16, 17] < illum[16, 16] < 1.0


def test_illumination_accepts_float_and_rejects_bad_shape():
    assert estimate_illumination(np.random.rand(8, 8, 3)).shape == (8, 8)
    with pytest.raises(ValueError):
        estimate_illumination(np.zeros((8, 8), np.uint8))
