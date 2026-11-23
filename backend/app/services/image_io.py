"""Safe decoding/encoding of user images.

Uploaded bytes are never stored or served as-is: they are decoded, validated, normalised
(EXIF orientation, RGB, bounded size) and re-encoded as PNG. This strips metadata and
neutralises polyglot/malformed files.
"""

from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from app.core.errors import InvalidImageError

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP"}


def decode_image(data: bytes, max_pixels: int, max_side: int) -> np.ndarray:
    """Decode bytes to a uint8 RGB array, downscaling if the longest side exceeds ``max_side``."""
    if not data:
        raise InvalidImageError("The uploaded file is empty.")
    try:
        with Image.open(io.BytesIO(data)) as img:
            if img.format not in ALLOWED_FORMATS:
                raise InvalidImageError(f"Unsupported image format; allowed: {', '.join(sorted(ALLOWED_FORMATS))}.")
            width, height = img.size
            if width * height > max_pixels:  # checked BEFORE decoding pixels (decompression bombs)
                raise InvalidImageError(f"Image too large ({width}x{height}); limit is {max_pixels:,} pixels.")
            img.load()
            rgb = ImageOps.exif_transpose(img).convert("RGB")
    except InvalidImageError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise InvalidImageError("The file is not a valid image.") from exc

    array = np.asarray(rgb, dtype=np.uint8)
    h, w = array.shape[:2]
    if h < 16 or w < 16:
        raise InvalidImageError("Image is too small (minimum 16x16 pixels).")
    longest = max(h, w)
    if longest > max_side:
        scale = max_side / longest
        array = cv2.resize(array, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(array)


def encode_png(image_rgb: np.ndarray) -> bytes:
    ok, buffer = cv2.imencode(".png", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
    if not ok:  # pragma: no cover - cv2 failure is not reproducible in tests
        raise RuntimeError("PNG encoding failed")
    return buffer.tobytes()


def read_png(path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
