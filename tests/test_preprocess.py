"""TC-01 .. TC-05: image decoding and preprocessing."""
import cv2
import numpy as np
import pytest

from tsr.preprocess import InvalidImageError, decode_image, preprocess_array, to_tensor


def _png(w=40, h=40, color=(0, 0, 255)) -> bytes:
    img = np.full((h, w, 3), color, np.uint8)
    return cv2.imencode(".png", img)[1].tobytes()


def test_tc01_decode_png_returns_rgb():
    rgb = decode_image(_png(color=(0, 0, 255)))  # BGR red
    assert rgb.shape == (40, 40, 3)
    assert rgb[0, 0, 0] == 255 and rgb[0, 0, 2] == 0  # now RGB


def test_tc02_invalid_bytes_rejected():
    with pytest.raises(InvalidImageError):
        decode_image(b"this is not an image")


def test_tc03_empty_and_tiny_rejected():
    with pytest.raises(InvalidImageError):
        decode_image(b"")
    with pytest.raises(InvalidImageError):
        decode_image(_png(4, 4))


@pytest.mark.parametrize("size", [32, 48, 64])
def test_tc04_preprocess_shape_and_dtype(size):
    rgb = np.random.default_rng(0).integers(0, 255, (73, 51, 3), dtype=np.uint8)
    out = preprocess_array(rgb, size)
    assert out.shape == (size, size, 3) and out.dtype == np.uint8


def test_tc05_grayscale_and_rgba_supported():
    gray = np.zeros((30, 30), np.uint8)
    rgba = np.zeros((30, 30, 4), np.uint8)
    assert preprocess_array(gray, 48).shape == (48, 48, 3)
    assert preprocess_array(rgba, 48).shape == (48, 48, 3)
    t = to_tensor(np.zeros((2, 48, 48, 3), np.uint8))
    assert tuple(t.shape) == (2, 3, 48, 48)
