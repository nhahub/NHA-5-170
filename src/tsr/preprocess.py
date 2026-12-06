"""Image preprocessing shared by training, evaluation, the API and the UI.

Keeping one function for every stage guarantees that the model sees identical
pixels at train time and at inference time (no train/serve skew).
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

from .config import MEAN, STD

_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


class InvalidImageError(ValueError):
    """Raised when bytes cannot be decoded into a usable image."""


def decode_image(data: bytes) -> np.ndarray:
    """Decode raw bytes (PNG/JPEG/PPM/BMP/WebP) into an RGB uint8 array."""
    if not data:
        raise InvalidImageError("Empty file.")
    arr = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise InvalidImageError("File is not a decodable image.")
    h, w = bgr.shape[:2]
    if h < 8 or w < 8:
        raise InvalidImageError(f"Image too small ({w}x{h}); minimum is 8x8 pixels.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def read_image(path) -> np.ndarray:
    """Read an image file from disk as RGB uint8."""
    with open(path, "rb") as fh:
        return decode_image(fh.read())


def apply_clahe(rgb: np.ndarray) -> np.ndarray:
    """Contrast-limited histogram equalisation on the luminance channel only."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[..., 0] = _CLAHE.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def preprocess_array(rgb: np.ndarray, img_size: int, clahe: bool = True) -> np.ndarray:
    """RGB uint8 (any size) -> CLAHE (optional, on by default) -> resized RGB uint8 (img_size x img_size).

    ``clahe=False`` exists only for the CLAHE ablation study; every deployed model uses CLAHE.
    """
    if rgb.ndim == 2:
        rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)
    if rgb.shape[2] == 4:
        rgb = cv2.cvtColor(rgb, cv2.COLOR_RGBA2RGB)
    rgb = np.ascontiguousarray(rgb)
    if clahe:
        rgb = apply_clahe(rgb)
    interp = cv2.INTER_AREA if min(rgb.shape[:2]) > img_size else cv2.INTER_CUBIC
    return cv2.resize(rgb, (img_size, img_size), interpolation=interp)


_MEAN_T = torch.tensor(MEAN).view(1, 3, 1, 1)
_STD_T = torch.tensor(STD).view(1, 3, 1, 1)


def to_tensor(batch_uint8: np.ndarray | torch.Tensor) -> torch.Tensor:
    """N x H x W x 3 uint8 -> normalised float tensor N x 3 x H x W."""
    t = torch.as_tensor(batch_uint8)
    if t.ndim == 3:
        t = t.unsqueeze(0)
    t = t.permute(0, 3, 1, 2).float().div_(255.0)
    return (t - _MEAN_T) / _STD_T
