"""Safe image reading (including mode='P' and 16-bit) and grayscale PNG saving."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def load_grayscale_uint8(path: str | Path) -> np.ndarray:
    """Load an image as a 2D uint8 grayscale array safely.

    Handles palette images (mode='P') via convert('L') instead of reading palette
    indices directly, and min-max scales 16-bit/int/float images into [0, 255].
    """
    src = Path(path)
    with Image.open(src) as img:
        mode = img.mode
        if mode in ("L", "P", "RGB", "RGBA", "LA", "CMYK", "YCbCr"):
            return np.asarray(img.convert("L"), dtype=np.uint8)

        arr = np.asarray(img)
        if arr.ndim == 3:
            arr = arr[..., :3].mean(axis=2)

        if arr.dtype == np.uint8:
            return arr

        arr_f = arr.astype(np.float32)
        vmin = float(arr_f.min())
        vmax = float(arr_f.max())
        if vmax <= vmin:
            return np.zeros(arr_f.shape, dtype=np.uint8)
        scaled = (arr_f - vmin) / (vmax - vmin) * 255.0
        return np.clip(np.round(scaled), 0, 255).astype(np.uint8)


def save_grayscale_png(image: np.ndarray, dst_path: str | Path) -> None:
    """Save a 2D uint8 array as a lossless 8-bit grayscale PNG."""
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError(
            f"Expected 2D uint8 grayscale image, got shape={image.shape}, dtype={image.dtype}."
        )
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image, mode="L").save(dst)
