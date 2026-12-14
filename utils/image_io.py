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


def save_binary_mask_png(mask: np.ndarray, dst_path: str | Path) -> None:
    """Save a 2D boolean or binary mask as a strict 0/255 8-bit PNG."""
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D mask array, got shape={mask.shape}.")
    binary_u8 = (mask > 0).astype(np.uint8) * 255
    save_grayscale_png(binary_u8, dst_path)


def load_binary_mask(path: str | Path) -> np.ndarray:
    """Load a binary mask image as a 2D boolean array (foreground > 0)."""
    src = Path(path)
    with Image.open(src) as img:
        arr = np.asarray(img)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr > 0


def save_label_png(labels: np.ndarray, dst_path: str | Path) -> None:
    """Save a 2D instance label map (0=background, 1..N=IDs) as lossless uint16 PNG."""
    if labels.ndim != 2:
        raise ValueError(f"Expected 2D label map, got shape={labels.shape}.")
    min_val = int(labels.min()) if labels.size else 0
    max_val = int(labels.max()) if labels.size else 0
    if min_val < 0 or max_val > 65535:
        raise ValueError(f"Label IDs must fit in uint16 [0, 65535], got [{min_val}, {max_val}].")
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(labels.astype(np.uint16)).save(dst)


def load_label_png(path: str | Path) -> np.ndarray:
    """Load an instance label map as a 2D uint16 array."""
    src = Path(path)
    with Image.open(src) as img:
        arr = np.asarray(img)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr.astype(np.uint16)


def load_matching_gray(
    stem: str,
    expected_shape: tuple[int, int],
    *stem_maps: dict[str, Path],
) -> np.ndarray | None:
    """Return the first grayscale image matching stem and expected_shape across candidate maps."""
    for s_map in stem_maps:
        cand = s_map.get(stem)
        if cand is not None and cand.is_file():
            gray = load_grayscale_uint8(cand)
            if gray.shape == expected_shape:
                return gray
    return None
