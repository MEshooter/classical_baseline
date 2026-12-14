"""Shared visualization helpers (multi-panel previews and overlays)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage import segmentation


def save_grid(
    panels: list[tuple[str, np.ndarray, str | None]],
    dst_path: str | Path,
    title: str = "",
) -> None:
    """Save horizontal comparison panels [(label, image, cmap_or_None), ...]."""
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(panels), figsize=(4.5 * len(panels), 4.2), dpi=150)
    if len(panels) == 1:
        axes = [axes]
    for ax, (label, img, cmap) in zip(axes, panels):
        kwargs = {"vmin": 0, "vmax": 255} if (cmap == "gray" and img.dtype == np.uint8) else {}
        ax.imshow(img, cmap=cmap, **kwargs)
        ax.set_title(label, fontsize=10)
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(dst, bbox_inches="tight")
    plt.close(fig)


def render_mask_overlay(gray: np.ndarray, mask: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    """Blend a cyan foreground mask onto a grayscale image."""
    rgb = np.stack([gray, gray, gray], axis=-1).astype(np.float32)
    cyan = np.array([0.0, 235.0, 255.0], dtype=np.float32)
    fg = mask > 0
    rgb[fg] = (1.0 - alpha) * rgb[fg] + alpha * cyan
    return np.clip(rgb, 0, 255).astype(np.uint8)


def render_instance_overlay(
    gray: np.ndarray | None,
    labels: np.ndarray,
    alpha: float = 0.28,
    seed: int = 42,
) -> np.ndarray:
    """Render uint16 instance labels as overlay on gray (or black-bg pseudo-color if gray is None)."""
    h, w = labels.shape
    max_id = int(labels.max())
    if gray is None or gray.shape != labels.shape:
        if max_id == 0:
            return np.zeros((h, w, 3), dtype=np.uint8)
        palette = np.random.default_rng(seed).integers(70, 245, size=(max_id + 1, 3), dtype=np.uint8)
        palette[0] = 0
        rgb = palette[labels]
        rgb[segmentation.find_boundaries(labels, mode="inner")] = 255
        return rgb

    base_rgb = np.stack([gray, gray, gray], axis=-1).astype(np.float32)
    if max_id == 0:
        return base_rgb.astype(np.uint8)

    palette = np.random.default_rng(seed).integers(70, 245, size=(max_id + 1, 3), dtype=np.uint8)
    palette[0] = 0
    fg = labels > 0
    out = base_rgb.copy()
    out[fg] = (1.0 - alpha) * base_rgb[fg] + alpha * palette[labels[fg]].astype(np.float32)
    out_u8 = np.clip(out, 0, 255).astype(np.uint8)

    inner = fg & segmentation.find_boundaries(labels, mode="inner")
    pad = np.pad(labels, 1, mode="edge")
    split_lines = np.zeros_like(fg)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nbr = pad[1 + dr : 1 + dr + h, 1 + dc : 1 + dc + w]
        split_lines |= fg & (nbr > 0) & (nbr != labels)
    out_u8[inner & ~split_lines] = palette[labels[inner & ~split_lines]]
    out_u8[split_lines] = 255
    return out_u8
