"""Shared visualization helpers (multi-panel previews and overlays)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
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


def save_size_distribution(
    values: np.ndarray,
    stats: dict[str, Any],
    unit: str,
    dst_path: str | Path,
    title: str = "",
) -> None:
    """Save particle ECD histogram + cumulative distribution (CDF) with D10/D50/D90 markers."""
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fig, ax1 = plt.subplots(figsize=(8.2, 4.8), dpi=150)

    if len(values) == 0:
        ax1.text(0.5, 0.5, "No particles measured", ha="center", va="center")
        ax1.axis("off")
        fig.savefig(dst, bbox_inches="tight")
        plt.close(fig)
        return

    bins = min(40, max(12, int(np.sqrt(len(values)))))
    ax1.hist(values, bins=bins, color="#3b82f6", alpha=0.72, edgecolor="white", linewidth=0.6)
    ax1.set_xlabel(f"Equivalent Circular Diameter ({unit})", fontsize=10)
    ax1.set_ylabel("Particle Count", fontsize=10, color="#1d4ed8")
    ax1.tick_params(axis="y", labelcolor="#1d4ed8")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    ax2 = ax1.twinx()
    sorted_vals = np.sort(values)
    cdf = np.arange(1, len(sorted_vals) + 1) / len(sorted_vals) * 100.0
    ax2.plot(sorted_vals, cdf, color="#dc2626", linewidth=1.8, label="Cumulative (%)")
    ax2.set_ylabel("Cumulative Percentage (%)", fontsize=10, color="#dc2626")
    ax2.set_ylim(0, 103)
    ax2.tick_params(axis="y", labelcolor="#dc2626")

    for key, ls, col in (("d10", "--", "#059669"), ("d50", "-.", "#b91c1c"), ("d90", "--", "#7c3aed")):
        val = stats.get(key)
        if val is not None:
            ax1.axvline(val, color=col, linestyle=ls, linewidth=1.3, label=f"{key.upper()}={val:.1f}")

    summary_txt = (
        f"N = {stats['count']}\n"
        f"Mean = {stats['mean']:.1f} ± {stats['std']:.1f} {unit}\n"
        f"D10 / D50 / D90 = {stats['d10']:.1f} / {stats['d50']:.1f} / {stats['d90']:.1f} {unit}\n"
        f"Span = {stats['span']:.3f} | CV = {stats['cv']:.3f}"
    )
    ax1.text(
        0.98,
        0.55,
        summary_txt,
        transform=ax1.transAxes,
        ha="right",
        va="center",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "alpha": 0.88, "edgecolor": "#cbd5e1"},
    )
    if title:
        ax1.set_title(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(dst, bbox_inches="tight")
    plt.close(fig)


def save_numbered_overlay(
    gray: np.ndarray | None,
    labels: np.ndarray,
    rows: list[dict[str, Any]],
    dst_path: str | Path,
    title: str = "",
) -> None:
    """Save original-image overlay annotated with particle IDs at centroids."""
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    vis = render_instance_overlay(gray, labels)
    h, w = labels.shape
    fig, ax = plt.subplots(figsize=(10.24, 7.04), dpi=120)
    ax.imshow(vis)
    stroke = [pe.withStroke(linewidth=1.8, foreground="black")]
    for row in rows:
        ax.text(
            row["centroid_x"],
            row["centroid_y"],
            str(row["particle_id"]),
            color="white",
            fontsize=6.5,
            ha="center",
            va="center",
            path_effects=stroke,
        )
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(dst, bbox_inches="tight")
    plt.close(fig)
