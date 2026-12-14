"""Shared visualization helpers (multi-panel previews and overlays)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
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
    """Save native-resolution overlay annotated with particle IDs at centroids."""
    del title
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    vis = render_instance_overlay(gray, labels)
    h, w = labels.shape
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.38
    for row in rows:
        text = str(row["particle_id"])
        (tw, th), _ = cv2.getTextSize(text, font, scale, 1)
        tx = int(np.clip(round(row["centroid_x"] - tw / 2), 2, max(2, w - tw - 2)))
        ty = int(np.clip(round(row["centroid_y"] + th / 2), th + 2, max(th + 2, h - 2)))
        cv2.putText(vis, text, (tx, ty), font, scale, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(vis, text, (tx, ty), font, scale, (255, 255, 255), 1, cv2.LINE_AA)
    Image.fromarray(vis).save(dst)


def save_psd_comparison(
    pred_vals: np.ndarray,
    gt_vals: np.ndarray,
    stats_pred: dict[str, Any],
    stats_gt: dict[str, Any],
    ks_stat: float | None,
    unit: str,
    dst_path: str | Path,
    title: str = "",
) -> None:
    """Save side-by-side normalized PSD histogram and CDF comparison (GT vs Pred)."""
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6), dpi=150)

    if len(pred_vals) == 0 or len(gt_vals) == 0:
        ax1.text(0.5, 0.5, "Insufficient particles for comparison", ha="center", va="center")
        ax1.axis("off")
        ax2.axis("off")
        fig.savefig(dst, bbox_inches="tight")
        plt.close(fig)
        return

    lo = float(min(pred_vals.min(), gt_vals.min()))
    hi = float(max(pred_vals.max(), gt_vals.max()))
    bins = np.linspace(lo, hi, 32)
    w_gt = np.ones_like(gt_vals) * (100.0 / len(gt_vals))
    w_pr = np.ones_like(pred_vals) * (100.0 / len(pred_vals))
    ax1.hist(gt_vals, bins=bins, weights=w_gt, color="#475569", alpha=0.45, label=f"GT (N={len(gt_vals)})")
    ax1.hist(pred_vals, bins=bins, weights=w_pr, color="#2563eb", alpha=0.55, label=f"Pred (N={len(pred_vals)})")
    ax1.axvline(stats_gt["d50"], color="#1e293b", linestyle="--", linewidth=1.4, label=f"GT D50={stats_gt['d50']:.1f}")
    ax1.axvline(stats_pred["d50"], color="#1d4ed8", linestyle="-.", linewidth=1.4, label=f"Pred D50={stats_pred['d50']:.1f}")
    ax1.set_xlabel(f"Equivalent Circular Diameter ({unit})", fontsize=10)
    ax1.set_ylabel("Number Frequency (%)", fontsize=10)
    ax1.set_title("Normalized Histogram", fontsize=10.5)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(fontsize=8.5, frameon=True)

    gt_s = np.sort(gt_vals)
    pr_s = np.sort(pred_vals)
    ax2.plot(gt_s, np.arange(1, len(gt_s) + 1) / len(gt_s) * 100.0, color="#1e293b", linewidth=2.0, label="GT CDF")
    ax2.plot(pr_s, np.arange(1, len(pr_s) + 1) / len(pr_s) * 100.0, color="#2563eb", linewidth=2.0, linestyle="--", label="Pred CDF")
    ax2.set_xlabel(f"Equivalent Circular Diameter ({unit})", fontsize=10)
    ax2.set_ylabel("Cumulative Percentage (%)", fontsize=10)
    ax2.set_title("Cumulative Distribution (CDF)", fontsize=10.5)
    ax2.set_ylim(0, 103)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=8.5, frameon=True)

    def _rel(p: float, g: float) -> str:
        return f"{(p - g) / g * 100.0:+.1f}%" if g > 0 else "n/a"

    ks_txt = f"{ks_stat:.4f}" if ks_stat is not None else "n/a"
    info_txt = (
        f"D10: {stats_gt['d10']:.1f} vs {stats_pred['d10']:.1f} ({_rel(stats_pred['d10'], stats_gt['d10'])})\n"
        f"D50: {stats_gt['d50']:.1f} vs {stats_pred['d50']:.1f} ({_rel(stats_pred['d50'], stats_gt['d50'])})\n"
        f"D90: {stats_gt['d90']:.1f} vs {stats_pred['d90']:.1f} ({_rel(stats_pred['d90'], stats_gt['d90'])})\n"
        f"KS stat = {ks_txt}"
    )
    ax2.text(
        0.97,
        0.12,
        info_txt,
        transform=ax2.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "alpha": 0.9, "edgecolor": "#cbd5e1"},
    )
    if title:
        fig.suptitle(title, fontsize=11.5)
    fig.tight_layout()
    fig.savefig(dst, bbox_inches="tight")
    plt.close(fig)


def save_eval_overlay(
    gray: np.ndarray | None,
    pred_lbl: np.ndarray,
    gt_lbl: np.ndarray,
    matched_pred_ids: set[int],
    matched_gt_ids: set[int],
    metrics_text: str,
    dst_path: str | Path,
) -> None:
    """Save 1:1 error overlay: Green=TP, Red=FP (over/under-split), Yellow=FN (missed/unsplit GT)."""
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    h, w = pred_lbl.shape
    base = (
        np.stack([gray, gray, gray], axis=-1).astype(np.float32)
        if gray is not None and gray.shape == pred_lbl.shape
        else np.zeros((h, w, 3), dtype=np.float32)
    )

    tp_mask = np.isin(pred_lbl, list(matched_pred_ids)) if matched_pred_ids else np.zeros((h, w), dtype=bool)
    fp_mask = (pred_lbl > 0) & ~tp_mask
    fn_mask = (gt_lbl > 0) & ~(np.isin(gt_lbl, list(matched_gt_ids)) if matched_gt_ids else False)

    green = np.array([34, 197, 94], dtype=np.float32)
    red = np.array([239, 68, 68], dtype=np.float32)
    yellow = np.array([250, 204, 21], dtype=np.float32)

    out = base.copy()
    missed_bg = fn_mask & (pred_lbl == 0)
    out[missed_bg] = 0.65 * out[missed_bg] + 0.35 * yellow
    out[tp_mask] = 0.75 * out[tp_mask] + 0.25 * green
    out[fp_mask] = 0.72 * out[fp_mask] + 0.28 * red
    out_u8 = np.clip(out, 0, 255).astype(np.uint8)

    if tp_mask.any():
        out_u8[segmentation.find_boundaries(np.where(tp_mask, pred_lbl, 0), mode="inner")] = [34, 197, 94]
    if fp_mask.any():
        out_u8[segmentation.find_boundaries(np.where(fp_mask, pred_lbl, 0), mode="inner")] = [239, 68, 68]
    if fn_mask.any():
        out_u8[segmentation.find_boundaries(np.where(fn_mask, gt_lbl, 0), mode="inner")] = [250, 204, 21]

    font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.48
    (tw, th), _ = cv2.getTextSize(metrics_text, font, scale, 1)
    bx2, by2 = min(w - 1, tw + 18), min(h - 1, th + 16)
    out_u8[4:by2, 4:bx2] = (out_u8[4:by2, 4:bx2].astype(np.float32) * 0.35).astype(np.uint8)
    cv2.putText(out_u8, metrics_text, (10, th + 9), font, scale, (255, 255, 255), 1, cv2.LINE_AA)
    Image.fromarray(out_u8).save(dst)


def save_ablation_chart(
    df: Any,
    unit: str,
    dst_path: str | Path,
    title: str = "",
) -> None:
    """Save side-by-side ablation comparison chart (accuracy metrics & D50/KS)."""
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if len(df) == 0:
        return

    labels = [f"{r['segmentation_method']}\n+ {r['separation_method']}" for _, r in df.iterrows()]
    x = np.arange(len(labels))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.8), dpi=150)

    metrics = [
        ("pixel_intersection_over_union", "Pixel Intersection over Union", "#2563eb"),
        ("instance_precision_macro", "Instance Precision", "#10b981"),
        ("instance_recall_macro", "Instance Recall", "#f59e0b"),
        ("instance_f1_macro", "Instance F1 Score", "#dc2626"),
    ]
    w = 0.2
    for idx, (col, name, color) in enumerate(metrics):
        vals = df[col].to_numpy(dtype=np.float64)
        bars = ax1.bar(x + (idx - 1.5) * w, vals, width=w, label=name, color=color, alpha=0.88)
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=6.8, rotation=90)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.8, rotation=18, ha="right")
    ax1.set_ylim(0, 1.24)
    ax1.set_ylabel("Score", fontsize=10)
    ax1.set_title("Segmentation & Instance Metrics", fontsize=10.5)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(loc="upper right", fontsize=7.8, ncol=2, frameon=True)

    gt_d50 = float(df["ground_truth_median_diameter_d50"].iloc[0])
    d50_vals = df["predicted_median_diameter_d50"].to_numpy(dtype=np.float64)
    ks_vals = df["kolmogorov_smirnov_statistic"].to_numpy(dtype=np.float64)
    bars2 = ax2.bar(x, d50_vals, width=0.48, color="#3b82f6", alpha=0.78, label=f"Predicted Median Diameter D50 ({unit})")
    for b in bars2:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, max(h * 0.5, 18), f"{h:.1f}", ha="center", va="center", fontsize=8, color="white", fontweight="bold")
    ax2.axhline(gt_d50, color="#0f172a", linestyle="--", linewidth=1.4, label=f"Ground-Truth Median Diameter D50 ({gt_d50:.1f} {unit})")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.8, rotation=18, ha="right")
    ax2.set_ylim(0, max(float(d50_vals.max()), gt_d50) * 1.32)
    ax2.set_ylabel(f"Median Diameter D50 ({unit})", fontsize=10, color="#1d4ed8")
    ax2.tick_params(axis="y", labelcolor="#1d4ed8")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    ax2_r = ax2.twinx()
    ax2_r.plot(x, ks_vals, color="#dc2626", marker="o", linewidth=1.8, markersize=5, label="Kolmogorov-Smirnov Statistic")
    ax2_r.set_ylabel("Kolmogorov-Smirnov Statistic (lower is better)", fontsize=10, color="#dc2626")
    ax2_r.set_ylim(0, max(0.6, float(ks_vals.max()) * 1.32))
    ax2_r.tick_params(axis="y", labelcolor="#dc2626")
    ax2.set_title("Particle Size Distribution Consistency", fontsize=10.5)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.6, frameon=True)

    if title:
        fig.suptitle(title, fontsize=11.5)
    fig.tight_layout()
    fig.savefig(dst, bbox_inches="tight")
    plt.close(fig)
