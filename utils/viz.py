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

THEME: dict[str, str] = {
    "orange_pale": "#FDE2C4",
    "orange_soft": "#FDBA74",
    "orange_mid": "#FB923C",
    "orange_deep": "#EA580C",
    "orange_dark": "#9A3412",
    "ink": "#1E293B",
    "ink_muted": "#64748B",
    "gray_bar": "#E2E8F0",
    "gray_edge": "#94A3B8",
    "grid": "#E5E7EB",
    "divider": "#CBD5E1",
}


def style_axes(ax: Any, *, dual_right: bool = False, grid_axis: str = "y") -> None:
    """Apply clean editorial styling (top/right spines hidden, dark bottom/left, soft grid)."""
    ax.set_facecolor("white")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(dual_right)
    for side in ("left", "bottom") + (("right",) if dual_right else ()):
        ax.spines[side].set_color(THEME["ink"])
        ax.spines[side].set_linewidth(1.15)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=THEME["grid"], linewidth=0.75, linestyle="-", alpha=0.9)
    else:
        ax.grid(False)
    ax.tick_params(colors=THEME["ink"], labelsize=9, width=1.0, length=4)


def style_right_axes(ax_r: Any) -> None:
    """Style secondary right y-axis cleanly to pair with style_axes(dual_right=True)."""
    for side in ("top", "left", "bottom"):
        ax_r.spines[side].set_visible(False)
    ax_r.spines["right"].set_color(THEME["ink"])
    ax_r.spines["right"].set_linewidth(1.15)
    ax_r.grid(False)
    ax_r.tick_params(colors=THEME["ink"], labelsize=9, width=1.0, length=4)


def annotate_pill(
    ax: Any,
    x: float,
    y: float,
    text: str,
    *,
    xytext: tuple[float, float] = (0, 10),
    fontsize: float = 8.0,
    color: str | None = None,
    bold: bool = True,
) -> None:
    """Place a white rounded callout pill label cleanly near a point."""
    ax.annotate(
        text,
        (x, y),
        textcoords="offset points",
        xytext=xytext,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color=color or THEME["ink"],
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": THEME["gray_bar"], "linewidth": 0.9, "alpha": 0.95},
        zorder=6,
    )


def plot_accent_line(
    ax: Any,
    x: Any,
    y: Any,
    *,
    label: str = "",
    color: str | None = None,
    marker: str = "D",
) -> None:
    """Plot crisp accent curve with white-bordered markers matching the DeepSeek reference."""
    c = color or THEME["ink"]
    ax.plot(
        x,
        y,
        color=c,
        linewidth=2.0,
        marker=marker,
        markersize=6.0,
        markerfacecolor=c,
        markeredgecolor="white",
        markeredgewidth=1.3,
        label=label,
        zorder=5,
    )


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
    fig, ax1 = plt.subplots(figsize=(8.4, 4.8), dpi=150)
    fig.patch.set_facecolor("white")

    if len(values) == 0:
        ax1.text(0.5, 0.5, "No particles measured", ha="center", va="center", color=THEME["ink"])
        ax1.axis("off")
        fig.savefig(dst, bbox_inches="tight")
        plt.close(fig)
        return

    style_axes(ax1, dual_right=True, grid_axis="y")
    bins = min(40, max(12, int(np.sqrt(len(values)))))
    ax1.hist(values, bins=bins, color=THEME["orange_mid"], alpha=0.88, edgecolor="white", linewidth=0.7)
    ax1.set_xlabel(f"Equivalent Circular Diameter ({unit})", fontsize=10, color=THEME["ink"])
    ax1.set_ylabel("Particle Count", fontsize=10, color=THEME["orange_deep"])
    ax1.tick_params(axis="y", colors=THEME["orange_deep"])

    ax2 = ax1.twinx()
    style_right_axes(ax2)
    sorted_vals = np.sort(values)
    cdf = np.arange(1, len(sorted_vals) + 1) / len(sorted_vals) * 100.0
    ax2.plot(sorted_vals, cdf, color=THEME["ink"], linewidth=2.1, label="Cumulative (%)")
    ax2.set_ylabel("Cumulative Percentage (%)", fontsize=10, color=THEME["ink"])
    ax2.set_ylim(0, 104)

    for key, ls, col, lw in (
        ("d10", "--", THEME["orange_soft"], 1.3),
        ("d50", "-", THEME["orange_deep"], 1.7),
        ("d90", "--", THEME["orange_dark"], 1.3),
    ):
        val = stats.get(key)
        if val is not None:
            ax1.axvline(val, color=col, linestyle=ls, linewidth=lw, label=f"{key.upper()}={val:.1f}")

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
        color=THEME["ink"],
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "white", "alpha": 0.94, "edgecolor": THEME["divider"]},
    )
    if title:
        ax1.set_title(title, fontsize=11, color=THEME["ink"], pad=10)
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
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=150)
    fig.patch.set_facecolor("white")

    if len(pred_vals) == 0 or len(gt_vals) == 0:
        ax1.text(0.5, 0.5, "Insufficient particles for comparison", ha="center", va="center", color=THEME["ink"])
        ax1.axis("off")
        ax2.axis("off")
        fig.savefig(dst, bbox_inches="tight")
        plt.close(fig)
        return

    style_axes(ax1, grid_axis="y")
    lo = float(min(pred_vals.min(), gt_vals.min()))
    hi = float(max(pred_vals.max(), gt_vals.max()))
    bins = np.linspace(lo, hi, 32)
    w_gt = np.ones_like(gt_vals) * (100.0 / len(gt_vals))
    w_pr = np.ones_like(pred_vals) * (100.0 / len(pred_vals))
    ax1.hist(gt_vals, bins=bins, weights=w_gt, color=THEME["gray_bar"], edgecolor=THEME["gray_edge"], linewidth=0.5, alpha=0.85, label=f"GT (N={len(gt_vals)})")
    ax1.hist(pred_vals, bins=bins, weights=w_pr, color=THEME["orange_mid"], edgecolor="white", linewidth=0.6, alpha=0.72, label=f"Pred (N={len(pred_vals)})")
    ax1.axvline(stats_gt["d50"], color=THEME["ink"], linestyle="--", linewidth=1.6, label=f"GT D50={stats_gt['d50']:.1f}")
    ax1.axvline(stats_pred["d50"], color=THEME["orange_deep"], linestyle="-", linewidth=1.8, label=f"Pred D50={stats_pred['d50']:.1f}")
    ax1.set_xlabel(f"Equivalent Circular Diameter ({unit})", fontsize=10, color=THEME["ink"])
    ax1.set_ylabel("Number Frequency (%)", fontsize=10, color=THEME["ink"])
    ax1.set_title("Normalized Histogram", fontsize=10.5, color=THEME["ink"])
    ax1.legend(fontsize=8.5, frameon=False)

    style_axes(ax2, grid_axis="both")
    gt_s = np.sort(gt_vals)
    pr_s = np.sort(pred_vals)
    ax2.plot(gt_s, np.arange(1, len(gt_s) + 1) / len(gt_s) * 100.0, color=THEME["ink"], linewidth=2.1, label="GT CDF")
    ax2.plot(pr_s, np.arange(1, len(pr_s) + 1) / len(pr_s) * 100.0, color=THEME["orange_deep"], linewidth=2.1, linestyle="--", label="Pred CDF")
    ax2.set_xlabel(f"Equivalent Circular Diameter ({unit})", fontsize=10, color=THEME["ink"])
    ax2.set_ylabel("Cumulative Percentage (%)", fontsize=10, color=THEME["ink"])
    ax2.set_title("Cumulative Distribution (CDF)", fontsize=10.5, color=THEME["ink"])
    ax2.set_ylim(0, 104)
    ax2.legend(loc="upper left", fontsize=8.5, frameon=False)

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
        0.10,
        info_txt,
        transform=ax2.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        color=THEME["ink"],
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "white", "alpha": 0.94, "edgecolor": THEME["divider"]},
    )
    if title:
        fig.suptitle(title, fontsize=11.5, color=THEME["ink"], y=1.01)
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
    """Save side-by-side ablation comparison chart in DeepSeek-inspired warm orange palette."""
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if len(df) == 0:
        return

    labels = [f"{r['seg_method']}\n+ {r['sep_method']}" for _, r in df.iterrows()]
    x = np.arange(len(labels))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 5.8), dpi=150)
    fig.patch.set_facecolor("white")

    style_axes(ax1, grid_axis="y")
    metrics = [
        ("pixel_iou_mean", "Pixel IoU", THEME["orange_pale"], None),
        ("inst_precision_macro", "Inst Prec", THEME["orange_soft"], None),
        ("inst_recall_macro", "Inst Recall", THEME["orange_mid"], None),
        ("inst_f1_macro", "Inst F1", THEME["orange_deep"], "////"),
    ]
    w = 0.20
    for idx, (col, name, color, hatch) in enumerate(metrics):
        vals = df[col].to_numpy(dtype=np.float64)
        bars = ax1.bar(
            x + (idx - 1.5) * w,
            vals,
            width=w,
            label=name,
            color=color,
            hatch=hatch,
            edgecolor="white",
            linewidth=0.7,
        )
        for b in bars:
            h = b.get_height()
            ax1.text(
                b.get_x() + b.get_width() / 2,
                h + 0.018,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.8,
                fontweight="bold" if hatch else "normal",
                color=THEME["ink"],
                rotation=90,
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0, rotation=16, ha="right", color=THEME["ink"])
    ax1.set_ylim(0, 1.18)
    ax1.set_ylabel("Score", fontsize=10, color=THEME["ink"])
    ax1.set_title("Segmentation & Instance Metrics", fontsize=10.5, color=THEME["ink"], pad=24)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=8.5, ncol=4, frameon=False)

    style_axes(ax2, dual_right=True, grid_axis="y")
    ax2_r = ax2.twinx()
    style_right_axes(ax2_r)

    gt_d50 = float(df["gt_d50"].iloc[0])
    d50_vals = df["pred_d50"].to_numpy(dtype=np.float64)
    ks_vals = df["ks_statistic"].to_numpy(dtype=np.float64)
    best_f1_idx = int(np.argmax(df["inst_f1_macro"].to_numpy(dtype=np.float64)))

    bars2 = ax2.bar(x, d50_vals, width=0.50, color=THEME["orange_soft"], edgecolor="white", linewidth=0.8, label=f"Pred D50 ({unit})")
    bars2[best_f1_idx].set_facecolor(THEME["orange_deep"])
    bars2[best_f1_idx].set_hatch("////")
    bars2[best_f1_idx].set_edgecolor("white")
    for idx, b in enumerate(bars2):
        h = b.get_height()
        is_best = idx == best_f1_idx
        bbox = {"boxstyle": "round,pad=0.22", "facecolor": THEME["orange_deep"], "edgecolor": "none", "alpha": 0.95} if is_best else None
        ax2.text(
            b.get_x() + b.get_width() / 2,
            min(h * 0.25, 72.0),
            f"{h:.1f}",
            ha="center",
            va="center",
            fontsize=8.2,
            color="white" if is_best else THEME["ink"],
            fontweight="bold",
            bbox=bbox,
            zorder=7,
        )

    ax2.axhline(gt_d50, color=THEME["ink_muted"], linestyle=":", linewidth=1.4, label=f"GT D50 ({gt_d50:.1f} {unit})")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.0, rotation=16, ha="right", color=THEME["ink"])
    ax2.set_ylim(0, max(float(d50_vals.max()), gt_d50) * 1.24)
    ax2.set_ylabel(f"D50 ({unit})", fontsize=10, color=THEME["orange_deep"])
    ax2.tick_params(axis="y", colors=THEME["orange_deep"])

    plot_accent_line(ax2_r, x, ks_vals, label="KS Statistic", color=THEME["ink"], marker="D")
    for xi, kv in zip(x, ks_vals):
        annotate_pill(ax2_r, xi, kv, f"{kv:.2f}", xytext=(0, 12), fontsize=7.6)
    ax2_r.set_ylabel("KS Statistic (lower is better)", fontsize=10, color=THEME["ink"])
    ax2_r.set_ylim(0, max(0.65, float(ks_vals.max()) * 1.26))
    ax2.set_title("Particle Size D50 & KS Consistency", fontsize=10.5, color=THEME["ink"], pad=24)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=8.5, ncol=3, frameon=False)

    if title:
        fig.suptitle(title, fontsize=12, color=THEME["ink"], y=1.03)
    fig.tight_layout()
    fig.savefig(dst, bbox_inches="tight")
    plt.close(fig)
