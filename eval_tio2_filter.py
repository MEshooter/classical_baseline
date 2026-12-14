"""Controlled study of complete-particle quality filtering on BAM TiO2 SEM."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from pipeline.evaluate import _rel_err_pct, _resolve_gt_dir, load_gt_labels
from pipeline.measure import choose_ecd_column, compute_size_stats, filter_particles, measure_labels
from utils.dataset import build_stem_map, load_dataset_config, require_images, stage_dir
from utils.image_io import load_label_png

FILTER_PRESETS: list[dict[str, Any]] = [
    {"preset": "all", "exclude_border": False, "min_area_px": 0, "min_solidity": 0.0, "min_circularity": 0.0},
    {"preset": "no_border", "exclude_border": True, "min_area_px": 0, "min_solidity": 0.0, "min_circularity": 0.0},
    {"preset": "no_tiny", "exclude_border": True, "min_area_px": 50, "min_solidity": 0.0, "min_circularity": 0.0},
    {"preset": "moderate", "exclude_border": True, "min_area_px": 50, "min_solidity": 0.85, "min_circularity": 0.65},
    {"preset": "strict", "exclude_border": True, "min_area_px": 50, "min_solidity": 0.90, "min_circularity": 0.75},
]


def _extract_ecd(rows: list[dict[str, Any]], col: str) -> np.ndarray:
    return np.array([float(r[col]) for r in rows], dtype=np.float64)


def _norm_ks(a: np.ndarray, b: np.ndarray) -> float | None:
    if a.size == 0 or b.size == 0:
        return None
    med_a, med_b = float(np.median(a)), float(np.median(b))
    if med_a <= 0 or med_b <= 0:
        return None
    return float(stats.ks_2samp(a / med_a, b / med_b).statistic)


def _load_raw_rows(
    meta: dict[str, Any],
    tag: str,
    ecd_col: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Measure all raw GT and prediction instances once across the dataset."""
    name = meta["name"]
    pred_dir = stage_dir(name, "instances", tag, "labels")
    pred_files = require_images(pred_dir, hint=f"Run 'python run.py configs/{name}.json --steps separate' first.")

    gt_dir = _resolve_gt_dir(meta, None)
    if gt_dir is None:
        raise ValueError(f"Dataset '{name}' has no mask_dir configured.")
    gt_map = build_stem_map(gt_dir)

    pixel_size_um = meta.get("pixel_size_um")
    mask_suffix = str(meta.get("mask_suffix", ""))
    connectivity = meta.get("mask_connectivity")
    roi = meta.get("roi") if (meta.get("mask_apply_roi") and gt_dir != stage_dir(name, "roi", "masks")) else None

    pred_rows: list[dict[str, Any]] = []
    gt_rows: list[dict[str, Any]] = []
    for pred_path in pred_files:
        gt_path = gt_map.get(f"{pred_path.stem}{mask_suffix}") or gt_map.get(pred_path.stem)
        if gt_path is None:
            raise FileNotFoundError(f"Missing GT mask for {pred_path.name} in {gt_dir}")
        pred_lbl = load_label_png(pred_path)
        gt_lbl = load_gt_labels(gt_path, connectivity=connectivity, roi=roi)
        pred_rows.extend(measure_labels(pred_lbl, pred_path.stem, pixel_size_um=pixel_size_um, exclude_border=False))
        gt_rows.extend(measure_labels(gt_lbl, pred_path.stem, pixel_size_um=pixel_size_um, exclude_border=False))

    _ = ecd_col  # validated by caller
    return pred_rows, gt_rows, len(pred_files)


def _evaluate_presets(
    pred_rows: list[dict[str, Any]],
    gt_rows: list[dict[str, Any]],
    ecd_col: str,
) -> tuple[pd.DataFrame, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Run all filter presets on both Pred and GT and collect PSD comparison metrics."""
    raw_gt_arr = _extract_ecd(gt_rows, ecd_col)
    raw_gt_st = compute_size_stats(raw_gt_arr)

    records: list[dict[str, Any]] = []
    arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for cfg in FILTER_PRESETS:
        preset = cfg["preset"]
        kw = {k: cfg[k] for k in ("exclude_border", "min_area_px", "min_solidity", "min_circularity")}
        f_pred = filter_particles(pred_rows, **kw)
        f_gt = filter_particles(gt_rows, **kw)

        p_arr = _extract_ecd(f_pred, ecd_col)
        g_arr = _extract_ecd(f_gt, ecd_col)
        st_p, st_g = compute_size_stats(p_arr), compute_size_stats(g_arr)
        arrays[preset] = (p_arr, g_arr)

        ks_same = float(stats.ks_2samp(p_arr, g_arr).statistic) if (p_arr.size and g_arr.size) else None
        ks_vs_raw_gt = float(stats.ks_2samp(p_arr, raw_gt_arr).statistic) if (p_arr.size and raw_gt_arr.size) else None
        nks_same = _norm_ks(p_arr, g_arr)

        def _r(val: float | None, ndigits: int = 2) -> float | None:
            return round(val, ndigits) if val is not None else None

        records.append({
            "preset": preset,
            "exclude_border": cfg["exclude_border"],
            "min_area_px": cfg["min_area_px"],
            "min_solidity": cfg["min_solidity"],
            "min_circularity": cfg["min_circularity"],
            "gt_count": st_g["count"],
            "gt_ret_pct": round(st_g["count"] / len(gt_rows) * 100.0, 2) if gt_rows else 0.0,
            "gt_mean": _r(st_g["mean"]),
            "gt_d10": _r(st_g["d10"]),
            "gt_d50": _r(st_g["d50"]),
            "gt_d90": _r(st_g["d90"]),
            "gt_span": _r(st_g["span"], 3),
            "gt_cv": _r(st_g["cv"], 3),
            "pred_count": st_p["count"],
            "pred_ret_pct": round(st_p["count"] / len(pred_rows) * 100.0, 2) if pred_rows else 0.0,
            "pred_mean": _r(st_p["mean"]),
            "pred_d10": _r(st_p["d10"]),
            "pred_d50": _r(st_p["d50"]),
            "pred_d90": _r(st_p["d90"]),
            "pred_span": _r(st_p["span"], 3),
            "pred_cv": _r(st_p["cv"], 3),
            "d50_rel_err_pct": _r(_rel_err_pct(st_p["d50"], st_g["d50"])),
            "mean_rel_err_pct": _r(_rel_err_pct(st_p["mean"], st_g["mean"])),
            "ks_same_gate": _r(ks_same, 4),
            "norm_ks_same_gate": _r(nks_same, 4),
            "d50_vs_raw_gt_pct": _r(_rel_err_pct(st_p["d50"], raw_gt_st["d50"])),
            "ks_vs_raw_gt": _r(ks_vs_raw_gt, 4),
        })

    return pd.DataFrame(records), arrays


def _save_comparison_chart(
    df: pd.DataFrame,
    arrays: dict[str, tuple[np.ndarray, np.ndarray]],
    unit: str,
    tag: str,
    dst_path: Path,
) -> None:
    """Plot 3-panel PSD and error trajectory chart across filter presets."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=150)

    # Panel 1: Cumulative PSD comparison (all vs moderate)
    ax = axes[0]
    curves = [
        ("GT (all)", arrays["all"][1], "#1f2937", "--"),
        ("GT (moderate)", arrays["moderate"][1], "#059669", "-"),
        ("Pred (all)", arrays["all"][0], "#ef4444", "--"),
        ("Pred (moderate)", arrays["moderate"][0], "#2563eb", "-"),
    ]
    for label, vals, color, ls in curves:
        if vals.size == 0:
            continue
        s = np.sort(vals)
        cdf = np.arange(1, s.size + 1) / s.size * 100.0
        d50 = float(np.median(vals))
        ax.plot(s, cdf, color=color, linestyle=ls, linewidth=1.8, label=f"{label}: {d50:.1f} {unit}")
    ax.axhline(50.0, color="#9ca3af", linestyle=":", linewidth=1.0)
    ax.set_xlim(0, min(600, max(float(np.percentile(arrays["all"][0], 98)), 450)))
    ax.set_xlabel(f"ECD ({unit})", fontsize=10)
    ax.set_ylabel("Cumulative (%)", fontsize=10)
    ax.set_title("Cumulative PSD (All vs Moderate Gate)", fontsize=10.5)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.35, linestyle=":")

    # Panel 2: D50 trajectory across presets
    ax = axes[1]
    x = np.arange(len(df))
    presets = df["preset"].tolist()
    ax.plot(x, df["gt_d50"], marker="o", linewidth=2.0, color="#059669", label="GT D50")
    ax.plot(x, df["pred_d50"], marker="s", linewidth=2.0, color="#2563eb", label="Pred D50")
    for xi, gv, pv in zip(x, df["gt_d50"], df["pred_d50"]):
        ax.annotate(f"{gv:.0f}", (xi, gv), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8, color="#065f46")
        ax.annotate(f"{pv:.0f}", (xi, pv), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color="#1e40af")
    ax.set_xticks(x)
    ax.set_xticklabels(presets, rotation=18, ha="right", fontsize=9)
    ax.set_ylabel(f"D50 ({unit})", fontsize=10)
    ax.set_ylim(float(df["gt_d50"].min()) * 0.85, float(df["pred_d50"].max()) * 1.12)
    ax.set_title("D50 Shift Under Quality Gating", fontsize=10.5)
    ax.legend(fontsize=8.5, loc="center right")
    ax.grid(alpha=0.35, linestyle=":")

    # Panel 3: Relative D50 error (%) & KS distance across presets
    ax = axes[2]
    abs_err = df["d50_rel_err_pct"].abs()
    bars = ax.bar(x, abs_err, width=0.5, color="#3b82f6", alpha=0.75, label="|D50 Rel%| (same gate)")
    for bar, ret_p in zip(bars, df["pred_ret_pct"]):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%\n({ret_p:.0f}%)", ha="center", va="bottom", fontsize=7.5, color="#1e3a8a")
    ax.set_xticks(x)
    ax.set_xticklabels(presets, rotation=18, ha="right", fontsize=9)
    ax.set_ylabel("|D50 Rel%| (%)", fontsize=10, color="#1d4ed8")
    ax.set_ylim(0, max(float(abs_err.max()) * 1.25, 10.0))
    ax.grid(axis="y", alpha=0.35, linestyle=":")

    ax2 = ax.twinx()
    ax2.plot(x, df["ks_same_gate"], marker="D", color="#dc2626", linewidth=1.8, label="KS (same gate)")
    ax2.set_ylabel("KS Statistic", fontsize=10, color="#dc2626")
    ax2.set_ylim(0, max(float(df["ks_same_gate"].max()) * 1.35, 0.2))
    ax.set_title("Same-Gate PSD Error & Retention", fontsize=10.5)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")

    fig.suptitle(f"BAM TiO2 Complete-Particle Filter Study ({tag})", fontsize=12)
    fig.tight_layout()
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dst_path, bbox_inches="tight")
    plt.close(fig)


def _save_report(df: pd.DataFrame, n_images: int, unit: str, tag: str, dst_path: Path) -> None:
    """Write concise markdown summary of the filter study."""
    lines = [
        f"# BAM TiO2 Complete-Particle Filter Report (`{tag}`, {n_images} images)",
        "",
        f"Size unit: `{unit}` (`ECD`). Both GT (4-connected manual masks) and Pred undergo identical quality filtering for fair complete-particle PSD comparison; last two columns also compare filtered Pred against raw unfiltered GT.",
        "",
        "| Preset | Border | MinArea | MinSol | MinCirc | GT N (Ret%) | GT D50 | GT Span | Pred N (Ret%) | Pred D50 | Pred Span | D50 Rel% | KS | Norm KS | D50 vs Raw GT% |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| `{r['preset']}` | {r['exclude_border']} | {int(r['min_area_px'])} | {r['min_solidity']:.2f} | {r['min_circularity']:.2f} "
            f"| {int(r['gt_count'])} ({r['gt_ret_pct']:.1f}%) | {r['gt_d50']:.1f} | {r['gt_span']:.3f} "
            f"| {int(r['pred_count'])} ({r['pred_ret_pct']:.1f}%) | {r['pred_d50']:.1f} | {r['pred_span']:.3f} "
            f"| {r['d50_rel_err_pct']:+.1f}% | {r['ks_same_gate']:.4f} | {r['norm_ks_same_gate']:.4f} | {r['d50_vs_raw_gt_pct']:+.1f}% |"
        )

    r_all = df.loc[df["preset"] == "all"].iloc[0]
    r_mod = df.loc[df["preset"] == "moderate"].iloc[0]
    lines.extend([
        "",
        "## Key Findings",
        f"- **Unfiltered GT distortion**: Raw GT contains `{int(r_all['gt_count'])}` objects with `D50 = {r_all['gt_d50']:.1f} {unit}` (`Span = {r_all['gt_span']:.3f}`), dragged down by occluded fragments (`area < 50 px` accounts for `{int(r_all['gt_count']) - int(df.loc[df['preset'] == 'no_tiny'].iloc[0]['gt_count'])}` objects).",
        f"- **Moderate quality gate (`no_border + area>=50 + sol>=0.85 + circ>=0.65`)**:",
        f"  - GT `D50` shifts from `{r_all['gt_d50']:.1f}` → `{r_mod['gt_d50']:.1f} {unit}` (retaining `{r_mod['gt_ret_pct']:.1f}%` particles); Pred `D50` shifts from `{r_all['pred_d50']:.1f}` → `{r_mod['pred_d50']:.1f} {unit}` (retaining `{r_mod['pred_ret_pct']:.1f}%`).",
        f"  - Same-gate `D50 Rel%` drops from `{r_all['d50_rel_err_pct']:+.1f}%` to `{r_mod['d50_rel_err_pct']:+.1f}%`, and `KS` drops from `{r_all['ks_same_gate']:.4f}` to `{r_mod['ks_same_gate']:.4f}`.",
    ])
    dst_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate complete-particle quality filtering on BAM TiO2.")
    parser.add_argument("config", type=Path, help="Path to dataset config JSON.")
    parser.add_argument("--seg-method", default=None, help="Segmentation method (default: from config).")
    parser.add_argument("--sep-method", default=None, help="Separation method (default: from config).")
    parser.add_argument("--out", type=Path, default=None, help="Output directory (default: outputs/<name>/filter_study).")
    args = parser.parse_args()

    meta = load_dataset_config(args.config)
    used_seg = str(args.seg_method or (meta.get("segment") or {}).get("method", "otsu"))
    used_sep = str(args.sep_method or (meta.get("separate") or {}).get("method", "watershed_edt"))
    tag = f"{used_seg}__{used_sep}"
    ecd_col, unit = choose_ecd_column(meta.get("pixel_size_um"))

    out_dir = Path(args.out).resolve() if args.out is not None else stage_dir(meta["name"], "filter_study")
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_rows, gt_rows, n_images = _load_raw_rows(meta, tag, ecd_col)
    df, arrays = _evaluate_presets(pred_rows, gt_rows, ecd_col)
    df.to_csv(out_dir / "filter_comparison.csv", index=False, encoding="utf-8-sig")
    _save_comparison_chart(df, arrays, unit, tag, out_dir / "filter_psd_comparison.png")
    _save_report(df, n_images, unit, tag, out_dir / "filter_report.md")

    print(f"[{meta['name']}] filter study finished ({n_images} images, {tag}) -> {out_dir}")
    print(df[["preset", "gt_count", "gt_d50", "pred_count", "pred_d50", "d50_rel_err_pct", "ks_same_gate"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
