"""Dataset-agnostic complete-particle quality filtering study (mask GT, size_gt, or unlabeled)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from pipeline.evaluate import (
    _rel_err_pct,
    _resolve_gt_dir,
    compute_norm_ks,
    find_size_gt_file,
    load_gt_labels,
    load_size_gt_values,
)
from pipeline.measure import choose_ecd_column, compute_size_stats, filter_particles, measure_labels
from run import run_pipeline
from utils.dataset import build_stem_map, list_images, load_dataset_config, stage_dir
from utils.image_io import load_label_png
from utils.viz import THEME, annotate_pill, fmt_unit, new_figure, plot_accent_line, save_figure, style_axes, style_right_axes

DEFAULT_FILTER_PRESETS: list[dict[str, Any]] = [
    {"name": "all", "exclude_border": False, "min_area_px": 0, "min_solidity": 0.0, "min_circularity": 0.0},
    {"name": "no_border", "exclude_border": True, "min_area_px": 0, "min_solidity": 0.0, "min_circularity": 0.0},
    {"name": "no_tiny", "exclude_border": True, "min_area_px": 50, "min_solidity": 0.0, "min_circularity": 0.0},
    {"name": "moderate", "exclude_border": True, "min_area_px": 50, "min_solidity": 0.85, "min_circularity": 0.65},
    {"name": "strict", "exclude_border": True, "min_area_px": 50, "min_solidity": 0.90, "min_circularity": 0.75},
]


def _normalize_presets(raw_presets: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    presets = raw_presets if raw_presets else DEFAULT_FILTER_PRESETS
    out: list[dict[str, Any]] = []
    for item in presets:
        out.append({
            "name": str(item.get("name") or item.get("preset")),
            "exclude_border": bool(item.get("exclude_border", False)),
            "min_area_px": float(item.get("min_area_px", 0.0)),
            "min_solidity": float(item.get("min_solidity", 0.0)),
            "min_circularity": float(item.get("min_circularity", 0.0)),
        })
    return out


def _ensure_raw_particles(
    config_path: Path,
    meta: dict[str, Any],
    seg_method: str,
    sep_method: str,
    limit: int | None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Obtain unfiltered per-particle measurements and image stems (supports save_intermediate=false)."""
    name, tag = meta["name"], f"{seg_method}__{sep_method}"
    pixel_size_um = meta.get("pixel_size_um")
    meas_dir = stage_dir(name, "measurements", tag)
    csv_path, sum_path, per_img_path = meas_dir / "all_particles.csv", meas_dir / "summary.json", meas_dir / "per_image_summary.csv"

    use_cached = False
    if csv_path.is_file() and sum_path.is_file() and per_img_path.is_file():
        s = json.loads(sum_path.read_text(encoding="utf-8"))
        flt = s.get("filter") or {}
        unfiltered = flt.get("raw_count") == flt.get("kept_count")
        enough = limit is None or int(s.get("n_images", 0)) >= limit
        if unfiltered and enough:
            use_cached = True

    if use_cached:
        stems = pd.read_csv(per_img_path)["image"].astype(str).tolist()
        if limit is not None:
            stems = stems[:limit]
        df = pd.read_csv(csv_path)
        df = df[df["image"].astype(str).isin(set(stems))]
        return df.to_dict("records"), stems

    label_dir = stage_dir(name, "instances", tag, "labels")
    if label_dir.is_dir() and list_images(label_dir):
        files = list_images(label_dir)
        if limit is not None:
            files = files[:limit]
        rows: list[dict[str, Any]] = []
        for p in files:
            rows.extend(measure_labels(load_label_png(p), p.stem, pixel_size_um=pixel_size_um, exclude_border=False))
        return rows, [p.stem for p in files]

    # Trigger standard pipeline (works both when save_intermediate=true or false)
    unfiltered_meta = dict(meta)
    unfiltered_meta["measure"] = {"exclude_border": False, "min_area_px": 0, "min_solidity": 0.0, "min_circularity": 0.0}
    steps = ("roi", "preprocess", "segment", "separate", "measure") if meta.get("roi") is not None else (
        "preprocess", "segment", "separate", "measure"
    )
    run_pipeline(unfiltered_meta, steps=steps, seg_method=seg_method, sep_method=sep_method, preview=1, no_overlay=True, limit=limit)
    stems = pd.read_csv(per_img_path)["image"].astype(str).tolist()
    if limit is not None:
        stems = stems[:limit]
    df = pd.read_csv(csv_path)
    df = df[df["image"].astype(str).isin(set(stems))]
    return df.to_dict("records"), stems


def _load_measurements_and_gt(
    meta: dict[str, Any],
    pred_rows: list[dict[str, Any]],
    stems: list[str],
    ecd_col: str,
) -> dict[str, Any]:
    """Load optional GT (mask_dir -> mask rows; size_gt -> scalar array)."""
    pixel_size_um = meta.get("pixel_size_um")
    gt_dir = _resolve_gt_dir(meta, None)
    if gt_dir is not None:
        gt_map = build_stem_map(gt_dir)
        mask_suffix = str(meta.get("mask_suffix", ""))
        connectivity = meta.get("mask_connectivity")
        roi = meta.get("roi") if (meta.get("mask_apply_roi") and gt_dir != stage_dir(meta["name"], "roi", "masks")) else None
        gt_rows: list[dict[str, Any]] = []
        for stem in stems:
            gt_path = gt_map.get(f"{stem}{mask_suffix}") or gt_map.get(stem)
            if gt_path is None:
                raise FileNotFoundError(f"Matching GT mask not found for '{stem}' in '{gt_dir}'.")
            gt_lbl = load_gt_labels(gt_path, connectivity=connectivity, roi=roi)
            gt_rows.extend(measure_labels(gt_lbl, stem, pixel_size_um=pixel_size_um, exclude_border=False))
        return {"gt_mode": "mask", "pred_rows": pred_rows, "gt_rows": gt_rows, "gt_arr": None}

    if meta.get("size_gt") is not None:
        sgt_cfg = meta["size_gt"]
        gt_vals: list[float] = []
        for stem in stems:
            gt_vals.extend(load_size_gt_values(find_size_gt_file(stem, sgt_cfg), sgt_cfg).tolist())
        return {"gt_mode": "size_gt", "pred_rows": pred_rows, "gt_rows": None, "gt_arr": np.asarray(gt_vals, dtype=np.float64)}

    _ = ecd_col
    return {"gt_mode": "none", "pred_rows": pred_rows, "gt_rows": None, "gt_arr": None}


def _evaluate_presets(
    data: dict[str, Any],
    presets: list[dict[str, Any]],
    ecd_col: str,
) -> tuple[pd.DataFrame, dict[str, tuple[np.ndarray, np.ndarray | None]]]:
    gt_mode = data["gt_mode"]
    pred_rows = data["pred_rows"]
    gt_rows = data["gt_rows"]
    fixed_gt_arr = data["gt_arr"]
    raw_gt_arr = np.array([float(r[ecd_col]) for r in gt_rows], dtype=np.float64) if gt_rows is not None else fixed_gt_arr
    raw_gt_st = compute_size_stats(raw_gt_arr) if raw_gt_arr is not None else None

    records: list[dict[str, Any]] = []
    arrays: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}

    def _r(val: float | None, ndigits: int = 2) -> float | None:
        return round(val, ndigits) if val is not None else None

    for cfg in presets:
        pname = cfg["name"]
        kw = {k: cfg[k] for k in ("exclude_border", "min_area_px", "min_solidity", "min_circularity")}
        p_kept = filter_particles(pred_rows, **kw)
        p_arr = np.array([float(r[ecd_col]) for r in p_kept], dtype=np.float64)
        st_p = compute_size_stats(p_arr)

        if gt_mode == "mask" and gt_rows is not None:
            g_kept = filter_particles(gt_rows, **kw)
            g_arr = np.array([float(r[ecd_col]) for r in g_kept], dtype=np.float64)
            gt_total = len(gt_rows)
        elif gt_mode == "size_gt" and fixed_gt_arr is not None:
            g_arr = fixed_gt_arr
            gt_total = int(fixed_gt_arr.size)
        else:
            g_arr = None
            gt_total = 0

        arrays[pname] = (p_arr, g_arr)
        row: dict[str, Any] = {
            "preset": pname,
            "exclude_border": cfg["exclude_border"],
            "min_area_px": cfg["min_area_px"],
            "min_solidity": cfg["min_solidity"],
            "min_circularity": cfg["min_circularity"],
            "pred_count": st_p["count"],
            "pred_ret_pct": round(st_p["count"] / len(pred_rows) * 100.0, 2) if pred_rows else 0.0,
            "pred_mean": _r(st_p["mean"]),
            "pred_d10": _r(st_p["d10"]),
            "pred_d50": _r(st_p["d50"]),
            "pred_d90": _r(st_p["d90"]),
            "pred_span": _r(st_p["span"], 3),
            "pred_cv": _r(st_p["cv"], 3),
        }

        if g_arr is not None:
            st_g = compute_size_stats(g_arr)
            ks_val = float(stats.ks_2samp(p_arr, g_arr).statistic) if (p_arr.size and g_arr.size) else None
            nks_val = compute_norm_ks(p_arr, g_arr)
            row.update({
                "gt_count": st_g["count"],
                "gt_ret_pct": round(st_g["count"] / gt_total * 100.0, 2) if gt_total else 0.0,
                "gt_mean": _r(st_g["mean"]),
                "gt_d10": _r(st_g["d10"]),
                "gt_d50": _r(st_g["d50"]),
                "gt_d90": _r(st_g["d90"]),
                "gt_span": _r(st_g["span"], 3),
                "gt_cv": _r(st_g["cv"], 3),
                "d50_rel_err_pct": _r(_rel_err_pct(st_p["d50"], st_g["d50"])),
                "mean_rel_err_pct": _r(_rel_err_pct(st_p["mean"], st_g["mean"])),
                "ks_stat": _r(ks_val, 4),
                "norm_ks": _r(nks_val, 4),
            })
            if raw_gt_st is not None and raw_gt_arr is not None:
                row["d50_vs_raw_gt_pct"] = _r(_rel_err_pct(st_p["d50"], raw_gt_st["d50"]))
                row["ks_vs_raw_gt"] = _r(float(stats.ks_2samp(p_arr, raw_gt_arr).statistic) if p_arr.size else None, 4)

        records.append(row)

    return pd.DataFrame(records), arrays


def _save_charts(
    df: pd.DataFrame,
    arrays: dict[str, tuple[np.ndarray, np.ndarray | None]],
    gt_mode: str,
    dataset: str,
    tag: str,
    unit: str,
    out_dir: Path,
) -> list[Path]:
    """Save 3 standalone filter-study figures (1920x1320 @ 300 DPI)."""
    presets = df["preset"].tolist()
    mid_preset = presets[len(presets) // 2] if len(presets) > 2 else presets[-1]
    first_preset = presets[0]
    u = fmt_unit(unit)
    x = np.arange(len(df))

    # 1. Cumulative PSD
    fig, ax = new_figure()
    style_axes(ax, grid_axis="y")
    if gt_mode == "mask":
        curves = [
            (f"GT ({first_preset})", arrays[first_preset][1], THEME["gray_edge"], "--", 1.7),
            (f"GT ({mid_preset})", arrays[mid_preset][1], THEME["line_gray"], "-", 2.1),
            (f"Pred ({first_preset})", arrays[first_preset][0], THEME["orange_soft"], "--", 1.9),
            (f"Pred ({mid_preset})", arrays[mid_preset][0], THEME["orange_deep"], "-", 2.2),
        ]
    elif gt_mode == "size_gt":
        curves = [
            ("Size GT (amodal)", arrays[first_preset][1], THEME["line_gray"], "--", 2.0),
            (f"Pred ({first_preset})", arrays[first_preset][0], THEME["orange_soft"], ":", 2.0),
            (f"Pred ({mid_preset})", arrays[mid_preset][0], THEME["orange_deep"], "-", 2.2),
        ]
    else:
        curves = [
            (f"Pred ({first_preset})", arrays[first_preset][0], THEME["orange_soft"], "--", 1.9),
            (f"Pred ({mid_preset})", arrays[mid_preset][0], THEME["orange_deep"], "-", 2.2),
        ]
    all_p = arrays[first_preset][0]
    xlim_hi = max(float(np.percentile(all_p, 98)) * 1.1, 10.0) if all_p.size else 100.0
    for label, vals, col, ls, lw in curves:
        if vals is None or vals.size == 0:
            continue
        s = np.sort(vals)
        ax.plot(s, np.arange(1, s.size + 1) / s.size * 100.0, color=col, linestyle=ls, linewidth=lw, label=rf"{label}: $D_{{50}}={float(np.median(vals)):.1f}$ {u}")
    ax.axhline(50.0, color=THEME["divider"], linestyle=":", linewidth=1.1)
    ax.set_xlim(0, xlim_hi)
    ax.set_xlabel(f"Equivalent Circular Diameter ({u})", color=THEME["ink"])
    ax.set_ylabel("Cumulative Percentage (%)", color=THEME["ink"])
    ax.set_title(f"{dataset} | Cumulative PSD ({first_preset} vs {mid_preset})", color=THEME["ink"], pad=8)
    ax.legend(loc="lower right", frameon=False)
    p1 = save_figure(fig, out_dir / "filter_cdf.png")

    # 2. D50 trajectory across presets
    fig, ax = new_figure()
    style_axes(ax, grid_axis="y")
    if gt_mode != "none":
        plot_accent_line(ax, x, df["gt_d50"], label=r"GT $D_{50}$", color=THEME["line_gray"], marker="D")
        for xi, gv in zip(x, df["gt_d50"]):
            annotate_pill(ax, xi, gv, f"{gv:.1f}", xytext=(0, -14), fontsize=8.0, color=THEME["line_gray"])
    plot_accent_line(ax, x, df["pred_d50"], label=r"Pred $D_{50}$", color=THEME["orange_deep"], marker="o")
    for xi, pv in zip(x, df["pred_d50"]):
        annotate_pill(ax, xi, pv, f"{pv:.1f}", xytext=(0, 12), fontsize=8.0, color=THEME["orange_dark"])
    ax.set_xticks(x)
    ax.set_xticklabels(presets, rotation=16, ha="right", color=THEME["ink"])
    ax.set_ylabel(rf"$D_{{50}}$ ({u})", color=THEME["ink"])
    lo = float(df[["gt_d50", "pred_d50"]].min().min()) * 0.84 if gt_mode != "none" else float(df["pred_d50"].min()) * 0.84
    hi = float(df[["gt_d50", "pred_d50"]].max().max()) * 1.15 if gt_mode != "none" else float(df["pred_d50"].max()) * 1.15
    ax.set_ylim(lo, hi)
    ax.set_title(rf"{dataset} | $D_{{50}}$ Shift Under Quality Gating", color=THEME["ink"], pad=8)
    ax.legend(loc="center right", frameon=False)
    p2 = save_figure(fig, out_dir / "filter_d50_shift.png")

    # 3. Error + Retention
    fig, ax = new_figure()
    style_axes(ax, dual_right=True, grid_axis="y")
    ax2 = ax.twinx()
    style_right_axes(ax2)
    ramp = [THEME["orange_pale"], THEME["orange_soft"], THEME["orange_mid"], THEME["orange_deep"], THEME["orange_deep"]]
    bar_colors = [ramp[min(i, len(ramp) - 1)] for i in range(len(df))]

    if gt_mode != "none":
        abs_err = df["d50_rel_err_pct"].abs()
        best_idx = int(np.argmin(abs_err.to_numpy(dtype=np.float64)))
        bars = ax.bar(x, abs_err, width=0.52, color=bar_colors, edgecolor="white", linewidth=0.8, label=r"$|\Delta D_{50}|$ (%)")
        bars[best_idx].set_hatch("////")
        bars[best_idx].set_edgecolor("white")
        for idx, (bar, ret_p) in enumerate(zip(bars, df["pred_ret_pct"])):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + max(float(abs_err.max()) * 0.025, 0.4),
                f"{h:.1f}%\n({ret_p:.0f}%)",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold" if idx == best_idx else "normal",
                color=THEME["ink"],
            )
        ax.set_ylabel(r"$|\Delta D_{50}|$ (%)", color=THEME["ink"])
        ax.set_ylim(0, max(float(abs_err.max()) * 1.34, 5.0))
        plot_accent_line(ax2, x, df["norm_ks"], label="Norm KS", color=THEME["line_gray"], marker="D")
        for xi, nv in zip(x, df["norm_ks"]):
            annotate_pill(ax2, xi, nv, f"{nv:.3f}", xytext=(0, -14), fontsize=7.8, color=THEME["line_gray"])
        ax2.set_ylabel("Norm KS Statistic", color=THEME["ink"])
        ax2.set_ylim(0, max(float(df["norm_ks"].max()) * 1.54, 0.1))
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=False)
        ax.set_title(f"{dataset} | PSD Error & Retention ({tag})", color=THEME["ink"], pad=8)
    else:
        ax.bar(x, df["pred_ret_pct"], width=0.52, color=bar_colors, edgecolor="white", linewidth=0.8, label="Retention (%)")
        ax.set_ylabel("Retention (%)", color=THEME["ink"])
        ax.set_ylim(0, 120)
        plot_accent_line(ax2, x, df["pred_span"], label="Pred Span", color=THEME["line_gray"], marker="D")
        ax2.set_ylabel(r"$\mathrm{Span}$", color=THEME["ink"])
        ax.set_title(f"{dataset} | Retention & Span ({tag})", color=THEME["ink"], pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(presets, rotation=16, ha="right", color=THEME["ink"])
    p3 = save_figure(fig, out_dir / "filter_error_retention.png")
    return [p1, p2, p3]


def _save_report(
    df: pd.DataFrame,
    gt_mode: str,
    dataset: str,
    n_images: int,
    unit: str,
    tag: str,
    dst_path: Path,
) -> None:
    """Write concise markdown report for the filter study."""
    lines = [
        f"# {dataset} Complete-Particle Filter Report (`{tag}`, {n_images} images, gt_mode=`{gt_mode}`)",
        "",
        f"Size unit: `{unit}` (`ECD`).",
        "",
    ]
    if gt_mode != "none":
        lines.extend([
            "| Preset | Border | MinArea | MinSol | MinCirc | GT N (Ret%) | GT D50 | GT Span | Pred N (Ret%) | Pred D50 | Pred Span | D50 Rel% | KS | Norm KS |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for _, r in df.iterrows():
            lines.append(
                f"| `{r['preset']}` | {r['exclude_border']} | {int(r['min_area_px'])} | {r['min_solidity']:.2f} | {r['min_circularity']:.2f} "
                f"| {int(r['gt_count'])} ({r['gt_ret_pct']:.1f}%) | {r['gt_d50']:.2f} | {r['gt_span']:.3f} "
                f"| {int(r['pred_count'])} ({r['pred_ret_pct']:.1f}%) | {r['pred_d50']:.2f} | {r['pred_span']:.3f} "
                f"| {r['d50_rel_err_pct']:+.1f}% | {r['ks_stat']:.4f} | {r['norm_ks']:.4f} |"
            )
    else:
        lines.extend([
            "| Preset | Border | MinArea | MinSol | MinCirc | Pred N (Ret%) | Pred D10 | Pred D50 | Pred D90 | Pred Span |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for _, r in df.iterrows():
            lines.append(
                f"| `{r['preset']}` | {r['exclude_border']} | {int(r['min_area_px'])} | {r['min_solidity']:.2f} | {r['min_circularity']:.2f} "
                f"| {int(r['pred_count'])} ({r['pred_ret_pct']:.1f}%) | {r['pred_d10']:.2f} | {r['pred_d50']:.2f} | {r['pred_d90']:.2f} | {r['pred_span']:.3f} |"
            )
    dst_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Dataset-agnostic complete-particle quality filtering study.")
    parser.add_argument("config", type=Path, help="Path to dataset config JSON.")
    parser.add_argument("--seg-method", default=None, help="Segmentation method (default: from config).")
    parser.add_argument("--sep-method", default=None, help="Separation method (default: from config).")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate at most N images.")
    parser.add_argument("--out", type=Path, default=None, help="Output directory (default: outputs/<name>/filter_study/<seg>__<sep>).")
    args = parser.parse_args()

    meta = load_dataset_config(args.config)
    seg_method = str(args.seg_method or (meta.get("segment") or {}).get("method", "otsu"))
    sep_method = str(args.sep_method or (meta.get("separate") or {}).get("method", "watershed_edt"))
    tag = f"{seg_method}__{sep_method}"
    ecd_col, unit = choose_ecd_column(meta.get("pixel_size_um"))
    presets = _normalize_presets(meta.get("filter_presets"))

    pred_rows, stems = _ensure_raw_particles(args.config, meta, seg_method, sep_method, args.limit)
    data = _load_measurements_and_gt(meta, pred_rows, stems, ecd_col)
    df, arrays = _evaluate_presets(data, presets, ecd_col)

    out_dir = Path(args.out).resolve() if args.out is not None else stage_dir(meta["name"], "filter_study", tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "filter_comparison.csv", index=False, encoding="utf-8-sig")
    _save_charts(df, arrays, data["gt_mode"], meta["name"], tag, unit, out_dir)
    _save_report(df, data["gt_mode"], meta["name"], len(stems), unit, tag, out_dir / "filter_report.md")

    print(f"[{meta['name']}] filter study ({len(stems)} imgs, {tag}, gt={data['gt_mode']}) -> {out_dir}")
    cols = ["preset", "pred_count", "pred_ret_pct", "pred_d50", "pred_span"]
    if data["gt_mode"] != "none":
        cols = ["preset", "gt_count", "gt_d50", "pred_count", "pred_d50", "d50_rel_err_pct", "ks_stat", "norm_ks"]
    print(df[cols].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
