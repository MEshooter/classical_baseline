"""Dataset-agnostic complete-particle quality filtering study (mask GT, size_gt, or unlabeled)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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


def _save_chart(
    df: pd.DataFrame,
    arrays: dict[str, tuple[np.ndarray, np.ndarray | None]],
    gt_mode: str,
    dataset: str,
    tag: str,
    unit: str,
    dst_path: Path,
) -> None:
    """Plot 3-panel PSD and filter trajectory chart."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=150)
    presets = df["preset"].tolist()
    mid_preset = presets[len(presets) // 2] if len(presets) > 2 else presets[-1]
    first_preset = presets[0]

    # Panel 1: Cumulative PSD comparison
    ax = axes[0]
    if gt_mode == "mask":
        curves = [
            (f"GT ({first_preset})", arrays[first_preset][1], "#1f2937", "--"),
            (f"GT ({mid_preset})", arrays[mid_preset][1], "#059669", "-"),
            (f"Pred ({first_preset})", arrays[first_preset][0], "#ef4444", "--"),
            (f"Pred ({mid_preset})", arrays[mid_preset][0], "#2563eb", "-"),
        ]
    elif gt_mode == "size_gt":
        curves = [
            ("Size GT (amodal)", arrays[first_preset][1], "#059669", "--"),
            (f"Pred ({first_preset})", arrays[first_preset][0], "#ef4444", ":"),
            (f"Pred ({mid_preset})", arrays[mid_preset][0], "#2563eb", "-"),
        ]
    else:
        curves = [
            (f"Pred ({first_preset})", arrays[first_preset][0], "#ef4444", "--"),
            (f"Pred ({mid_preset})", arrays[mid_preset][0], "#2563eb", "-"),
        ]

    all_p = arrays[first_preset][0]
    xlim_hi = max(float(np.percentile(all_p, 98)) * 1.1, 10.0) if all_p.size else 100.0
    for label, vals, col, ls in curves:
        if vals is None or vals.size == 0:
            continue
        s = np.sort(vals)
        cdf = np.arange(1, s.size + 1) / s.size * 100.0
        ax.plot(s, cdf, color=col, linestyle=ls, linewidth=1.8, label=f"{label}: {float(np.median(vals)):.1f} {unit}")
    ax.axhline(50.0, color="#9ca3af", linestyle=":", linewidth=1.0)
    ax.set_xlim(0, xlim_hi)
    ax.set_xlabel(f"ECD ({unit})", fontsize=10)
    ax.set_ylabel("Cumulative (%)", fontsize=10)
    ax.set_title(f"Cumulative PSD ({first_preset} vs {mid_preset})", fontsize=10.5)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.35, linestyle=":")

    # Panel 2: D50 trajectory across presets
    ax = axes[1]
    x = np.arange(len(df))
    if gt_mode != "none":
        ax.plot(x, df["gt_d50"], marker="o", linewidth=2.0, color="#059669", label="GT D50")
        for xi, gv in zip(x, df["gt_d50"]):
            ax.annotate(f"{gv:.1f}", (xi, gv), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8, color="#065f46")
    ax.plot(x, df["pred_d50"], marker="s", linewidth=2.0, color="#2563eb", label="Pred D50")
    for xi, pv in zip(x, df["pred_d50"]):
        ax.annotate(f"{pv:.1f}", (xi, pv), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color="#1e40af")
    ax.set_xticks(x)
    ax.set_xticklabels(presets, rotation=18, ha="right", fontsize=9)
    ax.set_ylabel(f"D50 ({unit})", fontsize=10)
    lo = float(df[["gt_d50", "pred_d50"]].min().min()) * 0.85 if gt_mode != "none" else float(df["pred_d50"].min()) * 0.85
    hi = float(df[["gt_d50", "pred_d50"]].max().max()) * 1.12 if gt_mode != "none" else float(df["pred_d50"].max()) * 1.12
    ax.set_ylim(lo, hi)
    ax.set_title("D50 Shift Under Quality Gating", fontsize=10.5)
    ax.legend(fontsize=8.5, loc="best")
    ax.grid(alpha=0.35, linestyle=":")

    # Panel 3: Error + Retention (or Span + Retention if unlabeled)
    ax = axes[2]
    if gt_mode != "none":
        abs_err = df["d50_rel_err_pct"].abs()
        bars = ax.bar(x, abs_err, width=0.5, color="#3b82f6", alpha=0.75, label="|D50 Rel%|")
        for bar, ret_p in zip(bars, df["pred_ret_pct"]):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + max(float(abs_err.max()) * 0.02, 0.3), f"{h:.1f}%\n({ret_p:.0f}%)", ha="center", va="bottom", fontsize=7.5, color="#1e3a8a")
        ax.set_ylabel("|D50 Rel%| (%)", fontsize=10, color="#1d4ed8")
        ax.set_ylim(0, max(float(abs_err.max()) * 1.28, 5.0))
        ax2 = ax.twinx()
        ax2.plot(x, df["norm_ks"], marker="D", color="#dc2626", linewidth=1.8, label="Norm KS")
        ax2.set_ylabel("Norm KS Statistic", fontsize=10, color="#dc2626")
        ax2.set_ylim(0, max(float(df["norm_ks"].max()) * 1.35, 0.1))
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
        ax.set_title("PSD Error & Retention", fontsize=10.5)
    else:
        ax.bar(x, df["pred_ret_pct"], width=0.5, color="#3b82f6", alpha=0.75, label="Retention %")
        ax.set_ylabel("Retention (%)", fontsize=10, color="#1d4ed8")
        ax.set_ylim(0, 115)
        ax2 = ax.twinx()
        ax2.plot(x, df["pred_span"], marker="D", color="#dc2626", linewidth=1.8, label="Pred Span")
        ax2.set_ylabel("Span", fontsize=10, color="#dc2626")
        ax.set_title("Retention & Span Shift", fontsize=10.5)
    ax.set_xticks(x)
    ax.set_xticklabels(presets, rotation=18, ha="right", fontsize=9)
    ax.grid(axis="y", alpha=0.35, linestyle=":")

    fig.suptitle(f"{dataset} Complete-Particle Filter Study ({tag}, mode={gt_mode})", fontsize=12)
    fig.tight_layout()
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dst_path, bbox_inches="tight")
    plt.close(fig)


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
    _save_chart(df, arrays, data["gt_mode"], meta["name"], tag, unit, out_dir / "filter_psd_comparison.png")
    _save_report(df, data["gt_mode"], meta["name"], len(stems), unit, tag, out_dir / "filter_report.md")

    print(f"[{meta['name']}] filter study ({len(stems)} imgs, {tag}, gt={data['gt_mode']}) -> {out_dir}")
    cols = ["preset", "pred_count", "pred_ret_pct", "pred_d50", "pred_span"]
    if data["gt_mode"] != "none":
        cols = ["preset", "gt_count", "gt_d50", "pred_count", "pred_d50", "d50_rel_err_pct", "ks_stat", "norm_ks"]
    print(df[cols].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
