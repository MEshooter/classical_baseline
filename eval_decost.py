"""Mask-free 8-subset PSD evaluation on DeCost2017 synthetic powder SEM against 3D Amodal JSON GT."""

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

from pipeline.measure import compute_size_stats, filter_particles, measure_labels
from pipeline.preprocess import preprocess_array
from pipeline.segment_mask import segment_array
from pipeline.separate_instances import separate_mask
from utils.dataset import BASE_DIR, load_dataset_config
from utils.image_io import load_grayscale_uint8
from utils.viz import render_instance_overlay, save_grid

# Blender camera scale: z=10, lens=35mm, sensor_width=32mm, res=512px -> diam_px = 112.0 * size
BLENDER_RADIUS_TO_PX = 112.0

REGIMES: list[dict[str, Any]] = [
    {"regime": "raw", "exclude_border": False, "min_area_px": 0, "min_solidity": 0.0, "min_circularity": 0.0},
    {"regime": "complete", "exclude_border": True, "min_area_px": 12, "min_solidity": 0.88, "min_circularity": 0.75},
    {"regime": "strict", "exclude_border": True, "min_area_px": 15, "min_solidity": 0.90, "min_circularity": 0.80},
]


def _norm_ks(pred_arr: np.ndarray, gt_arr: np.ndarray) -> float | None:
    if pred_arr.size == 0 or gt_arr.size == 0:
        return None
    mp, mg = float(np.median(pred_arr)), float(np.median(gt_arr))
    if mp <= 0 or mg <= 0:
        return None
    return float(stats.ks_2samp(pred_arr / mp, gt_arr / mg).statistic)


def _process_subset(
    subset_dir: Path,
    cfg: dict[str, Any],
    seg_method: str,
    sep_method: str,
    limit: int,
    preview_path: Path,
) -> tuple[list[dict[str, Any]], np.ndarray, dict[str, Any]]:
    """Run segmentation pipeline in-memory on one DeCost subset and load paired 3D JSON diameters."""
    renders = sorted((subset_dir / "renders").glob("*.png"), key=lambda p: p.stem)
    if limit > 0:
        renders = renders[:limit]
    if not renders:
        raise FileNotFoundError(f"No render PNGs found in {subset_dir / 'renders'}")

    pre_cfg = cfg.get("preprocess") or {}
    seg_cfg = cfg.get("segment") or {}
    sep_cfg = cfg.get("separate") or {}
    polarity = str(cfg.get("foreground_polarity", "bright"))

    all_rows: list[dict[str, Any]] = []
    gt_diams: list[float] = []
    meta_info: dict[str, Any] = {}

    for idx, png_path in enumerate(renders):
        json_path = subset_dir / "particles" / f"{png_path.stem}.json"
        if not json_path.is_file():
            raise FileNotFoundError(f"Missing paired JSON GT: {json_path}")
        jdata = json.loads(json_path.read_text(encoding="utf-8"))
        if not meta_info:
            meta_info = {"distribution": jdata.get("distribution"), "loc": jdata.get("loc"), "shape": jdata.get("shape")}
        gt_diams.extend(BLENDER_RADIUS_TO_PX * float(p["size"]) for p in jdata["particles"])

        gray = load_grayscale_uint8(png_path)
        pre = preprocess_array(gray, pre_cfg, polarity=polarity)["final"]
        mask = segment_array(pre, method=seg_method, cfg=seg_cfg)["clean_mask"]
        labels = separate_mask(mask, method=sep_method, cfg=sep_cfg)["labels"]
        all_rows.extend(measure_labels(labels, png_path.stem, pixel_size_um=None, exclude_border=False))

        if idx == 0:
            overlay = render_instance_overlay(gray, labels)
            save_grid(
                [("Original", gray, "gray"), (f"Mask ({seg_method})", mask.astype(np.uint8) * 255, "gray"), (f"Instances ({int(labels.max())})", overlay, None)],
                preview_path,
                title=f"{subset_dir.name} | {png_path.name} ({seg_method}__{sep_method})",
            )

    return all_rows, np.asarray(gt_diams, dtype=np.float64), {**meta_info, "n_images": len(renders)}


def _per_image_repeatability(rows: list[dict[str, Any]]) -> tuple[float | None, float | None]:
    """Compute std and CV% of per-image median ECD across images in a subset."""
    by_img: dict[str, list[float]] = {}
    for r in rows:
        by_img.setdefault(str(r["image"]), []).append(float(r["ecd_px"]))
    d50s = [float(np.median(vals)) for vals in by_img.values() if vals]
    if len(d50s) < 2:
        return None, None
    arr = np.asarray(d50s, dtype=np.float64)
    mean, std = float(arr.mean()), float(arr.std(ddof=1))
    return std, (std / mean * 100.0 if mean > 0 else None)


def _evaluate_subset(
    subset_name: str,
    rows: list[dict[str, Any]],
    gt_arr: np.ndarray,
    info: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Evaluate raw, complete, and strict filtering regimes against 3D Amodal GT."""
    gt_st = compute_size_stats(gt_arr)
    records: list[dict[str, Any]] = []
    regime_arrays: dict[str, np.ndarray] = {}

    for reg in REGIMES:
        r_name = reg["regime"]
        kw = {k: reg[k] for k in ("exclude_border", "min_area_px", "min_solidity", "min_circularity")}
        kept = filter_particles(rows, **kw)
        p_arr = np.array([float(r["ecd_px"]) for r in kept], dtype=np.float64)
        regime_arrays[r_name] = p_arr
        p_st = compute_size_stats(p_arr)

        d50_err = ((p_st["d50"] - gt_st["d50"]) / gt_st["d50"] * 100.0) if (p_st["d50"] and gt_st["d50"]) else None
        span_err = (p_st["span"] - gt_st["span"]) if (p_st["span"] is not None and gt_st["span"] is not None) else None
        span_rel = (span_err / gt_st["span"] * 100.0) if (span_err is not None and gt_st["span"]) else None
        cv_err = (p_st["cv"] - gt_st["cv"]) if (p_st["cv"] is not None and gt_st["cv"] is not None) else None
        raw_ks = float(stats.ks_2samp(p_arr, gt_arr).statistic) if p_arr.size else None
        norm_ks = _norm_ks(p_arr, gt_arr)
        rep_std, rep_cv = _per_image_repeatability(kept)

        def _r(val: float | None, n: int = 3) -> float | None:
            return round(val, n) if val is not None else None

        records.append({
            "subset": subset_name,
            "subset_id": subset_name.split("-")[0],
            "distribution": info["distribution"],
            "n_images": info["n_images"],
            "regime": r_name,
            "gt_n": gt_st["count"],
            "gt_d10": _r(gt_st["d10"], 2),
            "gt_d50": _r(gt_st["d50"], 2),
            "gt_d90": _r(gt_st["d90"], 2),
            "gt_mean": _r(gt_st["mean"], 2),
            "gt_span": _r(gt_st["span"], 3),
            "gt_cv": _r(gt_st["cv"], 3),
            "pred_n": p_st["count"],
            "ret_pct": round(p_st["count"] / len(rows) * 100.0, 2) if rows else 0.0,
            "pred_d10": _r(p_st["d10"], 2),
            "pred_d50": _r(p_st["d50"], 2),
            "pred_d90": _r(p_st["d90"], 2),
            "pred_mean": _r(p_st["mean"], 2),
            "pred_span": _r(p_st["span"], 3),
            "pred_cv": _r(p_st["cv"], 3),
            "d50_rel_err_pct": _r(d50_err, 2),
            "span_err": _r(span_err, 3),
            "span_rel_err_pct": _r(span_rel, 2),
            "cv_err": _r(cv_err, 3),
            "raw_ks": _r(raw_ks, 4),
            "norm_ks": _r(norm_ks, 4),
            "rep_d50_std": _r(rep_std, 3),
            "rep_d50_cv_pct": _r(rep_cv, 2),
        })

    return records, regime_arrays


def _cross_subset_metrics(df: pd.DataFrame) -> dict[str, Any]:
    """Compute cross-subset Pearson r, R^2, Spearman rho, and mean error metrics per regime."""
    out: dict[str, Any] = {}
    for reg_name in [r["regime"] for r in REGIMES]:
        sub = df[df["regime"] == reg_name]
        corr: dict[str, Any] = {}
        for metric in ("d50", "mean", "span", "cv"):
            g, p = sub[f"gt_{metric}"].to_numpy(float), sub[f"pred_{metric}"].to_numpy(float)
            pr = float(stats.pearsonr(g, p).statistic)
            sr = float(stats.spearmanr(g, p).statistic)
            corr[metric] = {"pearson_r": round(pr, 4), "r2": round(pr * pr, 4), "spearman_rho": round(sr, 4)}
        out[reg_name] = {
            "correlations": corr,
            "mean_ret_pct": round(float(sub["ret_pct"].mean()), 2),
            "mean_abs_d50_rel_err_pct": round(float(sub["d50_rel_err_pct"].abs().mean()), 2),
            "mean_abs_span_err": round(float(sub["span_err"].abs().mean()), 4),
            "mean_raw_ks": round(float(sub["raw_ks"].mean()), 4),
            "mean_norm_ks": round(float(sub["norm_ks"].mean()), 4),
            "mean_rep_cv_pct": round(float(sub["rep_d50_cv_pct"].mean()), 2),
        }
    return out


def _sample_convergence(rows: list[dict[str, Any]], gt_d50: float) -> list[dict[str, Any]]:
    """Measure cumulative D50 convergence as number of images increases on subset a."""
    comp_kw = {k: REGIMES[1][k] for k in ("exclude_border", "min_area_px", "min_solidity", "min_circularity")}
    kept = filter_particles(rows, **comp_kw)
    img_order = sorted({str(r["image"]) for r in rows})
    by_img: dict[str, list[float]] = {k: [] for k in img_order}
    for r in kept:
        by_img[str(r["image"])].append(float(r["ecd_px"]))

    pts = [n for n in (1, 2, 5, 10, 20, 30, 50, 100, len(img_order)) if n <= len(img_order)]
    pts = sorted(set(pts))
    curve: list[dict[str, Any]] = []
    for n in pts:
        # Pool first n images and compute cumulative D50 + bootstrap std across 100 random n-image draws
        vals_first = [v for img in img_order[:n] for v in by_img[img]]
        rng = np.random.default_rng(42)
        boot_d50s = []
        for _ in range(100):
            chosen = rng.choice(img_order, size=n, replace=(n > len(img_order) // 2))
            sample = [v for img in chosen for v in by_img[img]]
            if sample:
                boot_d50s.append(float(np.median(sample)))
        curve.append({
            "n_images": n,
            "cum_d50": float(np.median(vals_first)) if vals_first else 0.0,
            "boot_mean_d50": float(np.mean(boot_d50s)) if boot_d50s else 0.0,
            "boot_std_d50": float(np.std(boot_d50s)) if boot_d50s else 0.0,
            "gt_d50": gt_d50,
        })
    return curve


def _save_charts(
    df: pd.DataFrame,
    cross: dict[str, Any],
    subset_arrays: dict[str, tuple[np.ndarray, dict[str, np.ndarray]]],
    conv: list[dict[str, Any]],
    dst_path: Path,
) -> None:
    """Plot 2x2 summary figure: D50 correlation, Span bars, normalized CDF, and convergence."""
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.6), dpi=150)
    raw_df = df[df["regime"] == "raw"]
    cmp_df = df[df["regime"] == "complete"]

    # 1. Cross-subset D50 correlation (top-left)
    ax = axes[0, 0]
    g_d50 = raw_df["gt_d50"].to_numpy(float)
    r_d50 = raw_df["pred_d50"].to_numpy(float)
    c_d50 = cmp_df["pred_d50"].to_numpy(float)
    lo, hi = min(g_d50.min(), r_d50.min(), c_d50.min()) * 0.92, max(g_d50.max(), r_d50.max(), c_d50.max()) * 1.06
    ax.plot([lo, hi], [lo, hi], "--", color="#6b7280", linewidth=1.2, label="1:1 (y = x)")
    ax.scatter(g_d50, r_d50, color="#ef4444", marker="o", s=55, label=f"Raw (R2={cross['raw']['correlations']['d50']['r2']:.3f})")
    ax.scatter(g_d50, c_d50, color="#2563eb", marker="s", s=55, label=f"Complete (R2={cross['complete']['correlations']['d50']['r2']:.3f})")
    for sid, gx, cy in zip(cmp_df["subset_id"], g_d50, c_d50):
        ax.annotate(sid, (gx, cy), textcoords="offset points", xytext=(5, 4), fontsize=8.5, color="#1e3a8a")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("3D Amodal GT D50 (nominal px)", fontsize=10)
    ax.set_ylabel("Predicted D50 (px)", fontsize=10)
    ax.set_title("Cross-Subset D50 Sensitivity (a–h)", fontsize=11)
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.35, linestyle=":")

    # 2. Cross-subset Span grouped bars (top-right)
    ax = axes[0, 1]
    x = np.arange(len(raw_df))
    w = 0.26
    ax.bar(x - w, raw_df["gt_span"], width=w, color="#10b981", label="3D Amodal GT")
    ax.bar(x, raw_df["pred_span"], width=w, color="#f87171", label=f"Raw (R2={cross['raw']['correlations']['span']['r2']:.3f})")
    ax.bar(x + w, cmp_df["pred_span"], width=w, color="#3b82f6", label=f"Complete (R2={cross['complete']['correlations']['span']['r2']:.3f})")
    ax.set_xticks(x)
    ax.set_xticklabels(raw_df["subset_id"].tolist(), fontsize=9.5)
    ax.set_ylabel("Span = (D90 - D10) / D50", fontsize=10)
    ax.set_title("Scale-Free PSD Width (Span) Across Subsets", fontsize=11)
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.35, linestyle=":")

    # 3. Normalized CDF for wide (a) vs narrow (c) subsets (bottom-left)
    ax = axes[1, 0]
    a_key = next(k for k in subset_arrays if k.startswith("a-"))
    c_key = next(k for k in subset_arrays if k.startswith("c-"))
    for key, label_prefix, c_gt, c_raw, c_cmp in [
        (a_key, "a (lognormal wide)", "#065f46", "#fca5a5", "#1d4ed8"),
        (c_key, "c (normal narrow)", "#111827", "#fdba74", "#7c3aed"),
    ]:
        gt_a, regs = subset_arrays[key]
        for tag, arr, col, ls in [
            ("GT", gt_a, c_gt, "--"),
            ("Raw", regs["raw"], c_raw, ":"),
            ("Complete", regs["complete"], c_cmp, "-"),
        ]:
            s = np.sort(arr / np.median(arr))
            cdf = np.arange(1, s.size + 1) / s.size * 100.0
            ax.plot(s, cdf, color=col, linestyle=ls, linewidth=1.7, label=f"{label_prefix} {tag}")
    ax.set_xlim(0.2, 2.5)
    ax.set_xlabel("Normalized Diameter (D / D50)", fontsize=10)
    ax.set_ylabel("Cumulative (%)", fontsize=10)
    ax.set_title("Normalized PSD Shape: Wide (a) vs Narrow (c)", fontsize=11)
    ax.legend(fontsize=7.8, loc="lower right")
    ax.grid(alpha=0.35, linestyle=":")

    # 4. Sample-size convergence on subset a (bottom-right)
    ax = axes[1, 1]
    ns = [c["n_images"] for c in conv]
    means = np.array([c["boot_mean_d50"] for c in conv])
    stds = np.array([c["boot_std_d50"] for c in conv])
    ax.plot(ns, [c["cum_d50"] for c in conv], marker="o", color="#2563eb", linewidth=1.8, label="Cumulative Complete D50")
    ax.fill_between(ns, means - stds, means + stds, color="#93c5fd", alpha=0.45, label="Bootstrap ±1 Std Band")
    ax.axhline(conv[0]["gt_d50"], color="#059669", linestyle="--", linewidth=1.4, label=f"3D Amodal GT D50 ({conv[0]['gt_d50']:.2f} px)")
    ax.set_xlabel("Number of Images Sampled (Subset a)", fontsize=10)
    ax.set_ylabel("D50 (px)", fontsize=10)
    ax.set_title("Sampling Convergence & Repeatability (Subset a)", fontsize=11)
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(alpha=0.35, linestyle=":")

    fig.suptitle("DeCost2017 Synthetic Powder Mask-Free PSD Evaluation (8 Subsets)", fontsize=13)
    fig.tight_layout()
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dst_path, bbox_inches="tight")
    plt.close(fig)


def _save_report(df: pd.DataFrame, cross: dict[str, Any], tag: str, limit: int, dst_path: Path) -> None:
    """Write markdown report comparing Raw vs Complete-Particle regimes on DeCost2017."""
    raw_df = df[df["regime"] == "raw"].set_index("subset")
    cmp_df = df[df["regime"] == "complete"].set_index("subset")

    lines = [
        f"# DeCost2017 Synthetic Powder PSD Report (`{tag}`, {limit if limit > 0 else 'all'} images/subset)",
        "",
        "Mask-free evaluation against 3D Amodal JSON ground truth (`diam_px = 112.0 * size`).",
        "",
        "## 1. Per-Subset Comparison (`raw` vs `complete` gate: `no_border + area>=12 + sol>=0.88 + circ>=0.75`)",
        "",
        "| Subset | GT N | GT D50 | GT Span | Raw D50 (Err%) | Raw Span | Raw NormKS | Comp Ret% | Comp D50 (Err%) | Comp Span | Comp NormKS | Comp RepCV% |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sub in raw_df.index:
        r, c = raw_df.loc[sub], cmp_df.loc[sub]
        lines.append(
            f"| `{sub}` | {int(r['gt_n'])} | {r['gt_d50']:.2f} | {r['gt_span']:.3f} "
            f"| {r['pred_d50']:.2f} ({r['d50_rel_err_pct']:+.1f}%) | {r['pred_span']:.3f} | {r['norm_ks']:.4f} "
            f"| {c['ret_pct']:.1f}% | {c['pred_d50']:.2f} ({c['d50_rel_err_pct']:+.1f}%) | {c['pred_span']:.3f} | {c['norm_ks']:.4f} | {c['rep_d50_cv_pct']:.2f}% |"
        )

    lines.extend([
        "",
        "## 2. Cross-Subset Sensitivity Summary (Across Subsets `a`–`h`)",
        "",
        "| Regime | Ret% | Mean |D50 Rel%| | Mean |Span Err| | Mean Raw KS | Mean Norm KS | Mean RepCV% | D50 R² (r / ρ) | Span R² (r / ρ) | CV R² (r / ρ) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for reg_name in [r["regime"] for r in REGIMES]:
        m = cross[reg_name]
        c_d, c_s, c_c = m["correlations"]["d50"], m["correlations"]["span"], m["correlations"]["cv"]
        lines.append(
            f"| `{reg_name}` | {m['mean_ret_pct']:.1f}% | {m['mean_abs_d50_rel_err_pct']:.2f}% | {m['mean_abs_span_err']:.4f} "
            f"| {m['mean_raw_ks']:.4f} | {m['mean_norm_ks']:.4f} | {m['mean_rep_cv_pct']:.2f}% "
            f"| {c_d['r2']:.3f} ({c_d['pearson_r']:.3f} / {c_d['spearman_rho']:.3f}) "
            f"| {c_s['r2']:.3f} ({c_s['pearson_r']:.3f} / {c_s['spearman_rho']:.3f}) "
            f"| {c_c['r2']:.3f} ({c_c['pearson_r']:.3f} / {c_c['spearman_rho']:.3f}) |"
        )
    dst_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Mask-free 8-subset PSD evaluation on DeCost2017.")
    parser.add_argument("--root", type=Path, default=BASE_DIR / "../dataset/02_Synthetic_Powder/DeCost2017_Synthetic_Powder_SEM", help="Path to DeCost2017 dataset root.")
    parser.add_argument("--config", type=Path, default=BASE_DIR / "configs/decost_synthetic_powder_a.json", help="Base pipeline config JSON.")
    parser.add_argument("--limit", type=int, default=50, help="Images per subset (0 = all 256).")
    parser.add_argument("--seg-method", default=None, help="Override segmentation method.")
    parser.add_argument("--sep-method", default=None, help="Override separation method.")
    parser.add_argument("--out", type=Path, default=BASE_DIR / "outputs/decost_synthetic_powder/psd_eval", help="Output directory.")
    args = parser.parse_args()

    cfg = load_dataset_config(args.config)
    seg_method = str(args.seg_method or (cfg.get("segment") or {}).get("method", "otsu"))
    sep_method = str(args.sep_method or (cfg.get("separate") or {}).get("method", "watershed_edt"))
    tag = f"{seg_method}__{sep_method}"

    root = args.root.resolve()
    subsets = sorted(p for p in root.iterdir() if p.is_dir() and (p / "renders").is_dir())
    if not subsets:
        raise FileNotFoundError(f"No DeCost subsets found under {root}")

    out_dir = args.out.resolve()
    prev_dir = out_dir / "previews"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_records: list[dict[str, Any]] = []
    subset_arrays: dict[str, tuple[np.ndarray, dict[str, np.ndarray]]] = {}
    conv_curve: list[dict[str, Any]] = []

    for idx, sub_dir in enumerate(subsets):
        print(f"[DeCost] ({idx + 1}/{len(subsets)}) processing {sub_dir.name}...")
        rows, gt_arr, info = _process_subset(
            sub_dir, cfg, seg_method, sep_method, args.limit, prev_dir / f"{sub_dir.name.split('-')[0]}_preview.png"
        )
        recs, reg_arrs = _evaluate_subset(sub_dir.name, rows, gt_arr, info)
        all_records.extend(recs)
        subset_arrays[sub_dir.name] = (gt_arr, reg_arrs)
        if idx == 0:
            conv_curve = _sample_convergence(rows, float(np.median(gt_arr)))

    df = pd.DataFrame(all_records)
    cross = _cross_subset_metrics(df)

    df.to_csv(out_dir / "decost_subset_summary.csv", index=False, encoding="utf-8-sig")
    (out_dir / "decost_cross_subset_metrics.json").write_text(json.dumps(cross, indent=2, ensure_ascii=False), encoding="utf-8")
    _save_charts(df, cross, subset_arrays, conv_curve, out_dir / "decost_psd_comparison.png")
    _save_report(df, cross, tag, args.limit, out_dir / "decost_report.md")

    print(f"\n[DeCost] finished {len(subsets)} subsets ({tag}) -> {out_dir}")
    for reg_name in ("raw", "complete", "strict"):
        m = cross[reg_name]
        print(
            f"  {reg_name:8s}: Ret={m['mean_ret_pct']:.1f}%, |D50 Rel%|={m['mean_abs_d50_rel_err_pct']:.2f}%, "
            f"NormKS={m['mean_norm_ks']:.4f}, D50 R2={m['correlations']['d50']['r2']:.3f}, "
            f"Span R2={m['correlations']['span']['r2']:.3f}, RepCV={m['mean_rep_cv_pct']:.2f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
