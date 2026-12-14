"""Dataset-agnostic batch pipeline runner & multi-subset evaluation across a suite JSON config."""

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
from utils.dataset import build_stem_map, list_images, load_suite_config, stage_dir
from utils.viz import THEME, plot_accent_line, style_axes


def _normalize_regimes(raw: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if not raw:
        return [{"name": "raw", "exclude_border": False, "min_area_px": 0, "min_solidity": 0.0, "min_circularity": 0.0}]
    return [
        {
            "name": str(r.get("name") or r.get("regime")),
            "exclude_border": bool(r.get("exclude_border", False)),
            "min_area_px": float(r.get("min_area_px", 0.0)),
            "min_solidity": float(r.get("min_solidity", 0.0)),
            "min_circularity": float(r.get("min_circularity", 0.0)),
        }
        for r in raw
    ]


def _ensure_subset_evaluated(
    sub_meta: dict[str, Any],
    seg_method: str,
    sep_method: str,
    *,
    force: bool,
    preview: int | None,
    limit: int | None,
) -> tuple[pd.DataFrame, dict[str, Any], list[str]]:
    """Run standard pipeline if needed (honoring config output/evaluate options), returning results."""
    name, tag = sub_meta["name"], f"{seg_method}__{sep_method}"
    eval_path = stage_dir(name, "eval", tag) / "eval_summary.json"
    part_path = stage_dir(name, "measurements", tag) / "all_particles.csv"

    reuse = False
    if not force and eval_path.is_file() and part_path.is_file():
        existing = json.loads(eval_path.read_text(encoding="utf-8"))
        if limit is None or existing.get("n_images") == limit:
            reuse = True

    if not reuse:
        steps = ("roi", "preprocess", "segment", "separate", "measure", "evaluate") if sub_meta.get("roi") is not None else (
            "preprocess", "segment", "separate", "measure", "evaluate"
        )
        run_pipeline(sub_meta, steps=steps, seg_method=seg_method, sep_method=sep_method, preview=preview, limit=limit)

    part_df = pd.read_csv(part_path)
    summary = json.loads(eval_path.read_text(encoding="utf-8"))
    per_img = pd.read_csv(stage_dir(name, "eval", tag) / "per_image_eval.csv")
    stems = per_img["image"].astype(str).tolist()
    return part_df, summary, stems


def _load_subset_gt_sizes(sub_meta: dict[str, Any], stems: list[str], ecd_col: str) -> np.ndarray:
    """Load pooled GT particle sizes for a subset via size_gt or mask_dir."""
    if sub_meta.get("size_gt") is not None:
        sgt = sub_meta["size_gt"]
        vals: list[float] = []
        for stem in stems:
            vals.extend(load_size_gt_values(find_size_gt_file(stem, sgt), sgt).tolist())
        return np.asarray(vals, dtype=np.float64)

    gt_dir = _resolve_gt_dir(sub_meta, None)
    if gt_dir is not None:
        gt_map = build_stem_map(gt_dir)
        suffix = str(sub_meta.get("mask_suffix", ""))
        conn = sub_meta.get("mask_connectivity")
        roi = sub_meta.get("roi") if (sub_meta.get("mask_apply_roi") and gt_dir != stage_dir(sub_meta["name"], "roi", "masks")) else None
        px_um = sub_meta.get("pixel_size_um")
        gt_rows: list[dict[str, Any]] = []
        for stem in stems:
            gt_path = gt_map.get(f"{stem}{suffix}") or gt_map.get(stem)
            if gt_path is None:
                raise FileNotFoundError(f"Matching GT mask not found for '{stem}' in '{gt_dir}'.")
            gt_rows.extend(measure_labels(load_gt_labels(gt_path, connectivity=conn, roi=roi), stem, px_um, exclude_border=False))
        return np.array([float(r[ecd_col]) for r in gt_rows], dtype=np.float64)

    return np.empty(0, dtype=np.float64)


def _repeatability_cv(rows: list[dict[str, Any]], ecd_col: str) -> float | None:
    by_img: dict[str, list[float]] = {}
    for r in rows:
        by_img.setdefault(str(r["image"]), []).append(float(r[ecd_col]))
    d50s = [float(np.median(v)) for v in by_img.values() if v]
    if len(d50s) < 2:
        return None
    arr = np.asarray(d50s, dtype=np.float64)
    mean = float(arr.mean())
    return float(arr.std(ddof=1) / mean * 100.0) if mean > 0 else None


def _evaluate_subset_regimes(
    subset_label: str,
    part_df: pd.DataFrame,
    gt_arr: np.ndarray,
    n_images: int,
    ecd_col: str,
    regimes: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    raw_rows = part_df.to_dict("records")
    gt_st = compute_size_stats(gt_arr)
    records: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {}

    def _r(val: float | None, n: int = 3) -> float | None:
        return round(val, n) if val is not None else None

    for reg in regimes:
        r_name = reg["name"]
        kw = {k: reg[k] for k in ("exclude_border", "min_area_px", "min_solidity", "min_circularity")}
        kept = filter_particles(raw_rows, **kw)
        p_arr = np.array([float(r[ecd_col]) for r in kept], dtype=np.float64)
        arrays[r_name] = p_arr
        p_st = compute_size_stats(p_arr)

        span_err = (p_st["span"] - gt_st["span"]) if (p_st["span"] is not None and gt_st["span"] is not None) else None
        cv_err = (p_st["cv"] - gt_st["cv"]) if (p_st["cv"] is not None and gt_st["cv"] is not None) else None
        raw_ks = float(stats.ks_2samp(p_arr, gt_arr).statistic) if (p_arr.size and gt_arr.size) else None
        norm_ks = compute_norm_ks(p_arr, gt_arr)
        rep_cv = _repeatability_cv(kept, ecd_col)

        records.append({
            "subset": subset_label,
            "short_id": subset_label.split("-")[0],
            "n_images": n_images,
            "regime": r_name,
            "gt_n": gt_st["count"],
            "gt_d10": _r(gt_st["d10"], 2),
            "gt_d50": _r(gt_st["d50"], 2),
            "gt_d90": _r(gt_st["d90"], 2),
            "gt_mean": _r(gt_st["mean"], 2),
            "gt_span": _r(gt_st["span"], 3),
            "gt_cv": _r(gt_st["cv"], 3),
            "pred_n": p_st["count"],
            "ret_pct": round(p_st["count"] / len(raw_rows) * 100.0, 2) if raw_rows else 0.0,
            "pred_d10": _r(p_st["d10"], 2),
            "pred_d50": _r(p_st["d50"], 2),
            "pred_d90": _r(p_st["d90"], 2),
            "pred_mean": _r(p_st["mean"], 2),
            "pred_span": _r(p_st["span"], 3),
            "pred_cv": _r(p_st["cv"], 3),
            "d50_rel_err_pct": _r(_rel_err_pct(p_st["d50"], gt_st["d50"]), 2),
            "span_err": _r(span_err, 3),
            "cv_err": _r(cv_err, 3),
            "raw_ks": _r(raw_ks, 4),
            "norm_ks": _r(norm_ks, 4),
            "rep_d50_cv_pct": _r(rep_cv, 2),
        })
    return records, arrays


def _cross_subset_metrics(df: pd.DataFrame, regimes: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for reg in regimes:
        r_name = reg["name"]
        sub = df[df["regime"] == r_name]
        corr: dict[str, Any] = {}
        if len(sub) >= 3:
            for m in ("d50", "mean", "span", "cv"):
                g, p = sub[f"gt_{m}"].to_numpy(float), sub[f"pred_{m}"].to_numpy(float)
                if np.std(g) > 0 and np.std(p) > 0:
                    pr = float(stats.pearsonr(g, p).statistic)
                    sr = float(stats.spearmanr(g, p).statistic)
                    corr[m] = {"pearson_r": round(pr, 4), "r2": round(pr * pr, 4), "spearman_rho": round(sr, 4)}
        out[r_name] = {
            "correlations": corr,
            "mean_ret_pct": round(float(sub["ret_pct"].mean()), 2),
            "mean_abs_d50_rel_err_pct": round(float(sub["d50_rel_err_pct"].dropna().abs().mean()), 2) if sub["d50_rel_err_pct"].notna().any() else None,
            "mean_abs_span_err": round(float(sub["span_err"].dropna().abs().mean()), 4) if sub["span_err"].notna().any() else None,
            "mean_raw_ks": round(float(sub["raw_ks"].dropna().mean()), 4) if sub["raw_ks"].notna().any() else None,
            "mean_norm_ks": round(float(sub["norm_ks"].dropna().mean()), 4) if sub["norm_ks"].notna().any() else None,
            "mean_rep_cv_pct": round(float(sub["rep_d50_cv_pct"].dropna().mean()), 2) if sub["rep_d50_cv_pct"].notna().any() else None,
        }
    return out


def _sample_convergence(
    part_df: pd.DataFrame, stems: list[str], ecd_col: str, regime: dict[str, Any], gt_d50: float | None
) -> list[dict[str, Any]]:
    kw = {k: regime[k] for k in ("exclude_border", "min_area_px", "min_solidity", "min_circularity")}
    kept = filter_particles(part_df.to_dict("records"), **kw)
    by_img: dict[str, list[float]] = {s: [] for s in stems}
    for r in kept:
        by_img.setdefault(str(r["image"]), []).append(float(r[ecd_col]))

    pts = sorted({n for n in (1, 2, 5, 10, 20, 30, 50, len(stems)) if 1 <= n <= len(stems)})
    rng = np.random.default_rng(42)
    curve: list[dict[str, Any]] = []
    for n in pts:
        vals = [v for s in stems[:n] for v in by_img.get(s, [])]
        boots = []
        for _ in range(100):
            chosen = rng.choice(stems, size=n, replace=(n > len(stems) // 2))
            smp = [v for s in chosen for v in by_img.get(str(s), [])]
            if smp:
                boots.append(float(np.median(smp)))
        curve.append({
            "n_images": n,
            "cum_d50": float(np.median(vals)) if vals else 0.0,
            "boot_mean": float(np.mean(boots)) if boots else 0.0,
            "boot_std": float(np.std(boots)) if boots else 0.0,
            "gt_d50": gt_d50,
        })
    return curve


def _save_chart(
    df: pd.DataFrame,
    cross: dict[str, Any],
    regimes: list[dict[str, Any]],
    subset_arrays: dict[str, tuple[np.ndarray, dict[str, np.ndarray]]],
    conv: list[dict[str, Any]],
    unit: str,
    suite_name: str,
    dst_path: Path,
) -> None:
    """Plot 2x2 suite summary figure in warm orange DeepSeek style."""
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.8), dpi=150)
    fig.patch.set_facecolor("white")
    primary = regimes[1]["name"] if len(regimes) > 1 else regimes[0]["name"]
    raw_name = regimes[0]["name"]
    raw_df = df[df["regime"] == raw_name]
    pri_df = df[df["regime"] == primary]

    # 1. Cross-subset D50 correlation
    ax = axes[0, 0]
    style_axes(ax, grid_axis="both")
    g_d50 = raw_df["gt_d50"].to_numpy(float)
    r_d50 = raw_df["pred_d50"].to_numpy(float)
    p_d50 = pri_df["pred_d50"].to_numpy(float)
    lo = min(g_d50.min(), r_d50.min(), p_d50.min()) * 0.92
    hi = max(g_d50.max(), r_d50.max(), p_d50.max()) * 1.06
    ax.plot([lo, hi], [lo, hi], "--", color=THEME["ink_muted"], linewidth=1.3, label="1:1 (y = x)")
    r2_r = cross[raw_name]["correlations"].get("d50", {}).get("r2")
    r2_p = cross[primary]["correlations"].get("d50", {}).get("r2")
    ax.scatter(
        g_d50, r_d50, color=THEME["orange_soft"], edgecolor=THEME["orange_deep"],
        linewidth=0.9, marker="o", s=64, label=f"{raw_name} (R2={r2_r:.3f})" if r2_r else raw_name, zorder=3,
    )
    if primary != raw_name:
        ax.scatter(
            g_d50, p_d50, color=THEME["orange_deep"], edgecolor="white",
            linewidth=1.0, marker="s", s=72, label=f"{primary} (R2={r2_p:.3f})" if r2_p else primary, zorder=4,
        )
    offsets = [(7, -4), (-11, 5), (7, -6), (7, 4)]
    for i, (sid, gx, py) in enumerate(zip(pri_df["short_id"], g_d50, p_d50)):
        ox, oy = offsets[i % len(offsets)]
        ax.annotate(sid, (gx, py), textcoords="offset points", xytext=(ox, oy), fontsize=8.5, fontweight="bold", color=THEME["ink"])
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(f"GT D50 ({unit})", fontsize=10, color=THEME["ink"])
    ax.set_ylabel(f"Pred D50 ({unit})", fontsize=10, color=THEME["ink"])
    ax.set_title("Cross-Subset D50 Sensitivity", fontsize=11, color=THEME["ink"])
    ax.legend(fontsize=8.5, loc="upper left", frameon=False)

    # 2. Cross-subset Span grouped bars (DeepSeek hatched accent style)
    ax = axes[0, 1]
    style_axes(ax, grid_axis="y")
    x = np.arange(len(raw_df))
    w = 0.26 if primary != raw_name else 0.36
    ax.bar(x - w, raw_df["gt_span"], width=w, color=THEME["gray_bar"], edgecolor=THEME["gray_edge"], linewidth=0.6, label="GT")
    ax.bar(x, raw_df["pred_span"], width=w, color=THEME["orange_soft"], edgecolor="white", linewidth=0.6, label=raw_name)
    if primary != raw_name:
        ax.bar(x + w, pri_df["pred_span"], width=w, color=THEME["orange_deep"], hatch="////", edgecolor="white", linewidth=0.7, label=primary)
    ax.set_xticks(x)
    ax.set_xticklabels(raw_df["short_id"].tolist(), fontsize=9.5, color=THEME["ink"])
    ax.set_ylabel("Span = (D90 - D10) / D50", fontsize=10, color=THEME["ink"])
    ax.set_title("Scale-Free PSD Width (Span) Across Subsets", fontsize=11, color=THEME["ink"], pad=24)
    ax.legend(fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False)

    # 3. Normalized CDF for narrowest vs widest GT subset
    ax = axes[1, 0]
    style_axes(ax, grid_axis="both")
    ordered = raw_df.sort_values("gt_span")["subset"].tolist()
    pick = [ordered[0], ordered[-1]] if len(ordered) >= 2 else ordered
    palettes = [
        (THEME["line_gray"], THEME["orange_soft"], THEME["orange_deep"]),
        (THEME["gray_edge"], THEME["orange_pale"], THEME["orange_dark"]),
    ]
    for sub_name, (c_gt, c_raw, c_pri) in zip(pick, palettes):
        gt_a, regs = subset_arrays[sub_name]
        short = sub_name.split("-")[0]
        for label, arr, col, ls, lw in [
            ("GT", gt_a, c_gt, "--", 1.9),
            (raw_name, regs[raw_name], c_raw, ":", 1.8),
            (primary, regs[primary], c_pri, "-", 2.1),
        ]:
            if label == raw_name and primary == raw_name:
                continue
            if arr.size == 0:
                continue
            s = np.sort(arr / np.median(arr))
            ax.plot(s, np.arange(1, s.size + 1) / s.size * 100.0, color=col, linestyle=ls, linewidth=lw, label=f"{short} {label}")
    ax.set_xlim(0.2, 2.5)
    ax.set_xlabel("Normalized Diameter (D / D50)", fontsize=10, color=THEME["ink"])
    ax.set_ylabel("Cumulative (%)", fontsize=10, color=THEME["ink"])
    ax.set_title("Normalized PSD Shape (Narrowest vs Widest Subset)", fontsize=11, color=THEME["ink"])
    ax.legend(fontsize=8.0, loc="lower right", frameon=False)

    # 4. Sample-size convergence on first subset
    ax = axes[1, 1]
    style_axes(ax, grid_axis="y")
    ns = [c["n_images"] for c in conv]
    means = np.array([c["boot_mean"] for c in conv])
    stds = np.array([c["boot_std"] for c in conv])
    ax.fill_between(ns, means - stds, means + stds, color=THEME["orange_pale"], alpha=0.75, label="Bootstrap ±1 Std")
    plot_accent_line(ax, ns, [c["cum_d50"] for c in conv], label=f"Cumulative {primary} D50", color=THEME["orange_deep"], marker="o")
    if conv and conv[0]["gt_d50"] is not None:
        ax.axhline(conv[0]["gt_d50"], color=THEME["line_gray"], linestyle="--", linewidth=1.5, label=f"GT D50 ({conv[0]['gt_d50']:.2f} {unit})")
    ax.set_xlabel("Number of Images Sampled (First Subset)", fontsize=10, color=THEME["ink"])
    ax.set_ylabel(f"D50 ({unit})", fontsize=10, color=THEME["ink"])
    ax.set_title("Sampling Convergence & Repeatability", fontsize=11, color=THEME["ink"])
    ax.legend(fontsize=8.5, loc="best", frameon=False)

    fig.suptitle(f"{suite_name} Multi-Subset Batch Evaluation ({len(raw_df)} subsets)", fontsize=13, color=THEME["ink"])
    fig.tight_layout()
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dst_path, bbox_inches="tight")
    plt.close(fig)


def _save_report(
    df: pd.DataFrame,
    cross: dict[str, Any],
    regimes: list[dict[str, Any]],
    suite_name: str,
    tag: str,
    unit: str,
    dst_path: Path,
) -> None:
    raw_name = regimes[0]["name"]
    pri_name = regimes[1]["name"] if len(regimes) > 1 else raw_name
    raw_df = df[df["regime"] == raw_name].set_index("subset")
    pri_df = df[df["regime"] == pri_name].set_index("subset")

    lines = [
        f"# {suite_name} Batch Evaluation Report (`{tag}`, unit=`{unit}`)",
        "",
        f"## 1. Per-Subset Summary (`{raw_name}` vs `{pri_name}`)",
        "",
        f"| Subset | N imgs | GT D50 | GT Span | {raw_name} D50 (Err%) | {raw_name} Span | {raw_name} NormKS | {pri_name} Ret% | {pri_name} D50 (Err%) | {pri_name} Span | {pri_name} NormKS | {pri_name} RepCV% |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sub in raw_df.index:
        r, p = raw_df.loc[sub], pri_df.loc[sub]
        lines.append(
            f"| `{sub}` | {int(r['n_images'])} | {r['gt_d50']:.2f} | {r['gt_span']:.3f} "
            f"| {r['pred_d50']:.2f} ({r['d50_rel_err_pct']:+.1f}%) | {r['pred_span']:.3f} | {r['norm_ks']:.4f} "
            f"| {p['ret_pct']:.1f}% | {p['pred_d50']:.2f} ({p['d50_rel_err_pct']:+.1f}%) | {p['pred_span']:.3f} | {p['norm_ks']:.4f} | {p['rep_d50_cv_pct']:.2f}% |"
        )

    lines.extend([
        "",
        "## 2. Cross-Subset Sensitivity & Aggregate Error",
        "",
        "| Regime | Ret% | Mean |D50 Rel%| | Mean |Span Err| | Mean Raw KS | Mean Norm KS | Mean RepCV% | D50 R² (r / ρ) | Span R² (r / ρ) | CV R² (r / ρ) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for reg in regimes:
        m = cross[reg["name"]]
        cd, cs, cc = m["correlations"].get("d50"), m["correlations"].get("span"), m["correlations"].get("cv")
        f_corr = lambda c: f"{c['r2']:.3f} ({c['pearson_r']:.3f} / {c['spearman_rho']:.3f})" if c else "—"
        lines.append(
            f"| `{reg['name']}` | {m['mean_ret_pct']:.1f}% | {m['mean_abs_d50_rel_err_pct']:.2f}% | {m['mean_abs_span_err']:.4f} "
            f"| {m['mean_raw_ks']:.4f} | {m['mean_norm_ks']:.4f} | {m['mean_rep_cv_pct']:.2f}% "
            f"| {f_corr(cd)} | {f_corr(cs)} | {f_corr(cc)} |"
        )
    dst_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Dataset-agnostic multi-subset batch pipeline and PSD evaluation.")
    parser.add_argument("suite", type=Path, help="Path to suite config JSON.")
    parser.add_argument("--seg-method", default=None, help="Override segmentation method.")
    parser.add_argument("--sep-method", default=None, help="Override separation method.")
    parser.add_argument("--limit", type=int, default=None, help="Limit images per subset.")
    parser.add_argument("--preview", type=int, default=None, help="Override preview count per subset.")
    parser.add_argument("--force", action="store_true", help="Re-run subsets even if cached eval outputs exist.")
    args = parser.parse_args()

    suite_meta, subsets = load_suite_config(args.suite)
    suite_name = suite_meta["name"]
    regimes = _normalize_regimes(suite_meta.get("filter_regimes"))

    sample_cfg = subsets[0]
    seg_method = str(args.seg_method or (sample_cfg.get("segment") or {}).get("method", "otsu"))
    sep_method = str(args.sep_method or (sample_cfg.get("separate") or {}).get("method", "watershed_edt"))
    tag = f"{seg_method}__{sep_method}"
    ecd_col, unit = choose_ecd_column(sample_cfg.get("pixel_size_um"))

    all_records: list[dict[str, Any]] = []
    subset_arrays: dict[str, tuple[np.ndarray, dict[str, np.ndarray]]] = {}
    conv_curve: list[dict[str, Any]] = []

    for idx, sub_meta in enumerate(subsets):
        label = str(sub_meta.get("subset_label") or sub_meta["name"])
        print(f"\n[{suite_name}] ({idx + 1}/{len(subsets)}) subset={label}")
        part_df, summary, stems = _ensure_subset_evaluated(
            sub_meta, seg_method, sep_method, force=args.force, preview=args.preview, limit=args.limit
        )
        gt_arr = _load_subset_gt_sizes(sub_meta, stems, ecd_col)
        recs, reg_arrs = _evaluate_subset_regimes(label, part_df, gt_arr, summary["n_images"], ecd_col, regimes)
        all_records.extend(recs)
        subset_arrays[label] = (gt_arr, reg_arrs)
        if idx == 0:
            pri_reg = regimes[1] if len(regimes) > 1 else regimes[0]
            conv_curve = _sample_convergence(part_df, stems, ecd_col, pri_reg, float(np.median(gt_arr)) if gt_arr.size else None)

    df = pd.DataFrame(all_records)
    cross = _cross_subset_metrics(df, regimes)

    out_dir = stage_dir(suite_name, "batch_eval", tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "batch_summary.csv", index=False, encoding="utf-8-sig")
    (out_dir / "cross_subset_metrics.json").write_text(json.dumps(cross, indent=2, ensure_ascii=False), encoding="utf-8")
    _save_chart(df, cross, regimes, subset_arrays, conv_curve, unit, suite_name, out_dir / "batch_comparison.png")
    _save_report(df, cross, regimes, suite_name, tag, unit, out_dir / "batch_report.md")

    print(f"\n[{suite_name}] batch evaluation complete ({len(subsets)} subsets, {tag}) -> {out_dir}")
    for reg in regimes:
        m = cross[reg["name"]]
        r2_d = m["correlations"].get("d50", {}).get("r2")
        r2_s = m["correlations"].get("span", {}).get("r2")
        print(
            f"  {reg['name']:10s}: Ret={m['mean_ret_pct']:.1f}%, |D50 Rel%|={m['mean_abs_d50_rel_err_pct']}%, "
            f"NormKS={m['mean_norm_ks']}, RepCV={m['mean_rep_cv_pct']}%, D50 R2={r2_d}, Span R2={r2_s}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
