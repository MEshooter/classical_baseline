"""Configurable quantitative evaluation across pixel, instance, and PSD metrics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats
from skimage import measure

from pipeline.measure import choose_ecd_column, compute_size_stats, filter_particles, measure_labels
from utils.dataset import build_stem_map, list_images, load_dataset_config, require_images, stage_dir, validate_roi
from utils.image_io import load_label_png, load_matching_gray
from utils.viz import save_eval_overlay, save_psd_comparison


def load_gt_labels(
    path: str | Path,
    connectivity: int | None = 4,
    roi: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Load ground-truth mask and parse into uint16 instance labels (supports 4/8-conn or pre-labeled)."""
    with Image.open(path) as img:
        if roi is not None:
            x1, y1, x2, y2 = roi
            if img.size[0] > (x2 - x1) or img.size[1] > (y2 - y1):
                img = img.crop(validate_roi(roi, img.size[0], img.size[1]))
        arr = np.asarray(img)
    if arr.ndim == 3:
        arr = arr[..., 0]
    if connectivity is None:
        return arr.astype(np.uint16)
    if connectivity in (4, 8):
        return measure.label(arr > 0, connectivity=1 if connectivity == 4 else 2).astype(np.uint16)
    raise ValueError(f"Unsupported mask_connectivity '{connectivity}'; expected 4, 8, or null.")


def eval_pixel_metrics(pred_fg: np.ndarray, gt_fg: np.ndarray) -> dict[str, float]:
    """Compute pixel-level IoU, Dice, precision, and recall."""
    tp = int(np.logical_and(pred_fg, gt_fg).sum())
    fp = int(np.logical_and(pred_fg, ~gt_fg).sum())
    fn = int(np.logical_and(~pred_fg, gt_fg).sum())
    union = tp + fp + fn
    return {
        "pixel_iou": (tp / union) if union else 1.0,
        "pixel_dice": (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 1.0,
        "pixel_precision": (tp / (tp + fp)) if (tp + fp) else (1.0 if not fn else 0.0),
        "pixel_recall": (tp / (tp + fn)) if (tp + fn) else (1.0 if not fp else 0.0),
    }


def _compute_overlap_ious(
    pred_lbl: np.ndarray, gt_lbl: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (gt_ids, pred_ids, ious) for all overlapping non-background label pairs."""
    n_pred = int(pred_lbl.max())
    gt_flat, pr_flat = gt_lbl.ravel(), pred_lbl.ravel()
    valid = (gt_flat > 0) & (pr_flat > 0)
    if not valid.any():
        empty_i = np.empty(0, dtype=np.int64)
        return empty_i, empty_i, np.empty(0, dtype=np.float64)

    gt_areas, pr_areas = np.bincount(gt_flat), np.bincount(pr_flat)
    stride = n_pred + 1
    pairs = gt_flat[valid].astype(np.int64) * stride + pr_flat[valid].astype(np.int64)
    uniq, inters = np.unique(pairs, return_counts=True)
    g_ids, p_ids = uniq // stride, uniq % stride
    ious = inters / (gt_areas[g_ids] + pr_areas[p_ids] - inters)
    return g_ids, p_ids, ious


def eval_instance_metrics(
    pred_lbl: np.ndarray, gt_lbl: np.ndarray, iou_thresh: float = 0.5
) -> dict[str, Any]:
    """Compute greedy 1-to-1 matched instance metrics and return matched ID pairs."""
    n_gt, n_pred = int(gt_lbl.max()), int(pred_lbl.max())
    matches: list[tuple[int, int, float]] = []
    matched_g: set[int] = set()
    matched_p: set[int] = set()
    if n_gt > 0 and n_pred > 0:
        g_ids, p_ids, ious = _compute_overlap_ious(pred_lbl, gt_lbl)
        cand = np.flatnonzero(ious >= iou_thresh)
        for idx in cand[np.argsort(-ious[cand])]:
            g, p = int(g_ids[idx]), int(p_ids[idx])
            if g not in matched_g and p not in matched_p:
                matched_g.add(g)
                matched_p.add(p)
                matches.append((p, g, float(ious[idx])))

    tp = len(matches)
    prec = (tp / n_pred) if n_pred else (1.0 if n_gt == 0 else 0.0)
    rec = (tp / n_gt) if n_gt else (1.0 if n_pred == 0 else 0.0)
    return {
        "gt_count": n_gt,
        "pred_count": n_pred,
        "count_err": n_pred - n_gt,
        "tp": tp,
        "fp": n_pred - tp,
        "fn": n_gt - tp,
        "inst_precision": prec,
        "inst_recall": rec,
        "inst_f1": (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0,
        "mean_matched_iou": float(np.mean([m[2] for m in matches])) if matches else 0.0,
        "matches": matches,
        "matched_pred_ids": matched_p,
        "matched_gt_ids": matched_g,
    }


def _rel_err_pct(pred_val: float | None, gt_val: float | None) -> float | None:
    if pred_val is None or gt_val is None or gt_val == 0:
        return None
    return float((pred_val - gt_val) / gt_val * 100.0)


def compute_norm_ks(pred_arr: np.ndarray, gt_arr: np.ndarray) -> float | None:
    """Compute median-normalized two-sample KS statistic (scale-free shape distance)."""
    if pred_arr.size == 0 or gt_arr.size == 0:
        return None
    mp, mg = float(np.median(pred_arr)), float(np.median(gt_arr))
    if mp <= 0 or mg <= 0:
        return None
    return float(stats.ks_2samp(pred_arr / mp, gt_arr / mg).statistic)


def find_size_gt_file(stem: str, sgt_cfg: dict[str, Any]) -> Path:
    """Locate paired JSON or CSV size ground-truth file for an image stem."""
    gt_dir = Path(sgt_cfg["dir"])
    ext = ".csv" if sgt_cfg.get("format") == "csv_column" else ".json"
    suffix = str(sgt_cfg.get("suffix", ""))
    for candidate in (gt_dir / f"{stem}{suffix}{ext}", gt_dir / f"{stem}{ext}"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Matching size_gt file not found for '{stem}' in '{gt_dir}'.")


def load_size_gt_values(path: Path, sgt_cfg: dict[str, Any]) -> np.ndarray:
    """Load scalar particle sizes from a paired JSON list or CSV column and apply scale."""
    fmt = str(sgt_cfg.get("format", "json_list"))
    size_key = str(sgt_cfg.get("size_key", "size"))
    scale = float(sgt_cfg.get("scale", 1.0))

    if fmt == "json_list":
        data = json.loads(path.read_text(encoding="utf-8"))
        list_key = sgt_cfg.get("list_key")
        items = data[list_key] if (isinstance(data, dict) and list_key) else data
        vals = [float(it[size_key] if isinstance(it, dict) else it) * scale for it in items]
        return np.asarray(vals, dtype=np.float64)

    if fmt == "csv_column":
        df = pd.read_csv(path)
        if size_key not in df.columns:
            raise KeyError(f"Column '{size_key}' not found in {path}.")
        return df[size_key].dropna().to_numpy(dtype=np.float64) * scale

    raise ValueError(f"Unsupported size_gt format '{fmt}'; expected 'json_list' or 'csv_column'.")


def _build_match_rows(
    image_name: str,
    n_pred: int,
    n_gt: int,
    inst_m: dict[str, Any],
    pred_ecd: dict[int, float],
    gt_ecd: dict[int, float],
    unit: str,
) -> list[dict[str, Any]]:
    p_col, g_col = f"pred_ecd_{unit}", f"gt_ecd_{unit}"
    rows: list[dict[str, Any]] = []
    for p_id, g_id, iou in inst_m["matches"]:
        rows.append({"image": image_name, "status": "TP", "pred_id": p_id, "gt_id": g_id, "iou": round(iou, 4), p_col: pred_ecd.get(p_id), g_col: gt_ecd.get(g_id)})
    for p_id in range(1, n_pred + 1):
        if p_id not in inst_m["matched_pred_ids"]:
            rows.append({"image": image_name, "status": "FP", "pred_id": p_id, "gt_id": None, "iou": None, p_col: pred_ecd.get(p_id), g_col: None})
    for g_id in range(1, n_gt + 1):
        if g_id not in inst_m["matched_gt_ids"]:
            rows.append({"image": image_name, "status": "FN", "pred_id": None, "gt_id": g_id, "iou": None, p_col: None, g_col: gt_ecd.get(g_id)})
    return rows


def _resolve_gt_dir(meta: dict[str, Any], explicit_gt: str | Path | None) -> Path | None:
    if explicit_gt is not None:
        return Path(explicit_gt).resolve()
    roi_masks = stage_dir(meta["name"], "roi", "masks")
    if meta.get("roi") is not None and meta.get("mask_apply_roi") and roi_masks.is_dir():
        return roi_masks
    return meta.get("mask_dir")


def _r(val: float | None, ndigits: int = 2) -> float | None:
    return round(val, ndigits) if val is not None else None


def run_evaluate(
    config_path: str | Path | dict[str, Any],
    seg_method: str | None = None,
    sep_method: str | None = None,
    input_dir: str | Path | None = None,
    gt_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    iou_thresh: float | None = None,
    save_visuals: bool | None = None,
    limit: int | None = None,
    precomputed_labels: dict[str, np.ndarray] | None = None,
    precomputed_grays: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Evaluate predictions using composable pixel, instance, and PSD config options."""
    meta = load_dataset_config(config_path)
    name = meta["name"]
    used_seg = str(seg_method or (meta.get("segment") or {}).get("method", "otsu"))
    used_sep = str(sep_method or (meta.get("separate") or {}).get("method", "watershed_edt"))
    tag = f"{used_seg}__{used_sep}"

    eval_cfg, out_cfg = meta["evaluate"], meta["output"]
    resolved_gt = _resolve_gt_dir(meta, gt_dir)
    sgt_cfg = meta.get("size_gt")

    do_pixel = bool(eval_cfg["pixel_metrics"]) and (resolved_gt is not None)
    do_instance = bool(eval_cfg["instance_metrics"]) and (resolved_gt is not None)
    do_psd = bool(eval_cfg["psd_metrics"]) and (sgt_cfg is not None or resolved_gt is not None)

    if not (do_pixel or do_instance or do_psd):
        print(f"[{name}] 未启用任何可用评估项或缺少对应真值，跳过评估。")
        return {"dataset": name, "skipped": True}

    use_iou = float(eval_cfg["iou_thresh"]) if iou_thresh is None else float(iou_thresh)
    use_visuals = bool(out_cfg["save_eval_visual"]) if save_visuals is None else bool(save_visuals)
    use_matches = bool(out_cfg["save_eval_matches"])

    if precomputed_labels is not None:
        stems = sorted(precomputed_labels.keys())[:limit] if limit is not None else sorted(precomputed_labels.keys())
        items: list[tuple[str, np.ndarray]] = [(s, precomputed_labels[s]) for s in stems]
    else:
        pred_dir = Path(input_dir).resolve() if input_dir is not None else stage_dir(name, "instances", tag, "labels")
        pred_files = require_images(pred_dir, hint=f"Run 'python run.py configs/{name}.json --steps separate' first or pass --input.")
        if limit is not None:
            pred_files = pred_files[:limit]
        items = [(p.stem, load_label_png(p)) for p in pred_files]

    need_gt_mask = do_pixel or do_instance or (do_psd and sgt_cfg is None)
    gt_map = build_stem_map(resolved_gt) if (need_gt_mask and resolved_gt is not None) else {}
    mask_suffix, connectivity = str(meta.get("mask_suffix", "")), meta.get("mask_connectivity")
    roi = meta.get("roi") if (meta.get("mask_apply_roi") and resolved_gt != stage_dir(name, "roi", "masks")) else None

    orig_map = build_stem_map(stage_dir(name, "roi", "images") if meta.get("roi") is not None else meta["images_dir"])
    pre_map = build_stem_map(stage_dir(name, "preprocessed", "images"))
    pixel_size_um = meta.get("pixel_size_um")
    measure_cfg = meta.get("measure") or {}
    filter_kw = {
        "exclude_border": bool(measure_cfg.get("exclude_border", False)),
        "min_area_px": float(measure_cfg.get("min_area_px", 0.0)),
        "min_solidity": float(measure_cfg.get("min_solidity", 0.0)),
        "min_circularity": float(measure_cfg.get("min_circularity", 0.0)),
    }
    ecd_col, unit = choose_ecd_column(pixel_size_um)

    out_root = Path(out_dir).resolve() if out_dir is not None else stage_dir(name, "eval", tag)
    out_root.mkdir(parents=True, exist_ok=True)
    matches_dir, visuals_dir = out_root / "matches", out_root / "visuals"
    if do_instance and use_matches:
        matches_dir.mkdir(parents=True, exist_ok=True)

    rows, pred_ecds, gt_ecds, per_img_d50 = [], [], [], []
    raw_pred_total, visuals_saved = 0, 0
    match_cols = ["image", "status", "pred_id", "gt_id", "iou", f"pred_ecd_{unit}", f"gt_ecd_{unit}"]

    for stem, pred_lbl in items:
        row: dict[str, Any] = {"image": stem}
        gt_lbl: np.ndarray | None = None
        if need_gt_mask and resolved_gt is not None:
            gt_path = gt_map.get(f"{stem}{mask_suffix}") or gt_map.get(stem)
            if gt_path is None:
                raise FileNotFoundError(f"Matching GT mask not found for '{stem}' in '{resolved_gt}'.")
            gt_lbl = load_gt_labels(gt_path, connectivity=connectivity, roi=roi)
            if pred_lbl.shape != gt_lbl.shape:
                raise ValueError(f"Shape mismatch for {stem}: pred={pred_lbl.shape} vs gt={gt_lbl.shape}")

        if do_pixel and gt_lbl is not None:
            px_m = eval_pixel_metrics(pred_lbl > 0, gt_lbl > 0)
            row.update({k: round(v, 4) for k, v in px_m.items()})

        inst_m: dict[str, Any] | None = None
        if do_instance and gt_lbl is not None:
            inst_m = eval_instance_metrics(pred_lbl, gt_lbl, iou_thresh=use_iou)
            scalar_inst = {k: v for k, v in inst_m.items() if k not in ("matches", "matched_pred_ids", "matched_gt_ids")}
            row.update({k: (round(v, 4) if isinstance(v, float) else v) for k, v in scalar_inst.items()})

        pred_ecd_map: dict[int, float] = {}
        gt_ecd_map: dict[int, float] = {}
        if do_psd or (do_instance and use_matches):
            raw_p = measure_labels(pred_lbl, stem, pixel_size_um, exclude_border=False)
            raw_pred_total += len(raw_p)
            p_rows = filter_particles(raw_p, **filter_kw)
            pred_ecd_map = {int(r["particle_id"]): float(r[ecd_col]) for r in p_rows}
            if gt_lbl is not None and (sgt_cfg is None or (do_instance and use_matches)):
                g_rows = filter_particles(measure_labels(gt_lbl, stem, pixel_size_um, exclude_border=False), **filter_kw)
                gt_ecd_map = {int(r["particle_id"]): float(r[ecd_col]) for r in g_rows}

        if do_psd:
            p_vals = np.array(list(pred_ecd_map.values()), dtype=np.float64)
            if sgt_cfg is not None:
                g_vals = load_size_gt_values(find_size_gt_file(stem, sgt_cfg), sgt_cfg)
            else:
                g_vals = np.array(list(gt_ecd_map.values()), dtype=np.float64)

            st_p, st_g = compute_size_stats(p_vals), compute_size_stats(g_vals)
            ks_stat = float(stats.ks_2samp(p_vals, g_vals).statistic) if (p_vals.size and g_vals.size) else None
            nks_stat = compute_norm_ks(p_vals, g_vals)
            if st_p["d50"] is not None:
                per_img_d50.append(float(st_p["d50"]))
            pred_ecds.extend(p_vals.tolist())
            gt_ecds.extend(g_vals.tolist())
            if not do_instance:
                row["gt_count"] = st_g["count"]
                row["pred_count"] = st_p["count"]
            row.update({
                f"gt_d10_{unit}": _r(st_g["d10"]), f"gt_d50_{unit}": _r(st_g["d50"]), f"gt_d90_{unit}": _r(st_g["d90"]),
                f"pred_d10_{unit}": _r(st_p["d10"]), f"pred_d50_{unit}": _r(st_p["d50"]), f"pred_d90_{unit}": _r(st_p["d90"]),
                "d50_rel_err_pct": _r(_rel_err_pct(st_p["d50"], st_g["d50"])),
                "ks_stat": _r(ks_stat, 4), "norm_ks_stat": _r(nks_stat, 4),
            })

        if do_instance and inst_m is not None and gt_lbl is not None:
            if use_matches:
                m_rows = _build_match_rows(stem, inst_m["pred_count"], inst_m["gt_count"], inst_m, pred_ecd_map, gt_ecd_map, unit)
                pd.DataFrame(m_rows, columns=match_cols).to_csv(matches_dir / f"{stem}_matches.csv", index=False, encoding="utf-8-sig")
            if use_visuals:
                gray = precomputed_grays.get(stem) if precomputed_grays is not None else None
                if gray is None or gray.shape != pred_lbl.shape:
                    gray = load_matching_gray(stem, pred_lbl.shape, orig_map, pre_map)
                iou_txt = f"IoU={row['pixel_iou']:.3f} " if do_pixel else ""
                txt = f"{stem} | {iou_txt}F1={row['inst_f1']:.3f} | TP(G)={row['tp']} FP(R)={row['fp']} FN(Y)={row['fn']}"
                save_eval_overlay(gray, pred_lbl, gt_lbl, inst_m["matched_pred_ids"], inst_m["matched_gt_ids"], txt, visuals_dir / f"{stem}_eval.png")
                visuals_saved += 1

        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(out_root / "per_image_eval.csv", index=False, encoding="utf-8-sig")

    summary: dict[str, Any] = {
        "dataset": name,
        "tag": tag,
        "n_images": len(df),
        "size_unit": unit,
        "enabled_metrics": {"pixel": do_pixel, "instance": do_instance, "psd": do_psd},
        "visuals_saved": visuals_saved,
    }

    if do_pixel:
        summary.update({
            "pixel_iou_mean": float(df["pixel_iou"].mean()),
            "pixel_dice_mean": float(df["pixel_dice"].mean()),
            "pixel_precision_mean": float(df["pixel_precision"].mean()),
            "pixel_recall_mean": float(df["pixel_recall"].mean()),
        })

    if do_instance:
        total_gt, total_pred = int(df["gt_count"].sum()), int(df["pred_count"].sum())
        total_tp, total_fp, total_fn = int(df["tp"].sum()), int(df["fp"].sum()), int(df["fn"].sum())
        micro_p = total_tp / total_pred if total_pred else 0.0
        micro_r = total_tp / total_gt if total_gt else 0.0
        micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) else 0.0
        nonzero_gt = df[df["gt_count"] > 0]
        count_mape = float((nonzero_gt["count_err"].abs() / nonzero_gt["gt_count"]).mean() * 100.0) if not nonzero_gt.empty else 0.0
        summary.update({
            "iou_thresh": use_iou,
            "mask_connectivity": connectivity,
            "gt_total_count": total_gt,
            "pred_total_count": total_pred,
            "count_mae": float(df["count_err"].abs().mean()),
            "count_mape_pct": count_mape,
            "inst_tp": total_tp, "inst_fp": total_fp, "inst_fn": total_fn,
            "inst_precision_macro": float(df["inst_precision"].mean()),
            "inst_recall_macro": float(df["inst_recall"].mean()),
            "inst_f1_macro": float(df["inst_f1"].mean()),
            "inst_precision_micro": micro_p, "inst_recall_micro": micro_r, "inst_f1_micro": micro_f1,
        })

    if do_psd:
        pred_arr, gt_arr = np.asarray(pred_ecds, dtype=np.float64), np.asarray(gt_ecds, dtype=np.float64)
        st_pred, st_gt = compute_size_stats(pred_arr), compute_size_stats(gt_arr)
        ks_res = stats.ks_2samp(pred_arr, gt_arr) if (pred_arr.size and gt_arr.size) else None
        norm_ks = compute_norm_ks(pred_arr, gt_arr)
        rep_std = float(np.std(per_img_d50, ddof=1)) if len(per_img_d50) > 1 else None
        rep_mean = float(np.mean(per_img_d50)) if len(per_img_d50) > 1 else None
        rep_cv = (rep_std / rep_mean * 100.0) if (rep_std is not None and rep_mean and rep_mean > 0) else None
        span_err = (st_pred["span"] - st_gt["span"]) if (st_pred["span"] is not None and st_gt["span"] is not None) else None
        cv_err = (st_pred["cv"] - st_gt["cv"]) if (st_pred["cv"] is not None and st_gt["cv"] is not None) else None

        if not do_instance:
            summary.update({
                "gt_total_count": st_gt["count"],
                "pred_raw_count": raw_pred_total,
                "pred_total_count": st_pred["count"],
                "retention_rate": round(st_pred["count"] / raw_pred_total, 4) if raw_pred_total > 0 else 0.0,
            })
        summary.update({
            "gt_psd": st_gt, "pred_psd": st_pred,
            "d10_rel_err_pct": _rel_err_pct(st_pred["d10"], st_gt["d10"]),
            "d50_rel_err_pct": _rel_err_pct(st_pred["d50"], st_gt["d50"]),
            "d90_rel_err_pct": _rel_err_pct(st_pred["d90"], st_gt["d90"]),
            "mean_rel_err_pct": _rel_err_pct(st_pred["mean"], st_gt["mean"]),
            "span_err": span_err, "cv_err": cv_err,
            "ks_statistic": float(ks_res.statistic) if ks_res is not None else None,
            "ks_pvalue": float(ks_res.pvalue) if ks_res is not None else None,
            "norm_ks_statistic": norm_ks,
            "rep_d50_std": rep_std, "rep_d50_cv_pct": rep_cv,
        })
        save_psd_comparison(pred_arr, gt_arr, st_pred, st_gt, summary["ks_statistic"], unit, out_root / "psd_comparison.png", title=f"{name} | {tag} Evaluation (n_imgs={len(df)})")

    (out_root / "eval_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    parts = [f"[{name}] eval ({tag}, {len(df)} imgs, visuals={visuals_saved}) -> {out_root}"]
    if do_pixel:
        parts.append(f"  Pixel IoU={summary['pixel_iou_mean']:.4f}, Dice={summary['pixel_dice_mean']:.4f}")
    if do_instance:
        parts.append(
            f"  Count GT={summary['gt_total_count']} vs Pred={summary['pred_total_count']} (MAE={summary['count_mae']:.1f}, MAPE={summary['count_mape_pct']:.1f}%) | "
            f"Inst@{use_iou:.2f} Macro P={summary['inst_precision_macro']:.3f} R={summary['inst_recall_macro']:.3f} F1={summary['inst_f1_macro']:.3f}"
        )
    if do_psd:
        parts.append(
            f"  PSD D50 GT={summary['gt_psd']['d50']:.2f} vs Pred={summary['pred_psd']['d50']:.2f} {unit} ({summary['d50_rel_err_pct']:+.1f}%) | "
            f"Span GT={summary['gt_psd']['span']:.3f} vs Pred={summary['pred_psd']['span']:.3f} | NormKS={summary['norm_ks_statistic']:.4f}"
        )
    print("\n".join(parts))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Configurable quantitative evaluation (pixel / instance / PSD).")
    parser.add_argument("config", type=Path, help="Path to dataset config JSON.")
    parser.add_argument("--seg-method", default=None, help="Binary mask method name.")
    parser.add_argument("--sep-method", default=None, help="Instance separation method name.")
    parser.add_argument("--input", type=Path, default=None, help="Override uint16 label directory.")
    parser.add_argument("--gt-dir", type=Path, default=None, help="Override GT mask directory.")
    parser.add_argument("--out", type=Path, default=None, help="Output directory (default: outputs/<name>/eval/<seg>__<sep>).")
    parser.add_argument("--iou-thresh", type=float, default=None, help="Override instance matching IoU threshold.")
    parser.add_argument("--no-visual", action="store_true", default=None, help="Skip saving per-image error visual overlays.")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate at most N images.")
    args = parser.parse_args()
    save_visuals = False if args.no_visual else None
    run_evaluate(
        args.config,
        seg_method=args.seg_method,
        sep_method=args.sep_method,
        input_dir=args.input,
        gt_dir=args.gt_dir,
        out_dir=args.out,
        iou_thresh=args.iou_thresh,
        save_visuals=save_visuals,
        limit=args.limit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
