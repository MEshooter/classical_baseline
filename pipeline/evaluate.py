"""Quantitative evaluation against manual ground-truth masks and PSD consistency."""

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

from pipeline.measure import choose_ecd_column, compute_size_stats, measure_labels
from utils.dataset import build_stem_map, load_dataset_config, require_images, stage_dir, validate_roi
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


def evaluate_image(
    pred_path: Path,
    gt_path: Path,
    *,
    connectivity: int | None,
    roi: tuple[int, int, int, int] | None,
    pixel_size_um: float | None,
    exclude_border: bool,
    ecd_col: str,
    unit: str,
    iou_thresh: float,
) -> dict[str, Any]:
    """Evaluate one prediction label map against GT, returning metrics, matches, and arrays."""
    pred_lbl = load_label_png(pred_path)
    gt_lbl = load_gt_labels(gt_path, connectivity=connectivity, roi=roi)
    if pred_lbl.shape != gt_lbl.shape:
        raise ValueError(f"Shape mismatch for {pred_path.stem}: pred={pred_lbl.shape} vs gt={gt_lbl.shape}")

    px_m = eval_pixel_metrics(pred_lbl > 0, gt_lbl > 0)
    inst_m = eval_instance_metrics(pred_lbl, gt_lbl, iou_thresh=iou_thresh)

    p_rows = measure_labels(pred_lbl, pred_path.stem, pixel_size_um, exclude_border)
    g_rows = measure_labels(gt_lbl, pred_path.stem, pixel_size_um, exclude_border)
    pred_ecd = {int(r["particle_id"]): float(r[ecd_col]) for r in p_rows}
    gt_ecd = {int(r["particle_id"]): float(r[ecd_col]) for r in g_rows}
    p_vals, g_vals = list(pred_ecd.values()), list(gt_ecd.values())
    st_p, st_g = compute_size_stats(np.asarray(p_vals)), compute_size_stats(np.asarray(g_vals))

    def _r(val: float | None, ndigits: int = 2) -> float | None:
        return round(val, ndigits) if val is not None else None

    scalar_inst = {k: v for k, v in inst_m.items() if k not in ("matches", "matched_pred_ids", "matched_gt_ids")}
    summary_row = {
        "image": pred_path.stem,
        **{k: round(v, 4) for k, v in px_m.items()},
        **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in scalar_inst.items()},
        f"gt_d10_{unit}": _r(st_g["d10"]), f"gt_d50_{unit}": _r(st_g["d50"]), f"gt_d90_{unit}": _r(st_g["d90"]),
        f"pred_d10_{unit}": _r(st_p["d10"]), f"pred_d50_{unit}": _r(st_p["d50"]), f"pred_d90_{unit}": _r(st_p["d90"]),
        "d50_rel_err_pct": _r(_rel_err_pct(st_p["d50"], st_g["d50"])),
    }
    match_rows = _build_match_rows(pred_path.stem, inst_m["pred_count"], inst_m["gt_count"], inst_m, pred_ecd, gt_ecd, unit)
    return {
        "summary_row": summary_row,
        "match_rows": match_rows,
        "p_vals": p_vals,
        "g_vals": g_vals,
        "pred_lbl": pred_lbl,
        "gt_lbl": gt_lbl,
        "matched_pred_ids": inst_m["matched_pred_ids"],
        "matched_gt_ids": inst_m["matched_gt_ids"],
    }


def summarize_evaluation(
    df: pd.DataFrame,
    pred_arr: np.ndarray,
    gt_arr: np.ndarray,
    *,
    dataset: str,
    tag: str,
    iou_thresh: float,
    connectivity: int | None,
    unit: str,
    visuals_saved: int,
) -> dict[str, Any]:
    """Aggregate per-image metrics, micro/macro instance F1, PSD errors, and KS test."""
    total_gt, total_pred = int(df["gt_count"].sum()), int(df["pred_count"].sum())
    total_tp, total_fp, total_fn = int(df["tp"].sum()), int(df["fp"].sum()), int(df["fn"].sum())
    micro_p = total_tp / total_pred if total_pred else 0.0
    micro_r = total_tp / total_gt if total_gt else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) else 0.0

    nonzero_gt = df[df["gt_count"] > 0]
    count_mape = float((nonzero_gt["count_err"].abs() / nonzero_gt["gt_count"]).mean() * 100.0) if not nonzero_gt.empty else 0.0

    st_pred, st_gt = compute_size_stats(pred_arr), compute_size_stats(gt_arr)
    ks_res = stats.ks_2samp(pred_arr, gt_arr) if (len(pred_arr) > 0 and len(gt_arr) > 0) else None

    return {
        "dataset": dataset, "tag": tag, "n_images": len(df), "visuals_saved": visuals_saved,
        "iou_thresh": iou_thresh, "mask_connectivity": connectivity, "size_unit": unit,
        "pixel_iou_mean": float(df["pixel_iou"].mean()), "pixel_dice_mean": float(df["pixel_dice"].mean()),
        "pixel_precision_mean": float(df["pixel_precision"].mean()), "pixel_recall_mean": float(df["pixel_recall"].mean()),
        "gt_total_count": total_gt, "pred_total_count": total_pred,
        "count_mae": float(df["count_err"].abs().mean()), "count_mape_pct": count_mape,
        "inst_tp": total_tp, "inst_fp": total_fp, "inst_fn": total_fn,
        "inst_precision_macro": float(df["inst_precision"].mean()),
        "inst_recall_macro": float(df["inst_recall"].mean()),
        "inst_f1_macro": float(df["inst_f1"].mean()),
        "inst_precision_micro": micro_p, "inst_recall_micro": micro_r, "inst_f1_micro": micro_f1,
        "gt_psd": st_gt, "pred_psd": st_pred,
        "d10_rel_err_pct": _rel_err_pct(st_pred["d10"], st_gt["d10"]),
        "d50_rel_err_pct": _rel_err_pct(st_pred["d50"], st_gt["d50"]),
        "d90_rel_err_pct": _rel_err_pct(st_pred["d90"], st_gt["d90"]),
        "mean_rel_err_pct": _rel_err_pct(st_pred["mean"], st_gt["mean"]),
        "ks_statistic": float(ks_res.statistic) if ks_res is not None else None,
        "ks_pvalue": float(ks_res.pvalue) if ks_res is not None else None,
    }


def _resolve_gt_dir(meta: dict[str, Any], explicit_gt: str | Path | None) -> Path | None:
    if explicit_gt is not None:
        return Path(explicit_gt).resolve()
    roi_masks = stage_dir(meta["name"], "roi", "masks")
    if meta.get("roi") is not None and meta.get("mask_apply_roi") and roi_masks.is_dir():
        return roi_masks
    return meta.get("mask_dir")


def run_evaluate(
    config_path: str | Path,
    seg_method: str | None = None,
    sep_method: str | None = None,
    input_dir: str | Path | None = None,
    gt_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    iou_thresh: float = 0.5,
    save_visuals: bool = True,
    limit: int | None = None,
) -> dict[str, Any]:
    """Evaluate predictions against GT masks and export per-image visuals, CSVs, and summary."""
    meta = load_dataset_config(config_path)
    name = meta["name"]
    used_seg = str(seg_method or (meta.get("segment") or {}).get("method", "otsu"))
    used_sep = str(sep_method or (meta.get("separate") or {}).get("method", "watershed_edt"))
    tag = f"{used_seg}__{used_sep}"

    resolved_gt = _resolve_gt_dir(meta, gt_dir)
    if resolved_gt is None:
        print(f"[{name}] 数据集未配置真值掩膜目录，跳过评估。")
        return {"dataset": name, "skipped": True}

    pred_dir = Path(input_dir).resolve() if input_dir is not None else stage_dir(name, "instances", tag, "labels")
    pred_files = require_images(pred_dir, hint=f"Run 'python run.py configs/{name}.json --steps separate' first or pass --input.")
    if limit is not None:
        pred_files = pred_files[:limit]

    gt_map = build_stem_map(resolved_gt)
    orig_map = build_stem_map(stage_dir(name, "roi", "images") if meta.get("roi") is not None else meta["images_dir"])
    pre_map = build_stem_map(stage_dir(name, "preprocessed", "images"))
    mask_suffix, connectivity = str(meta.get("mask_suffix", "")), meta.get("mask_connectivity")
    roi = meta.get("roi") if meta.get("mask_apply_roi") else None
    pixel_size_um = meta.get("pixel_size_um")
    exclude_border = bool((meta.get("measure") or {}).get("exclude_border", False))
    ecd_col, unit = choose_ecd_column(pixel_size_um)

    out_root = Path(out_dir).resolve() if out_dir is not None else stage_dir(name, "eval", tag)
    per_img_dir, matches_dir, visuals_dir = out_root / "per_image", out_root / "matches", out_root / "visuals"
    per_img_dir.mkdir(parents=True, exist_ok=True)
    matches_dir.mkdir(parents=True, exist_ok=True)

    rows, pred_ecds, gt_ecds = [], [], []
    visuals_saved = 0
    match_cols = ["image", "status", "pred_id", "gt_id", "iou", f"pred_ecd_{unit}", f"gt_ecd_{unit}"]

    for pred_path in pred_files:
        gt_path = gt_map.get(f"{pred_path.stem}{mask_suffix}") or gt_map.get(pred_path.stem)
        if gt_path is None:
            raise FileNotFoundError(f"Matching GT mask not found for '{pred_path.name}' in '{resolved_gt}'.")

        res = evaluate_image(
            pred_path, gt_path, connectivity=connectivity, roi=roi,
            pixel_size_um=pixel_size_um, exclude_border=exclude_border,
            ecd_col=ecd_col, unit=unit, iou_thresh=iou_thresh,
        )
        row = res["summary_row"]
        rows.append(row)
        pred_ecds.extend(res["p_vals"])
        gt_ecds.extend(res["g_vals"])

        pd.DataFrame([row]).to_csv(per_img_dir / f"{pred_path.stem}_eval.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(res["match_rows"], columns=match_cols).to_csv(matches_dir / f"{pred_path.stem}_matches.csv", index=False, encoding="utf-8-sig")

        if save_visuals:
            gray = load_matching_gray(pred_path.stem, res["pred_lbl"].shape, orig_map, pre_map)
            txt = f"{pred_path.stem} | IoU={row['pixel_iou']:.3f} F1={row['inst_f1']:.3f} | TP(G)={row['tp']} FP(R)={row['fp']} FN(Y)={row['fn']}"
            save_eval_overlay(gray, res["pred_lbl"], res["gt_lbl"], res["matched_pred_ids"], res["matched_gt_ids"], txt, visuals_dir / f"{pred_path.stem}_eval.png")
            visuals_saved += 1

    df = pd.DataFrame(rows)
    df.to_csv(out_root / "per_image_eval.csv", index=False, encoding="utf-8-sig")

    pred_arr, gt_arr = np.asarray(pred_ecds, dtype=np.float64), np.asarray(gt_ecds, dtype=np.float64)
    summary = summarize_evaluation(
        df, pred_arr, gt_arr, dataset=name, tag=tag, iou_thresh=iou_thresh,
        connectivity=connectivity, unit=unit, visuals_saved=visuals_saved,
    )
    (out_root / "eval_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    save_psd_comparison(pred_arr, gt_arr, summary["pred_psd"], summary["gt_psd"], summary["ks_statistic"], unit, out_root / "psd_comparison.png", title=f"{name} | {tag} Evaluation (n_imgs={len(df)})")

    print(
        f"[{name}] eval ({tag}, {len(df)} imgs, visuals={visuals_saved}) -> {out_root}\n"
        f"  Pixel IoU={summary['pixel_iou_mean']:.4f}, Dice={summary['pixel_dice_mean']:.4f} | "
        f"Count GT={summary['gt_total_count']} vs Pred={summary['pred_total_count']} (MAE={summary['count_mae']:.1f}, MAPE={summary['count_mape_pct']:.1f}%)\n"
        f"  Inst@{iou_thresh:.2f} Macro P={summary['inst_precision_macro']:.3f} R={summary['inst_recall_macro']:.3f} F1={summary['inst_f1_macro']:.3f} | "
        f"D50 GT={summary['gt_psd']['d50']:.1f} vs Pred={summary['pred_psd']['d50']:.1f} {unit} ({summary['d50_rel_err_pct']:+.1f}%)"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate instance predictions against GT masks.")
    parser.add_argument("config", type=Path, help="Path to dataset config JSON.")
    parser.add_argument("--seg-method", default=None, help="Binary mask method name.")
    parser.add_argument("--sep-method", default=None, help="Instance separation method name.")
    parser.add_argument("--input", type=Path, default=None, help="Override uint16 label directory.")
    parser.add_argument("--gt-dir", type=Path, default=None, help="Override GT mask directory.")
    parser.add_argument("--out", type=Path, default=None, help="Output directory (default: outputs/<name>/eval/<seg>__<sep>).")
    parser.add_argument("--iou-thresh", type=float, default=0.5, help="Instance matching IoU threshold.")
    parser.add_argument("--no-visual", action="store_true", help="Skip saving per-image error visual overlays.")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate at most N images.")
    args = parser.parse_args()
    run_evaluate(args.config, seg_method=args.seg_method, sep_method=args.sep_method, input_dir=args.input, gt_dir=args.gt_dir, out_dir=args.out, iou_thresh=args.iou_thresh, save_visuals=not args.no_visual, limit=args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
