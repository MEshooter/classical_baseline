"""Run and evaluate controlled ablation experiments across segmentation & separation methods."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from run import run_pipeline
from utils.dataset import list_images, load_dataset_config, stage_dir
from utils.viz import save_ablation_chart

DEFAULT_PAIRS: tuple[tuple[str, str], ...] = (
    # Segmentation ablation (fixed watershed_edt)
    ("otsu", "watershed_edt"),
    ("adaptive", "watershed_edt"),
    ("multiotsu", "watershed_edt"),
    ("li", "watershed_edt"),
    ("hysteresis", "watershed_edt"),
    # Separation ablation (fixed hysteresis)
    ("hysteresis", "connected"),
    ("hysteresis", "watershed_hmax"),
)


def parse_pairs(pairs_str: str | None) -> list[tuple[str, str]]:
    """Parse 'seg1:sep1,seg2:sep2' into a list of (seg_method, sep_method) tuples."""
    if not pairs_str:
        return list(DEFAULT_PAIRS)
    pairs: list[tuple[str, str]] = []
    for token in pairs_str.split(","):
        item = token.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"Invalid pair '{item}'; expected 'seg_method:sep_method'.")
        seg, sep = item.split(":", 1)
        pairs.append((seg.strip(), sep.strip()))
    return pairs


def _ensure_preprocessed(config_path: str | Path, meta: dict[str, Any], limit: int | None) -> None:
    name = meta["name"]
    pre_dir = stage_dir(name, "preprocessed", "images")
    if pre_dir.is_dir() and list_images(pre_dir):
        return
    steps = ("roi", "preprocess") if meta.get("roi") is not None else ("preprocess",)
    run_pipeline(config_path, steps=steps, preview=3, no_overlay=True, limit=limit)


def run_ablation_experiments(
    config_path: str | Path,
    pairs: list[tuple[str, str]],
    *,
    force: bool = False,
    no_overlay: bool = True,
    limit: int | None = None,
) -> None:
    """Run missing (or forced) segment->separate->measure->evaluate combinations."""
    meta = load_dataset_config(config_path)
    name = meta["name"]
    _ensure_preprocessed(config_path, meta, limit=limit)

    for idx, (seg, sep) in enumerate(pairs, start=1):
        tag = f"{seg}__{sep}"
        summary_path = stage_dir(name, "eval", tag) / "eval_summary.json"
        if not force and summary_path.is_file():
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
            if limit is None or existing.get("n_images") == limit:
                print(f"[{idx}/{len(pairs)}] Reusing existing eval for {tag}")
                continue

        print(f"\n[{idx}/{len(pairs)}] Running ablation pair: {tag}")
        run_pipeline(
            config_path,
            steps=("segment", "separate", "measure", "evaluate"),
            seg_method=seg,
            sep_method=sep,
            preview=1,
            no_overlay=no_overlay,
            limit=limit,
        )


def collect_ablation_results(
    dataset_name: str, pairs: list[tuple[str, str]] | None = None
) -> pd.DataFrame:
    """Load eval_summary.json across evaluated combinations into a comparison DataFrame."""
    eval_root = stage_dir(dataset_name, "eval")
    if not eval_root.is_dir():
        raise FileNotFoundError(f"Evaluation directory not found: '{eval_root}'.")

    if pairs is not None:
        ordered_items = [(seg, sep, eval_root / f"{seg}__{sep}") for seg, sep in pairs]
    else:
        ordered_items = []
        for d in sorted(p for p in eval_root.iterdir() if p.is_dir() and "__" in p.name):
            seg, sep = d.name.split("__", 1)
            ordered_items.append((seg, sep, d))

    rows: list[dict[str, Any]] = []
    for seg, sep, exp_dir in ordered_items:
        s_path = exp_dir / "eval_summary.json"
        if not s_path.is_file():
            continue
        s = json.loads(s_path.read_text(encoding="utf-8"))
        per_img = pd.read_csv(exp_dir / "per_image_eval.csv")
        rows.append({
            "tag": f"{seg}__{sep}",
            "seg_method": seg,
            "sep_method": sep,
            "n_images": s["n_images"],
            "size_unit": s["size_unit"],
            "pixel_iou_mean": round(s["pixel_iou_mean"], 4),
            "pixel_iou_std": round(float(per_img["pixel_iou"].std()), 4),
            "pixel_dice_mean": round(s["pixel_dice_mean"], 4),
            "pixel_precision_mean": round(s["pixel_precision_mean"], 4),
            "pixel_recall_mean": round(s["pixel_recall_mean"], 4),
            "gt_total_count": s["gt_total_count"],
            "pred_total_count": s["pred_total_count"],
            "count_mae": round(s["count_mae"], 2),
            "count_mape_pct": round(s["count_mape_pct"], 2),
            "inst_precision_macro": round(s["inst_precision_macro"], 4),
            "inst_recall_macro": round(s["inst_recall_macro"], 4),
            "inst_f1_macro": round(s["inst_f1_macro"], 4),
            "inst_f1_std": round(float(per_img["inst_f1"].std()), 4),
            "inst_f1_micro": round(s["inst_f1_micro"], 4),
            "gt_d50": round(s["gt_psd"]["d50"], 2),
            "pred_d50": round(s["pred_psd"]["d50"], 2),
            "d50_rel_err_pct": round(s["d50_rel_err_pct"], 2),
            "ks_statistic": round(s["ks_statistic"], 4) if s["ks_statistic"] is not None else None,
        })
    return pd.DataFrame(rows)


def write_ablation_report(df: pd.DataFrame, out_dir: Path, dataset_name: str) -> None:
    """Save CSV, Markdown comparison report, and side-by-side comparison chart."""
    if df.empty:
        raise ValueError(f"No evaluation results found to summarize for '{dataset_name}'.")
    out_dir.mkdir(parents=True, exist_ok=True)
    unit = str(df["size_unit"].iloc[0])

    csv_path = out_dir / "ablation_summary.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    chart_path = out_dir / "ablation_comparison.png"
    save_ablation_chart(df, unit, chart_path, title=f"{dataset_name} | Classical Baseline Ablation (n_imgs={int(df['n_images'].iloc[0])})")

    best_iou = df.loc[df["pixel_iou_mean"].idxmax()]
    best_f1 = df.loc[df["inst_f1_macro"].idxmax()]
    best_ks = df.loc[df["ks_statistic"].idxmin()]

    md_lines = [
        f"# {dataset_name} — Classical Baseline Ablation Report",
        "",
        f"- **Images**: {int(df['n_images'].iloc[0])} | **GT Total Count**: {int(df['gt_total_count'].iloc[0])} | **GT D50**: {df['gt_d50'].iloc[0]:.1f} {unit}",
        f"- **Best Pixel IoU**: `{best_iou['tag']}` (`{best_iou['pixel_iou_mean']:.4f}`)",
        f"- **Best Instance F1 (Macro)**: `{best_f1['tag']}` (`{best_f1['inst_f1_macro']:.4f}`)",
        f"- **Best PSD Consistency (Lowest KS)**: `{best_ks['tag']}` (`KS={best_ks['ks_statistic']:.4f}`, `D50={best_ks['pred_d50']:.1f} {unit}`)",
        "",
        f"| Seg | Sep | Pixel IoU | Pixel Prec | Pixel Rec | Pred Count | Count MAE | Inst P | Inst R | Inst F1 | Pred D50 ({unit}) | D50 Err | KS |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in df.iterrows():
        md_lines.append(
            f"| `{r['seg_method']}` | `{r['sep_method']}` | {r['pixel_iou_mean']:.4f} | {r['pixel_precision_mean']:.4f} | "
            f"{r['pixel_recall_mean']:.4f} | {int(r['pred_total_count'])} | {r['count_mae']:.1f} | "
            f"{r['inst_precision_macro']:.3f} | {r['inst_recall_macro']:.3f} | **{r['inst_f1_macro']:.3f}** | "
            f"{r['pred_d50']:.1f} | {r['d50_rel_err_pct']:+.1f}% | {r['ks_statistic']:.4f} |"
        )
    md_path = out_dir / "ablation_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"\n[{dataset_name}] Ablation summary ({len(df)} configs) -> {out_dir}")
    print(df[["seg_method", "sep_method", "pixel_iou_mean", "pred_total_count", "inst_precision_macro", "inst_recall_macro", "inst_f1_macro", "pred_d50", "ks_statistic"]].to_string(index=False))


def main() -> int:
    parser = argparse.ArgumentParser(description="Run and summarize ablation experiments.")
    parser.add_argument("config", type=Path, help="Path to dataset config JSON.")
    parser.add_argument("--pairs", default=None, help="Comma-separated seg:sep pairs (default: 7-config matrix).")
    parser.add_argument("--eval-only", action="store_true", help="Only aggregate existing eval results without running.")
    parser.add_argument("--force", action="store_true", help="Re-run combinations even if eval_summary.json exists.")
    parser.add_argument("--with-overlay", action="store_true", help="Save full per-image overlays/visuals for each run.")
    parser.add_argument("--limit", type=int, default=None, help="Process at most N images per run.")
    args = parser.parse_args()

    meta = load_dataset_config(args.config)
    pairs = parse_pairs(args.pairs)
    if not args.eval_only:
        run_ablation_experiments(args.config, pairs, force=args.force, no_overlay=not args.with_overlay, limit=args.limit)

    df = collect_ablation_results(meta["name"], pairs=pairs)
    write_ablation_report(df, stage_dir(meta["name"], "ablation"), meta["name"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
