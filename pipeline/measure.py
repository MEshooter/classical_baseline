"""Single-particle geometric measurement and particle size distribution (PSD) analysis."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from skimage import measure

from utils.dataset import build_stem_map, load_dataset_config, require_images, stage_dir
from utils.image_io import load_label_png, load_matching_gray
from utils.viz import save_numbered_overlay, save_size_distribution


def choose_ecd_column(pixel_size_um: float | None) -> tuple[str, str]:
    """Select display ECD column and unit ('nm', 'um', or 'px') from calibration."""
    if pixel_size_um is None:
        return "ecd_px", "px"
    return ("ecd_nm", "nm") if float(pixel_size_um) < 0.1 else ("ecd_um", "um")


def particle_columns(pixel_size_um: float | None) -> list[str]:
    """Return ordered CSV column names for single-particle measurement tables."""
    cols = [
        "image", "particle_id", "centroid_x", "centroid_y", "touches_border",
        "area_px", "perimeter_px", "ecd_px", "feret_max_px", "circularity", "solidity",
    ]
    if pixel_size_um is not None:
        cols.extend(["area_um2", "perimeter_um", "ecd_um", "ecd_nm", "feret_max_um", "feret_max_nm"])
    return cols


def measure_labels(
    labels: np.ndarray,
    image_name: str,
    pixel_size_um: float | None = None,
    exclude_border: bool = False,
) -> list[dict[str, Any]]:
    """Measure geometric descriptors for each labeled particle in a 2D label map."""
    h, w = labels.shape
    rows: list[dict[str, Any]] = []
    for prop in measure.regionprops(labels):
        minr, minc, maxr, maxc = prop.bbox
        touches_border = bool(minr == 0 or minc == 0 or maxr == h or maxc == w)
        if exclude_border and touches_border:
            continue

        area_px = float(prop.area)
        perim_px = float(prop.perimeter)
        ecd_px = float(prop.equivalent_diameter_area)
        feret_px = float(prop.feret_diameter_max)
        circ = min(1.0, 4.0 * math.pi * area_px / (perim_px * perim_px)) if perim_px > 0 else 0.0

        row: dict[str, Any] = {
            "image": image_name,
            "particle_id": int(prop.label),
            "centroid_x": round(float(prop.centroid[1]), 2),
            "centroid_y": round(float(prop.centroid[0]), 2),
            "touches_border": touches_border,
            "area_px": round(area_px, 2),
            "perimeter_px": round(perim_px, 2),
            "ecd_px": round(ecd_px, 3),
            "feret_max_px": round(feret_px, 3),
            "circularity": round(circ, 4),
            "solidity": round(float(prop.solidity), 4),
        }
        if pixel_size_um is not None:
            s_um = float(pixel_size_um)
            s_nm = s_um * 1000.0
            row.update({
                "area_um2": round(area_px * s_um * s_um, 6),
                "perimeter_um": round(perim_px * s_um, 4),
                "ecd_um": round(ecd_px * s_um, 5),
                "ecd_nm": round(ecd_px * s_nm, 2),
                "feret_max_um": round(feret_px * s_um, 5),
                "feret_max_nm": round(feret_px * s_nm, 2),
            })
        rows.append(row)
    return rows


def filter_particles(
    rows: list[dict[str, Any]],
    *,
    exclude_border: bool = False,
    min_area_px: float = 0.0,
    min_solidity: float = 0.0,
    min_circularity: float = 0.0,
) -> list[dict[str, Any]]:
    """Filter measured particle rows to retain complete, well-formed particles."""
    kept: list[dict[str, Any]] = []
    for r in rows:
        if exclude_border and r["touches_border"]:
            continue
        if min_area_px > 0 and float(r["area_px"]) < min_area_px:
            continue
        if min_solidity > 0 and float(r["solidity"]) < min_solidity:
            continue
        if min_circularity > 0 and float(r["circularity"]) < min_circularity:
            continue
        kept.append(r)
    return kept


def compute_size_stats(values: np.ndarray) -> dict[str, Any]:
    """Compute count, mean, std, CV, percentiles (D10/D50/D90), and Span for 1D sizes."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"count": 0, "mean": None, "std": None, "cv": None, "min": None, "d10": None, "d50": None, "d90": None, "max": None, "span": None}

    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    d10, d50, d90 = [float(x) for x in np.percentile(arr, [10, 50, 90])]
    return {
        "count": int(arr.size),
        "mean": mean,
        "std": std,
        "cv": (std / mean) if mean > 0 else 0.0,
        "min": float(arr.min()),
        "d10": d10,
        "d50": d50,
        "d90": d90,
        "max": float(arr.max()),
        "span": ((d90 - d10) / d50) if d50 > 0 else 0.0,
    }


def summarize_group(rows: list[dict[str, Any]], ecd_col: str, feret_col: str) -> dict[str, Any]:
    """Compute PSD and shape summary statistics for a group of measured particle rows."""
    ecds = np.array([r[ecd_col] for r in rows], dtype=np.float64)
    stats_dict = compute_size_stats(ecds)
    stats_dict[f"mean_{feret_col}"] = float(np.mean([r[feret_col] for r in rows])) if rows else None
    stats_dict["mean_circularity"] = float(np.mean([r["circularity"] for r in rows])) if rows else None
    return stats_dict


def _format_image_summary(image_name: str, stats: dict[str, Any], ecd_col: str, feret_col: str) -> dict[str, Any]:
    def _r(val: float | None, ndigits: int) -> float | None:
        return round(val, ndigits) if val is not None else None

    return {
        "image": image_name,
        "n_particles": stats["count"],
        f"mean_{ecd_col}": _r(stats["mean"], 2),
        f"std_{ecd_col}": _r(stats["std"], 2),
        "cv": _r(stats["cv"], 4),
        f"d10_{ecd_col}": _r(stats["d10"], 2),
        f"d50_{ecd_col}": _r(stats["d50"], 2),
        f"d90_{ecd_col}": _r(stats["d90"], 2),
        "span": _r(stats["span"], 4),
        f"mean_{feret_col}": _r(stats[f"mean_{feret_col}"], 2),
        "mean_circularity": _r(stats["mean_circularity"], 4),
    }


def run_measure(
    config_path: str | Path | dict[str, Any],
    seg_method: str | None = None,
    sep_method: str | None = None,
    input_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    save_numbered: bool | None = None,
    save_per_image_csv: bool | None = None,
    limit: int | None = None,
    exclude_border: bool | None = None,
    min_area_px: float | None = None,
    min_solidity: float | None = None,
    min_circularity: float | None = None,
    precomputed_labels: dict[str, np.ndarray] | None = None,
    precomputed_grays: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Measure all instance label maps, export summary CSV/JSON, and plot PSD & optional overlays."""
    meta = load_dataset_config(config_path)
    name = meta["name"]
    used_seg = str(seg_method or (meta.get("segment") or {}).get("method", "otsu"))
    used_sep = str(sep_method or (meta.get("separate") or {}).get("method", "watershed_edt"))
    tag = f"{used_seg}__{used_sep}"
    pixel_size_um = meta.get("pixel_size_um")
    measure_cfg = meta.get("measure") or {}
    out_cfg = meta["output"]
    use_exclude_border = bool(measure_cfg.get("exclude_border", False)) if exclude_border is None else bool(exclude_border)
    use_min_area = float(measure_cfg.get("min_area_px", 0.0)) if min_area_px is None else float(min_area_px)
    use_min_solidity = float(measure_cfg.get("min_solidity", 0.0)) if min_solidity is None else float(min_solidity)
    use_min_circularity = float(measure_cfg.get("min_circularity", 0.0)) if min_circularity is None else float(min_circularity)
    use_numbered = bool(out_cfg["save_numbered"]) if save_numbered is None else bool(save_numbered)
    use_per_csv = bool(out_cfg["save_per_image_csv"]) if save_per_image_csv is None else bool(save_per_image_csv)

    if precomputed_labels is not None:
        stems = sorted(precomputed_labels.keys())[:limit] if limit is not None else sorted(precomputed_labels.keys())
        items: list[tuple[str, np.ndarray]] = [(s, precomputed_labels[s]) for s in stems]
    else:
        src_dir = Path(input_dir).resolve() if input_dir is not None else stage_dir(name, "instances", tag, "labels")
        files = require_images(src_dir, hint=f"Run 'python run.py configs/{name}.json --steps separate' first or pass --input.")
        if limit is not None:
            files = files[:limit]
        items = [(p.stem, load_label_png(p)) for p in files]

    out_root = Path(out_dir).resolve() if out_dir is not None else stage_dir(name, "measurements", tag)
    out_root.mkdir(parents=True, exist_ok=True)
    particles_dir, numbered_dir = out_root / "particles", out_root / "numbered"
    if use_per_csv:
        particles_dir.mkdir(parents=True, exist_ok=True)

    orig_map = build_stem_map(stage_dir(name, "roi", "images") if meta.get("roi") is not None else meta["images_dir"])
    pre_map = build_stem_map(stage_dir(name, "preprocessed", "images"))
    ecd_col, unit = choose_ecd_column(pixel_size_um)
    feret_col, cols = f"feret_max_{unit}", particle_columns(pixel_size_um)

    all_rows: list[dict[str, Any]] = []
    image_summaries: list[dict[str, Any]] = []
    numbered_saved = 0
    raw_count = 0

    for stem, labels in items:
        raw_rows = measure_labels(labels, stem, pixel_size_um=pixel_size_um, exclude_border=False)
        raw_count += len(raw_rows)
        rows = filter_particles(
            raw_rows,
            exclude_border=use_exclude_border,
            min_area_px=use_min_area,
            min_solidity=use_min_solidity,
            min_circularity=use_min_circularity,
        )
        all_rows.extend(rows)
        if use_per_csv:
            pd.DataFrame(rows, columns=cols).to_csv(particles_dir / f"{stem}_particles.csv", index=False, encoding="utf-8-sig")
        image_summaries.append(_format_image_summary(stem, summarize_group(rows, ecd_col, feret_col), ecd_col, feret_col))

        if use_numbered:
            gray = precomputed_grays.get(stem) if precomputed_grays is not None else None
            if gray is None or gray.shape != labels.shape:
                gray = load_matching_gray(stem, labels.shape, orig_map, pre_map)
            save_numbered_overlay(gray, labels, rows, numbered_dir / f"{stem}_numbered.png")
            numbered_saved += 1

    pd.DataFrame(all_rows, columns=cols).to_csv(out_root / "all_particles.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(image_summaries).to_csv(out_root / "per_image_summary.csv", index=False, encoding="utf-8-sig")

    psd_stats = summarize_group(all_rows, ecd_col, feret_col)
    kept_count = psd_stats["count"]
    summary = {
        "dataset": name, "tag": tag, "n_images": len(items),
        "pixel_size_um": pixel_size_um, "exclude_border": use_exclude_border,
        "size_unit": unit, "ecd_column": ecd_col, "raw_count": raw_count,
        "filter": {
            "exclude_border": use_exclude_border,
            "min_area_px": use_min_area,
            "min_solidity": use_min_solidity,
            "min_circularity": use_min_circularity,
            "raw_count": raw_count,
            "kept_count": kept_count,
            "retention_rate": round(kept_count / raw_count, 4) if raw_count > 0 else 0.0,
        },
        **psd_stats, "numbered_saved": numbered_saved,
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    all_ecd = np.array([r[ecd_col] for r in all_rows], dtype=np.float64)
    save_size_distribution(all_ecd, psd_stats, unit, out_root / "size_distribution.png", title=f"{name} | {tag} (N={psd_stats['count']})")

    if psd_stats["span"] is not None:
        print(f"[{name}] measured {psd_stats['count']} particles across {len(items)} images ({tag}) -> {out_root} (per_image_csvs={len(items) if use_per_csv else 0}, numbered={numbered_saved}, D50={psd_stats['d50']:.1f} {unit}, Span={psd_stats['span']:.3f})")
    else:
        print(f"[{name}] measured 0 particles across {len(items)} images -> {out_root}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure single-particle geometry and PSD statistics.")
    parser.add_argument("config", type=Path, help="Path to dataset config JSON.")
    parser.add_argument("--seg-method", default=None, help="Binary mask method name.")
    parser.add_argument("--sep-method", default=None, help="Instance separation method name.")
    parser.add_argument("--input", type=Path, default=None, help="Override uint16 label directory.")
    parser.add_argument("--out", type=Path, default=None, help="Output directory (default: outputs/<name>/measurements/<seg>__<sep>).")
    parser.add_argument("--no-numbered", action="store_true", default=None, help="Skip saving numbered particle overlays.")
    parser.add_argument("--limit", type=int, default=None, help="Process at most N label maps.")
    parser.add_argument("--exclude-border", action="store_true", default=None, help="Exclude particles touching image border.")
    parser.add_argument("--min-area", type=float, default=None, help="Minimum particle area in pixels.")
    parser.add_argument("--min-solidity", type=float, default=None, help="Minimum solidity threshold (0-1).")
    parser.add_argument("--min-circularity", type=float, default=None, help="Minimum circularity threshold (0-1).")
    args = parser.parse_args()
    save_numbered = False if args.no_numbered else None
    run_measure(
        args.config,
        seg_method=args.seg_method,
        sep_method=args.sep_method,
        input_dir=args.input,
        out_dir=args.out,
        save_numbered=save_numbered,
        limit=args.limit,
        exclude_border=args.exclude_border,
        min_area_px=args.min_area,
        min_solidity=args.min_solidity,
        min_circularity=args.min_circularity,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
