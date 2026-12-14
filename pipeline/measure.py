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
from utils.image_io import load_grayscale_uint8, load_label_png
from utils.viz import save_numbered_overlay, save_size_distribution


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
            row["area_um2"] = round(area_px * s_um * s_um, 6)
            row["perimeter_um"] = round(perim_px * s_um, 4)
            row["ecd_um"] = round(ecd_px * s_um, 5)
            row["ecd_nm"] = round(ecd_px * s_nm, 2)
            row["feret_max_um"] = round(feret_px * s_um, 5)
            row["feret_max_nm"] = round(feret_px * s_nm, 2)
        rows.append(row)
    return rows


def compute_size_stats(values: np.ndarray) -> dict[str, Any]:
    """Compute summary statistics and D10/D50/D90/Span for a 1D particle size array."""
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


def _choose_ecd_column(pixel_size_um: float | None) -> tuple[str, str]:
    if pixel_size_um is None:
        return "ecd_px", "px"
    return ("ecd_nm", "nm") if float(pixel_size_um) < 0.1 else ("ecd_um", "um")


def _particle_columns(pixel_size_um: float | None) -> list[str]:
    cols = [
        "image", "particle_id", "centroid_x", "centroid_y", "touches_border",
        "area_px", "perimeter_px", "ecd_px", "feret_max_px", "circularity", "solidity",
    ]
    if pixel_size_um is not None:
        cols.extend(["area_um2", "perimeter_um", "ecd_um", "ecd_nm", "feret_max_um", "feret_max_nm"])
    return cols


def run_measure(
    config_path: str | Path,
    seg_method: str | None = None,
    sep_method: str | None = None,
    input_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    save_numbered: bool = True,
    limit: int | None = None,
) -> dict[str, Any]:
    """Measure all instance label maps, export per-image + summary CSV/JSON, and plot PSD & numbered overlays."""
    meta = load_dataset_config(config_path)
    name = meta["name"]
    used_seg = str(seg_method or (meta.get("segment") or {}).get("method", "otsu"))
    used_sep = str(sep_method or (meta.get("separate") or {}).get("method", "watershed_edt"))
    tag = f"{used_seg}__{used_sep}"
    pixel_size_um = meta.get("pixel_size_um")
    exclude_border = bool((meta.get("measure") or {}).get("exclude_border", False))

    src_dir = Path(input_dir).resolve() if input_dir is not None else stage_dir(name, "instances", tag, "labels")
    files = require_images(src_dir, hint=f"Run 'python run.py configs/{name}.json --steps separate' first or pass --input.")
    if limit is not None:
        files = files[:limit]

    out_root = Path(out_dir).resolve() if out_dir is not None else stage_dir(name, "measurements", tag)
    particles_dir = out_root / "particles"
    numbered_dir = out_root / "numbered"
    particles_dir.mkdir(parents=True, exist_ok=True)

    orig_map = build_stem_map(stage_dir(name, "roi", "images") if meta.get("roi") is not None else meta["images_dir"])
    pre_map = build_stem_map(stage_dir(name, "preprocessed", "images"))
    ecd_col, unit = _choose_ecd_column(pixel_size_um)
    feret_col = f"feret_max_{unit}"
    columns = _particle_columns(pixel_size_um)

    all_rows: list[dict[str, Any]] = []
    image_summaries: list[dict[str, Any]] = []
    numbered_saved = 0

    for src in files:
        labels = load_label_png(src)
        rows = measure_labels(labels, src.stem, pixel_size_um=pixel_size_um, exclude_border=exclude_border)
        all_rows.extend(rows)
        pd.DataFrame(rows, columns=columns).to_csv(particles_dir / f"{src.stem}_particles.csv", index=False, encoding="utf-8-sig")

        vals = np.array([r[ecd_col] for r in rows], dtype=np.float64)
        st = compute_size_stats(vals)
        image_summaries.append({
            "image": src.stem,
            "n_particles": len(rows),
            f"mean_{ecd_col}": round(st["mean"], 2) if st["mean"] is not None else None,
            f"std_{ecd_col}": round(st["std"], 2) if st["std"] is not None else None,
            "cv": round(st["cv"], 4) if st["cv"] is not None else None,
            f"d10_{ecd_col}": round(st["d10"], 2) if st["d10"] is not None else None,
            f"d50_{ecd_col}": round(st["d50"], 2) if st["d50"] is not None else None,
            f"d90_{ecd_col}": round(st["d90"], 2) if st["d90"] is not None else None,
            "span": round(st["span"], 4) if st["span"] is not None else None,
            f"mean_{feret_col}": round(float(np.mean([r[feret_col] for r in rows])), 2) if rows else None,
            "mean_circularity": round(float(np.mean([r["circularity"] for r in rows])), 4) if rows else None,
        })

        if save_numbered:
            gray: np.ndarray | None = None
            for cand in (orig_map.get(src.stem), pre_map.get(src.stem)):
                if cand is not None and cand.is_file():
                    loaded = load_grayscale_uint8(cand)
                    if loaded.shape == labels.shape:
                        gray = loaded
                        break
            save_numbered_overlay(gray, labels, rows, numbered_dir / f"{src.stem}_numbered.png")
            numbered_saved += 1

    particles_df = pd.DataFrame(all_rows, columns=columns)
    per_image_df = pd.DataFrame(image_summaries)
    particles_df.to_csv(out_root / "all_particles.csv", index=False, encoding="utf-8-sig")
    per_image_df.to_csv(out_root / "per_image_summary.csv", index=False, encoding="utf-8-sig")

    all_ecd = particles_df[ecd_col].to_numpy(dtype=np.float64) if not particles_df.empty else np.array([], dtype=np.float64)
    psd_stats = compute_size_stats(all_ecd)
    summary = {
        "dataset": name,
        "tag": tag,
        "n_images": len(files),
        "pixel_size_um": pixel_size_um,
        "exclude_border": exclude_border,
        "size_unit": unit,
        "ecd_column": ecd_col,
        **psd_stats,
        f"mean_{feret_col}": float(particles_df[feret_col].mean()) if not particles_df.empty else None,
        "mean_circularity": float(particles_df["circularity"].mean()) if not particles_df.empty else None,
        "numbered_saved": numbered_saved,
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    save_size_distribution(all_ecd, psd_stats, unit, out_root / "size_distribution.png", title=f"{name} | {tag} (N={psd_stats['count']})")

    d50_str = f"{psd_stats['d50']:.1f}" if psd_stats["d50"] is not None else "n/a"
    print(
        f"[{name}] measured {psd_stats['count']} particles across {len(files)} images ({tag}) -> {out_root} "
        f"(per_image_csvs={len(files)}, numbered={numbered_saved}, D50={d50_str} {unit}, Span={psd_stats['span']:.3f})"
        if psd_stats["span"] is not None
        else f"[{name}] measured 0 particles across {len(files)} images -> {out_root}"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure single-particle geometry and PSD statistics.")
    parser.add_argument("config", type=Path, help="Path to dataset config JSON.")
    parser.add_argument("--seg-method", default=None, help="Binary mask method name.")
    parser.add_argument("--sep-method", default=None, help="Instance separation method name.")
    parser.add_argument("--input", type=Path, default=None, help="Override uint16 label directory.")
    parser.add_argument("--out", type=Path, default=None, help="Output directory (default: outputs/<name>/measurements/<seg>__<sep>).")
    parser.add_argument("--no-numbered", action="store_true", help="Skip saving numbered particle overlays.")
    parser.add_argument("--limit", type=int, default=None, help="Process at most N label maps.")
    args = parser.parse_args()
    run_measure(
        args.config,
        seg_method=args.seg_method,
        sep_method=args.sep_method,
        input_dir=args.input,
        out_dir=args.out,
        save_numbered=not args.no_numbered,
        limit=args.limit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
