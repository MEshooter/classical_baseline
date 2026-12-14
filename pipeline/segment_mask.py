"""Binary foreground segmentation and morphological mask cleanup."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Callable

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import scipy.ndimage as ndi
from skimage import filters, morphology

from utils.dataset import load_dataset_config, require_images, stage_dir
from utils.image_io import load_grayscale_uint8, save_binary_mask_png
from utils.viz import render_mask_overlay, save_grid

SegFn = Callable[..., tuple[np.ndarray, dict[str, Any]]]


def segment_otsu(gray: np.ndarray, **_: Any) -> tuple[np.ndarray, dict[str, Any]]:
    thr, fg = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return fg > 0, {"threshold": float(thr)}


def segment_li(gray: np.ndarray, **_: Any) -> tuple[np.ndarray, dict[str, Any]]:
    thr = float(filters.threshold_li(gray))
    return gray > thr, {"threshold": thr}


def segment_multiotsu(gray: np.ndarray, **cfg: Any) -> tuple[np.ndarray, dict[str, Any]]:
    thresholds = [float(t) for t in filters.threshold_multiotsu(gray, classes=int(cfg.get("multiotsu_classes", 3)))]
    return gray > thresholds[0], {"threshold": thresholds[0], "thresholds": thresholds}


def segment_hysteresis(gray: np.ndarray, **_: Any) -> tuple[np.ndarray, dict[str, Any]]:
    low, high = float(filters.threshold_li(gray)), float(filters.threshold_otsu(gray))
    if low > high:
        low, high = high, low
    return filters.apply_hysteresis_threshold(gray, low, high), {"threshold_low": low, "threshold_high": high}


def segment_adaptive(gray: np.ndarray, **cfg: Any) -> tuple[np.ndarray, dict[str, Any]]:
    block = int(cfg.get("adaptive_block_size", 101))
    if block < 3 or block % 2 == 0:
        raise ValueError(f"adaptive_block_size must be an odd integer >= 3, got {block}.")
    c_val = float(cfg.get("adaptive_c", -15.0))
    fg = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, c_val)
    return fg > 0, {"block_size": block, "c": c_val}


METHODS: dict[str, SegFn] = {
    "otsu": segment_otsu,
    "li": segment_li,
    "multiotsu": segment_multiotsu,
    "hysteresis": segment_hysteresis,
    "adaptive": segment_adaptive,
}


def _morph(mask: np.ndarray, op: int, radius: int) -> np.ndarray:
    k = 2 * int(radius) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.morphologyEx(mask.astype(np.uint8) * 255, op, kernel) > 0


def clean_binary_mask(
    mask: np.ndarray,
    max_hole_area: int = 150,
    min_object_area: int = 15,
    open_radius: int = 0,
    close_radius: int = 0,
) -> np.ndarray:
    """Fill small interior holes, drop tiny speckles, and optionally open/close."""
    cleaned = mask.astype(bool, copy=True)
    if close_radius > 0:
        cleaned = _morph(cleaned, cv2.MORPH_CLOSE, close_radius)
    if max_hole_area < 0:
        cleaned = ndi.binary_fill_holes(cleaned)
    elif max_hole_area > 0:
        cleaned = morphology.remove_small_holes(cleaned, max_size=int(max_hole_area))
    if min_object_area > 1:
        cleaned = morphology.remove_small_objects(cleaned, max_size=int(min_object_area) - 1)
    if open_radius > 0:
        cleaned = _morph(cleaned, cv2.MORPH_OPEN, open_radius)
    return cleaned


def segment_array(gray: np.ndarray, method: str = "otsu", cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Segment a single preprocessed uint8 grayscale image into a cleaned binary mask."""
    if method not in METHODS:
        raise ValueError(f"Unknown method '{method}'. Available: {', '.join(sorted(METHODS))}")
    params = cfg or {}
    raw_mask, info = METHODS[method](gray, **params)
    clean_mask = clean_binary_mask(
        raw_mask,
        max_hole_area=int(params.get("max_hole_area", 150)),
        min_object_area=int(params.get("min_object_area", 15)),
        open_radius=int(params.get("open_radius", 0)),
        close_radius=int(params.get("close_radius", 0)),
    )
    return {"raw_mask": raw_mask, "clean_mask": clean_mask, "info": info}


def run_segment_mask(
    config_path: str | Path | dict[str, Any],
    method: str | None = None,
    input_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    preview: int | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run binary segmentation over preprocessed images and save 0/255 PNG masks."""
    meta = load_dataset_config(config_path)
    name = meta["name"]
    cfg = meta.get("segment") or {}
    seg_method = str(method or cfg.get("method", "otsu"))
    use_preview = int(meta["output"]["preview"]) if preview is None else int(preview)

    src_dir = Path(input_dir).resolve() if input_dir is not None else stage_dir(name, "preprocessed", "images")
    files = require_images(src_dir, hint=f"Run 'python run.py configs/{name}.json --steps preprocess' first or pass --input.")
    if limit is not None:
        files = files[:limit]

    out_root = Path(out_dir).resolve() if out_dir is not None else stage_dir(name, "masks", seg_method)
    mask_out_dir, prev_out_dir = out_root / "images", out_root / "preview"

    fg_ratios: list[float] = []
    for idx, src in enumerate(files):
        gray = load_grayscale_uint8(src)
        res = segment_array(gray, method=seg_method, cfg=cfg)
        clean_mask = res["clean_mask"]
        save_binary_mask_png(clean_mask, mask_out_dir / f"{src.stem}.png")
        fg_ratios.append(float(clean_mask.mean()))

        if idx < use_preview:
            info = res["info"]
            thr = (
                f", thr={info['threshold_low']:.1f}/{info['threshold_high']:.1f}"
                if "threshold_low" in info
                else (f", thr={info['threshold']:.1f}" if "threshold" in info else "")
            )
            save_grid(
                [
                    ("Preprocessed Gray", gray, "gray"),
                    ("Raw Mask", res["raw_mask"], "gray"),
                    ("Cleaned Mask Overlay", render_mask_overlay(gray, clean_mask), None),
                ],
                prev_out_dir / f"{src.stem}_mask_preview.png",
                title=f"{name} | {src.name} | method={seg_method}{thr}",
            )

    mean_fg = (sum(fg_ratios) / len(fg_ratios) * 100.0) if fg_ratios else 0.0
    print(f"[{name}] segmented {len(files)} masks ({seg_method}) -> {mask_out_dir} (mean_fg={mean_fg:.2f}%, previews={min(use_preview, len(files))})")
    return {"dataset": name, "method": seg_method, "count": len(files), "masks_dir": mask_out_dir, "out_root": out_root}


def main() -> int:
    parser = argparse.ArgumentParser(description="Binary foreground segmentation and cleanup.")
    parser.add_argument("config", type=Path, help="Path to dataset config JSON.")
    parser.add_argument("--method", choices=sorted(METHODS), default=None, help="Segmentation method.")
    parser.add_argument("--input", type=Path, default=None, help="Override preprocessed image directory.")
    parser.add_argument("--out", type=Path, default=None, help="Output directory (default: outputs/<name>/masks/<method>).")
    parser.add_argument("--preview", type=int, default=None, help="Number of comparison previews to save.")
    parser.add_argument("--limit", type=int, default=None, help="Process at most N images.")
    args = parser.parse_args()
    run_segment_mask(args.config, method=args.method, input_dir=args.input, out_dir=args.out, preview=args.preview, limit=args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
