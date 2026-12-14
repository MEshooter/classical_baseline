"""Binary foreground segmentation and morphological mask cleanup."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Callable

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.ndimage as ndi
from skimage import filters, morphology

from utils.dataset import BASE_DIR, list_images, load_dataset_config
from utils.image_io import load_grayscale_uint8, save_binary_mask_png

DEFAULT_SEGMENT_CFG: dict[str, Any] = {
    "method": "otsu",
    "max_hole_area": 150,
    "min_object_area": 15,
    "open_radius": 0,
    "close_radius": 0,
    "multiotsu_classes": 3,
    "adaptive_block_size": 101,
    "adaptive_c": -15.0,
}

SegFn = Callable[..., tuple[np.ndarray, dict[str, Any]]]


def segment_otsu(gray: np.ndarray, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
    """Global Otsu thresholding on bright-foreground grayscale image."""
    thresh, fg = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return fg > 0, {"threshold": float(thresh)}


def segment_li(gray: np.ndarray, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
    """Minimum cross-entropy (Li) thresholding for skewed intensity histograms."""
    thresh = float(filters.threshold_li(gray))
    return gray > thresh, {"threshold": thresh}


def segment_multiotsu(gray: np.ndarray, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
    """Multi-Otsu thresholding using the lowest class boundary to retain dim particles."""
    classes = int(kwargs.get("multiotsu_classes", 3))
    thresholds = [float(t) for t in filters.threshold_multiotsu(gray, classes=classes)]
    low_thresh = thresholds[0]
    return gray > low_thresh, {"threshold": low_thresh, "thresholds": thresholds}


def segment_hysteresis(gray: np.ndarray, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
    """Dual-threshold hysteresis: Otsu seeds connected with Li dim-particle regions."""
    low = float(filters.threshold_li(gray))
    high = float(filters.threshold_otsu(gray))
    if low > high:
        low, high = high, low
    fg = filters.apply_hysteresis_threshold(gray, low, high)
    return fg, {"threshold_low": low, "threshold_high": high}


def segment_adaptive(gray: np.ndarray, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
    """Local Gaussian adaptive thresholding."""
    block_size = int(kwargs.get("adaptive_block_size", 101))
    if block_size < 3 or block_size % 2 == 0:
        raise ValueError(f"adaptive_block_size must be an odd integer >= 3, got {block_size}.")
    c_val = float(kwargs.get("adaptive_c", -15.0))
    fg = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_size, c_val
    )
    return fg > 0, {"block_size": block_size, "c": c_val}


# Registry for binary segmentation methods.
# New methods only need signature: fn(gray: np.ndarray, **kwargs) -> tuple[bool_mask, info_dict]
METHODS: dict[str, SegFn] = {
    "otsu": segment_otsu,
    "li": segment_li,
    "multiotsu": segment_multiotsu,
    "hysteresis": segment_hysteresis,
    "adaptive": segment_adaptive,
}


def _apply_morph_op(mask: np.ndarray, op: int, radius: int) -> np.ndarray:
    ksize = 2 * int(radius) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    out = cv2.morphologyEx(mask.astype(np.uint8) * 255, op, kernel)
    return out > 0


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
        cleaned = _apply_morph_op(cleaned, cv2.MORPH_CLOSE, close_radius)

    if max_hole_area < 0:
        cleaned = ndi.binary_fill_holes(cleaned)
    elif max_hole_area > 0:
        cleaned = morphology.remove_small_holes(cleaned, max_size=int(max_hole_area))

    if min_object_area > 1:
        cleaned = morphology.remove_small_objects(cleaned, max_size=int(min_object_area) - 1)

    if open_radius > 0:
        cleaned = _apply_morph_op(cleaned, cv2.MORPH_OPEN, open_radius)

    return cleaned


def segment_array(
    gray: np.ndarray,
    method: str = "otsu",
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Segment a single preprocessed uint8 grayscale image into a cleaned binary mask."""
    if method not in METHODS:
        available = ", ".join(sorted(METHODS))
        raise ValueError(f"Unknown segmentation method '{method}'. Available: {available}")

    params = {**DEFAULT_SEGMENT_CFG, **(cfg or {})}
    raw_mask, info = METHODS[method](gray, **params)
    clean_mask = clean_binary_mask(
        raw_mask,
        max_hole_area=int(params["max_hole_area"]),
        min_object_area=int(params["min_object_area"]),
        open_radius=int(params["open_radius"]),
        close_radius=int(params["close_radius"]),
    )
    return {
        "raw_mask": raw_mask,
        "clean_mask": clean_mask,
        "info": info,
    }


def save_preview(
    gray: np.ndarray,
    raw_mask: np.ndarray,
    clean_mask: np.ndarray,
    dst_path: Path,
    title: str = "",
) -> None:
    """Save a 3-panel comparison: Gray | Raw Mask | Cleaned Mask Overlay."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    overlay = np.stack([gray, gray, gray], axis=-1).astype(np.float32)
    cyan = np.array([0.0, 235.0, 255.0], dtype=np.float32)
    fg = clean_mask > 0
    overlay[fg] = 0.65 * overlay[fg] + 0.35 * cyan
    overlay_u8 = np.clip(overlay, 0, 255).astype(np.uint8)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=150)
    axes[0].imshow(gray, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Preprocessed Gray", fontsize=10)
    axes[1].imshow(raw_mask, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Raw Mask", fontsize=10)
    axes[2].imshow(overlay_u8)
    axes[2].set_title("Cleaned Mask Overlay", fontsize=10)
    for ax in axes:
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(dst_path, bbox_inches="tight")
    plt.close(fig)


def resolve_input_dir(meta: dict[str, Any], explicit_input: str | Path | None = None) -> Path:
    """Resolve preprocessed image directory unless overridden by --input."""
    if explicit_input is not None:
        return Path(explicit_input).resolve()
    pre_dir = BASE_DIR / "outputs" / "preprocessed" / meta["name"] / "images"
    if not pre_dir.is_dir() or not list_images(pre_dir):
        raise FileNotFoundError(
            f"Preprocessed images not found at '{pre_dir}'. "
            f"Run 'python preprocess.py configs/{meta['name']}.json' first or pass --input."
        )
    return pre_dir


def run_segment_mask(
    config_path: str | Path,
    method: str | None = None,
    input_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
    preview_count: int = 3,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run binary segmentation over preprocessed images and save 0/255 PNG masks."""
    meta = load_dataset_config(config_path)
    name = meta["name"]
    cfg = {**DEFAULT_SEGMENT_CFG, **(meta.get("segment") or {}), **(overrides or {})}
    seg_method = str(method or cfg.get("method", "otsu"))
    if seg_method not in METHODS:
        available = ", ".join(sorted(METHODS))
        raise ValueError(f"Unknown segmentation method '{seg_method}'. Available: {available}")

    src_dir = resolve_input_dir(meta, explicit_input=input_dir)
    files = list_images(src_dir)
    if limit is not None:
        files = files[:limit]

    out_root = (
        Path(out_dir).resolve()
        if out_dir is not None
        else BASE_DIR / "outputs" / "masks" / name / seg_method
    )
    mask_out_dir = out_root / "images"
    prev_out_dir = out_root / "preview"

    fg_ratios: list[float] = []
    thresholds: list[float] = []
    thresholds_low: list[float] = []
    thresholds_high: list[float] = []
    previews_saved = 0

    for idx, src in enumerate(files):
        gray = load_grayscale_uint8(src)
        res = segment_array(gray, method=seg_method, cfg=cfg)
        clean_mask = res["clean_mask"]
        save_binary_mask_png(clean_mask, mask_out_dir / f"{src.stem}.png")

        info = res["info"]
        fg_ratios.append(float(clean_mask.mean()))
        if "threshold" in info:
            thresholds.append(float(info["threshold"]))
        if "threshold_low" in info and "threshold_high" in info:
            thresholds_low.append(float(info["threshold_low"]))
            thresholds_high.append(float(info["threshold_high"]))

        if idx < preview_count:
            if "threshold_low" in info and "threshold_high" in info:
                thresh_str = f", thr={info['threshold_low']:.1f}/{info['threshold_high']:.1f}"
            elif "threshold" in info:
                thresh_str = f", thr={info['threshold']:.1f}"
            else:
                thresh_str = ""
            save_preview(
                gray,
                res["raw_mask"],
                clean_mask,
                prev_out_dir / f"{src.stem}_mask_preview.png",
                title=(
                    f"{name} | {src.name} | method={seg_method}{thresh_str}, "
                    f"hole<={cfg['max_hole_area']}, obj>={cfg['min_object_area']}"
                ),
            )
            previews_saved += 1

    mean_fg = (sum(fg_ratios) / len(fg_ratios) * 100.0) if fg_ratios else 0.0
    mean_thr = (sum(thresholds) / len(thresholds)) if thresholds else None
    if thresholds_low and thresholds_high:
        mean_low = sum(thresholds_low) / len(thresholds_low)
        mean_high = sum(thresholds_high) / len(thresholds_high)
        thr_msg = f", mean_thresh={mean_low:.1f}/{mean_high:.1f}"
    elif mean_thr is not None:
        thr_msg = f", mean_thresh={mean_thr:.1f}"
    else:
        thr_msg = ""
    print(
        f"[{name}] segmented {len(files)} masks ({seg_method}) -> {mask_out_dir} "
        f"(mean_fg={mean_fg:.2f}%{thr_msg}, previews={previews_saved})"
    )

    return {
        "dataset": name,
        "method": seg_method,
        "count": len(files),
        "input_dir": src_dir,
        "out_root": out_root,
        "masks_dir": mask_out_dir,
        "preview_dir": prev_out_dir,
        "previews_saved": previews_saved,
        "mean_fg_ratio": mean_fg / 100.0,
        "mean_threshold": mean_thr,
        "config": cfg,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Binary foreground segmentation and cleanup.")
    parser.add_argument("config", type=Path, help="Path to dataset config JSON.")
    parser.add_argument("--method", choices=sorted(METHODS), default=None, help="Segmentation method.")
    parser.add_argument("--input", type=Path, default=None, help="Override preprocessed image directory.")
    parser.add_argument("--out", type=Path, default=None, help="Output directory (default: outputs/masks/<name>/<method>).")
    parser.add_argument("--max-hole-area", type=int, default=None, help="Max interior hole area in px (-1=all, 0=none).")
    parser.add_argument("--min-object-area", type=int, default=None, help="Minimum foreground component area in px.")
    parser.add_argument("--open-radius", type=int, default=None, help="Optional morphological open radius.")
    parser.add_argument("--close-radius", type=int, default=None, help="Optional morphological close radius.")
    parser.add_argument("--preview", type=int, default=3, help="Number of comparison previews to save.")
    parser.add_argument("--limit", type=int, default=None, help="Process at most N images.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    overrides: dict[str, Any] = {}
    if args.max_hole_area is not None:
        overrides["max_hole_area"] = args.max_hole_area
    if args.min_object_area is not None:
        overrides["min_object_area"] = args.min_object_area
    if args.open_radius is not None:
        overrides["open_radius"] = args.open_radius
    if args.close_radius is not None:
        overrides["close_radius"] = args.close_radius

    run_segment_mask(
        config_path=args.config,
        method=args.method,
        input_dir=args.input,
        out_dir=args.out,
        overrides=overrides,
        preview_count=args.preview,
        limit=args.limit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
