"""Safe grayscale conversion, background flattening, and edge-preserving denoising."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from utils.dataset import BASE_DIR, list_images, load_dataset_config
from utils.image_io import load_grayscale_uint8, save_grayscale_png

DEFAULT_PREPROCESS_CFG: dict[str, Any] = {
    "bg_method": "tophat",
    "bg_radius": 45,
    "denoise_method": "median",
    "denoise_ksize": 3,
    "clahe": False,
    "clahe_clip": 2.0,
    "clahe_grid": 8,
    "sigma_color": 30.0,
    "sigma_space": 5.0,
}


def normalize_polarity(gray: np.ndarray, polarity: str = "bright") -> np.ndarray:
    """Ensure particles are bright on dark background."""
    if polarity == "bright":
        return gray
    if polarity == "dark":
        return (255 - gray).astype(np.uint8)
    raise ValueError(f"Unsupported foreground_polarity '{polarity}'; expected 'bright' or 'dark'.")


def correct_background(gray: np.ndarray, method: str = "tophat", radius: int = 45) -> np.ndarray:
    """Flatten uneven illumination background."""
    if method == "none" or radius <= 0:
        return gray
    if method == "tophat":
        ksize = 2 * int(radius) + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        return cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    if method == "gaussian":
        bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=float(radius))
        return cv2.subtract(gray, bg)
    raise ValueError(f"Unsupported bg_method '{method}'; expected 'none', 'tophat', or 'gaussian'.")


def denoise_image(
    gray: np.ndarray,
    method: str = "median",
    ksize: int = 3,
    sigma_color: float = 30.0,
    sigma_space: float = 5.0,
) -> np.ndarray:
    """Apply denoising while preserving particle edges."""
    if method == "none" or ksize <= 1:
        return gray
    if method in ("median", "gaussian"):
        k = int(ksize)
        if k < 3 or k % 2 == 0:
            raise ValueError(f"Kernel size for '{method}' must be an odd integer >= 3, got {k}.")
        if method == "median":
            return cv2.medianBlur(gray, k)
        return cv2.GaussianBlur(gray, (k, k), sigmaX=0)
    if method == "bilateral":
        d = int(ksize) if int(ksize) > 0 else 5
        return cv2.bilateralFilter(gray, d=d, sigmaColor=float(sigma_color), sigmaSpace=float(sigma_space))
    raise ValueError(
        f"Unsupported denoise_method '{method}'; expected 'none', 'median', 'bilateral', or 'gaussian'."
    )


def enhance_contrast(
    gray: np.ndarray, use_clahe: bool = False, clip_limit: float = 2.0, tile_grid: int = 8
) -> np.ndarray:
    """Optionally apply CLAHE contrast enhancement."""
    if not use_clahe:
        return gray
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile_grid), int(tile_grid)))
    return clahe.apply(gray)


def preprocess_array(
    gray: np.ndarray, cfg: dict[str, Any] | None = None, polarity: str = "bright"
) -> dict[str, np.ndarray]:
    """Run polarity normalization, background correction, denoising, and optional CLAHE."""
    params = {**DEFAULT_PREPROCESS_CFG, **(cfg or {})}
    raw_norm = normalize_polarity(gray, polarity=polarity)
    bg_corr = correct_background(
        raw_norm, method=str(params["bg_method"]), radius=int(params["bg_radius"])
    )
    denoised = denoise_image(
        bg_corr,
        method=str(params["denoise_method"]),
        ksize=int(params["denoise_ksize"]),
        sigma_color=float(params["sigma_color"]),
        sigma_space=float(params["sigma_space"]),
    )
    final = enhance_contrast(
        denoised,
        use_clahe=bool(params["clahe"]),
        clip_limit=float(params["clahe_clip"]),
        tile_grid=int(params["clahe_grid"]),
    )
    return {
        "raw_gray": raw_norm,
        "bg_corrected": bg_corr,
        "final": final,
    }


def save_preview(stages: dict[str, np.ndarray], dst_path: Path, title: str = "") -> None:
    """Save a side-by-side preview of raw grayscale, background-corrected, and final images."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=150)
    panels = [
        ("Raw Gray (uint8)", stages["raw_gray"]),
        ("Background Corrected", stages["bg_corrected"]),
        ("Final Preprocessed", stages["final"]),
    ]
    for ax, (label, arr) in zip(axes, panels):
        ax.imshow(arr, cmap="gray", vmin=0, vmax=255)
        ax.set_title(label, fontsize=10)
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(dst_path, bbox_inches="tight")
    plt.close(fig)


def resolve_input_dir(meta: dict[str, Any], explicit_input: str | Path | None = None) -> Path:
    """Resolve preprocessing input directory (ROI output if dataset has ROI, else raw images_dir)."""
    if explicit_input is not None:
        return Path(explicit_input).resolve()
    if meta.get("roi") is not None:
        roi_dir = BASE_DIR / "outputs" / "roi" / meta["name"] / "images"
        if not roi_dir.is_dir() or not list_images(roi_dir):
            raise FileNotFoundError(
                f"ROI images not found at '{roi_dir}'. "
                f"Run 'python crop_roi.py configs/{meta['name']}.json' first or pass --input."
            )
        return roi_dir
    return meta["images_dir"]


def run_preprocess(
    config_path: str | Path,
    input_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
    preview_count: int = 3,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run preprocessing over a dataset and save 8-bit grayscale PNGs + comparison previews."""
    meta = load_dataset_config(config_path)
    name = meta["name"]
    polarity = str(meta.get("foreground_polarity", "bright"))
    cfg = {**DEFAULT_PREPROCESS_CFG, **(meta.get("preprocess") or {}), **(overrides or {})}

    src_dir = resolve_input_dir(meta, explicit_input=input_dir)
    files = list_images(src_dir)
    if limit is not None:
        files = files[:limit]

    out_root = (
        Path(out_dir).resolve() if out_dir is not None else BASE_DIR / "outputs" / "preprocessed" / name
    )
    img_out_dir = out_root / "images"
    prev_out_dir = out_root / "preview"

    previews_saved = 0
    for idx, src in enumerate(files):
        gray = load_grayscale_uint8(src)
        stages = preprocess_array(gray, cfg=cfg, polarity=polarity)
        save_grayscale_png(stages["final"], img_out_dir / f"{src.stem}.png")
        if idx < preview_count:
            save_preview(
                stages,
                prev_out_dir / f"{src.stem}_compare.png",
                title=f"{name} | {src.name} (bg={cfg['bg_method']}:{cfg['bg_radius']}, denoise={cfg['denoise_method']}:{cfg['denoise_ksize']})",
            )
            previews_saved += 1

    print(
        f"[{name}] preprocessed {len(files)} images from {src_dir} -> {img_out_dir} "
        f"(previews={previews_saved}, bg={cfg['bg_method']}:{cfg['bg_radius']}, "
        f"denoise={cfg['denoise_method']}:{cfg['denoise_ksize']}, clahe={cfg['clahe']})"
    )
    return {
        "dataset": name,
        "count": len(files),
        "input_dir": src_dir,
        "out_root": out_root,
        "images_dir": img_out_dir,
        "preview_dir": prev_out_dir,
        "previews_saved": previews_saved,
        "config": cfg,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Safe grayscale conversion and image preprocessing.")
    parser.add_argument("config", type=Path, help="Path to dataset config JSON.")
    parser.add_argument("--input", type=Path, default=None, help="Override input image directory.")
    parser.add_argument("--out", type=Path, default=None, help="Output directory (default: outputs/preprocessed/<name>).")
    parser.add_argument("--bg-method", choices=["none", "tophat", "gaussian"], default=None)
    parser.add_argument("--bg-radius", type=int, default=None)
    parser.add_argument("--denoise-method", choices=["none", "median", "bilateral", "gaussian"], default=None)
    parser.add_argument("--denoise-ksize", type=int, default=None)
    parser.add_argument("--clahe", action="store_true", help="Enable CLAHE contrast enhancement.")
    parser.add_argument("--preview", type=int, default=3, help="Number of comparison previews to save.")
    parser.add_argument("--limit", type=int, default=None, help="Process at most N images.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    overrides: dict[str, Any] = {}
    if args.bg_method is not None:
        overrides["bg_method"] = args.bg_method
    if args.bg_radius is not None:
        overrides["bg_radius"] = args.bg_radius
    if args.denoise_method is not None:
        overrides["denoise_method"] = args.denoise_method
    if args.denoise_ksize is not None:
        overrides["denoise_ksize"] = args.denoise_ksize
    if args.clahe:
        overrides["clahe"] = True

    run_preprocess(
        config_path=args.config,
        input_dir=args.input,
        out_dir=args.out,
        overrides=overrides,
        preview_count=args.preview,
        limit=args.limit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
