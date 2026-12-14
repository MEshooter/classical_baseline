"""Safe grayscale conversion, background flattening, and edge-preserving denoising."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from utils.dataset import load_dataset_config, require_images, stage_dir
from utils.image_io import load_grayscale_uint8, save_grayscale_png
from utils.viz import save_grid


def preprocess_array(
    gray: np.ndarray, cfg: dict[str, Any], polarity: str = "bright"
) -> dict[str, np.ndarray]:
    """Run polarity normalization, background correction, denoising, and optional CLAHE."""
    if polarity == "bright":
        raw_norm = gray
    elif polarity == "dark":
        raw_norm = (255 - gray).astype(np.uint8)
    else:
        raise ValueError(f"Unsupported foreground_polarity '{polarity}'; expected 'bright' or 'dark'.")

    bg_method = str(cfg.get("bg_method", "tophat"))
    bg_radius = int(cfg.get("bg_radius", 45))
    if bg_method == "none" or bg_radius <= 0:
        bg_corr = raw_norm
    elif bg_method == "tophat":
        k = 2 * bg_radius + 1
        bg_corr = cv2.morphologyEx(raw_norm, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    elif bg_method == "gaussian":
        bg_corr = cv2.subtract(raw_norm, cv2.GaussianBlur(raw_norm, (0, 0), sigmaX=float(bg_radius)))
    else:
        raise ValueError(f"Unsupported bg_method '{bg_method}'.")

    dn_method = str(cfg.get("denoise_method", "median"))
    dn_ksize = int(cfg.get("denoise_ksize", 3))
    if dn_method == "none" or dn_ksize <= 1:
        denoised = bg_corr
    elif dn_method == "median":
        denoised = cv2.medianBlur(bg_corr, dn_ksize)
    elif dn_method == "gaussian":
        denoised = cv2.GaussianBlur(bg_corr, (dn_ksize, dn_ksize), sigmaX=0)
    elif dn_method == "bilateral":
        denoised = cv2.bilateralFilter(
            bg_corr, d=dn_ksize, sigmaColor=float(cfg.get("sigma_color", 30.0)), sigmaSpace=float(cfg.get("sigma_space", 5.0))
        )
    else:
        raise ValueError(f"Unsupported denoise_method '{dn_method}'.")

    final = denoised
    if cfg.get("clahe", False):
        grid = int(cfg.get("clahe_grid", 8))
        final = cv2.createCLAHE(clipLimit=float(cfg.get("clahe_clip", 2.0)), tileGridSize=(grid, grid)).apply(denoised)

    return {"raw_gray": raw_norm, "bg_corrected": bg_corr, "final": final}


def run_preprocess(
    config_path: str | Path | dict[str, Any],
    input_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    preview: int | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Preprocess dataset images into 8-bit grayscale PNGs and comparison previews."""
    meta = load_dataset_config(config_path)
    name = meta["name"]
    cfg = meta.get("preprocess") or {}
    polarity = str(meta.get("foreground_polarity", "bright"))
    use_preview = int(meta["output"]["preview"]) if preview is None else int(preview)

    if input_dir is not None:
        src_dir = Path(input_dir).resolve()
    elif meta.get("roi") is not None:
        src_dir = stage_dir(name, "roi", "images")
    else:
        src_dir = meta["images_dir"]
    files = require_images(src_dir, hint=f"Run 'python run.py configs/{name}.json --steps roi' first or pass --input.")
    if limit is not None:
        files = files[:limit]

    out_root = Path(out_dir).resolve() if out_dir is not None else stage_dir(name, "preprocessed")
    img_out_dir, prev_out_dir = out_root / "images", out_root / "preview"

    for idx, src in enumerate(files):
        stages = preprocess_array(load_grayscale_uint8(src), cfg=cfg, polarity=polarity)
        save_grayscale_png(stages["final"], img_out_dir / f"{src.stem}.png")
        if idx < use_preview:
            save_grid(
                [
                    ("Raw Gray (uint8)", stages["raw_gray"], "gray"),
                    ("Background Corrected", stages["bg_corrected"], "gray"),
                    ("Final Preprocessed", stages["final"], "gray"),
                ],
                prev_out_dir / f"{src.stem}_compare.png",
                title=f"{name} | {src.name} (bg={cfg.get('bg_method')}:{cfg.get('bg_radius')}, denoise={cfg.get('denoise_method')}:{cfg.get('denoise_ksize')})",
            )

    print(f"[{name}] preprocessed {len(files)} images -> {img_out_dir} (previews={min(use_preview, len(files))})")
    return {"dataset": name, "count": len(files), "images_dir": img_out_dir, "out_root": out_root}


def main() -> int:
    parser = argparse.ArgumentParser(description="Safe grayscale conversion and image preprocessing.")
    parser.add_argument("config", type=Path, help="Path to dataset config JSON.")
    parser.add_argument("--input", type=Path, default=None, help="Override input image directory.")
    parser.add_argument("--out", type=Path, default=None, help="Output directory (default: outputs/<name>/preprocessed).")
    parser.add_argument("--preview", type=int, default=None, help="Number of comparison previews to save.")
    parser.add_argument("--limit", type=int, default=None, help="Process at most N images.")
    args = parser.parse_args()
    run_preprocess(args.config, input_dir=args.input, out_dir=args.out, preview=args.preview, limit=args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
