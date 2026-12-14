"""Standalone ROI cropping module (preserves original image mode and bit depth)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image

from utils.dataset import list_images, load_dataset_config, stage_dir, validate_roi


def crop_folder(src_dir: Path, dst_dir: Path, roi: tuple[int, int, int, int]) -> int:
    """Crop all supported images in src_dir into dst_dir without altering color mode."""
    files = list_images(src_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    for src in files:
        with Image.open(src) as img:
            box = validate_roi(roi, img.size[0], img.size[1])
            img.crop(box).save(dst_dir / src.name)
    return len(files)


def run_crop_roi(
    config_path: str | Path,
    out_dir: str | Path | None = None,
    with_mask: bool = False,
) -> dict[str, Any]:
    """Run ROI cropping from a flat dataset JSON config."""
    meta = load_dataset_config(config_path)
    name, roi = meta["name"], meta["roi"]
    if roi is None:
        print(f"[{name}] 数据集未配置 ROI，无需裁切。")
        return {"dataset": name, "skipped": True}

    out_root = Path(out_dir).resolve() if out_dir is not None else stage_dir(name, "roi")
    n_img = crop_folder(meta["images_dir"], out_root / "images", roi)
    print(f"[{name}] images: cropped {n_img} files -> {out_root / 'images'} (roi={roi})")

    n_mask = 0
    if with_mask and meta.get("mask_dir") is not None and meta.get("mask_apply_roi"):
        n_mask = crop_folder(meta["mask_dir"], out_root / "masks", roi)
        print(f"[{name}] masks:  cropped {n_mask} files -> {out_root / 'masks'} (roi={roi})")

    return {"dataset": name, "skipped": False, "images": n_img, "masks": n_mask, "out_root": out_root}


def main() -> int:
    parser = argparse.ArgumentParser(description="Crop dataset images (and masks) by ROI.")
    parser.add_argument("config", type=Path, help="Path to dataset config JSON.")
    parser.add_argument("--out", type=Path, default=None, help="Output directory (default: outputs/<name>/roi).")
    parser.add_argument("--with-mask", action="store_true", help="Also crop mask_dir when mask_apply_roi is true.")
    args = parser.parse_args()
    run_crop_roi(args.config, out_dir=args.out, with_mask=args.with_mask)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
