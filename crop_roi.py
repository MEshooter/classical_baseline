"""Standalone ROI cropping module (preserves original image mode and bit depth)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from PIL import Image

from utils.dataset import BASE_DIR, list_images, load_dataset_config, validate_roi


def crop_single_image(
    src_path: Path, dst_path: Path, roi: tuple[int, int, int, int]
) -> dict[str, Any]:
    """Crop one image file by ROI and save without altering color mode or palette."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_path) as img:
        src_size = img.size
        src_mode = img.mode
        box = validate_roi(roi, src_size[0], src_size[1])
        cropped = img.crop(box)
        cropped.save(dst_path)
        return {
            "name": src_path.name,
            "src_size": src_size,
            "dst_size": cropped.size,
            "mode": cropped.mode,
            "src_mode": src_mode,
        }


def crop_folder(
    src_dir: Path, dst_dir: Path, roi: tuple[int, int, int, int]
) -> dict[str, Any]:
    """Crop all supported images in src_dir into dst_dir."""
    files = list_images(src_dir)
    sample: dict[str, Any] | None = None
    for idx, src in enumerate(files):
        info = crop_single_image(src, dst_dir / src.name, roi)
        if idx == 0:
            sample = info
    return {
        "count": len(files),
        "dst_dir": dst_dir,
        "sample": sample,
    }


def run_crop_roi(
    config_path: str | Path,
    out_dir: str | Path | None = None,
    with_mask: bool = False,
) -> dict[str, Any]:
    """Run ROI cropping from a flat dataset JSON config."""
    meta = load_dataset_config(config_path)
    name = meta["name"]
    roi = meta["roi"]

    if roi is None:
        print(f"[{name}] 数据集未配置 ROI，无需裁切。")
        return {"dataset": name, "skipped": True}

    out_root = Path(out_dir).resolve() if out_dir is not None else BASE_DIR / "outputs" / "roi" / name

    img_res = crop_folder(meta["images_dir"], out_root / "images", roi)
    s = img_res["sample"]
    sample_msg = f" | sample: {s['src_size']}({s['src_mode']}) -> {s['dst_size']}({s['mode']})" if s else ""
    print(f"[{name}] images: cropped {img_res['count']} files -> {img_res['dst_dir']}{sample_msg}")

    mask_res: dict[str, Any] | None = None
    if with_mask and meta.get("mask_dir") is not None and meta.get("mask_apply_roi"):
        mask_res = crop_folder(meta["mask_dir"], out_root / "masks", roi)
        ms = mask_res["sample"]
        m_msg = f" | sample: {ms['src_size']}({ms['src_mode']}) -> {ms['dst_size']}({ms['mode']})" if ms else ""
        print(f"[{name}] masks:  cropped {mask_res['count']} files -> {mask_res['dst_dir']}{m_msg}")

    return {
        "dataset": name,
        "skipped": False,
        "roi": roi,
        "out_root": out_root,
        "images": img_res,
        "masks": mask_res,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Crop dataset images (and masks) by ROI.")
    parser.add_argument("config", type=Path, help="Path to dataset config JSON.")
    parser.add_argument("--out", type=Path, default=None, help="Output directory (default: outputs/roi/<name>).")
    parser.add_argument("--with-mask", action="store_true", help="Also crop mask_dir when mask_apply_roi is true.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    run_crop_roi(args.config, out_dir=args.out, with_mask=args.with_mask)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
