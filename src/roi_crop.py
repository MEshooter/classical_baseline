"""Standalone ROI cropping utilities preserving original image mode and bit depth."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from PIL import Image

from src.dataset_meta import DEFAULT_IMAGE_EXTENSIONS, DatasetMeta, ROISpec


def crop_pil_image(
    img: Image.Image, roi: ROISpec | None
) -> tuple[Image.Image, tuple[int, int, int, int] | None]:
    """Crop a PIL Image according to ``roi`` without altering color mode or palette."""
    if roi is None or not roi.enabled:
        return img, None
    width, height = img.size
    box = roi.resolve_box(width, height)
    if box is None:
        return img, None
    return img.crop(box), box


def crop_image_file(
    src_path: str | Path,
    dst_path: str | Path,
    roi: ROISpec | None,
    copy_if_no_roi: bool = False,
) -> dict[str, Any]:
    """Crop a single image file to ROI (or copy/skip when ROI is disabled)."""
    src = Path(src_path)
    dst = Path(dst_path)

    with Image.open(src) as img:
        src_size = [int(img.size[0]), int(img.size[1])]
        src_mode = img.mode

        if roi is None or not roi.enabled:
            if copy_if_no_roi:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                return {
                    "src_path": str(src),
                    "dst_path": str(dst),
                    "src_size": src_size,
                    "dst_size": src_size,
                    "src_mode": src_mode,
                    "dst_mode": src_mode,
                    "crop_box": None,
                    "action": "copied",
                }
            return {
                "src_path": str(src),
                "dst_path": None,
                "src_size": src_size,
                "dst_size": None,
                "src_mode": src_mode,
                "dst_mode": None,
                "crop_box": None,
                "action": "skipped",
            }

        cropped, box = crop_pil_image(img, roi)
        dst.parent.mkdir(parents=True, exist_ok=True)
        # Preserve original mode (e.g., mode='P' palette, 'L', 'RGB', 'I;16').
        cropped.save(dst)
        dst_size = [int(cropped.size[0]), int(cropped.size[1])]
        dst_mode = cropped.mode

    return {
        "src_path": str(src),
        "dst_path": str(dst),
        "src_size": src_size,
        "dst_size": dst_size,
        "src_mode": src_mode,
        "dst_mode": dst_mode,
        "crop_box": list(box) if box is not None else None,
        "action": "cropped",
    }


def crop_directory(
    input_path: str | Path,
    output_dir: str | Path,
    roi: ROISpec | None,
    extensions: tuple[str, ...] = DEFAULT_IMAGE_EXTENSIONS,
    recursive: bool = False,
    copy_if_no_roi: bool = False,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Crop a directory of images (or a single file) into ``output_dir``."""
    in_path = Path(input_path)
    out_dir = Path(output_dir)

    if not in_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {in_path}")

    if in_path.is_file():
        dst = out_dir / in_path.name
        return [crop_image_file(in_path, dst, roi, copy_if_no_roi=copy_if_no_roi)]

    ext_set = {e.lower() for e in extensions}
    iterator = in_path.rglob("*") if recursive else in_path.iterdir()
    files = sorted(p for p in iterator if p.is_file() and p.suffix.lower() in ext_set)
    if limit is not None:
        files = files[:limit]

    records: list[dict[str, Any]] = []
    for src in files:
        rel = src.relative_to(in_path) if recursive else Path(src.name)
        records.append(crop_image_file(src, out_dir / rel, roi, copy_if_no_roi=copy_if_no_roi))
    return records


def _summarize_actions(records: list[dict[str, Any]]) -> dict[str, int]:
    counts = {"total": len(records), "cropped": 0, "copied": 0, "skipped": 0}
    for rec in records:
        act = rec.get("action")
        if act in counts:
            counts[act] += 1
    return counts


def crop_dataset_roi(
    meta: DatasetMeta,
    output_root: str | Path,
    include_masks: bool = False,
    copy_if_no_roi: bool = False,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run ROI cropping on a dataset described by ``DatasetMeta`` and write a manifest."""
    out_root = Path(output_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    image_paths = meta.list_image_paths()
    if limit is not None:
        image_paths = image_paths[:limit]

    images_out_dir = out_root / "images"
    images_base = meta.images_dir
    image_records: list[dict[str, Any]] = []
    for src in image_paths:
        rel = src.relative_to(images_base) if meta.images.recursive else Path(src.name)
        rec = crop_image_file(
            src, images_out_dir / rel, meta.roi, copy_if_no_roi=copy_if_no_roi
        )
        image_records.append(rec)

    mask_results: dict[str, Any] = {}
    if include_masks:
        for mask in meta.masks:
            mask_paths = meta.list_mask_paths(mask)
            if limit is not None:
                mask_paths = mask_paths[:limit]

            effective_roi = meta.roi if (meta.has_roi and mask.apply_roi) else None
            mask_out_dir = out_root / "masks" / mask.name
            records: list[dict[str, Any]] = []
            for m_src in mask_paths:
                rec = crop_image_file(
                    m_src,
                    mask_out_dir / m_src.name,
                    effective_roi,
                    copy_if_no_roi=copy_if_no_roi,
                )
                records.append(rec)

            mask_results[mask.name] = {
                "apply_roi": mask.apply_roi,
                "connectivity": mask.connectivity,
                "counts": _summarize_actions(records),
                "records": records,
            }

    manifest: dict[str, Any] = {
        "dataset": meta.name,
        "config_path": str(meta.config_path) if meta.config_path else None,
        "root_dir": str(meta.root_dir),
        "output_root": str(out_root),
        "roi": meta.roi.to_dict() if meta.roi is not None else None,
        "images": {
            "counts": _summarize_actions(image_records),
            "records": image_records,
        },
        "masks": mask_results,
    }

    manifest_path = out_root / "roi_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    manifest["manifest_path"] = str(manifest_path)
    return manifest
