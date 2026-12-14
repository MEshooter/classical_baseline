"""Lightweight dataset config loader and path/ROI helpers."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
IMAGE_EXTS: set[str] = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}


def resolve_path(path_str: str | Path) -> Path:
    """Resolve a path relative to classical_baseline/ if it is not absolute."""
    p = Path(path_str)
    return p if p.is_absolute() else (BASE_DIR / p).resolve()


def load_dataset_config(config_path: str | Path | dict[str, Any]) -> dict[str, Any]:
    """Load flat dataset JSON config (or dict copy) and normalize paths, ROI, and size_gt."""
    if isinstance(config_path, dict):
        meta = copy.deepcopy(config_path)
        cfg_label = f"<dict:{meta.get('name', 'unnamed')}>"
    else:
        cfg_path = resolve_path(config_path)
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Dataset config not found: {cfg_path}")
        with cfg_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        cfg_label = str(cfg_path)

    if not meta.get("name") or not meta.get("images_dir"):
        raise ValueError(f"Config {cfg_label} must define non-empty 'name' and 'images_dir'.")

    meta["images_dir"] = resolve_path(meta["images_dir"])
    meta["mask_dir"] = resolve_path(meta["mask_dir"]) if meta.get("mask_dir") else None

    raw_sgt = meta.get("size_gt")
    if raw_sgt is None:
        meta["size_gt"] = None
    else:
        sgt = dict(raw_sgt)
        if not sgt.get("dir"):
            raise ValueError(f"Config {cfg_label} 'size_gt' must define a non-empty 'dir'.")
        sgt["dir"] = resolve_path(sgt["dir"])
        sgt.setdefault("format", "json_list")
        sgt.setdefault("list_key", "particles")
        sgt.setdefault("size_key", "size")
        sgt["scale"] = float(sgt.get("scale", 1.0))
        sgt.setdefault("suffix", "")
        meta["size_gt"] = sgt

    raw_roi = meta.get("roi")
    if raw_roi is None:
        meta["roi"] = None
    else:
        if len(raw_roi) != 4:
            raise ValueError(f"Config 'roi' must have 4 elements [x1, y1, x2, y2], got: {raw_roi}")
        meta["roi"] = tuple(int(v) for v in raw_roi)

    has_mask = meta["mask_dir"] is not None
    has_sgt = meta["size_gt"] is not None
    raw_eval = meta.get("evaluate") or {}
    meta["evaluate"] = {
        "pixel_metrics": bool(raw_eval.get("pixel_metrics", has_mask)),
        "instance_metrics": bool(raw_eval.get("instance_metrics", has_mask)),
        "psd_metrics": bool(raw_eval.get("psd_metrics", has_mask or has_sgt)),
        "iou_thresh": float(raw_eval.get("iou_thresh", 0.5)),
    }

    raw_out = meta.get("output") or {}
    meta["output"] = {
        "save_intermediate": bool(raw_out.get("save_intermediate", True)),
        "save_overlay": bool(raw_out.get("save_overlay", True)),
        "save_numbered": bool(raw_out.get("save_numbered", True)),
        "save_per_image_csv": bool(raw_out.get("save_per_image_csv", True)),
        "save_eval_visual": bool(raw_out.get("save_eval_visual", True)),
        "save_eval_matches": bool(raw_out.get("save_eval_matches", True)),
        "preview": int(raw_out.get("preview", 3)),
    }

    return meta


def load_suite_config(suite_path: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load a multi-subset suite config via explicit config list or directory discovery."""
    s_path = resolve_path(suite_path)
    if not s_path.is_file():
        raise FileNotFoundError(f"Suite config not found: {s_path}")
    suite_meta: dict[str, Any] = json.loads(s_path.read_text(encoding="utf-8"))
    suite_name = str(suite_meta.get("name") or s_path.stem)
    suite_meta["name"] = suite_name

    subsets: list[dict[str, Any]] = []
    if suite_meta.get("configs"):
        for cfg_entry in suite_meta["configs"]:
            meta = load_dataset_config(cfg_entry)
            meta.setdefault("subset_label", str(meta["name"]).split("/")[-1])
            subsets.append(meta)
        return suite_meta, subsets

    if not suite_meta.get("base_config") or not suite_meta.get("root_dir"):
        raise ValueError(f"Suite {s_path} must define either 'configs' or ('base_config' + 'root_dir').")

    base_meta = load_dataset_config(suite_meta["base_config"])
    root_dir = resolve_path(suite_meta["root_dir"])
    if not root_dir.is_dir():
        raise FileNotFoundError(f"Suite root_dir not found: {root_dir}")

    img_sub = str(suite_meta.get("images_subpath", ""))
    mask_sub = suite_meta.get("mask_subpath")
    sgt_sub = suite_meta.get("size_gt_subpath")
    prefix = str(suite_meta.get("name_prefix") or suite_name)

    for sub in sorted(p for p in root_dir.iterdir() if p.is_dir()):
        img_dir = (sub / img_sub) if img_sub else sub
        if not img_dir.is_dir() or not list_images(img_dir):
            continue
        item = copy.deepcopy(base_meta)
        item["name"] = f"{prefix}/{sub.name}"
        item["subset_label"] = sub.name
        item["images_dir"] = img_dir
        if mask_sub:
            item["mask_dir"] = sub / str(mask_sub)
        if sgt_sub and item.get("size_gt") is not None:
            item["size_gt"] = dict(item["size_gt"])
            item["size_gt"]["dir"] = sub / str(sgt_sub)
        if isinstance(suite_meta.get("evaluate"), dict):
            item["evaluate"] = {**item.get("evaluate", {}), **suite_meta["evaluate"]}
        if isinstance(suite_meta.get("output"), dict):
            item["output"] = {**item.get("output", {}), **suite_meta["output"]}
        subsets.append(load_dataset_config(item))

    if not subsets:
        raise FileNotFoundError(f"No valid subsets discovered under {root_dir} (images_subpath='{img_sub}').")
    return suite_meta, subsets


def list_images(folder: Path, exts: set[str] | None = None) -> list[Path]:
    """List sorted image files inside a directory."""
    if not folder.is_dir():
        raise FileNotFoundError(f"Image directory not found: {folder}")
    allowed = {e.lower() for e in (exts or IMAGE_EXTS)}
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in allowed)


def require_images(folder: Path, hint: str = "") -> list[Path]:
    """Return sorted image paths in folder or raise FileNotFoundError with an optional hint."""
    if not folder.is_dir():
        suffix = f" {hint}" if hint else ""
        raise FileNotFoundError(f"Directory not found: '{folder}'.{suffix}")
    files = list_images(folder)
    if not files:
        suffix = f" {hint}" if hint else ""
        raise FileNotFoundError(f"No images found in '{folder}'.{suffix}")
    return files


def build_stem_map(folder: Path) -> dict[str, Path]:
    """Map filename stem -> path for all images in folder (empty dict if missing)."""
    return {p.stem: p for p in list_images(folder)} if folder.is_dir() else {}


def validate_roi(roi: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int]:
    """Ensure ROI (x1, y1, x2, y2) stays strictly within image bounds."""
    x1, y1, x2, y2 = roi
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(
            f"ROI {roi} is out of bounds for image size ({width}, {height})."
        )
    return roi


def stage_dir(dataset_name: str, stage: str, *subparts: str) -> Path:
    """Return canonical output directory: outputs/<dataset>/<stage>[/<subparts>...]."""
    path = BASE_DIR / "outputs" / dataset_name / stage
    for part in subparts:
        path = path / part
    return path
