"""Lightweight dataset config loader and path/ROI helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
IMAGE_EXTS: set[str] = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}


def resolve_path(path_str: str | Path) -> Path:
    """Resolve a path relative to classical_baseline/ if it is not absolute."""
    p = Path(path_str)
    return p if p.is_absolute() else (BASE_DIR / p).resolve()


def load_dataset_config(config_path: str | Path) -> dict[str, Any]:
    """Load flat dataset JSON config and normalize paths and ROI."""
    cfg_path = resolve_path(config_path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Dataset config not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        meta: dict[str, Any] = json.load(f)

    if not meta.get("name") or not meta.get("images_dir"):
        raise ValueError(f"Config {cfg_path} must define non-empty 'name' and 'images_dir'.")

    meta["images_dir"] = resolve_path(meta["images_dir"])
    meta["mask_dir"] = resolve_path(meta["mask_dir"]) if meta.get("mask_dir") else None

    raw_roi = meta.get("roi")
    if raw_roi is None:
        meta["roi"] = None
    else:
        if len(raw_roi) != 4:
            raise ValueError(f"Config 'roi' must have 4 elements [x1, y1, x2, y2], got: {raw_roi}")
        meta["roi"] = tuple(int(v) for v in raw_roi)

    return meta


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
