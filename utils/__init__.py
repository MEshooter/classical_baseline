"""Shared utilities for classical_baseline."""

from utils.dataset import (
    BASE_DIR,
    IMAGE_EXTS,
    build_stem_map,
    list_images,
    load_dataset_config,
    require_images,
    resolve_path,
    stage_dir,
    validate_roi,
)
from utils.image_io import (
    load_binary_mask,
    load_grayscale_uint8,
    load_label_png,
    load_matching_gray,
    save_binary_mask_png,
    save_grayscale_png,
    save_label_png,
)
from utils.viz import (
    render_instance_overlay,
    render_mask_overlay,
    save_ablation_chart,
    save_eval_overlay,
    save_grid,
    save_numbered_overlay,
    save_psd_comparison,
    save_size_distribution,
)

__all__ = [
    "BASE_DIR",
    "IMAGE_EXTS",
    "build_stem_map",
    "list_images",
    "load_dataset_config",
    "require_images",
    "resolve_path",
    "stage_dir",
    "validate_roi",
    "load_binary_mask",
    "load_grayscale_uint8",
    "load_label_png",
    "load_matching_gray",
    "save_binary_mask_png",
    "save_grayscale_png",
    "save_label_png",
    "render_instance_overlay",
    "render_mask_overlay",
    "save_ablation_chart",
    "save_eval_overlay",
    "save_grid",
    "save_numbered_overlay",
    "save_psd_comparison",
    "save_size_distribution",
]
