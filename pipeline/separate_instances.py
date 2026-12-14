"""Instance separation module (connected components & distance-transform watershed)."""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path
from typing import Any, Callable

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import scipy.ndimage as ndi
from PIL import Image
from skimage import feature, measure, morphology, segmentation

from utils.dataset import build_stem_map, load_dataset_config, require_images, stage_dir
from utils.image_io import load_binary_mask, load_matching_gray, save_label_png
from utils.viz import render_instance_overlay, save_grid

SepFn = Callable[..., tuple[np.ndarray, dict[str, Any]]]


def filter_and_relabel(labels: np.ndarray, min_area: int = 15) -> np.ndarray:
    """Drop instances smaller than min_area and relabel sequentially to uint16 (1..N)."""
    if labels.size == 0 or int(labels.max()) == 0:
        return np.zeros(labels.shape, dtype=np.uint16)
    counts = np.bincount(labels.ravel())
    keep = counts >= max(1, int(min_area))
    keep[0] = False
    n_kept = int(keep.sum())
    if n_kept == 0:
        return np.zeros(labels.shape, dtype=np.uint16)
    lut = np.zeros(len(counts), dtype=np.int32)
    lut[keep] = np.arange(1, n_kept + 1, dtype=np.int32)
    return lut[labels].astype(np.uint16)


def _smoothed_edt(fg: np.ndarray, sigma: float) -> np.ndarray:
    dist = ndi.distance_transform_edt(fg).astype(np.float32)
    return cv2.GaussianBlur(dist, (0, 0), sigmaX=float(sigma)) if sigma > 0 else dist


def _fill_missing_markers(fg: np.ndarray, dist: np.ndarray, markers: np.ndarray) -> np.ndarray:
    """Ensure every foreground component has at least one watershed seed."""
    comps = measure.label(fg, connectivity=2)
    n_comp = int(comps.max())
    if n_comp == 0:
        return markers
    out = markers.copy()
    seeded = set(np.unique(comps[out > 0]).tolist())
    next_id = int(out.max()) + 1
    for cid in range(1, n_comp + 1):
        if cid not in seeded:
            ys, xs = np.nonzero(comps == cid)
            best = int(np.argmax(dist[ys, xs]))
            out[ys[best], xs[best]] = next_id
            next_id += 1
    return out


def separate_connected(fg: np.ndarray, **cfg: Any) -> tuple[np.ndarray, dict[str, Any]]:
    labels = filter_and_relabel(measure.label(fg > 0, connectivity=2), int(cfg.get("min_area", 15)))
    return labels, {"dist_map": None}


def separate_watershed_edt(fg: np.ndarray, **cfg: Any) -> tuple[np.ndarray, dict[str, Any]]:
    fg_b = fg > 0
    if not fg_b.any():
        return np.zeros(fg_b.shape, dtype=np.uint16), {"dist_map": None}
    dist = _smoothed_edt(fg_b, float(cfg.get("dist_sigma", 1.0)))
    coords = feature.peak_local_max(dist, min_distance=max(1, int(cfg.get("min_distance", 6))), labels=fg_b)
    markers = np.zeros(fg_b.shape, dtype=np.int32)
    if len(coords) > 0:
        markers[coords[:, 0], coords[:, 1]] = np.arange(1, len(coords) + 1, dtype=np.int32)
    markers = _fill_missing_markers(fg_b, dist, markers)
    raw = segmentation.watershed(-dist, markers, mask=fg_b, watershed_line=bool(cfg.get("watershed_line", False)))
    return filter_and_relabel(raw, int(cfg.get("min_area", 15))), {"dist_map": dist}


def separate_watershed_hmax(fg: np.ndarray, **cfg: Any) -> tuple[np.ndarray, dict[str, Any]]:
    fg_b = fg > 0
    if not fg_b.any():
        return np.zeros(fg_b.shape, dtype=np.uint16), {"dist_map": None}
    dist = _smoothed_edt(fg_b, float(cfg.get("dist_sigma", 1.0)))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning, module="skimage")
        hmax = morphology.h_maxima(dist, float(cfg.get("h_max", 1.0)))
    markers = _fill_missing_markers(fg_b, dist, measure.label(hmax & fg_b, connectivity=2))
    raw = segmentation.watershed(-dist, markers, mask=fg_b, watershed_line=bool(cfg.get("watershed_line", False)))
    return filter_and_relabel(raw, int(cfg.get("min_area", 15))), {"dist_map": dist}


METHODS: dict[str, SepFn] = {
    "connected": separate_connected,
    "watershed_edt": separate_watershed_edt,
    "watershed_hmax": separate_watershed_hmax,
}


def separate_mask(fg: np.ndarray, method: str = "watershed_edt", cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Separate touching particles in a binary foreground mask into uint16 instance labels."""
    if method not in METHODS:
        raise ValueError(f"Unknown method '{method}'. Available: {', '.join(sorted(METHODS))}")
    labels, info = METHODS[method](fg > 0, **(cfg or {}))
    return {"labels": labels, "count": int(labels.max()), "info": info}


def run_separate_instances(
    config_path: str | Path | dict[str, Any],
    seg_method: str | None = None,
    method: str | None = None,
    input_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    no_overlay: bool | None = None,
    preview: int | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Separate binary masks into uint16 labels and native-resolution overlays."""
    meta = load_dataset_config(config_path)
    name = meta["name"]
    used_seg = str(seg_method or (meta.get("segment") or {}).get("method", "otsu"))
    sep_cfg = meta.get("separate") or {}
    sep_method = str(method or sep_cfg.get("method", "watershed_edt"))
    out_cfg = meta["output"]
    use_overlay = (not no_overlay) if no_overlay is not None else bool(out_cfg["save_overlay"])
    use_preview = int(out_cfg["preview"]) if preview is None else int(preview)

    src_dir = Path(input_dir).resolve() if input_dir is not None else stage_dir(name, "masks", used_seg, "images")
    files = require_images(src_dir, hint=f"Run 'python run.py configs/{name}.json --steps segment --seg-method {used_seg}' first or pass --input.")
    if limit is not None:
        files = files[:limit]

    tag = f"{used_seg}__{sep_method}"
    out_root = Path(out_dir).resolve() if out_dir is not None else stage_dir(name, "instances", tag)
    labels_dir, overlays_dir, prev_dir = out_root / "labels", out_root / "overlays", out_root / "preview"

    orig_map = build_stem_map(stage_dir(name, "roi", "images") if meta.get("roi") is not None else meta["images_dir"])
    pre_map = build_stem_map(stage_dir(name, "preprocessed", "images"))

    counts: list[int] = []
    overlays_saved = 0
    for idx, src in enumerate(files):
        fg = load_binary_mask(src)
        res = separate_mask(fg, method=sep_method, cfg=sep_cfg)
        labels = res["labels"]
        save_label_png(labels, labels_dir / f"{src.stem}.png")
        counts.append(res["count"])

        gray = (
            load_matching_gray(src.stem, labels.shape, orig_map, pre_map)
            if (use_overlay or idx < use_preview)
            else None
        )

        if use_overlay and gray is not None:
            overlays_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray(render_instance_overlay(gray, labels)).save(overlays_dir / f"{src.stem}_overlay.png")
            overlays_saved += 1

        if idx < use_preview:
            dist = res["info"].get("dist_map")
            save_grid(
                [
                    ("Original Gray" if gray is not None else "Binary Mask", gray if gray is not None else fg.astype(np.uint8) * 255, "gray"),
                    ("Smoothed EDT" if dist is not None else "Binary Mask", dist if dist is not None else fg.astype(np.float32), "magma" if dist is not None else "gray"),
                    (f"Overlay on Original (n={res['count']})" if gray is not None else f"Instances (n={res['count']})", render_instance_overlay(gray, labels), None),
                ],
                prev_dir / f"{src.stem}_instances.png",
                title=f"{name} | {src.name} | {tag} (n={res['count']}, min_dist={sep_cfg.get('min_distance', 6)})",
            )

    total = sum(counts)
    mean_c = (total / len(counts)) if counts else 0.0
    print(f"[{name}] separated {len(files)} images ({tag}) -> {labels_dir} (total={total}, mean={mean_c:.1f}/img, overlays={overlays_saved}, previews={min(use_preview, len(files))})")
    return {"dataset": name, "tag": tag, "count": len(files), "total_particles": total, "labels_dir": labels_dir, "out_root": out_root}


def main() -> int:
    parser = argparse.ArgumentParser(description="Separate touching particles into uint16 instance labels.")
    parser.add_argument("config", type=Path, help="Path to dataset config JSON.")
    parser.add_argument("--seg-method", default=None, help="Binary mask method subdir to read from.")
    parser.add_argument("--method", choices=sorted(METHODS), default=None, help="Separation method.")
    parser.add_argument("--input", type=Path, default=None, help="Override binary mask directory.")
    parser.add_argument("--out", type=Path, default=None, help="Output directory (default: outputs/<name>/instances/<seg>__<sep>).")
    parser.add_argument("--no-overlay", action="store_true", default=None, help="Skip saving native-resolution overlay images.")
    parser.add_argument("--preview", type=int, default=None, help="Number of 3-panel previews to save.")
    parser.add_argument("--limit", type=int, default=None, help="Process at most N masks.")
    args = parser.parse_args()
    run_separate_instances(
        args.config,
        seg_method=args.seg_method,
        method=args.method,
        input_dir=args.input,
        out_dir=args.out,
        no_overlay=args.no_overlay,
        preview=args.preview,
        limit=args.limit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
