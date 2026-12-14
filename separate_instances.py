"""Instance separation module (connected components & distance-transform watershed)."""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Any, Callable

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.ndimage as ndi
from PIL import Image
from skimage import feature, measure, morphology, segmentation

from utils.dataset import list_images, load_dataset_config, stage_dir
from utils.image_io import load_binary_mask, load_grayscale_uint8, save_label_png

DEFAULT_SEPARATE_CFG: dict[str, Any] = {
    "method": "watershed_edt",
    "dist_sigma": 1.0,
    "min_distance": 6,
    "h_max": 1.0,
    "min_area": 15,
    "watershed_line": False,
}

SepFn = Callable[..., tuple[np.ndarray, dict[str, Any]]]


def filter_and_relabel(labels: np.ndarray, min_area: int = 15) -> np.ndarray:
    """Drop instances smaller than min_area and relabel sequentially to uint16 (1..N)."""
    max_id = int(labels.max()) if labels.size else 0
    if max_id == 0:
        return np.zeros(labels.shape, dtype=np.uint16)

    counts = np.bincount(labels.ravel())
    keep = counts >= max(1, int(min_area))
    keep[0] = False
    lut = np.zeros(len(counts), dtype=np.int32)
    n_kept = int(keep.sum())
    if n_kept == 0:
        return np.zeros(labels.shape, dtype=np.uint16)
    lut[keep] = np.arange(1, n_kept + 1, dtype=np.int32)
    return lut[labels].astype(np.uint16)


def _compute_smoothed_edt(fg: np.ndarray, dist_sigma: float) -> np.ndarray:
    dist = ndi.distance_transform_edt(fg).astype(np.float32)
    if dist_sigma > 0:
        dist = cv2.GaussianBlur(dist, (0, 0), sigmaX=float(dist_sigma))
    return dist


def _ensure_component_markers(
    fg: np.ndarray, dist: np.ndarray, markers: np.ndarray
) -> np.ndarray:
    """Ensure every foreground connected component has at least one marker seed."""
    comp_labels = measure.label(fg, connectivity=2)
    n_comp = int(comp_labels.max())
    if n_comp == 0:
        return markers

    out = markers.copy()
    next_id = int(out.max()) + 1
    seeded_comps = set(np.unique(comp_labels[out > 0]).tolist())
    for cid in range(1, n_comp + 1):
        if cid in seeded_comps:
            continue
        comp_mask = comp_labels == cid
        ys, xs = np.nonzero(comp_mask)
        best_idx = int(np.argmax(dist[ys, xs]))
        out[ys[best_idx], xs[best_idx]] = next_id
        next_id += 1
    return out


def separate_connected(fg: np.ndarray, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
    """Baseline without touching-particle splitting (8-connected components)."""
    min_area = int(kwargs.get("min_area", 15))
    raw_labels = measure.label(fg > 0, connectivity=2)
    labels = filter_and_relabel(raw_labels, min_area=min_area)
    return labels, {"dist_map": None, "n_seeds": int(labels.max())}


def separate_watershed_edt(fg: np.ndarray, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
    """Euclidean distance transform + local-maxima marker-controlled watershed."""
    fg_bool = fg > 0
    if not fg_bool.any():
        return np.zeros(fg_bool.shape, dtype=np.uint16), {"dist_map": None, "n_seeds": 0}

    dist_sigma = float(kwargs.get("dist_sigma", 1.0))
    min_distance = max(1, int(kwargs.get("min_distance", 6)))
    min_area = int(kwargs.get("min_area", 15))
    ws_line = bool(kwargs.get("watershed_line", False))

    dist = _compute_smoothed_edt(fg_bool, dist_sigma)
    coords = feature.peak_local_max(dist, min_distance=min_distance, labels=fg_bool)
    markers = np.zeros(fg_bool.shape, dtype=np.int32)
    if len(coords) > 0:
        markers[coords[:, 0], coords[:, 1]] = np.arange(1, len(coords) + 1, dtype=np.int32)
    markers = _ensure_component_markers(fg_bool, dist, markers)

    raw_labels = segmentation.watershed(-dist, markers, mask=fg_bool, watershed_line=ws_line)
    labels = filter_and_relabel(raw_labels, min_area=min_area)
    return labels, {"dist_map": dist, "n_seeds": int(markers.max())}


def separate_watershed_hmax(fg: np.ndarray, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
    """H-maxima suppressed distance transform + marker-controlled watershed."""
    fg_bool = fg > 0
    if not fg_bool.any():
        return np.zeros(fg_bool.shape, dtype=np.uint16), {"dist_map": None, "n_seeds": 0}

    dist_sigma = float(kwargs.get("dist_sigma", 1.0))
    h_max = float(kwargs.get("h_max", 1.0))
    min_area = int(kwargs.get("min_area", 15))
    ws_line = bool(kwargs.get("watershed_line", False))

    dist = _compute_smoothed_edt(fg_bool, dist_sigma)
    # Suppress skimage grayreconstruct internal NumPy 2.5 DeprecationWarning
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning, module="skimage")
        hmax = morphology.h_maxima(dist, h_max)
    markers = measure.label(hmax & fg_bool, connectivity=2)
    markers = _ensure_component_markers(fg_bool, dist, markers)

    raw_labels = segmentation.watershed(-dist, markers, mask=fg_bool, watershed_line=ws_line)
    labels = filter_and_relabel(raw_labels, min_area=min_area)
    return labels, {"dist_map": dist, "n_seeds": int(markers.max())}


# Registry for instance separation methods.
# New methods only need signature: fn(fg: np.ndarray, **kwargs) -> tuple[uint16_labels, info_dict]
METHODS: dict[str, SepFn] = {
    "connected": separate_connected,
    "watershed_edt": separate_watershed_edt,
    "watershed_hmax": separate_watershed_hmax,
}


def separate_mask(
    fg: np.ndarray,
    method: str = "watershed_edt",
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Separate touching particles in a binary foreground mask into uint16 instance labels."""
    if method not in METHODS:
        available = ", ".join(sorted(METHODS))
        raise ValueError(f"Unknown separation method '{method}'. Available: {available}")

    params = {**DEFAULT_SEPARATE_CFG, **(cfg or {})}
    labels, info = METHODS[method](fg > 0, **params)
    return {
        "labels": labels,
        "count": int(labels.max()),
        "info": info,
    }


def _build_stem_map(folder: Path) -> dict[str, Path]:
    if not folder.is_dir():
        return {}
    return {p.stem: p for p in list_images(folder)}


def _make_palette(max_id: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    palette = rng.integers(70, 245, size=(max_id + 1, 3), dtype=np.uint8)
    palette[0] = np.array([0, 0, 0], dtype=np.uint8)
    return palette


def _split_and_outer_boundaries(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (outer_edges, split_lines) masks inside labeled particles."""
    if labels.max() == 0:
        empty = np.zeros(labels.shape, dtype=bool)
        return empty, empty
    inner = (labels > 0) & segmentation.find_boundaries(labels, mode="inner")
    pad = np.pad(labels, 1, mode="edge")
    split_lines = np.zeros(labels.shape, dtype=bool)
    fg = labels > 0
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nbr = pad[1 + dr : 1 + dr + labels.shape[0], 1 + dc : 1 + dc + labels.shape[1]]
        split_lines |= fg & (nbr > 0) & (nbr != labels)
    outer_edges = inner & ~split_lines
    return outer_edges, split_lines


def _colorize_labels(labels: np.ndarray, seed: int = 42) -> np.ndarray:
    """Render uint16 label map as deterministic pseudo-color RGB with white boundaries."""
    h, w = labels.shape
    max_id = int(labels.max())
    if max_id == 0:
        return np.zeros((h, w, 3), dtype=np.uint8)

    palette = _make_palette(max_id, seed=seed)
    rgb = palette[labels]
    boundaries = segmentation.find_boundaries(labels, mode="inner")
    rgb[boundaries] = np.array([255, 255, 255], dtype=np.uint8)
    return rgb


def render_overlay_on_image(
    gray: np.ndarray,
    labels: np.ndarray,
    alpha: float = 0.28,
    seed: int = 42,
) -> np.ndarray:
    """Overlay instance segmentation colors, outer contours, and white split lines on gray image."""
    base_rgb = np.stack([gray, gray, gray], axis=-1).astype(np.float32)
    max_id = int(labels.max())
    if max_id == 0:
        return base_rgb.astype(np.uint8)

    palette = _make_palette(max_id, seed=seed)
    fg = labels > 0
    color_f = palette[labels].astype(np.float32)
    out = base_rgb.copy()
    out[fg] = (1.0 - alpha) * base_rgb[fg] + alpha * color_f[fg]
    out_u8 = np.clip(out, 0, 255).astype(np.uint8)

    outer_edges, split_lines = _split_and_outer_boundaries(labels)
    out_u8[outer_edges] = palette[labels[outer_edges]]
    out_u8[split_lines] = np.array([255, 255, 255], dtype=np.uint8)
    return out_u8


def save_preview(
    fg: np.ndarray,
    labels: np.ndarray,
    dst_path: Path,
    gray: np.ndarray | None = None,
    dist: np.ndarray | None = None,
    title: str = "",
) -> None:
    """Save 3-panel preview: Original Gray | Smoothed EDT | Overlay on Original."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    left_img = gray if gray is not None else fg.astype(np.uint8) * 255
    left_title = "Original Gray" if gray is not None else "Binary Mask"
    mid_img = dist if dist is not None else fg.astype(np.float32)
    mid_cmap = "magma" if dist is not None else "gray"
    mid_title = "Smoothed EDT" if dist is not None else "Binary Mask"
    right_img = (
        render_overlay_on_image(gray, labels)
        if gray is not None and gray.shape == labels.shape
        else _colorize_labels(labels)
    )
    right_title = f"Overlay on Original (n={int(labels.max())})" if gray is not None else f"Instances (n={int(labels.max())})"

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=150)
    axes[0].imshow(left_img, cmap="gray")
    axes[0].set_title(left_title, fontsize=10)
    axes[1].imshow(mid_img, cmap=mid_cmap)
    axes[1].set_title(mid_title, fontsize=10)
    axes[2].imshow(right_img)
    axes[2].set_title(right_title, fontsize=10)
    for ax in axes:
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(dst_path, bbox_inches="tight")
    plt.close(fig)


def resolve_mask_dir(
    meta: dict[str, Any], seg_method: str, explicit_input: str | Path | None = None
) -> Path:
    """Resolve binary mask directory unless overridden by --input."""
    if explicit_input is not None:
        return Path(explicit_input).resolve()
    mask_dir = stage_dir(meta["name"], "masks", seg_method, "images")
    if not mask_dir.is_dir() or not list_images(mask_dir):
        raise FileNotFoundError(
            f"Binary masks not found at '{mask_dir}'. "
            f"Run 'python segment_mask.py configs/{meta['name']}.json --method {seg_method}' first or pass --input."
        )
    return mask_dir


def run_separate_instances(
    config_path: str | Path,
    seg_method: str | None = None,
    method: str | None = None,
    input_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
    preview_count: int = 3,
    save_overlays: bool = True,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run instance separation over binary masks and save uint16 labels + overlays."""
    meta = load_dataset_config(config_path)
    name = meta["name"]
    seg_cfg = meta.get("segment") or {}
    used_seg_method = str(seg_method or seg_cfg.get("method", "otsu"))
    sep_cfg = {**DEFAULT_SEPARATE_CFG, **(meta.get("separate") or {}), **(overrides or {})}
    sep_method = str(method or sep_cfg.get("method", "watershed_edt"))
    if sep_method not in METHODS:
        available = ", ".join(sorted(METHODS))
        raise ValueError(f"Unknown separation method '{sep_method}'. Available: {available}")

    src_dir = resolve_mask_dir(meta, used_seg_method, explicit_input=input_dir)
    files = list_images(src_dir)
    if limit is not None:
        files = files[:limit]

    tag = f"{used_seg_method}__{sep_method}"
    out_root = (
        Path(out_dir).resolve()
        if out_dir is not None
        else stage_dir(name, "instances", tag)
    )
    labels_out_dir = out_root / "labels"
    overlays_out_dir = out_root / "overlays"
    prev_out_dir = out_root / "preview"

    orig_dir = stage_dir(name, "roi", "images") if meta.get("roi") is not None else meta["images_dir"]
    orig_map = _build_stem_map(orig_dir)
    pre_map = _build_stem_map(stage_dir(name, "preprocessed", "images"))

    counts: list[int] = []
    overlays_saved = 0
    previews_saved = 0

    for idx, src in enumerate(files):
        fg = load_binary_mask(src)
        res = separate_mask(fg, method=sep_method, cfg=sep_cfg)
        labels = res["labels"]
        save_label_png(labels, labels_out_dir / f"{src.stem}.png")
        counts.append(res["count"])

        need_gray = save_overlays or (idx < preview_count)
        gray: np.ndarray | None = None
        if need_gray:
            for candidate in (orig_map.get(src.stem), pre_map.get(src.stem)):
                if candidate is not None and candidate.is_file():
                    loaded = load_grayscale_uint8(candidate)
                    if loaded.shape == labels.shape:
                        gray = loaded
                        break

        if save_overlays and gray is not None:
            overlays_out_dir.mkdir(parents=True, exist_ok=True)
            overlay_rgb = render_overlay_on_image(gray, labels)
            Image.fromarray(overlay_rgb).save(overlays_out_dir / f"{src.stem}_overlay.png")
            overlays_saved += 1

        if idx < preview_count:
            save_preview(
                fg,
                labels,
                prev_out_dir / f"{src.stem}_instances.png",
                gray=gray,
                dist=res["info"].get("dist_map"),
                title=f"{name} | {src.name} | {tag} (n={res['count']}, min_dist={sep_cfg['min_distance']})",
            )
            previews_saved += 1

    total_particles = sum(counts)
    mean_particles = (total_particles / len(counts)) if counts else 0.0
    print(
        f"[{name}] separated {len(files)} images ({tag}) -> {labels_out_dir} "
        f"(total={total_particles}, mean={mean_particles:.1f}/img, overlays={overlays_saved}, previews={previews_saved})"
    )
    return {
        "dataset": name,
        "tag": tag,
        "seg_method": used_seg_method,
        "method": sep_method,
        "count": len(files),
        "total_particles": total_particles,
        "mean_particles": mean_particles,
        "input_dir": src_dir,
        "out_root": out_root,
        "labels_dir": labels_out_dir,
        "overlays_dir": overlays_out_dir,
        "overlays_saved": overlays_saved,
        "preview_dir": prev_out_dir,
        "previews_saved": previews_saved,
        "config": sep_cfg,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Separate touching particles into uint16 instance labels.")
    parser.add_argument("config", type=Path, help="Path to dataset config JSON.")
    parser.add_argument("--seg-method", default=None, help="Binary mask method subdir to read from.")
    parser.add_argument("--method", choices=sorted(METHODS), default=None, help="Separation method.")
    parser.add_argument("--input", type=Path, default=None, help="Override binary mask directory.")
    parser.add_argument("--out", type=Path, default=None, help="Output directory (default: outputs/<name>/instances/<seg>__<sep>).")
    parser.add_argument("--dist-sigma", type=float, default=None, help="Gaussian sigma for smoothing EDT.")
    parser.add_argument("--min-distance", type=int, default=None, help="Minimum distance between EDT peak seeds.")
    parser.add_argument("--h-max", type=float, default=None, help="H-maxima depth for watershed_hmax.")
    parser.add_argument("--min-area", type=int, default=None, help="Minimum separated instance area in px.")
    parser.add_argument("--watershed-line", action="store_true", help="Leave 1-px watershed dividing lines.")
    parser.add_argument("--no-overlay", action="store_true", help="Skip saving native-resolution overlay images.")
    parser.add_argument("--preview", type=int, default=3, help="Number of 3-panel previews to save.")
    parser.add_argument("--limit", type=int, default=None, help="Process at most N masks.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    overrides: dict[str, Any] = {}
    if args.dist_sigma is not None:
        overrides["dist_sigma"] = args.dist_sigma
    if args.min_distance is not None:
        overrides["min_distance"] = args.min_distance
    if args.h_max is not None:
        overrides["h_max"] = args.h_max
    if args.min_area is not None:
        overrides["min_area"] = args.min_area
    if args.watershed_line:
        overrides["watershed_line"] = True

    run_separate_instances(
        config_path=args.config,
        seg_method=args.seg_method,
        method=args.method,
        input_dir=args.input,
        out_dir=args.out,
        overrides=overrides,
        preview_count=args.preview,
        save_overlays=not args.no_overlay,
        limit=args.limit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
