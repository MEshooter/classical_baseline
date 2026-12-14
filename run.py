"""Lightweight end-to-end entry point for the classical particle analysis pipeline."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

from pipeline.crop_roi import run_crop_roi
from pipeline.evaluate import run_evaluate
from pipeline.measure import run_measure
from pipeline.preprocess import preprocess_array, run_preprocess
from pipeline.segment_mask import run_segment_mask, segment_array
from pipeline.separate_instances import run_separate_instances, separate_mask
from utils.dataset import load_dataset_config, require_images, stage_dir, validate_roi
from utils.image_io import load_grayscale_uint8
from utils.viz import render_instance_overlay, render_mask_overlay, save_grid

ALL_STEPS: tuple[str, ...] = ("roi", "preprocess", "segment", "separate", "measure", "evaluate")


def _run_in_memory(
    meta: dict[str, Any],
    selected: tuple[str, ...],
    seg_method: str,
    sep_method: str,
    *,
    use_preview: int,
    use_overlay: bool,
    explicit_no_overlay: bool | None,
    limit: int | None,
) -> dict[str, Any]:
    """Stream preprocess->segment->separate in memory without writing intermediate PNGs."""
    name, tag = meta["name"], f"{seg_method}__{sep_method}"
    pre_cfg = meta.get("preprocess") or {}
    seg_cfg = meta.get("segment") or {}
    sep_cfg = meta.get("separate") or {}
    polarity = str(meta.get("foreground_polarity", "bright"))
    roi = meta.get("roi")

    src_files = require_images(meta["images_dir"])
    if limit is not None:
        src_files = src_files[:limit]

    need_labels = any(s in selected for s in ("separate", "measure", "evaluate"))
    labels_by_stem: dict[str, np.ndarray] = {}
    grays_by_stem: dict[str, np.ndarray] = {}
    out_inst = stage_dir(name, "instances", tag)
    prev_dir, overlays_dir = out_inst / "preview", out_inst / "overlays"
    overlays_saved = 0

    for idx, src in enumerate(src_files):
        gray = load_grayscale_uint8(src)
        if roi is not None:
            x1, y1, x2, y2 = validate_roi(roi, gray.shape[1], gray.shape[0])
            gray = gray[y1:y2, x1:x2]
        pre = preprocess_array(gray, pre_cfg, polarity=polarity)["final"]
        seg_res = segment_array(pre, method=seg_method, cfg=seg_cfg)
        sep_res = separate_mask(seg_res["clean_mask"], method=sep_method, cfg=sep_cfg)
        labels = sep_res["labels"]
        if need_labels:
            labels_by_stem[src.stem] = labels
            grays_by_stem[src.stem] = gray

        if use_overlay:
            overlays_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray(render_instance_overlay(gray, labels)).save(overlays_dir / f"{src.stem}_overlay.png")
            overlays_saved += 1

        if idx < use_preview:
            save_grid(
                [
                    ("Original Gray", gray, "gray"),
                    ("Preprocessed", pre, "gray"),
                    (f"Mask ({seg_method})", render_mask_overlay(pre, seg_res["clean_mask"]), None),
                    (f"Instances ({sep_res['count']})", render_instance_overlay(gray, labels), None),
                ],
                prev_dir / f"{src.stem}_pipeline.png",
                title=f"{name} | {src.name} | {tag}",
            )

    print(f"[{name}] streamed {len(src_files)} images in-memory ({tag}, overlays={overlays_saved}, previews={min(use_preview, len(src_files))})")
    results: dict[str, Any] = {"in_memory": True, "count": len(src_files), "tag": tag}
    if "measure" in selected:
        results["measure"] = run_measure(
            meta,
            seg_method=seg_method,
            sep_method=sep_method,
            save_numbered=False if explicit_no_overlay else None,
            limit=limit,
            precomputed_labels=labels_by_stem,
            precomputed_grays=grays_by_stem,
        )
    if "evaluate" in selected:
        results["evaluate"] = run_evaluate(
            meta,
            seg_method=seg_method,
            sep_method=sep_method,
            save_visuals=False if explicit_no_overlay else None,
            limit=limit,
            precomputed_labels=labels_by_stem,
            precomputed_grays=grays_by_stem,
        )
    return results


def run_pipeline(
    config_path: str | Path | dict[str, Any],
    steps: Iterable[str] = ALL_STEPS,
    seg_method: str | None = None,
    sep_method: str | None = None,
    preview: int | None = None,
    no_overlay: bool | None = None,
    save_intermediate: bool | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run selected pipeline stages sequentially (disk-backed or in-memory via output config)."""
    selected = tuple(steps)
    invalid = [s for s in selected if s not in ALL_STEPS]
    if invalid:
        raise ValueError(f"Unknown pipeline step(s): {invalid}. Valid steps: {list(ALL_STEPS)}")

    meta = load_dataset_config(config_path)
    out_cfg = meta["output"]
    use_seg = str(seg_method or (meta.get("segment") or {}).get("method", "otsu"))
    use_sep = str(sep_method or (meta.get("separate") or {}).get("method", "watershed_edt"))
    use_inter = bool(out_cfg["save_intermediate"]) if save_intermediate is None else bool(save_intermediate)
    use_preview = int(out_cfg["preview"]) if preview is None else int(preview)
    use_overlay = (not no_overlay) if no_overlay is not None else bool(out_cfg["save_overlay"])

    t0 = time.perf_counter()
    if not use_inter and any(s in selected for s in ("preprocess", "segment", "separate")):
        results = _run_in_memory(
            meta, selected, use_seg, use_sep, use_preview=use_preview, use_overlay=use_overlay, explicit_no_overlay=no_overlay, limit=limit
        )
        print(f"\n[done] finished in-memory pipeline in {time.perf_counter() - t0:.2f}s.")
        return results

    results = {}
    total = len(selected)
    for idx, step in enumerate(selected, start=1):
        print(f"\n=== [{idx}/{total}] {step} ===")
        if step == "roi":
            results[step] = run_crop_roi(meta, with_mask=True)
        elif step == "preprocess":
            results[step] = run_preprocess(meta, preview=use_preview, limit=limit)
        elif step == "segment":
            results[step] = run_segment_mask(meta, method=seg_method, preview=use_preview, limit=limit)
        elif step == "separate":
            results[step] = run_separate_instances(
                meta, seg_method=seg_method, method=sep_method, no_overlay=not use_overlay, preview=use_preview, limit=limit
            )
        elif step == "measure":
            results[step] = run_measure(
                meta, seg_method=seg_method, sep_method=sep_method,
                save_numbered=False if no_overlay else None, limit=limit,
            )
        elif step == "evaluate":
            results[step] = run_evaluate(
                meta, seg_method=seg_method, sep_method=sep_method,
                save_visuals=False if no_overlay else None, limit=limit,
            )

    print(f"\n[done] finished {total} stage(s) in {time.perf_counter() - t0:.2f}s.")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Run classical particle analysis pipeline.")
    parser.add_argument("config", type=Path, help="Path to dataset config JSON.")
    parser.add_argument("--steps", default=",".join(ALL_STEPS), help=f"Comma-separated stages to run (default: {','.join(ALL_STEPS)}).")
    parser.add_argument("--seg-method", default=None, help="Override segmentation method.")
    parser.add_argument("--sep-method", default=None, help="Override separation method.")
    parser.add_argument("--preview", type=int, default=None, help="Override number of grid previews.")
    parser.add_argument("--no-overlay", action="store_true", default=None, help="Force skip visual overlays and numbered images.")
    parser.add_argument("--save-intermediate", dest="save_intermediate", action="store_true", default=None, help="Force write intermediate stage images.")
    parser.add_argument("--no-intermediate", dest="save_intermediate", action="store_false", help="Stream intermediate stages in memory.")
    parser.add_argument("--limit", type=int, default=None, help="Process at most N images per stage.")
    args = parser.parse_args()

    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    run_pipeline(
        args.config,
        steps=steps,
        seg_method=args.seg_method,
        sep_method=args.sep_method,
        preview=args.preview,
        no_overlay=args.no_overlay,
        save_intermediate=args.save_intermediate,
        limit=args.limit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
