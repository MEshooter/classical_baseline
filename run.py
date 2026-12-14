"""Lightweight end-to-end entry point for the classical particle analysis pipeline."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Iterable

from pipeline.crop_roi import run_crop_roi
from pipeline.evaluate import run_evaluate
from pipeline.measure import run_measure
from pipeline.preprocess import run_preprocess
from pipeline.segment_mask import run_segment_mask
from pipeline.separate_instances import run_separate_instances

ALL_STEPS: tuple[str, ...] = ("roi", "preprocess", "segment", "separate", "measure", "evaluate")


def run_pipeline(
    config_path: str | Path,
    steps: Iterable[str] = ALL_STEPS,
    seg_method: str | None = None,
    sep_method: str | None = None,
    preview: int = 3,
    no_overlay: bool = False,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run selected pipeline stages sequentially for a dataset config."""
    selected = tuple(steps)
    invalid = [s for s in selected if s not in ALL_STEPS]
    if invalid:
        raise ValueError(f"Unknown pipeline step(s): {invalid}. Valid steps: {list(ALL_STEPS)}")

    t0 = time.perf_counter()
    results: dict[str, Any] = {}
    total = len(selected)

    for idx, step in enumerate(selected, start=1):
        print(f"\n=== [{idx}/{total}] {step} ===")
        if step == "roi":
            results[step] = run_crop_roi(config_path, with_mask=True)
        elif step == "preprocess":
            results[step] = run_preprocess(config_path, preview=preview, limit=limit)
        elif step == "segment":
            results[step] = run_segment_mask(config_path, method=seg_method, preview=preview, limit=limit)
        elif step == "separate":
            results[step] = run_separate_instances(
                config_path,
                seg_method=seg_method,
                method=sep_method,
                no_overlay=no_overlay,
                preview=preview,
                limit=limit,
            )
        elif step == "measure":
            results[step] = run_measure(
                config_path,
                seg_method=seg_method,
                sep_method=sep_method,
                save_numbered=not no_overlay,
                limit=limit,
            )
        elif step == "evaluate":
            results[step] = run_evaluate(
                config_path,
                seg_method=seg_method,
                sep_method=sep_method,
                save_visuals=not no_overlay,
                limit=limit,
            )

    elapsed = time.perf_counter() - t0
    print(f"\n[done] finished {total} stage(s) in {elapsed:.2f}s.")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Run classical particle analysis pipeline.")
    parser.add_argument("config", type=Path, help="Path to dataset config JSON.")
    parser.add_argument(
        "--steps",
        default=",".join(ALL_STEPS),
        help=f"Comma-separated stages to run (default: {','.join(ALL_STEPS)}).",
    )
    parser.add_argument("--seg-method", default=None, help="Override segmentation method.")
    parser.add_argument("--sep-method", default=None, help="Override separation method.")
    parser.add_argument("--preview", type=int, default=3, help="Number of grid previews per stage.")
    parser.add_argument("--no-overlay", action="store_true", help="Skip native-resolution overlays and numbered images.")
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
        limit=args.limit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
