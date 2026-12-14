"""CLI entry point for standalone ROI cropping."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_meta import DEFAULT_IMAGE_EXTENSIONS, ROISpec, load_dataset_meta
from src.roi_crop import crop_dataset_roi, crop_directory


def _parse_bound(token: str) -> int | None:
    lowered = token.strip().lower()
    if lowered in ("none", "null", "-1"):
        return None
    return int(token)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Standalone ROI cropper (preserves original image mode and bit depth)."
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--config",
        type=Path,
        help="Path to a dataset metadata JSON file (e.g., configs/datasets/bam_tio2_sem.json).",
    )
    mode_group.add_argument(
        "--input",
        type=Path,
        help="Ad-hoc input image file or directory.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory. Defaults to outputs/roi/<dataset.name> in --config mode; required in --input mode.",
    )
    parser.add_argument(
        "--box",
        nargs=4,
        metavar=("X1", "Y1", "X2", "Y2"),
        help="ROI box in pixels for --input mode (use 'none' or '-1' for X2/Y2 to extend to image edge).",
    )
    parser.add_argument(
        "--margins",
        nargs=4,
        type=int,
        metavar=("TOP", "BOTTOM", "LEFT", "RIGHT"),
        help="Pixels to trim from each side in --input mode.",
    )
    parser.add_argument(
        "--include-masks",
        action="store_true",
        help="Also process masks marked with apply_roi=true (only in --config mode).",
    )
    parser.add_argument(
        "--copy-if-no-roi",
        action="store_true",
        help="Copy files unchanged when ROI is disabled or apply_roi=false.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively scan subdirectories (only in --input mode).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process at most N files (for quick inspection).",
    )
    return parser


def _print_sample(label: str, records: list[dict]) -> None:
    sample = next((r for r in records if r["action"] != "skipped"), records[0] if records else None)
    if sample is None:
        return
    print(
        f"  Sample ({label}): {Path(sample['src_path']).name} | "
        f"action={sample['action']} | {sample['src_size']} ({sample['src_mode']}) "
        f"-> {sample['dst_size']} ({sample['dst_mode']})"
    )


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    if args.config is not None:
        meta = load_dataset_meta(args.config)
        out_root = args.output if args.output is not None else PROJECT_ROOT / "outputs" / "roi" / meta.name
        manifest = crop_dataset_roi(
            meta=meta,
            output_root=out_root,
            include_masks=args.include_masks,
            copy_if_no_roi=args.copy_if_no_roi,
            limit=args.limit,
        )
        img_counts = manifest["images"]["counts"]
        print(f"Dataset: {meta.name}")
        print(f"ROI enabled: {meta.has_roi} ({meta.roi.to_dict() if meta.roi else 'None'})")
        print(
            f"Images: total={img_counts['total']}, cropped={img_counts['cropped']}, "
            f"copied={img_counts['copied']}, skipped={img_counts['skipped']}"
        )
        _print_sample("image", manifest["images"]["records"])

        for m_name, m_info in manifest["masks"].items():
            mc = m_info["counts"]
            print(
                f"Mask[{m_name}] (apply_roi={m_info['apply_roi']}): "
                f"total={mc['total']}, cropped={mc['cropped']}, "
                f"copied={mc['copied']}, skipped={mc['skipped']}"
            )
            _print_sample(f"mask:{m_name}", m_info["records"])

        print(f"Manifest written: {manifest['manifest_path']}")
        return 0

    # Ad-hoc --input mode
    if args.output is None:
        parser.error("--output is required when using --input.")
    if args.box is not None and args.margins is not None:
        parser.error("Specify either --box or --margins, not both.")

    if args.box is not None:
        roi = ROISpec(
            enabled=True,
            mode="box",
            box=(
                int(args.box[0]),
                int(args.box[1]),
                _parse_bound(args.box[2]),
                _parse_bound(args.box[3]),
            ),
        )
    elif args.margins is not None:
        top, bottom, left, right = args.margins
        roi = ROISpec(
            enabled=True,
            mode="margins",
            margins={"top": top, "bottom": bottom, "left": left, "right": right},
        )
    else:
        roi = ROISpec(enabled=False)

    records = crop_directory(
        input_path=args.input,
        output_dir=args.output,
        roi=roi,
        extensions=DEFAULT_IMAGE_EXTENSIONS,
        recursive=args.recursive,
        copy_if_no_roi=args.copy_if_no_roi,
        limit=args.limit,
    )
    cropped = sum(1 for r in records if r["action"] == "cropped")
    copied = sum(1 for r in records if r["action"] == "copied")
    skipped = sum(1 for r in records if r["action"] == "skipped")
    print(f"Input: {args.input}")
    print(f"ROI: {roi.to_dict()}")
    print(f"Files: total={len(records)}, cropped={cropped}, copied={copied}, skipped={skipped}")
    _print_sample("ad-hoc", records)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
