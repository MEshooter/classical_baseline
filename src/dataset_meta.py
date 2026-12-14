"""Dataset metadata models and loader for classical_baseline."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE_EXTENSIONS: tuple[str, ...] = (".tif", ".tiff", ".png", ".jpg", ".jpeg")
DEFAULT_MASK_EXTENSIONS: tuple[str, ...] = (".tif", ".tiff", ".png")


def _normalize_extensions(exts: Any, default: tuple[str, ...]) -> tuple[str, ...]:
    if exts is None:
        return default
    normalized: list[str] = []
    for ext in exts:
        s = str(ext).strip().lower()
        if not s:
            continue
        if not s.startswith("."):
            s = f".{s}"
        normalized.append(s)
    return tuple(normalized) if normalized else default


def _collect_files(
    directory: Path, extensions: tuple[str, ...], recursive: bool = False
) -> list[Path]:
    if not directory.exists():
        raise FileNotFoundError(f"Directory does not exist: {directory}")
    if not directory.is_dir():
        raise NotADirectoryError(f"Expected a directory, got: {directory}")
    ext_set = {e.lower() for e in extensions}
    iterator = directory.rglob("*") if recursive else directory.iterdir()
    files = [p for p in iterator if p.is_file() and p.suffix.lower() in ext_set]
    return sorted(files)


@dataclass(frozen=True)
class ImageSpec:
    """Specification of input images in a dataset."""

    dir: str
    extensions: tuple[str, ...] = DEFAULT_IMAGE_EXTENSIONS
    recursive: bool = False
    expected_size: tuple[int, int] | None = None
    raw_mode: str | None = None
    foreground_polarity: str = "bright"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ImageSpec:
        if "dir" not in data or not data["dir"]:
            raise ValueError("images.dir is required in dataset metadata.")
        expected_size = data.get("expected_size")
        parsed_size: tuple[int, int] | None = None
        if expected_size is not None:
            if len(expected_size) != 2:
                raise ValueError(f"images.expected_size must have 2 elements: {expected_size}")
            parsed_size = (int(expected_size[0]), int(expected_size[1]))
        return cls(
            dir=str(data["dir"]),
            extensions=_normalize_extensions(data.get("extensions"), DEFAULT_IMAGE_EXTENSIONS),
            recursive=bool(data.get("recursive", False)),
            expected_size=parsed_size,
            raw_mode=str(data["raw_mode"]) if data.get("raw_mode") is not None else None,
            foreground_polarity=str(data.get("foreground_polarity", "bright")),
        )


@dataclass(frozen=True)
class ROISpec:
    """Region-of-interest crop rule for removing info bars or borders."""

    enabled: bool = False
    mode: str = "box"
    box: tuple[int, int, int | None, int | None] | None = None
    margins: dict[str, int] | None = None
    note: str = ""

    def __post_init__(self) -> None:
        if self.mode not in ("box", "margins"):
            raise ValueError(f"Unsupported ROI mode '{self.mode}'; expected 'box' or 'margins'.")
        if self.enabled:
            if self.mode == "box" and self.box is None:
                raise ValueError("ROI mode='box' requires 'box' coordinates [x1, y1, x2, y2].")
            if self.mode == "margins" and self.margins is None:
                raise ValueError("ROI mode='margins' requires 'margins' dict (top/bottom/left/right).")

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ROISpec | None:
        if data is None:
            return None
        enabled = bool(data.get("enabled", False))
        mode = str(data.get("mode", "box")).lower()
        raw_box = data.get("box")
        parsed_box: tuple[int, int, int | None, int | None] | None = None
        if raw_box is not None:
            if len(raw_box) != 4:
                raise ValueError(f"roi.box must have 4 elements [x1, y1, x2, y2], got: {raw_box}")
            parsed_box = (
                int(raw_box[0]),
                int(raw_box[1]),
                int(raw_box[2]) if raw_box[2] is not None else None,
                int(raw_box[3]) if raw_box[3] is not None else None,
            )
        raw_margins = data.get("margins")
        parsed_margins: dict[str, int] | None = None
        if raw_margins is not None:
            parsed_margins = {
                "top": int(raw_margins.get("top", 0)),
                "bottom": int(raw_margins.get("bottom", 0)),
                "left": int(raw_margins.get("left", 0)),
                "right": int(raw_margins.get("right", 0)),
            }
        return cls(
            enabled=enabled,
            mode=mode,
            box=parsed_box,
            margins=parsed_margins,
            note=str(data.get("note", "")),
        )

    def resolve_box(self, width: int, height: int) -> tuple[int, int, int, int] | None:
        """Resolve ROI into a validated (left, top, right, bottom) crop box."""
        if not self.enabled:
            return None

        if self.mode == "box":
            assert self.box is not None
            x1, y1, x2, y2 = self.box
            left = int(x1)
            top = int(y1)
            right = width if x2 is None else int(x2)
            bottom = height if y2 is None else int(y2)
        elif self.mode == "margins":
            assert self.margins is not None
            m_left = int(self.margins.get("left", 0))
            m_top = int(self.margins.get("top", 0))
            m_right = int(self.margins.get("right", 0))
            m_bottom = int(self.margins.get("bottom", 0))
            if min(m_left, m_top, m_right, m_bottom) < 0:
                raise ValueError(f"ROI margins must be non-negative, got: {self.margins}")
            left = m_left
            top = m_top
            right = width - m_right
            bottom = height - m_bottom
        else:
            raise ValueError(f"Unsupported ROI mode: {self.mode}")

        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError(
                f"Resolved ROI box {(left, top, right, bottom)} is invalid or out of bounds "
                f"for image size ({width}, {height})."
            )
        return (left, top, right, bottom)

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "mode": self.mode,
            "box": list(self.box) if self.box is not None else None,
            "margins": dict(self.margins) if self.margins is not None else None,
            "note": self.note,
        }


@dataclass(frozen=True)
class CalibrationSpec:
    """Physical pixel-scale calibration metadata."""

    pixel_size_um: float | None = None
    unit: str = "um"
    note: str = ""

    @property
    def pixel_size_nm(self) -> float | None:
        if self.pixel_size_um is None:
            return None
        return self.pixel_size_um * 1000.0

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> CalibrationSpec | None:
        if data is None:
            return None
        px_um = data.get("pixel_size_um")
        return cls(
            pixel_size_um=float(px_um) if px_um is not None else None,
            unit=str(data.get("unit", "um")),
            note=str(data.get("note", "")),
        )


@dataclass(frozen=True)
class MaskSpec:
    """Specification of an associated ground-truth mask directory."""

    name: str
    dir: str
    extensions: tuple[str, ...] = DEFAULT_MASK_EXTENSIONS
    suffix: str = ""
    connectivity: int | None = None
    apply_roi: bool = False
    mask_type: str = ""
    note: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MaskSpec:
        if "name" not in data or "dir" not in data:
            raise ValueError("Each mask entry must define 'name' and 'dir'.")
        conn = data.get("connectivity")
        return cls(
            name=str(data["name"]),
            dir=str(data["dir"]),
            extensions=_normalize_extensions(data.get("extensions"), DEFAULT_MASK_EXTENSIONS),
            suffix=str(data.get("suffix", "")),
            connectivity=int(conn) if conn is not None else None,
            apply_roi=bool(data.get("apply_roi", False)),
            mask_type=str(data.get("mask_type", "")),
            note=str(data.get("note", "")),
        )


@dataclass
class DatasetMeta:
    """Unified metadata interface describing a particle image dataset."""

    name: str
    root_dir: Path
    images: ImageSpec
    roi: ROISpec | None = None
    calibration: CalibrationSpec | None = None
    masks: list[MaskSpec] = field(default_factory=list)
    description: str = ""
    extra: dict[str, Any] = field(default_factory=dict)
    config_path: Path | None = None

    @property
    def has_roi(self) -> bool:
        return bool(self.roi is not None and self.roi.enabled)

    @property
    def images_dir(self) -> Path:
        img_dir = Path(self.images.dir)
        return img_dir if img_dir.is_absolute() else (self.root_dir / img_dir).resolve()

    def list_image_paths(self) -> list[Path]:
        return _collect_files(
            self.images_dir, self.images.extensions, recursive=self.images.recursive
        )

    def get_mask_spec(self, name: str) -> MaskSpec:
        for mask in self.masks:
            if mask.name == name:
                return mask
        raise KeyError(f"Mask spec '{name}' not found in dataset '{self.name}'.")

    def mask_dir(self, mask: MaskSpec) -> Path:
        m_dir = Path(mask.dir)
        return m_dir if m_dir.is_absolute() else (self.root_dir / m_dir).resolve()

    def list_mask_paths(self, mask: MaskSpec) -> list[Path]:
        return _collect_files(self.mask_dir(mask), mask.extensions, recursive=False)


def load_dataset_meta(
    config_path: str | Path, base_dir: str | Path | None = None
) -> DatasetMeta:
    """Load dataset metadata from a JSON descriptor file.

    Relative ``root_dir`` paths resolve against ``base_dir`` if given, otherwise
    against ``classical_baseline/`` (independent of current working directory).
    """
    cfg_path = Path(config_path).resolve()
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Dataset metadata file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = json.load(f)

    if "name" not in raw or "root_dir" not in raw or "images" not in raw:
        raise ValueError(
            f"Dataset metadata {cfg_path} must include 'name', 'root_dir', and 'images'."
        )

    anchor = Path(base_dir).resolve() if base_dir is not None else PROJECT_ROOT
    raw_root = Path(str(raw["root_dir"]))
    resolved_root = raw_root if raw_root.is_absolute() else (anchor / raw_root).resolve()

    known_keys = {
        "name",
        "description",
        "root_dir",
        "images",
        "roi",
        "calibration",
        "masks",
    }
    extra = {k: v for k, v in raw.items() if k not in known_keys}

    masks = [MaskSpec.from_dict(item) for item in raw.get("masks", [])]
    return DatasetMeta(
        name=str(raw["name"]),
        root_dir=resolved_root,
        images=ImageSpec.from_dict(raw["images"]),
        roi=ROISpec.from_dict(raw.get("roi")),
        calibration=CalibrationSpec.from_dict(raw.get("calibration")),
        masks=masks,
        description=str(raw.get("description", "")),
        extra=extra,
        config_path=cfg_path,
    )
