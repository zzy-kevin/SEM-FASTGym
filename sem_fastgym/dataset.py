"""Dataset discovery, manifest loading, filename parsing, and grayscale image loading.

Supported filenames encode ``(focus, X, Y)`` offsets as either
``img_Z<z>_X<x>_Y<y>.png`` or ``F_<f>_X_<x>_Y_<y>.<ext>``.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, NamedTuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
)

# Group order is always (focus, X, Y).
_FILENAME_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^F_([+-]?\d+)_X_([+-]?\d+)_Y_([+-]?\d+)$"),
    re.compile(r"^img_Z([+-]?\d+)_X([+-]?\d+)_Y([+-]?\d+)$"),
)

METADATA_FILENAME = "metadata.json"
LABELS_FILENAME = "dataset_labels.csv"
MANIFEST_FILENAME = "volumes.csv"
GRID_SPLIT_SEED = 0


@dataclass(frozen=True)
class ImageRecord:
    """One image path plus parsed offsets and optional metadata."""

    sample_id: str
    region_id: str
    image_path: Path
    filename: str
    F: int  # focus offset (Z)
    X: int
    Y: int
    is_center: bool
    metadata: dict[str, Any] | None


def parse_offsets(filename: str) -> tuple[int, int, int]:
    """Parse ``(focus, X, Y)`` integer offsets from a supported filename."""
    stem = Path(filename).stem
    for pattern in _FILENAME_PATTERNS:
        match = pattern.match(stem)
        if match is not None:
            f_off, x_off, y_off = (int(group) for group in match.groups())
            return f_off, x_off, y_off
    raise ValueError(
        f"filename {filename!r} does not match a supported pattern "
        "('F_<o>_X_<o>_Y_<o>.<ext>' or 'img_Z<o>_X<o>_Y<o>.png')"
    )


def _coerce(value: str) -> Any:
    """Convert a CSV cell to int or float when possible, else keep the string."""
    if value == "":
        return None
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def load_volume_manifest(dataset_root: "Path | str") -> dict[str, dict[str, Any]]:
    """Load the dataset-level ``volumes.csv`` manifest keyed by ``volume_id``.

    Returns an empty dict if ``volumes.csv`` is absent (e.g., synthetic test fixtures).
    """
    manifest_path = Path(dataset_root) / MANIFEST_FILENAME
    if not manifest_path.is_file():
        return {}
    out: dict[str, dict[str, Any]] = {}
    with manifest_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or "volume_id" not in reader.fieldnames:
            logger.warning("%s has no 'volume_id' column; ignoring it", manifest_path)
            return {}
        for row in reader:
            vid = row.get("volume_id")
            if not vid:
                continue
            out[vid] = {
                key: _coerce(val)
                for key, val in row.items()
                if key != "volume_id" and val is not None
            }
    return out


def load_metadata(region_dir: Path) -> dict[str, Any] | None:
    """Load optional shared ``metadata.json`` from a volume directory."""
    metadata_path = region_dir / METADATA_FILENAME
    if not metadata_path.is_file():
        return None
    try:
        with metadata_path.open("r", encoding="utf-8") as fh:
            loaded = json.load(fh)
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Could not read %s: %s", metadata_path, exc)
        return None
    if not isinstance(loaded, dict):
        logger.warning("%s does not contain a JSON object; ignoring it", metadata_path)
        return None
    return loaded


def load_labels(region_dir: Path) -> dict[str, dict[str, Any]]:
    """Load per-image rows from ``dataset_labels.csv``."""
    labels_path = region_dir / LABELS_FILENAME
    if not labels_path.is_file():
        return {}
    rows: dict[str, dict[str, Any]] = {}
    try:
        with labels_path.open("r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None or "filename" not in reader.fieldnames:
                logger.warning("%s has no 'filename' column; ignoring it", labels_path)
                return {}
            for row in reader:
                name = row.get("filename")
                if not name:
                    continue
                rows[name] = {
                    key: _coerce(val)
                    for key, val in row.items()
                    if key != "filename" and val is not None
                }
    except OSError as exc:
        logger.warning("Could not read %s: %s", labels_path, exc)
        return {}
    return rows


def load_region_metadata(
    region_dir: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None]:
    """Return ``(per_image_labels, shared_metadata)`` for a volume directory."""
    return load_labels(region_dir), load_metadata(region_dir)


def find_image_files(dataset_root: Path) -> list[Path]:
    """Return sorted supported image files under ``dataset_root``."""
    root = Path(dataset_root)
    if not root.is_dir():
        raise FileNotFoundError(f"dataset root {root} is not an existing directory")
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def iter_records(dataset_root: Path) -> Iterator[ImageRecord]:
    """Yield image records without loading pixel data."""
    root = Path(dataset_root)
    metadata_cache: dict[Path, tuple[dict[str, dict[str, Any]], dict[str, Any] | None]] = {}

    for image_path in find_image_files(root):
        f_off, x_off, y_off = parse_offsets(image_path.name)
        region_dir = image_path.parent
        region_id = region_dir.name
        if region_dir == root or region_dir.parent == root:
            sample_id = root.name
        else:
            sample_id = region_dir.parent.name

        if region_dir not in metadata_cache:
            metadata_cache[region_dir] = load_region_metadata(region_dir)
        labels, shared = metadata_cache[region_dir]
        metadata = labels.get(image_path.name, shared)

        yield ImageRecord(
            sample_id=sample_id,
            region_id=region_id,
            image_path=image_path,
            filename=image_path.name,
            F=f_off,
            X=x_off,
            Y=y_off,
            is_center=(f_off == 0 and x_off == 0 and y_off == 0),
            metadata=metadata,
        )


def load_image(image_path: Path) -> np.ndarray:
    """Load an image file as a grayscale uint8 array."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"image file not found: {path}")
    raw = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"could not decode {path} as an image")
    return image


_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def image_shape(image_path: Path) -> tuple[int, int]:
    """Return ``(height, width)`` of an image, reading the PNG IHDR header when possible."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"image file not found: {path}")
    if path.suffix.lower() == ".png":
        with path.open("rb") as fh:
            header = fh.read(24)
        if len(header) == 24 and header[:8] == _PNG_SIGNATURE and header[12:16] == b"IHDR":
            width = int.from_bytes(header[16:20], "big")
            height = int.from_bytes(header[20:24], "big")
            return (height, width)
    image = load_image(path)
    return (int(image.shape[0]), int(image.shape[1]))


class GridSplit(NamedTuple):
    """Train/validation/test volume-id partitions."""

    train: list[str]
    val: list[str]
    test: list[str]


def list_grid_ids(dataset_root: "Path | str") -> list[str]:
    """Return sorted volume ids discovered under ``dataset_root``."""
    return sorted({rec.region_id for rec in iter_records(Path(dataset_root))})


def _split_counts(n: int, fractions: tuple[float, float, float]) -> list[int]:
    """Allocate split sizes while keeping all splits nonempty when ``n >= 3``."""
    base = [1, 1, 1] if n >= 3 else [0, 0, 0]
    remaining = n - sum(base)
    raw = [f * remaining for f in fractions]
    counts = [b + int(math.floor(r)) for b, r in zip(base, raw)]
    leftover = remaining - sum(int(math.floor(r)) for r in raw)
    by_remainder = sorted(range(3), key=lambda i: raw[i] - math.floor(raw[i]), reverse=True)
    for i in range(leftover):
        counts[by_remainder[i]] += 1
    return counts


def split_grids(
    grid_ids: Sequence[str],
    fractions: tuple[float, float, float] = (0.6, 0.2, 0.2),
    seed: int = 0,
) -> GridSplit:
    """Partition whole volume ids into train/val/test."""
    ids = list(grid_ids)
    if len(set(ids)) != len(ids):
        raise ValueError("grid_ids must not contain duplicates")
    if len(fractions) != 3 or any(f < 0 for f in fractions):
        raise ValueError(f"fractions must be three nonnegative values, got {fractions!r}")
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError(f"fractions must sum to 1, got {sum(fractions)}")

    shuffled = sorted(ids)
    random.Random(seed).shuffle(shuffled)
    train_n, val_n, _ = _split_counts(len(ids), fractions)
    return GridSplit(
        train=sorted(shuffled[:train_n]),
        val=sorted(shuffled[train_n:train_n + val_n]),
        test=sorted(shuffled[train_n + val_n:]),
    )


def leave_one_grid_out_folds(
    grid_ids: Sequence[str],
    seed: int = GRID_SPLIT_SEED,
) -> list[GridSplit]:
    """Build deterministic leave-one-volume-out cross-validation folds."""
    ids = list(grid_ids)
    if len(set(ids)) != len(ids):
        raise ValueError("grid_ids must not contain duplicates")
    if len(ids) < 3:
        raise ValueError(
            f"leave-one-grid-out needs at least 3 volumes for distinct train/val/test, "
            f"got {len(ids)}"
        )

    order = sorted(ids)
    random.Random(seed).shuffle(order)
    n = len(order)
    folds: list[GridSplit] = []
    for i in range(n):
        test_grid = order[i]
        val_grid = order[(i + 1) % n]
        train = sorted(g for g in order if g not in (test_grid, val_grid))
        folds.append(GridSplit(train=train, val=[val_grid], test=[test_grid]))
    folds.sort(key=lambda f: f.test[0])
    return folds
