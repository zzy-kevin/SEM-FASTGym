"""Integrity tests for the extracted SEM-FASTGym V1.0 dataset (40 volumes, 25,346 PNGs)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import pytest

from sem_fastgym.dataset import list_grid_ids, load_volume_manifest

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = REPO_ROOT / "data" / "sem_fastgym_v1"

pytestmark = pytest.mark.real_data

EXPECTED_LABEL_COLS = [
    "filename",
    "iz",
    "ix",
    "iy",
    "dZ",
    "dSx",
    "dSy",
    "abs_Z",
    "abs_Sx",
    "abs_Sy",
]


def _require_dataset() -> Path:
    if not (DATASET_ROOT / "volumes.csv").is_file():
        pytest.skip(
            f"SEM-FASTGym V1.0 dataset not extracted at {DATASET_ROOT}; "
            "run `python scripts/download_dataset.py` first."
        )
    return DATASET_ROOT


def test_real_dataset_volumes_and_counts():
    root = _require_dataset()
    gids = list_grid_ids(root)
    assert gids == [f"vol_{i:02d}" for i in range(1, 41)]

    manifest = load_volume_manifest(root)
    assert sorted(manifest.keys()) == gids
    assert sum(int(m["n_images"]) for m in manifest.values()) == 25346

    total_pngs = 0
    for vid in gids:
        vdir = root / vid
        labels_path = vdir / "dataset_labels.csv"
        assert labels_path.is_file(), f"missing {labels_path}"
        with labels_path.open("r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            assert reader.fieldnames == EXPECTED_LABEL_COLS
            rows = list(reader)
        pngs = sorted(p.name for p in vdir.glob("*.png"))
        assert len(rows) == int(manifest[vid]["n_images"])
        assert len(pngs) == len(rows)
        assert sorted(r["filename"] for r in rows) == pngs
        assert "img_Z0_X0_Y0.png" in pngs
        total_pngs += len(pngs)
    assert total_pngs == 25346


def test_real_dataset_folds_and_image_shape():
    root = _require_dataset()
    # Raw Zenodo dataset should stay split-agnostic (canonical 5-fold split lives in configs/folds_cv5.json)
    assert not (root / "folds.json").exists()
    manifest = load_volume_manifest(root)
    assert all("cv_fold" not in entry for entry in manifest.values())

    folds_data = json.loads((REPO_ROOT / "configs" / "folds_cv5.json").read_text(encoding="utf-8"))
    folds = folds_data["folds"]
    assert len(folds) == 5

    all_val: list[str] = []
    for entry in folds:
        train = entry["train"]
        val = entry["val"]
        assert len(train) == 32
        assert len(val) == 8
        assert set(train).isdisjoint(val)
        all_val.extend(val)
    assert sorted(all_val) == [f"vol_{i:02d}" for i in range(1, 41)]

    # Spot-check center image dimensions and 8-bit grayscale encoding across first/middle/last volumes
    for vid in ("vol_01", "vol_20", "vol_40"):
        img = cv2.imread(str(root / vid / "img_Z0_X0_Y0.png"), cv2.IMREAD_UNCHANGED)
        assert img is not None
        assert img.shape == (388, 388)
        assert img.dtype == "uint8"
