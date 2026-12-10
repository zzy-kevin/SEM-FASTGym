"""Shared synthetic SEM dataset fixtures for fast offline unit tests."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest

from sem_fastgym.env import build_grids
from sem_fastgym.feature_aug import LOCAL_SCALE_KEY, local_adjacent_scale
from sem_fastgym.features import DEFAULT_POLAR_CONFIG, fft_polar_features


def _make_sharp_frame(size: int, seed: int) -> np.ndarray:
    """Create a deterministic high-frequency grayscale texture of shape ``(size, size)``."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size].astype(np.float64)
    img = (
        128.0
        + 42.0 * np.sin(0.24 * xx + 0.1 * seed) * np.cos(0.21 * yy)
        + 28.0 * np.sin(0.43 * xx + 0.37 * yy)
        + 18.0 * np.cos(0.17 * xx - 0.31 * yy)
        + rng.normal(0.0, 5.0, size=(size, size))
    )
    return np.clip(img, 0, 255).astype(np.uint8)


def _degrade_frame(sharp: np.ndarray, iz: int, ix: int, iy: int) -> np.ndarray:
    """Apply smooth focus (isotropic) and stigmation (anisotropic) Gaussian blur."""
    if iz == 0 and ix == 0 and iy == 0:
        return sharp
    sigma_z = 0.85 * abs(iz)
    sigma_x = max(0.35, np.hypot(sigma_z, 0.9 * abs(ix) + 0.3 * abs(iy)))
    sigma_y = max(0.35, np.hypot(sigma_z, 0.9 * abs(iy) + 0.3 * abs(ix)))
    return cv2.GaussianBlur(sharp, (0, 0), sigmaX=float(sigma_x), sigmaY=float(sigma_y))


@pytest.fixture(scope="session")
def synthetic_dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a 3-volume 5x5x5 160x160 grayscale dataset matching the V1.0 schema."""
    root = tmp_path_factory.mktemp("sem_fastgym_synth")
    size = 160
    idx_vals = [-2, -1, 0, 1, 2]
    step_z, step_x, step_y = 40, 60, 60
    specs = [
        ("vol_01", 10000, 101),
        ("vol_02", 20000, 202),
        ("vol_03", None, 303),
    ]

    manifest_rows = []
    for vol_id, mag, seed in specs:
        vdir = root / vol_id
        vdir.mkdir(parents=True, exist_ok=True)
        sharp = _make_sharp_frame(size, seed)
        label_rows = []
        for iz in idx_vals:
            for ix in idx_vals:
                for iy in idx_vals:
                    dz, dx, dy = iz * step_z, ix * step_x, iy * step_y
                    fname = f"img_Z{dz}_X{dx}_Y{dy}.png"
                    frame = _degrade_frame(sharp, iz, ix, iy)
                    ok = cv2.imwrite(str(vdir / fname), frame)
                    assert ok, f"failed to write {fname}"
                    label_rows.append(
                        [fname, iz, ix, iy, dz, dx, dy, 30000 + dz, dx, dy]
                    )
        with (vdir / "dataset_labels.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(
                ["filename", "iz", "ix", "iy", "dZ", "dSx", "dSy", "abs_Z", "abs_Sx", "abs_Sy"]
            )
            w.writerows(label_rows)
        manifest_rows.append(
            [
                vol_id,
                "2026-05-01",
                5,
                len(label_rows),
                size,
                size,
                step_z,
                step_x,
                step_y,
                "" if mag is None else mag,
            ]
        )

    with (root / "volumes.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "volume_id",
                "acquired_date",
                "grid_size",
                "n_images",
                "image_width",
                "image_height",
                "step_dz_dac",
                "step_dsx_dac",
                "step_dsy_dac",
                "magnification_x",
            ]
        )
        w.writerows(manifest_rows)

    return root


@pytest.fixture(scope="session")
def synthetic_feature_tables(
    synthetic_dataset: Path, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """Precompute ``[steer_lmin_s2, polar_total]`` feature tables for the synthetic dataset."""
    out = tmp_path_factory.mktemp("synth_feature_tables")
    polar = DEFAULT_POLAR_CONFIG
    grids = build_grids(synthetic_dataset)
    for gid, grid in sorted(grids.items()):
        table = np.empty(
            (len(grid.z_vals), len(grid.x_vals), len(grid.y_vals), polar.n_features),
            dtype=np.float32,
        )
        for i, z in enumerate(grid.z_vals):
            for j, x in enumerate(grid.x_vals):
                for k, y in enumerate(grid.y_vals):
                    img = cv2.imread(str(grid.path(z, x, y)), cv2.IMREAD_GRAYSCALE)
                    table[i, j, k] = fft_polar_features(img, polar=polar)
        np.savez_compressed(
            out / f"{gid}.npz",
            features=table,
            **{LOCAL_SCALE_KEY: local_adjacent_scale(table).astype(np.float32)},
            feature_names=np.array(polar.feature_names),
            z_vals=np.array(grid.z_vals, np.int64),
            x_vals=np.array(grid.x_vals, np.int64),
            y_vals=np.array(grid.y_vals, np.int64),
        )
    return out
