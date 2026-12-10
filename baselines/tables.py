"""Per-volume sharpness measurement tables for classical and spectral baselines.

Precomputes per-micrograph scalar sharpness scores (variance, normalized variance,
Tenengrad, Laplacian variance, Brenner gradient, mid-band FFT power, ``polar_total``)
and Ong et al. (1997) thresholded-FFT sector counts once per volume.

Example::

    python -m baselines.tables --workers 8
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from baselines import bench  # noqa: E402
from sem_fastgym.dataset import load_image, parse_offsets  # noqa: E402
from sem_fastgym.features import PolarConfig, fft_polar_features  # noqa: E402

MEASURES = (
    "variance",
    "normvar",
    "tenengrad",
    "laplacian",
    "brenner",
    "fft_midpass",
    "polar_total",
)
ONG_THRESHOLDS = tuple(range(60, 201, 10))

_POLAR_TOTAL_CFG = PolarConfig(
    band_edges=(6, 13, 29, 63),
    n_slices=4,
    use_power=False,
    window=True,
    share_normalize=False,
    include_total=True,
    median_ksize=7,
    log_polar=False,
    total_only=True,
    lmin_first=False,
)


def _radius2(shape):
    h, w = shape
    cy, cx = h // 2, w // 2
    Y, X = np.ogrid[:h, :w]
    return (X - cx) ** 2 + (Y - cy) ** 2


def fft_midpass(img: np.ndarray, *, median_ksize: int = 7, r_inner: int = 6, r_outer: int = 90) -> float:
    """Mid-frequency FFT power after median filtering."""
    img_m = cv2.medianBlur(img.astype(np.uint8), median_ksize)
    psd = np.abs(np.fft.fftshift(np.fft.fft2(img_m.astype(np.float32)))) ** 2
    r2 = _radius2(psd.shape)
    return float(np.sum(psd[(r2 >= r_inner ** 2) & (r2 <= r_outer ** 2)]))


def scalar_measures(img: np.ndarray) -> dict[str, float]:
    """Compute standard scalar focus/sharpness measures on one grayscale frame."""
    f = img.astype(np.float64)
    mean = float(f.mean())
    var = float(f.var())
    gx = cv2.Sobel(f, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_64F, 0, 1, ksize=3)
    return {
        "variance": var,
        "normvar": var / max(mean, 1e-9) ** 2,
        "tenengrad": float(np.mean(gx * gx + gy * gy)),
        "laplacian": float(cv2.Laplacian(f, cv2.CV_64F, ksize=3).var()),
        "brenner": float(np.mean((f[:, 2:] - f[:, :-2]) ** 2)),
        "fft_midpass": fft_midpass(img),
    }


_SECTOR_CACHE: dict[tuple[int, int], dict[str, np.ndarray]] = {}


def _ong_sectors(shape) -> dict[str, np.ndarray]:
    """Four 45-degree folded sector pairs of the centered FFT plane (Ong et al. 1997)."""
    key = tuple(shape)
    if key not in _SECTOR_CACHE:
        h, w = shape
        Y, X = np.mgrid[:h, :w]
        theta = np.degrees(np.arctan2(Y - h // 2, X - w // 2)) % 180.0
        dist = lambda c: np.minimum(np.abs(theta - c), 180.0 - np.abs(theta - c))
        _SECTOR_CACHE[key] = {
            "R12": dist(0.0) < 22.5,
            "R34": dist(90.0) < 22.5,
            "S12": dist(45.0) < 22.5,
            "S34": dist(135.0) < 22.5,
        }
    return _SECTOR_CACHE[key]


def ong_counts(img: np.ndarray, thresholds=ONG_THRESHOLDS) -> dict[str, np.ndarray]:
    """Thresholded log-scaled FFT point counts (Ong, Phang & Thong 1997, eq. 1)."""
    mag = np.abs(np.fft.fftshift(np.fft.fft2(img.astype(np.float64))))
    s = np.log1p(mag)
    s *= 255.0 / max(float(s.max()), 1e-12)
    sectors = _ong_sectors(s.shape)
    out = {k: np.zeros(len(thresholds)) for k in ("P", "R12", "R34", "S12", "S34")}
    for i, t in enumerate(thresholds):
        on = s >= t
        out["P"][i] = on.sum()
        for name, mask in sectors.items():
            out[name][i] = np.count_nonzero(on & mask)
    return out


def build_grid(grid_id: str) -> Path:
    B = bench.active()
    grid_dir = B.dataset / grid_id
    files = sorted(grid_dir.glob("*.png"))
    offsets = [parse_offsets(p.name) for p in files]
    zs = sorted({o[0] for o in offsets})
    xs = sorted({o[1] for o in offsets})
    ys = sorted({o[2] for o in offsets})
    shape = (len(zs), len(xs), len(ys))
    if len(files) != shape[0] * shape[1] * shape[2]:
        raise ValueError(f"{grid_id}: {len(files)} images for a {shape} volume")
    zi, xi, yi = ({v: i for i, v in enumerate(a)} for a in (zs, xs, ys))

    arrays: dict[str, np.ndarray] = {}
    for name in MEASURES:
        arrays[f"measure__{name}"] = np.full(shape, np.nan)
    for name in ("P", "R12", "R34", "S12", "S34"):
        arrays[f"ong__{name}"] = np.full(shape + (len(ONG_THRESHOLDS),), np.nan)

    feat_table_file = B.feature_tables / f"{grid_id}.npz"
    use_cached_polar = feat_table_file.is_file()

    for path, (dz, dx, dy) in zip(files, offsets):
        idx = (zi[dz], xi[dx], yi[dy])
        img = load_image(path)
        for name, value in scalar_measures(img).items():
            arrays[f"measure__{name}"][idx] = value
        if not use_cached_polar:
            arrays["measure__polar_total"][idx] = float(
                fft_polar_features(img, polar=_POLAR_TOTAL_CFG)[0]
            )
        for name, counts in ong_counts(img).items():
            arrays[f"ong__{name}"][idx] = counts

    if use_cached_polar:
        with np.load(feat_table_file, allow_pickle=True) as z:
            if list(z["z_vals"]) != zs or list(z["x_vals"]) != xs or list(z["y_vals"]) != ys:
                raise ValueError(f"{grid_id}: feature table offsets differ from images")
            names = [str(n) for n in z["feature_names"]]
            feats = np.asarray(z["features"], dtype=np.float64)
        arrays["measure__polar_total"] = feats[..., names.index("polar_total")]

    for key, value in arrays.items():
        if value.dtype.kind == "f" and np.isnan(value).any():
            raise ValueError(f"{grid_id}: {key} has unfilled entries")
    arrays.update(
        z_vals=np.asarray(zs),
        x_vals=np.asarray(xs),
        y_vals=np.asarray(ys),
        ong_thresholds=np.asarray(ONG_THRESHOLDS),
    )
    B.grid_tables_dir.mkdir(parents=True, exist_ok=True)
    target = B.grid_tables_dir / f"{grid_id}.npz"
    np.savez_compressed(target, **arrays)
    return target


def list_grids() -> list[str]:
    return bench.active().grids()


def load_table(grid_id: str) -> dict[str, np.ndarray]:
    with np.load(bench.active().tables_dir / f"{grid_id}.npz", allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--bench", default=None, help="benchmark name (default: v1)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--grids", nargs="*", default=None)
    args = p.parse_args(argv)
    B = bench.select(args.bench)
    print(B.describe(), flush=True)
    grids = args.grids or list_grids()
    todo = (
        grids
        if args.grids
        else [g for g in grids if not (B.grid_tables_dir / f"{g}.npz").is_file()]
    )
    print(f"{len(grids) - len(todo)} volumes already built; building {len(todo)}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for target in pool.map(build_grid, todo):
            print("wrote", target, flush=True)
    manifest = {
        "grids": grids,
        "measures": list(MEASURES),
        "ong_thresholds": list(ONG_THRESHOLDS),
        "dataset": str(B.dataset),
    }
    (B.grid_tables_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
