"""Precompute open-world MAPFoSt aberration estimates for every lattice point.

Uses the ``mapfost`` package (Binding, Mikula & Denk 2013, Gaussian MTF,
``est_aberr``) on symmetric focus pairs ``(z - k, x, y)`` and ``(z + k, x, y)``
from ``baselines.frames_open``.

Example::

    python -m baselines.mapfost_tables --workers 8
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from baselines import bench  # noqa: E402

KS = (1, 2)
NAS_OPEN = (0.25, 0.5, 1.0, 2.0)
CROP = 384


def nas() -> tuple:
    """Effective numerical apertures per grid step for open-world calibration."""
    return NAS_OPEN


def build_grid_open(grid_id: str) -> Path:
    from baselines import frames_open
    from baselines.tables import load_table
    from mapfost.mapfost import est_aberr

    B = bench.active()
    M = int(B.area_margin)
    t = load_table(grid_id)
    zs, xs, ys = (np.asarray(t[k]) for k in ("z_vals", "x_vals", "y_vals"))
    shape = tuple(int(s) for s in t["grid_shape"])
    ext = tuple(s + 2 * M for s in shape)
    frames = frames_open.load(grid_id)
    if frames.shape[:3] != ext:
        raise ValueError(f"{grid_id}: frame cache {frames.shape[:3]} != padded shape {ext}")
    NA = nas()

    def image(g):
        img = frames[tuple(a + M for a in g)]
        h, w = img.shape
        top, left = (h - CROP) // 2, (w - CROP) // 2
        return np.ascontiguousarray(img[top:top + CROP, left:left + CROP])

    est = np.full((len(KS), len(NA)) + ext + (3,), np.nan)
    ok = np.zeros((len(KS), len(NA)) + ext, dtype=bool)
    for iz, ix, iy in np.ndindex(*ext):
        gz, gx, gy = iz - M, ix - M, iy - M
        for ki, k in enumerate(KS):
            if not (-M <= gz - k and gz + k < shape[0] + M):
                continue
            pair = [image((gz - k, gx, gy)), image((gz + k, gx, gy))]
            for ni, na in enumerate(NA):
                valid, _, res = est_aberr(
                    pair,
                    [float(-k), float(k)],
                    pix_size_um=1.0,
                    num_aperture=na,
                    crop_size=(CROP, CROP),
                    crop_ref=[0, 0],
                    test_ims_aligned=1,
                )
                if valid is True and res is not None:
                    est[ki, ni, iz, ix, iy] = res.x
                    ok[ki, ni, iz, ix, iy] = True
    B.mapfost_dir.mkdir(parents=True, exist_ok=True)
    target = B.mapfost_dir / f"{grid_id}.npz"
    np.savez_compressed(
        target,
        est=est,
        ok=ok,
        ks=np.asarray(KS),
        nas=np.asarray(NA),
        z_vals=zs,
        x_vals=xs,
        y_vals=ys,
        margin=M,
        grid_shape=np.asarray(shape),
    )
    return target


def load(grid_id: str) -> dict:
    with np.load(bench.active().mapfost_dir / f"{grid_id}.npz") as z:
        return {k: z[k] for k in z.files}


def main(argv=None) -> int:
    from baselines.tables import list_grids

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--bench", default=None, help="benchmark name (default: v1)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--grids", nargs="*", default=None)
    args = p.parse_args(argv)
    B = bench.select(args.bench)
    print(B.describe(), flush=True)
    grids = args.grids or list_grids()
    grids.sort(key=lambda g: -len(list((B.dataset / g).glob("*.png"))))
    todo = (
        grids
        if args.grids
        else [g for g in grids if not (B.mapfost_dir / f"{g}.npz").is_file()]
    )
    print(f"{len(grids) - len(todo)} volumes already built; building {len(todo)}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for target in pool.map(build_grid_open, todo):
            print("wrote", target, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
