"""Precompute per-volume ``[steer_lmin_s2, polar_total]`` feature tables.

Reads all 40 volumes in ``data/sem_fastgym_v1/`` and writes one ``.npz`` per
volume under ``outputs/feature_tables/lmin_ptot/`` so RL training and evaluation
avoid repeated PNG decoding.

Example::

    python scripts/build_feature_tables.py --workers 8
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sem_fastgym.dataset import load_image  # noqa: E402
from sem_fastgym.env import build_grids  # noqa: E402
from sem_fastgym.feature_aug import LOCAL_SCALE_KEY, local_adjacent_scale  # noqa: E402
from sem_fastgym.features import DEFAULT_POLAR_CONFIG, fft_polar_features  # noqa: E402


def _build_one(job: tuple[Path, str, Path]) -> str:
    dataset, gid, out = job
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    polar = DEFAULT_POLAR_CONFIG
    grid = build_grids(dataset)[gid]
    table = np.empty(
        (len(grid.z_vals), len(grid.x_vals), len(grid.y_vals), polar.n_features), np.float32
    )
    for i, z in enumerate(grid.z_vals):
        for j, x in enumerate(grid.x_vals):
            for k, y in enumerate(grid.y_vals):
                table[i, j, k] = fft_polar_features(load_image(grid.path(z, x, y)), polar=polar)
    if not (np.isfinite(table).all() and (table > 0).all()):
        raise ValueError(f"{gid}: non-finite or non-positive sharpness features")
    np.savez_compressed(
        out / f"{gid}.npz",
        features=table,
        **{LOCAL_SCALE_KEY: local_adjacent_scale(table).astype(np.float32)},
        feature_names=np.array(polar.feature_names),
        z_vals=np.array(grid.z_vals, np.int64),
        x_vals=np.array(grid.x_vals, np.int64),
        y_vals=np.array(grid.y_vals, np.int64),
    )
    return gid


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", type=Path, default=REPO / "data/sem_fastgym_v1")
    p.add_argument("--out", type=Path, default=REPO / "outputs/feature_tables/lmin_ptot")
    p.add_argument("--grids", nargs="*", default=None)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--force", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    all_grids = sorted(build_grids(args.dataset))
    grids = args.grids or all_grids
    jobs = [
        (args.dataset, g, args.out)
        for g in grids
        if args.force or not (args.out / f"{g}.npz").is_file()
    ]
    print(f"{len(grids) - len(jobs)} volumes cached; building {len(jobs)}", flush=True)
    if args.workers <= 1:
        for job in jobs:
            print("done", _build_one(job), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for gid in pool.map(_build_one, jobs):
                print("done", gid, flush=True)
    (args.out / "manifest.json").write_text(
        json.dumps(
            {
                "dataset_path": str(args.dataset),
                "grids": grids,
                "polar": DEFAULT_POLAR_CONFIG.to_dict(),
                "feature_names": list(DEFAULT_POLAR_CONFIG.feature_names),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
