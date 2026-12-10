"""Precompute 2-step open-world Gaussian MTF beam-model OOB feature tables.

Fits :class:`sem_fastgym.oob_synth.GridSynth` to each recorded volume, renders
frames up to ``--margin`` steps past every boundary, and stores
``[steer_lmin_s2, polar_total]`` under ``outputs/feature_tables/oob_beam_lmin_ptot/raw/``.

Example::

    python scripts/build_oob_tables.py --margin 3 --workers 8
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sem_fastgym.dataset import list_grid_ids  # noqa: E402
from sem_fastgym.features import DEFAULT_POLAR_CONFIG, fft_polar_features  # noqa: E402
from sem_fastgym.oob_synth import GridImages, GridSynth, load_fit  # noqa: E402


def _build_one(job: tuple[Path, str, Path, int, Path]) -> tuple[str, float, list[float]]:
    dataset, gid, out, margin, fit_cache = job
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    t0 = time.time()
    polar = DEFAULT_POLAR_CONFIG
    images = GridImages(dataset, gid)
    synth = GridSynth(images, load_fit(images, fit_cache, exclude_outer=False))
    n = images.size
    shape = tuple(s + 2 * margin for s in n)
    raw = np.empty(shape + (polar.n_features,), np.float32)
    for i in range(shape[0]):
        for j in range(shape[1]):
            for k in range(shape[2]):
                d = (
                    i - margin - images.center[0],
                    j - margin - images.center[1],
                    k - margin - images.center[2],
                )
                frame, _ = synth.frame(d)
                raw[i, j, k] = fft_polar_features(frame, polar=polar)
    if not (np.isfinite(raw).all() and (raw > 0).all()):
        raise ValueError(f"{gid}: non-finite or non-positive OOB features")
    vals = {f"{a}_vals": np.array(v, np.int64) for a, v in zip("zxy", images.values)}
    np.savez_compressed(
        out / "raw" / f"{gid}.npz",
        features=raw,
        margin=margin,
        feature_names=np.array(polar.feature_names),
        **vals,
    )
    return gid, time.time() - t0, synth.fit.theta.tolist()


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", type=Path, default=REPO / "data/sem_fastgym_v1")
    p.add_argument("--out", type=Path, default=REPO / "outputs/feature_tables/oob_beam_lmin_ptot")
    p.add_argument("--margin", type=int, default=3)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--fit-cache", type=Path, default=REPO / "outputs/oob_fit_cache")
    p.add_argument("--grids", nargs="*", default=None)
    p.add_argument("--force", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    (args.out / "raw").mkdir(parents=True, exist_ok=True)
    grids = args.grids or list_grid_ids(args.dataset)
    jobs = [
        (args.dataset, g, args.out, args.margin, args.fit_cache)
        for g in grids
        if args.force or not (args.out / "raw" / f"{g}.npz").is_file()
    ]
    jobs.sort(key=lambda j: -len(list((args.dataset / j[1]).glob("*.png"))))
    print(f"{len(grids) - len(jobs)} volumes cached; building {len(jobs)} (margin {args.margin})", flush=True)
    if args.workers <= 1:
        for job in jobs:
            gid, dt, theta = _build_one(job)
            print(f"done {gid} in {dt:.1f}s theta={np.round(theta, 3).tolist()}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for gid, dt, theta in pool.map(_build_one, jobs):
                print(f"done {gid} in {dt:.1f}s theta={np.round(theta, 3).tolist()}", flush=True)
    (args.out / "manifest.json").write_text(
        json.dumps(
            {
                "dataset_path": str(args.dataset),
                "margin": args.margin,
                "grids": grids,
                "polar": DEFAULT_POLAR_CONFIG.to_dict(),
                "renderer": "sem_fastgym.oob_synth.GridSynth",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
