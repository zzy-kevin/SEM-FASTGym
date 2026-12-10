"""Memory-mapped open-world frame cache (recorded micrographs + 2-step beam-model margin).

Used by image-based baselines (MAPFoSt test pairs, DeepFocus focus-pair CNN, and
3x3 median-filtered quantities in ``baselines.tables_open --add-median``).

Example::

    python -m baselines.frames_open --workers 8
"""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from baselines import bench  # noqa: E402


def path(grid_id: str) -> Path:
    return bench.active().root / "frames_open" / f"{grid_id}.npy"


def load(grid_id: str) -> np.ndarray:
    return np.load(path(grid_id), mmap_mode="r")


def build_grid(grid_id: str) -> str:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from baselines.tables_open import FIT_CACHE
    from sem_fastgym.oob_synth import GridImages, GridSynth, load_fit

    B = bench.active()
    M = int(B.area_margin)
    images = GridImages(B.dataset, grid_id)
    synth = GridSynth(images, load_fit(images, FIT_CACHE, exclude_outer=False))
    shape = tuple(images.size)
    ext = tuple(s + 2 * M for s in shape)
    h, w = images.image((0, 0, 0)).shape
    target = path(grid_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".partial.npy")
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=ext + (h, w))
    for idx in np.ndindex(*ext):
        frame, _ = synth.frame(tuple(i - M - c for i, c in zip(idx, images.center)))
        out[idx] = frame
    out.flush()
    del out
    os.replace(tmp, target)
    return grid_id


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--bench", default=None, help="benchmark name (default: v1)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--grids", nargs="*", default=None)
    args = p.parse_args(argv)
    B = bench.select(args.bench)
    grids = args.grids or B.grids()
    todo = grids if args.grids else [g for g in grids if not path(g).is_file()]
    print(f"{len(grids) - len(todo)} volumes already rendered; rendering {len(todo)}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for gid in pool.map(build_grid, todo):
            print("wrote", gid, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
