"""Open-world baseline measurement tables extending volume caches into the 2-step margin.

Renders out-of-bounds margin frames with :class:`sem_fastgym.oob_synth.GridSynth`
(the same Gaussian MTF beam model used by the RL environment) and evaluates every
baseline sharpness measure and Ong FFT sector count on them.

Example::

    python -m baselines.tables_open --workers 8
    python -m baselines.tables_open --workers 8 --add-median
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

from baselines import bench  # noqa: E402
from baselines.tables import ong_counts, scalar_measures  # noqa: E402

FIT_CACHE = REPO / "outputs/oob_fit_cache"
POLAR = dict(
    band_edges=[6, 13, 29, 63],
    n_slices=4,
    use_power=False,
    window=True,
    include_total=True,
    median_ksize=7,
    log_polar=False,
    total_only=True,
    share_normalize=False,
    lmin_first=False,
)
RTOL = 1e-6


def _measures(img: np.ndarray, polar) -> dict[str, np.ndarray]:
    from sem_fastgym.features import fft_polar_features

    out = {f"measure__{k}": v for k, v in scalar_measures(img).items()}
    out["measure__polar_total"] = float(fft_polar_features(img, polar=polar)[0])
    out.update({f"ong__{k}": v for k, v in ong_counts(img).items()})
    return out


def build_grid(job) -> tuple[str, dict]:
    grid_id, agent_oob = job
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from sem_fastgym.features import PolarConfig
    from sem_fastgym.oob_synth import GridImages, GridSynth, load_fit

    B = bench.active()
    M = int(B.area_margin)
    with np.load(B.grid_tables_dir / f"{grid_id}.npz", allow_pickle=True) as z:
        grid = {k: z[k] for k in z.files}
    shape = tuple(int(s) for s in grid["measure__variance"].shape)
    images = GridImages(B.dataset, grid_id)
    if tuple(images.size) != shape or list(images.center) != [s // 2 for s in shape]:
        raise ValueError(
            f"{grid_id}: renderer size {images.size} / center {images.center} vs table {shape}"
        )
    synth = GridSynth(images, load_fit(images, FIT_CACHE, exclude_outer=False))
    polar = PolarConfig.from_dict(POLAR)

    keys = [k for k in grid if k.startswith(("measure__", "ong__"))]
    ext = tuple(s + 2 * M for s in shape)
    out = {k: np.full(ext + grid[k].shape[3:], np.nan) for k in keys}
    for k in keys:
        out[k][M:M + shape[0], M:M + shape[1], M:M + shape[2]] = grid[k]

    rng = np.random.default_rng(0)
    checked = 0
    for flat in rng.choice(int(np.prod(shape)), size=3, replace=False):
        idx = np.unravel_index(int(flat), shape)
        frame, info = synth.frame(tuple(i - c for i, c in zip(idx, images.center)))
        assert info["real"]
        for k, v in _measures(frame, polar).items():
            if not np.allclose(v, grid[k][idx], rtol=RTOL, atol=0):
                raise ValueError(f"{grid_id}: {k} at {idx} recomputed {v} vs table {grid[k][idx]}")
        checked += 1

    n_out = 0
    for idx in np.ndindex(*ext):
        g = tuple(i - M for i in idx)
        if all(0 <= a < s for a, s in zip(g, shape)):
            continue
        frame, info = synth.frame(tuple(a - c for a, c in zip(g, images.center)))
        assert not info["real"]
        for k, v in _measures(frame, polar).items():
            out[k][idx] = v
        n_out += 1
    for k, v in out.items():
        if np.isnan(v).any():
            raise ValueError(f"{grid_id}: {k} has unfilled entries")

    worst = None
    agent_path = Path(agent_oob) / f"{grid_id}.npz" if agent_oob is not None else None
    if agent_path is not None and agent_path.is_file():
        with np.load(agent_path, allow_pickle=True) as z:
            names = [str(n) for n in z["feature_names"]]
            am = int(z["margin"])
            agent = np.asarray(z["features"], np.float64)[..., names.index("polar_total")]
        if am < M:
            raise ValueError(f"{grid_id}: agent beam table margin {am} < {M}")
        agent = agent[am - M:am - M + ext[0], am - M:am - M + ext[1], am - M:am - M + ext[2]]
        worst = float(np.max(np.abs(agent - out["measure__polar_total"]) / np.abs(agent)))
        if worst > 1e-5:
            raise ValueError(
                f"{grid_id}: polar_total differs from agent OOB table (rel {worst:.2e})"
            )

    B.tables_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        B.tables_dir / f"{grid_id}.npz",
        **out,
        margin=M,
        grid_shape=np.asarray(shape),
        z_vals=grid["z_vals"],
        x_vals=grid["x_vals"],
        y_vals=grid["y_vals"],
        ong_thresholds=grid["ong_thresholds"],
    )
    return grid_id, {
        "rendered": n_out,
        "real_frames_checked": checked,
        "polar_total_vs_agent_rel": worst,
    }


def add_median(grid_id: str) -> str:
    """Add 3x3 median-filtered variance (Batten 2000) and Ong FFT counts from frames_open."""
    import cv2
    from baselines import frames_open

    B = bench.active()
    path = B.tables_dir / f"{grid_id}.npz"
    with np.load(path, allow_pickle=True) as z:
        if "measure__variance_med3" in z.files:
            return grid_id
        table = {k: z[k] for k in z.files}
    frames = frames_open.load(grid_id)
    ext = frames.shape[:3]
    table["measure__variance_med3"] = np.empty(ext)
    for name in ("P", "R12", "R34", "S12", "S34"):
        table[f"ong3__{name}"] = np.empty(ext + table[f"ong__{name}"].shape[3:])
    for idx in np.ndindex(*ext):
        med = cv2.medianBlur(np.asarray(frames[idx]), 3)
        table["measure__variance_med3"][idx] = float(med.astype(np.float64).var())
        for name, counts in ong_counts(med).items():
            table[f"ong3__{name}"][idx] = counts
    np.savez_compressed(path, **table)
    return grid_id


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--bench", default=None, help="benchmark name (default: v1)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--grids", nargs="*", default=None)
    p.add_argument("--agent-oob-tables", type=Path, default=None)
    p.add_argument("--add-median", action="store_true")
    args = p.parse_args(argv)
    B = bench.select(args.bench)
    print(B.describe(), flush=True)
    agent_oob = args.agent_oob_tables or B.oob_tables
    grids = args.grids or B.grids()
    if args.add_median:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for gid in pool.map(add_median, grids):
                print("median done", gid, flush=True)
        return 0
    todo = (
        grids
        if args.grids
        else [g for g in grids if not (B.tables_dir / f"{g}.npz").is_file()]
    )
    print(f"{len(grids) - len(todo)} volumes already built; building {len(todo)}", flush=True)
    report = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for gid, info in pool.map(build_grid, [(g, agent_oob) for g in todo]):
            report[gid] = info
            print(gid, json.dumps(info), flush=True)
    manifest = B.tables_dir / "manifest.json"
    old = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {}
    old.update(
        {
            "margin": B.area_margin,
            "dataset": str(B.dataset),
            "renderer": "sem_fastgym.oob_synth.GridSynth",
            "fit_cache": str(FIT_CACHE),
            "agent_oob_tables": str(agent_oob),
            "grids": {**old.get("grids", {}), **report},
        }
    )
    manifest.write_text(json.dumps(old, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
