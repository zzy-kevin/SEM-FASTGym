"""Cross-platform orchestrator for the full SEM-FASTGym V1.0 13-baseline benchmark.

Runs all cache construction steps, classical/spectral/Bayesian searches, MAPFoSt,
DAgger imitation (with and without augmentation), and optional DeepFocus CNN
training across the canonical 5-fold split.

Example::

    python scripts/run_benchmark.py --workers 8 --skip-deepfocus
    python scripts/run_benchmark.py --workers 8
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

CLASSICAL_METHODS = [
    "stop_at_start",
    "random_sampling",
    "coordinate_sweep",
    "hill_climb",
    "quadratic_line_search",
    "nelder_mead",
    "beacon",
    "gpr_exploit",
    "ong1997",
]


def _run(cmd: list[str], env: dict[str, str]) -> None:
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=REPO, env=env, check=True)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--folds", nargs="*", type=int, default=None)
    p.add_argument("--caps", nargs="*", type=int, default=[50, 25])
    p.add_argument("--skip-deepfocus", action="store_true")
    p.add_argument("--deepfocus-steps", type=int, default=1_000_000)
    p.add_argument("--python", type=str, default=sys.executable)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    env = dict(os.environ)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[var] = "1"
    py = args.python
    w = str(args.workers)
    fold_args = ["--folds", *[str(f) for f in args.folds]] if args.folds is not None else []

    # 1. Build per-volume and open-world caches
    _run([py, "-m", "baselines.tables", "--workers", w], env)
    _run([py, "-m", "baselines.tables_open", "--workers", w], env)
    _run([py, "-m", "baselines.frames_open", "--workers", w], env)
    _run([py, "-m", "baselines.tables_open", "--workers", w, "--add-median"], env)
    _run([py, "-m", "baselines.mapfost_tables", "--workers", w], env)

    # 2. Run classical, spectral, Bayesian, and MAPFoSt baselines
    for cap in args.caps:
        _run(
            [
                py,
                "scripts/run_baselines.py",
                "--main-budget",
                str(cap),
                "--methods",
                *CLASSICAL_METHODS,
                "mapfost",
                "--workers",
                w,
                "--no-plot",
                *fold_args,
            ],
            env,
        )

    # 3. Supervised imitation (DAgger, clean and augmented)
    im_workers = str(min(args.workers, 5))
    _run([py, "-m", "baselines.imitation", "--workers", im_workers, *fold_args], env)
    _run([py, "-m", "baselines.imitation", "--workers", im_workers, "--augment", *fold_args], env)

    # 4. Focus-pair CNN (DeepFocus)
    if not args.skip_deepfocus:
        _run(
            [
                py,
                "-m",
                "baselines.deepfocus_style",
                "--arms",
                "pair",
                "--steps",
                str(args.deepfocus_steps),
                *fold_args,
            ],
            env,
        )
        for cap in args.caps:
            _run(
                [
                    py,
                    "scripts/run_baselines.py",
                    "--main-budget",
                    str(cap),
                    "--methods",
                    "deepfocus_pair",
                    "--workers",
                    w,
                    "--no-plot",
                    *fold_args,
                ],
                env,
            )

    # 5. Re-evaluate any complete trained RL checkpoints under non-headline caps (e.g. cap 25)
    from baselines import bench as _bench

    _b = _bench.active()
    target_folds = (
        [int(f) for f in args.folds]
        if args.folds is not None
        else [int(e["fold"]) for e in _b.plan()["folds"]]
    )
    avail_refs = [
        k
        for k in _b.rl_refs
        if _b.rl_stage_dir(k).is_dir()
        and all(
            any(
                p.is_dir() and (p / "model.zip").is_file()
                for p in _b.rl_stage_dir(k).glob(f"*fold{f}*")
            )
            for f in target_folds
        )
    ]
    for cap in args.caps:
        if avail_refs and cap != _bench.HEADLINE_CAP:
            _run(
                [
                    py,
                    "-m",
                    "baselines.rl_reeval",
                    "--budget",
                    str(cap),
                    "--refs",
                    *avail_refs,
                    "--workers",
                    str(min(args.workers, 5)),
                    *fold_args,
                ],
                env,
            )

    # 6. Summary tables and comparison plots
    for cap in args.caps:
        _run([py, "scripts/plot_baselines.py", "--budget", str(cap), *fold_args], env)

    print("Benchmark complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
