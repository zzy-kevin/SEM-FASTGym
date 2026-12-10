"""Five-fold cross-validation runner for the headline SEM-FASTGym PPO agent.

For each requested seed and fold:
1. Measures train-only empirical log-contrast and jitter spreads from the fold's
   32 training volumes.
2. Trains the single-stage ``plain47`` ``[64, 64, 32]`` tanh PPO policy with
   50% pairwise synthetic volume blending and log-contrast/jitter from step 0.
3. Evaluates deterministically and exhaustively on all 8 held-out volumes.
4. Automatically generates both the five-panel training/validation curves and
   the five-panel per-volume stacked outcome figure.

Example::

    python scripts/run_cv5.py --seeds 0 1 2 --workers 5
    python scripts/run_cv5.py --seeds 0 --folds 0 --timesteps 2048 --smoke
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SCRIPT_DIR))

from plot_cv5_curves import draw_cv5_curves  # noqa: E402
from plot_cv5_outcomes import fig_per_grid  # noqa: E402
from sem_fastgym.agent.config import RunConfig  # noqa: E402
from sem_fastgym.feature_aug import measure_log_response  # noqa: E402


def _cpu_env(threads: int = 1) -> dict[str, str]:
    env = dict(os.environ)
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "TORCH_NUM_THREADS",
    ):
        env[var] = str(threads)
    return env


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base-config", type=Path, default=REPO / "configs/cv5_plain47_64_64_32.json")
    p.add_argument("--plan", type=Path, default=REPO / "configs/folds_cv5.json")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--folds", type=int, nargs="+", default=None)
    p.add_argument("--timesteps", type=int, default=None)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--python", type=str, default=sys.executable)
    return p.parse_args(argv)


def run_one(args: argparse.Namespace, base_cfg: RunConfig, entry: dict, seed: int) -> Path:
    fold = int(entry["fold"])
    train_ids = list(entry["train"])
    val_ids = list(entry["val"])

    out_root = REPO / ("outputs/runs/cv5_smoke" if args.smoke else "outputs/runs/cv5_plain47_64_64_32")
    seed_dir = out_root / f"seed{seed}"
    run_name = f"cv5_plain47_64_64_32_fold{fold}"
    run_dir = seed_dir / run_name
    cfg_path = seed_dir / "configs" / f"{run_name}.json"

    per = [measure_log_response(REPO / base_cfg.feature_tables_path, train_ids, channel=c) for c in range(2)]
    measured = {
        "contrast_sd": [float(per[0]["contrast_sd"]), float(per[1]["contrast_sd"])],
        "noise_sd": [float(per[0]["noise_sd"]), float(per[1]["noise_sd"])],
    }
    timesteps = 2048 if args.smoke else (args.timesteps or base_cfg.total_timesteps)
    ckpt_iv = 1024 if args.smoke else base_cfg.checkpoint_interval
    eval_iv = 1024 if args.smoke else base_cfg.eval_interval
    synth_base = Path(base_cfg.synthetic_tables_path).parent if base_cfg.synthetic_tables_path else None
    synth_path = str(synth_base / f"fold{fold}") if synth_base is not None else None

    cfg = base_cfg.with_overrides(
        fold=fold,
        seed=seed,
        val_grids=tuple(val_ids),
        spatial_aug=measured,
        synthetic_tables_path=synth_path,
        total_timesteps=timesteps,
        checkpoint_interval=ckpt_iv,
        eval_interval=eval_iv,
        eval_max_starts_per_grid=4 if args.smoke else base_cfg.eval_max_starts_per_grid,
        output_dir=str(seed_dir),
        run_name=run_name,
    )
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.save(cfg_path)

    log_dir = seed_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    env = _cpu_env(1)

    if not (args.skip_existing and (run_dir / "model.zip").is_file()):
        with (log_dir / f"{run_name}_train.log").open("w", encoding="utf-8") as fh:
            subprocess.run(
                [args.python, "scripts/train_agent.py", "--config", str(cfg_path), "--verbose", "0"],
                cwd=REPO,
                stdout=fh,
                stderr=subprocess.STDOUT,
                env=env,
                check=True,
            )

    eval_csv = run_dir / "eval_val_final.csv"
    if not (args.skip_existing and eval_csv.is_file()):
        eval_cmd = [
            args.python,
            "scripts/evaluate_agent.py",
            "--run-dir",
            str(run_dir),
            "--split",
            "val",
            "--model",
            "final",
            "--output-prefix",
            str(run_dir / "eval_val_final"),
        ] + (["--max-starts-per-grid", "4"] if args.smoke else ["--exhaustive"])
        with (log_dir / f"{run_name}_eval.log").open("w", encoding="utf-8") as fh:
            subprocess.run(eval_cmd, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT, env=env, check=True)

    print(f"[done] seed={seed} fold={fold} -> {run_dir}", flush=True)
    return run_dir


def main(argv=None) -> int:
    args = parse_args(argv)
    base_cfg = RunConfig.load(args.base_config)
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    entries = [
        e for e in sorted(plan["folds"], key=lambda x: int(x["fold"]))
        if args.folds is None or int(e["fold"]) in set(args.folds)
    ]

    jobs = [(e, s) for s in args.seeds for e in entries]
    if args.workers <= 1:
        for e, s in jobs:
            run_one(args, base_cfg, e, s)
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(run_one, args, base_cfg, e, s) for e, s in jobs]
            for fut in futs:
                fut.result()

    out_root = REPO / ("outputs/runs/cv5_smoke" if args.smoke else "outputs/runs/cv5_plain47_64_64_32")
    for s in args.seeds:
        seed_dir = out_root / f"seed{s}"
        fold_specs = [
            {"fold": int(e["fold"]), "val": e["val"], "run_dir": seed_dir / f"cv5_plain47_64_64_32_fold{e['fold']}"}
            for e in entries
        ]
        per_grid = fig_per_grid(
            fold_specs,
            seed_dir / "cv5_outcomes.png",
            title=f"SEM-FASTGym PPO [64, 64, 32] held-out outcomes (seed {s})",
        )
        draw_cv5_curves(
            [(f["fold"], f["run_dir"]) for f in fold_specs],
            seed_dir / "cv5_curves.png",
            title=f"SEM-FASTGym PPO [64, 64, 32] learning curves (seed {s})",
        )
        macro = float(np.mean(list(per_grid.values()))) if per_grid else 0.0
        print(f"[seed {s}] macro held-out success: {macro:.3f} (plots -> {seed_dir})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
