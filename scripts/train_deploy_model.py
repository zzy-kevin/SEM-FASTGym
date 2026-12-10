"""Train, sanity-check, plot, and export the all-40 deployment PPO model to ONNX.

Trains the headline ``plain47`` ``[64, 64, 32]`` tanh PPO recipe across all 40
SEM-FASTGym V1.0 volumes (``mode="final_fit"``), exports ``policy.onnx`` +
``deploy_meta.json`` with 100% SB3 parity verification, and saves both the
rolling training curve and the 5-panel in-sample outcome sanity check.

Example::

    python scripts/train_deploy_model.py
    python scripts/train_deploy_model.py --smoke
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SCRIPT_DIR))

from plot_cv5_curves import load_train_episodes, rolling  # noqa: E402
from plot_cv5_outcomes import CATEGORIES, fig_per_grid, load_val_fractions  # noqa: E402
from precompute_interpolation_tables import precompute_fold_synthetic_tables  # noqa: E402
from sem_fastgym.agent.config import RunConfig  # noqa: E402
from sem_fastgym.dataset import list_grid_ids  # noqa: E402
from sem_fastgym.feature_aug import measure_log_response  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base-config", type=Path, default=REPO / "configs/deploy_all40.json")
    p.add_argument("--plan", type=Path, default=REPO / "configs/folds_cv5.json")
    p.add_argument("--name", type=str, default="plain47_64_64_32_all40")
    p.add_argument("--timesteps", type=int, default=3_500_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--window", type=int, default=500)
    p.add_argument("--dpi", type=int, default=160)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--python", type=str, default=sys.executable)
    return p.parse_args(argv)


def _cpu_env() -> dict[str, str]:
    env = dict(os.environ)
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "TORCH_NUM_THREADS",
    ):
        env[var] = "1"
    return env


def _run_logged(cmd: list[str], log_path: Path) -> float:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with log_path.open("w", encoding="utf-8", errors="replace") as fh:
        fh.write("$ " + " ".join(cmd) + "\n\n")
        fh.flush()
        proc = subprocess.run(
            cmd, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT, text=True, env=_cpu_env()
        )
    if proc.returncode != 0:
        raise RuntimeError(f"command failed (exit {proc.returncode}); see {log_path}")
    return time.time() - t0


def _plot_train_curve(run_dir: Path, out_path: Path, window: int, name: str, dpi: int) -> float:
    steps, ok = load_train_episodes(run_dir)
    if steps.size == 0:
        raise FileNotFoundError(f"no training episodes in {run_dir / 'train_episodes.csv'}")
    curve = rolling(ok, window)
    final_val = float(curve[-1])
    fig, ax = plt.subplots(figsize=(9.5, 4.8), layout="constrained")
    ax.plot(steps / 1000.0, curve, linewidth=2.0, color="#1f6fb4", label="Single-stage PPO")
    ax.set_xlabel("cumulative training steps (thousands)")
    ax.set_ylabel(f"training success rate (rolling {window} episodes)")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.25)
    ax.set_title(f"Deployment training curve ({name}, final rolling {final_val:.3f})")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return final_val


def main(argv=None) -> int:
    args = parse_args(argv)
    base_cfg = RunConfig.load(args.base_config)
    dataset_dir = REPO / base_cfg.dataset_path
    feat_dir = REPO / base_cfg.feature_tables_path
    all_ids = sorted(list_grid_ids(dataset_dir))

    sub = "smoke" if args.smoke else ""
    run_parent = REPO / "outputs/runs/deployment" / sub
    deploy_dir = REPO / "outputs/deployment" / sub
    bundle_dir = REPO / "outputs/deploy" / sub / args.name
    synth_base = REPO / ("outputs/synthetic_tables/deploy_smoke" if args.smoke else "outputs/synthetic_tables/deploy_all40_lmin_ptot")
    run_name = f"deploy_{args.name}"
    run_dir = run_parent / run_name
    cfg_path = deploy_dir / f"{run_name}.json"
    log_dir = deploy_dir / "logs"

    precompute_fold_synthetic_tables(
        {"fold": 0, "train": all_ids, "val": [], "test": []},
        feat_dir,
        synth_base,
        force=False,
        plan_held_out=[],
    )

    per = [measure_log_response(feat_dir, all_ids, channel=c) for c in range(2)]
    measured = {
        "contrast_sd": [float(per[0]["contrast_sd"]), float(per[1]["contrast_sd"])],
        "noise_sd": [float(per[0]["noise_sd"]), float(per[1]["noise_sd"])],
    }

    cfg = base_cfg.with_overrides(
        mode="final_fit",
        select_best_on_val=False,
        val_grids=None,
        seed=args.seed,
        total_timesteps=2048 if args.smoke else args.timesteps,
        checkpoint_interval=1024 if args.smoke else 100_000,
        spatial_aug=measured,
        synthetic_tables_path=str(synth_base / "fold0"),
        output_dir=str(run_parent),
        run_name=run_name,
    )
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.save(cfg_path)

    if not (args.skip_existing and (run_dir / "model.zip").is_file()):
        dt = _run_logged(
            [args.python, "scripts/train_agent.py", "--config", str(cfg_path), "--verbose", "0"],
            log_dir / f"{run_name}_train.log",
        )
        print(f"[train] done in {dt / 60:.1f} min")

    eval_csv = run_dir / "eval_train_final.csv"
    if not (args.skip_existing and eval_csv.is_file()):
        eval_cmd = [
            args.python,
            "scripts/evaluate_agent.py",
            "--run-dir",
            str(run_dir),
            "--split",
            "train",
            "--model",
            "final",
            "--output-prefix",
            str(run_dir / "eval_train_final"),
        ] + (["--max-starts-per-grid", "4"] if args.smoke else ["--exhaustive"])
        _run_logged(eval_cmd, log_dir / f"{run_name}_eval.log")

    check_n = "256" if args.smoke else "20000"
    _run_logged(
        [
            args.python,
            "scripts/export_deployment_bundle.py",
            "--run-dir",
            str(run_dir),
            "--output",
            str(bundle_dir),
            "--model",
            "final",
            "--model-id",
            args.name,
            "--check-samples",
            check_n,
        ],
        log_dir / f"{run_name}_export.log",
    )
    check = json.loads((bundle_dir / "bundle_check.json").read_text(encoding="utf-8"))
    if check["action_agreement"] != 1.0:
        raise RuntimeError(f"ONNX/SB3 parity check failed: {check}")

    train_curve_path = deploy_dir / "plots" / f"{args.name}_train_curve.png"
    insample_path = deploy_dir / "plots" / f"{args.name}_insample_outcomes.png"
    final_rolling = _plot_train_curve(run_dir, train_curve_path, args.window, args.name, args.dpi)

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    folds = [{"fold": int(e["fold"]), "val": list(e["val"]), "run_dir": run_dir} for e in plan["folds"]]
    fr = load_val_fractions(run_dir, "eval_train_final.csv")
    overall = float(np.mean([v["success"] for v in fr.values()]))
    fig_per_grid(
        folds,
        insample_path,
        dpi=args.dpi,
        eval_name="eval_train_final.csv",
        ylabel="fraction of in-sample episodes",
        title=f"Deployment checkpoint ({args.name}): in-sample check (macro {overall:.3f})",
    )
    summary = {
        "name": args.name,
        "smoke": args.smoke,
        "final_rolling_train_success": final_rolling,
        "insample_macro_success": overall,
        "composition": {c: float(np.mean([g[c] for g in fr.values()])) for c in CATEGORIES},
        "bundle_dir": str(bundle_dir),
        "plots": [str(train_curve_path), str(insample_path)],
    }
    (deploy_dir / f"{args.name}_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Exported verified ONNX bundle -> {bundle_dir} (in-sample macro {overall:.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
