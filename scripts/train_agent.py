"""Train one SEM-FASTGym PPO agent from a JSON RunConfig.

Example::

    python scripts/train_agent.py --config configs/cv5_plain47_64_64_32.json --seed 0
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sem_fastgym.agent import algorithms, artifacts  # noqa: E402
from sem_fastgym.agent.config import RunConfig  # noqa: E402
from sem_fastgym.agent.env_factory import EnvFactory  # noqa: E402
from sem_fastgym.agent.evaluation import (  # noqa: E402
    make_train_episode_logger,
    make_validation_callback,
)
from sem_fastgym.dataset import list_grid_ids  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="run config JSON path")
    parser.add_argument("--fold", type=int, default=None, help="override fold index")
    parser.add_argument("--seed", type=int, default=None, help="override random seed")
    parser.add_argument("--total-timesteps", type=int, default=None, help="override timesteps")
    parser.add_argument("--device", type=str, default=None, help="override device (cpu/cuda/auto)")
    parser.add_argument("--output-dir", type=str, default=None, help="override output_dir")
    parser.add_argument("--run-name", type=str, default=None, help="override run name")
    parser.add_argument("--val-grids", type=str, nargs="+", default=None)
    parser.add_argument("--synthetic-tables-path", type=str, default=None)
    parser.add_argument("--synthetic-prob", type=float, default=None)
    parser.add_argument("--keep-checkpoints", action="store_true")
    parser.add_argument("--verbose", type=int, default=1)
    return parser.parse_args(argv)


def prune_intermediate_checkpoints(checkpoint_dir: Path) -> list[Path]:
    if not checkpoint_dir.is_dir():
        return []
    ckpts = sorted(
        (int(p.name[len("ckpt_"):-len("_steps.zip")]), p)
        for p in checkpoint_dir.glob("ckpt_*_steps.zip")
        if p.name[len("ckpt_"):-len("_steps.zip")].isdigit()
    )
    removed = [p for _, p in ckpts[:-1]]
    for p in removed:
        p.unlink()
    return removed


def resolve_config(args: argparse.Namespace) -> RunConfig:
    config = RunConfig.load(args.config)
    overrides: dict = {}
    for key in (
        "fold",
        "seed",
        "total_timesteps",
        "device",
        "output_dir",
        "run_name",
        "synthetic_tables_path",
        "synthetic_prob",
    ):
        val = getattr(args, key)
        if val is not None:
            overrides[key] = val
    if args.val_grids is not None:
        overrides["val_grids"] = tuple(args.val_grids)
    return config.with_overrides(**overrides) if overrides else config


def default_run_name(config: RunConfig) -> str:
    if config.run_name:
        return config.run_name
    if config.mode == "final_fit":
        return f"{config.algorithm}_final_fit_seed{config.seed}"
    return f"{config.algorithm}_fold{config.fold}_seed{config.seed}"


def _build_factory(config: RunConfig) -> EnvFactory:
    if config.mode == "final_fit":
        all_ids = sorted(list_grid_ids(config.dataset_path))
        return EnvFactory.from_explicit_split(config, train=all_ids)
    if config.mode == "train_val":
        all_ids = sorted(list_grid_ids(config.dataset_path))
        val = list(config.val_grids)
        missing = sorted(set(val) - set(all_ids))
        if missing:
            raise ValueError(f"val_grids not present in dataset: {missing}")
        train = [g for g in all_ids if g not in set(val)]
        return EnvFactory.from_explicit_split(config, train=train, val=val)
    return EnvFactory.from_config(config)


def main(argv=None) -> int:
    args = parse_args(argv)
    config = resolve_config(args)
    algorithms.validate_algo_kwargs(config.algorithm, config.algo_kwargs)

    print(
        f"Algorithm: {config.algorithm}   mode={config.mode}   "
        f"fold={config.fold}   seed={config.seed}"
    )
    print(f"Dataset:   {config.dataset_path}")
    factory = _build_factory(config)
    layout = factory.observation_layout()
    print(f"Train volumes: {len(factory.split.train)}  Val volumes: {len(factory.split.val)}")
    print(f"Observation dim: {layout['observation_dim']} (features={layout['feature_names']})")

    run_dir = Path(config.output_dir) / default_run_name(config)
    artifacts.save_static_artifacts(
        run_dir,
        config=config,
        feature_config=factory.feature_config,
        normalizer=factory.normalizer,
        split=factory.split,
        observation_layout=layout,
    )
    print(f"Run directory: {run_dir}")

    train_env = factory.make_train_env()
    model = algorithms.build_model(config, train_env, verbose=args.verbose)

    from stable_baselines3.common.callbacks import CheckpointCallback

    callbacks = [
        CheckpointCallback(
            save_freq=config.checkpoint_interval,
            save_path=str(run_dir / "checkpoints"),
            name_prefix="ckpt",
        ),
        make_train_episode_logger(run_dir / artifacts.TRAIN_EPISODES_FILENAME),
    ]
    validation_cb = None
    if factory.split.val:
        val_env = factory.make_eval_env("val")
        validation_cb = make_validation_callback(
            val_env,
            eval_freq=config.eval_interval,
            deterministic=config.eval_deterministic,
            max_per_grid=config.eval_max_starts_per_grid,
            best_model_path=(
                str(run_dir / artifacts.BEST_MODEL_FILENAME) if config.select_best_on_val else None
            ),
            seed=config.seed,
            verbose=args.verbose,
        )
        callbacks.append(validation_cb)

    print(f"Training for {config.total_timesteps:,} timesteps...")
    start = time.time()
    model.learn(
        total_timesteps=config.total_timesteps,
        callback=callbacks,
        progress_bar=False,
        reset_num_timesteps=True,
    )
    elapsed = time.time() - start

    model.save(str(run_dir / artifacts.MODEL_FILENAME))
    if not args.keep_checkpoints:
        prune_intermediate_checkpoints(run_dir / "checkpoints")

    artifacts.write_summary(
        run_dir,
        artifacts.TRAINING_SUMMARY_FILENAME,
        {
            "algorithm": config.algorithm,
            "mode": config.mode,
            "fold": config.fold,
            "seed": config.seed,
            "total_timesteps": config.total_timesteps,
            "elapsed_seconds": elapsed,
            "train_grids": list(factory.split.train),
            "val_grids": list(factory.split.val),
            "test_grids": list(factory.split.test),
            "observation_dim": layout["observation_dim"],
            "device": config.device,
            "synthetic_tables_path": config.synthetic_tables_path,
            "synthetic_prob": config.synthetic_prob,
            "spatial_aug": config.spatial_aug,
        },
    )
    if validation_cb is not None:
        artifacts.write_summary(
            run_dir,
            artifacts.VALIDATION_SUMMARY_FILENAME,
            {
                "metric": "exact_centre_success_stop_rate",
                "select_best_on_val": config.select_best_on_val,
                "best_success_rate": validation_cb.best_success_rate,
                "best_timesteps": validation_cb.best_timesteps,
                "eval_max_starts_per_grid": config.eval_max_starts_per_grid,
                "history": validation_cb.history,
            },
        )

    print(f"\nTraining complete in {elapsed:.1f}s -> {run_dir / artifacts.MODEL_FILENAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
