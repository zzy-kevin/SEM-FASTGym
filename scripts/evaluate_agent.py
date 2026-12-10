"""Evaluate a saved SEM-FASTGym PPO run deterministically by exact-optimum success.

Example::

    python scripts/evaluate_agent.py --run-dir outputs/runs/cv5_plain47_64_64_32/seed0/cv5_plain47_64_64_32_fold0 --split val --exhaustive
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sem_fastgym.agent import algorithms, artifacts  # noqa: E402
from sem_fastgym.agent.env_factory import EnvFactory  # noqa: E402
from sem_fastgym.agent.evaluation import episodes_to_rows, evaluate_model  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, required=True, help="saved run directory")
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--exhaustive", action="store_true")
    parser.add_argument("--max-starts-per-grid", type=int, default=None)
    parser.add_argument("--model", choices=["final", "best"], default="final")
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--output-prefix", type=str, default=None)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    loaded = artifacts.load_run(args.run_dir)
    if args.max_steps is not None:
        loaded = dataclasses.replace(
            loaded, config=loaded.config.with_overrides(max_episode_steps=args.max_steps)
        )
    config = loaded.config
    factory = EnvFactory.from_loaded_run(loaded)
    eval_env = factory.make_eval_env(args.split)

    model_path = loaded.best_model_path if args.model == "best" else loaded.model_path
    if not model_path.is_file():
        raise FileNotFoundError(f"model artifact not found: {model_path}")
    model = algorithms.load_model(config.algorithm, str(model_path), device=config.device)

    if args.exhaustive:
        max_per_grid = None
    elif args.max_starts_per_grid is not None:
        max_per_grid = args.max_starts_per_grid
    else:
        max_per_grid = config.eval_max_starts_per_grid

    episodes, metrics = evaluate_model(
        model,
        eval_env,
        deterministic=not args.stochastic,
        max_per_grid=max_per_grid,
        seed=args.seed,
    )

    prefix = Path(args.output_prefix) if args.output_prefix else (args.run_dir / f"eval_{args.split}_final")
    json_path = prefix.with_suffix(".json")
    csv_path = prefix.with_suffix(".csv")

    report = {
        "run_dir": str(args.run_dir),
        "split": args.split,
        "model": args.model,
        "grid_ids": factory.grid_ids(args.split),
        "deterministic": not args.stochastic,
        "max_starts_per_grid": max_per_grid,
        "exhaustive": max_per_grid is None,
        "max_steps": config.max_episode_steps,
        "algorithm": config.algorithm,
        "fold": config.fold,
        "seed": config.seed,
        "metrics": metrics,
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    rows = episodes_to_rows(episodes)
    fieldnames = (
        list(rows[0].keys())
        if rows
        else [
            "grid_id",
            "start_z",
            "start_x",
            "start_y",
            "initial_distance",
            "outcome",
            "final_distance",
            "steps",
            "invalid_actions",
        ]
    )
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Episodes: {metrics['n_episodes']}")
    print(f"  exact-optimum success : {metrics['success']['rate']:.3f} (macro {metrics['mean_grid_success_rate']:.3f})")
    print(f"  wrong stop            : {metrics['wrong_stop']['rate']:.3f}")
    print(f"  truncated             : {metrics['truncated']['rate']:.3f}")
    print(f"  left area             : {metrics['left_area']['rate']:.3f}")
    print(f"Wrote {json_path} and {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
