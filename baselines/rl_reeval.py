"""Re-evaluate saved RL fold models under a different step cap (e.g. 25 steps).

Example::

    python -m baselines.rl_reeval --budget 25 --workers 5
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from baselines import bench  # noqa: E402


def out_dir(budget: int, key: str, fold: int) -> Path:
    return bench.active().rl_dir(budget) / key / f"fold{fold}"


def run_one(key: str, fold: int, budget: int) -> dict:
    import torch

    torch.set_num_threads(1)
    from sem_fastgym.agent import algorithms, artifacts
    from sem_fastgym.agent.env_factory import EnvFactory
    from sem_fastgym.agent.evaluation import episodes_to_rows, evaluate_model

    B = bench.active()
    run_dir = next(p for p in sorted(B.rl_stage_dir(key).glob(f"*fold{fold}*")) if p.is_dir())
    loaded = artifacts.load_run(run_dir)
    plan = B.fold(fold)
    if sorted(loaded.split_info["val"]) != sorted(plan["val"]):
        raise ValueError(f"{run_dir}: held-out volumes differ from plan")
    factory = EnvFactory.from_loaded_run(loaded)
    env = factory.make_eval_env("val")
    env.unwrapped.max_steps = int(budget)
    model = algorithms.load_model(loaded.config.algorithm, str(loaded.model_path), device="cpu")
    episodes, metrics = evaluate_model(model, env)
    rows = episodes_to_rows(episodes)
    d = out_dir(budget, key, fold)
    d.mkdir(parents=True, exist_ok=True)
    with (d / "eval_val_final.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (d / "source.json").write_text(
        json.dumps({"run_dir": str(run_dir), "max_steps": budget}, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "key": key,
        "fold": fold,
        "success": metrics["success"]["rate"],
        "mean_grid_success": metrics["mean_grid_success_rate"],
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--bench", default=None, help="benchmark name (default: v1)")
    p.add_argument("--budget", type=int, default=25)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--refs", nargs="*", default=None)
    p.add_argument("--folds", nargs="*", type=int, default=None)
    args = p.parse_args(argv)
    B = bench.select(args.bench)
    print(B.describe(), flush=True)
    folds = args.folds if args.folds is not None else [int(f["fold"]) for f in B.plan()["folds"]]
    jobs = [(k, f, args.budget) for k in (args.refs or list(B.rl_refs)) for f in folds]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for res in pool.map(run_one, *zip(*jobs)):
            print(json.dumps(res), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
