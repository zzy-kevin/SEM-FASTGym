"""Run non-learned and model-based baselines under the SEM-FASTGym open-world protocol.

For each method and fold:
1. Selects hyperparameters on the fold's 32 training volumes only.
2. Evaluates the selected configuration exhaustively across all starting
   coordinates of the 8 held-out volumes.

Example::

    python scripts/run_baselines.py --workers 8 --main-budget 50
    python scripts/run_baselines.py --methods hill_climb quadratic_line_search --folds 0
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from baselines import bench  # noqa: E402
from baselines.episode import all_starts, run_episode, summarize, write_csv  # noqa: E402
from baselines.methods import METHODS  # noqa: E402
from baselines.tables import load_table  # noqa: E402

_TABLES: dict[str, dict] = {}


def out_root(budget: int) -> Path:
    return bench.active().methods_dir(budget)


def table(grid_id: str) -> dict:
    if grid_id not in _TABLES:
        _TABLES[grid_id] = load_table(grid_id)
        _TABLES[grid_id]["__grid_id"] = grid_id
    return _TABLES[grid_id]


def method_grid(method: str, train: list[str]) -> list[dict]:
    spec = METHODS[method]
    return spec["fit"](train) if spec.get("fit") else spec["grid"]


def seed_for(*parts) -> int:
    return zlib.crc32("|".join(str(p) for p in parts).encode())


def selection_starts(grid_id: str, n: int) -> list[tuple[int, int, int]]:
    starts = all_starts(table(grid_id))
    if n >= len(starts):
        return starts
    rng = np.random.default_rng(seed_for("select", grid_id))
    return [starts[i] for i in sorted(rng.choice(len(starts), size=n, replace=False))]


def run_set(method: str, params: dict, grid_starts: dict, budget: int):
    fn = METHODS[method]["fn"]
    results = []
    for grid_id, starts in grid_starts.items():
        t = table(grid_id)
        for s in starts:
            rng = np.random.default_rng(seed_for(method, grid_id, s))
            results.append(run_episode(fn, params, grid_id, t, s, budget, rng))
    return results


def select_task(
    method: str, fold: int, train: list[str], idxs: list[int], n_starts: int, budget: int
):
    grid_starts = {g: selection_starts(g, n_starts) for g in train}
    grid = method_grid(method, train)
    out = []
    for i in idxs:
        m = summarize(run_set(method, grid[i], grid_starts, budget))["macro"]
        out.append((i, m["success"], m["mean_frames"], m["never_terminate"]))
    return method, fold, out


def eval_task(
    method: str,
    fold: int,
    val: list[str],
    train: list[str],
    cfg_idx: int,
    budgets: list[int],
    main_budget: int,
):
    params = method_grid(method, train)[cfg_idx]
    grid_starts = {g: all_starts(table(g)) for g in val}
    fold_dir = out_root(main_budget) / method / f"fold{fold}"
    curve = {}
    for b in budgets:
        results = run_set(method, params, grid_starts, b)
        s = summarize(results)
        curve[str(b)] = {
            "macro": s["macro"],
            "per_grid_success": {g: v["success"] for g, v in s["per_grid"].items()},
        }
        if b == main_budget:
            write_csv(results, fold_dir / "eval_val_final.csv")
    (fold_dir / "budget_curve.json").write_text(
        json.dumps(curve, indent=2) + "\n", encoding="utf-8"
    )
    return method, fold, curve[str(main_budget)]["macro"]


def chunks(n: int, size: int):
    return [list(range(i, min(i + size, n))) for i in range(0, n, size)]


def jsonable(params: dict) -> dict:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in params.items()}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--methods",
        nargs="*",
        default=[m for m, spec in METHODS.items() if spec["fn"] is not None and spec.get("paper")],
    )
    p.add_argument("--folds", nargs="*", type=int, default=None)
    p.add_argument("--bench", default=None, help="benchmark name (default: v1)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--select-starts", type=int, default=96)
    p.add_argument("--budgets", nargs="*", type=int, default=list(bench.BUDGETS))
    p.add_argument("--main-budget", type=int, default=50)
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_args(argv)
    B = bench.select(args.bench)
    print(B.describe(), flush=True)
    if args.main_budget not in args.budgets:
        args.budgets.append(args.main_budget)
    OUT = out_root(args.main_budget)

    plan = B.plan()
    folds = [f for f in plan["folds"] if args.folds is None or f["fold"] in args.folds]
    t0 = time.time()

    scores: dict[tuple[str, int], list] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = []
        for method in args.methods:
            for f in folds:
                n_cfg = len(method_grid(method, f["train"]))
                size = max(1, n_cfg // 12) if n_cfg > 24 else n_cfg
                for idxs in chunks(n_cfg, size):
                    futures.append(
                        pool.submit(
                            select_task,
                            method,
                            f["fold"],
                            f["train"],
                            idxs,
                            args.select_starts,
                            args.main_budget,
                        )
                    )
        for fut in as_completed(futures):
            method, fold, out = fut.result()
            scores.setdefault((method, fold), []).extend(out)
        print(f"selection done in {time.time() - t0:.0f}s", flush=True)

        chosen = {}
        for (method, fold), rows in scores.items():
            rows.sort(key=lambda r: (-r[1], r[2]))
            best = rows[0][0]
            chosen[(method, fold)] = best
            fold_train = next(f["train"] for f in folds if f["fold"] == fold)
            grid = method_grid(method, fold_train)
            fold_dir = OUT / method / f"fold{fold}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            (fold_dir / "selection.json").write_text(
                json.dumps(
                    {
                        "method": method,
                        "fold": fold,
                        "budget": args.main_budget,
                        "select_starts_per_grid": args.select_starts,
                        "chosen_index": best,
                        "chosen_params": jsonable(grid[best]),
                        "train_success_of_chosen": rows[0][1],
                        "configs": [
                            {
                                "index": i,
                                "params": jsonable(grid[i]),
                                "train_success": s,
                                "train_mean_frames": fr,
                                "train_truncated": tr,
                            }
                            for i, s, fr, tr in rows
                        ],
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

        futures = [
            pool.submit(
                eval_task,
                method,
                f["fold"],
                f["val"],
                f["train"],
                chosen[(method, f["fold"])],
                args.budgets,
                args.main_budget,
            )
            for method in args.methods
            for f in folds
        ]
        for fut in as_completed(futures):
            method, fold, macro = fut.result()
            print(
                f"{method:24s} fold {fold}  held-out success {macro['success']:.3f}  "
                f"steps {macro['mean_frames']:.1f}",
                flush=True,
            )

    print(f"all done in {time.time() - t0:.0f}s")
    if not args.no_plot:
        subprocess.run(
            [
                sys.executable,
                str(REPO / "scripts/plot_baselines.py"),
                "--bench",
                B.name,
                "--budget",
                str(args.main_budget),
            ],
            check=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
