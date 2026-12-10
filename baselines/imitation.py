"""Supervised imitation of the shortest-path oracle via DAgger (Ross et al. 2011).

Uses the identical 47-D observation pipeline, 13-action space, open-world
2-step beam margin, and exhaustive evaluation protocol as the PPO agent. Pass
``--augment`` to include synthetic interpolated volumes and log-contrast/jitter
augmentation during DAgger rollouts.

Example::

    python -m baselines.imitation --workers 5
    python -m baselines.imitation --workers 5 --augment
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from baselines import bench  # noqa: E402

AXIS_ACTIONS = {0: (1, 2, 3, 4), 1: (5, 6, 7, 8), 2: (9, 10, 11, 12)}


def oracle_action(index, center) -> int:
    offset = [c - i for i, c in zip(index, center)]
    if not any(offset):
        return 0
    axis = int(np.argmax(np.abs(offset)))
    d = offset[axis]
    neg_c, neg_f, pos_f, pos_c = AXIS_ACTIONS[axis]
    if d > 0:
        return pos_c if d >= 2 else pos_f
    return neg_c if d <= -2 else neg_f


class Policy:
    """PyTorch MLP classifier exposing the SB3-compatible ``predict`` interface."""

    def __init__(self, n_in: int, n_out: int, seed: int):
        import torch

        torch.manual_seed(seed)
        self.torch = torch
        self.net = torch.nn.Sequential(
            torch.nn.Linear(n_in, 256),
            torch.nn.Tanh(),
            torch.nn.Linear(256, 256),
            torch.nn.Tanh(),
            torch.nn.Linear(256, n_out),
        )

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int, seed: int) -> float:
        torch = self.torch
        g = torch.Generator().manual_seed(seed)
        Xt = torch.as_tensor(X, dtype=torch.float32)
        yt = torch.as_tensor(y, dtype=torch.long)
        opt = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        loss_fn = torch.nn.CrossEntropyLoss()
        n = len(Xt)
        for _ in range(epochs):
            perm = torch.randperm(n, generator=g)
            for i in range(0, n, 512):
                b = perm[i:i + 512]
                opt.zero_grad()
                loss = loss_fn(self.net(Xt[b]), yt[b])
                loss.backward()
                opt.step()
        with torch.no_grad():
            acc = float((self.net(Xt).argmax(1) == yt).float().mean())
        return acc

    def predict(self, obs, deterministic: bool = True, **_):
        with self.torch.no_grad():
            x = self.torch.as_tensor(np.asarray(obs, dtype=np.float32).reshape(1, -1))
            return np.array([int(self.net(x).argmax(1)[0])]), None


def collect(env, starts, policy=None, max_steps=50):
    base = env.unwrapped
    X, y = [], []
    for grid_id, start in starts:
        obs, info = env.reset(options={"grid_id": grid_id, "start": start})
        center = base._center_index()
        for _ in range(max_steps):
            idx = (info["z_index"], info["x_index"], info["y_index"])
            a_star = oracle_action(idx, center)
            X.append(np.asarray(obs, dtype=np.float32).reshape(-1))
            y.append(a_star)
            a = a_star if policy is None else int(policy.predict(obs)[0][0])
            obs, _r, terminated, truncated, info = env.step(a)
            if terminated or truncated:
                break
    return np.asarray(X), np.asarray(y)


def augmented_train_env(factory, seed: int):
    from sem_fastgym.agent.env_factory import (
        load_feature_tables,
        load_oob_tables,
        synthetic_oob_tables,
    )
    from sem_fastgym.env import Grid
    from sem_fastgym.interpolation import load_synthetic_tables

    cfg = factory.config
    real = factory.grid_ids("train")
    base = factory._make_base_env(real)
    if cfg.synthetic_tables_path is not None:
        tables = load_synthetic_tables(
            cfg.synthetic_tables_path,
            fold_train_ids=real,
            fold_held_out_ids=list(factory.split.val) + list(factory.split.test),
            expected_feature_names=list(factory.feature_config.active_feature_names),
            parent_tables=load_feature_tables(cfg.feature_tables_path, real),
            n_features=factory.feature_config.n_features,
            fold=cfg.fold,
        )
        grids = {
            g: Grid(
                grid_id=g,
                coords={},
                z_vals=[int(v) for v in t["z_vals"]],
                x_vals=[int(v) for v in t["x_vals"]],
                y_vals=[int(v) for v in t["y_vals"]],
            )
            for g, t in tables.items()
        }
        base.add_synthetic_grids(grids, {g: t["features"] for g, t in tables.items()})
        if cfg.oob_tables_path is not None:
            base.set_out_of_bounds_tables(
                synthetic_oob_tables(
                    cfg.synthetic_tables_path,
                    load_oob_tables(cfg.oob_tables_path, real),
                    {g: t["features"] for g, t in tables.items()},
                    fold=cfg.fold,
                )
            )
    return factory._wrap(base, augment_seed=seed + 10_000), real


def run_fold(
    fold: int,
    rounds: int,
    epochs: int,
    seed: int,
    augment: bool = False,
    config_path: Path | None = None,
) -> dict:
    import torch

    torch.set_num_threads(1)
    from sem_fastgym.agent.config import RunConfig
    from sem_fastgym.agent.env_factory import EnvFactory
    from sem_fastgym.agent.evaluation import enumerate_starts, episodes_to_rows, evaluate_model
    from sem_fastgym.feature_aug import measure_log_response

    B = bench.active()
    plan = B.fold(fold)
    cfg_file = config_path or B.imitation_config
    cfg = RunConfig.load(cfg_file)
    overrides = {
        "fold": fold,
        "val_grids": tuple(plan["val"]),
    }
    if augment:
        per = [
            measure_log_response(cfg.feature_tables_path, plan["train"], channel=c)
            for c in range(2)
        ]
        overrides["spatial_aug"] = {
            "contrast_sd": [float(per[0]["contrast_sd"]), float(per[1]["contrast_sd"])],
            "noise_sd": [float(per[0]["noise_sd"]), float(per[1]["noise_sd"])],
        }
        overrides["synthetic_tables_path"] = f"outputs/synthetic_tables/cv5_lmin_ptot/fold{fold}"
    else:
        overrides["spatial_aug"] = None
        overrides["synthetic_tables_path"] = None
    cfg = cfg.with_overrides(**overrides)

    factory = EnvFactory.from_explicit_split(cfg, train=plan["train"], val=plan["val"])
    val_env = factory.make_eval_env("val")
    if augment:
        train_env, real = augmented_train_env(factory, seed)
        all_starts_ = enumerate_starts(train_env)
        real_starts = [s for s in all_starts_ if s[0] in real]
        synth = [s for s in all_starts_ if s[0] not in real]
        pick = np.random.default_rng(seed).choice(
            len(synth), size=min(len(synth), len(real_starts)), replace=False
        )
        starts = real_starts + [synth[i] for i in sorted(pick)]
    else:
        train_env = factory.make_eval_env("train")
        starts = enumerate_starts(train_env)

    name = "imitation_dagger_aug" if augment else "imitation_dagger"
    n_in = int(np.prod(train_env.observation_space.shape))
    n_out = int(train_env.action_space.n)

    t0 = time.time()
    X, y = collect(train_env, starts)
    policy = Policy(n_in, n_out, seed)
    log = [{"round": 0, "samples": len(X), "train_acc": policy.fit(X, y, epochs, seed)}]
    for r in range(1, rounds):
        Xr, yr = collect(train_env, starts, policy)
        X, y = np.concatenate([X, Xr]), np.concatenate([y, yr])
        log.append({"round": r, "samples": len(X), "train_acc": policy.fit(X, y, epochs, seed + r)})

    meta = {
        "method": name,
        "fold": fold,
        "config": str(cfg_file),
        "chosen_params": {
            "dagger_rounds": rounds,
            "epochs": epochs,
            "net": [256, 256],
            "activation": "tanh",
            "augment": augment,
        },
        "n_train_starts": len(starts),
        "rounds": log,
        "wall_time_s": time.time() - t0,
    }
    (B.methods_dir(bench.HEADLINE_CAP) / name / f"fold{fold}").mkdir(parents=True, exist_ok=True)
    torch.save(
        policy.net.state_dict(),
        B.methods_dir(bench.HEADLINE_CAP) / name / f"fold{fold}" / "policy.pt",
    )

    for cap in bench.CAPS:
        val_env.unwrapped.max_steps = cap
        episodes, _ = evaluate_model(policy, val_env)
        fold_dir = B.methods_dir(cap) / name / f"fold{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        rows = episodes_to_rows(episodes)
        with (fold_dir / "eval_val_final.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        by_grid: dict[str, list] = {}
        for e in episodes:
            by_grid.setdefault(e.grid_id, []).append(e)
        curve = {}
        for b in sorted({b for b in bench.BUDGETS if b <= cap} | {cap}):
            pg = {
                g: float(np.mean([e.outcome == "success" and e.steps <= b for e in es]))
                for g, es in by_grid.items()
            }
            curve[str(b)] = {
                "macro": {"success": float(np.mean(list(pg.values())))},
                "per_grid_success": pg,
            }
        (fold_dir / "budget_curve.json").write_text(json.dumps(curve, indent=2) + "\n", encoding="utf-8")
        (fold_dir / "selection.json").write_text(
            json.dumps(dict(meta, max_steps=cap), indent=2) + "\n", encoding="utf-8"
        )
        meta[f"held_out_success_{cap}"] = curve[str(cap)]["macro"]["success"]

    return {
        "fold": fold,
        **{k: v for k, v in meta.items() if k.startswith("held_out")},
        "rounds": log,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--bench", default=None, help="benchmark name (default: v1)")
    p.add_argument("--config", type=Path, default=None, help="base RL config JSON")
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--folds", nargs="*", type=int, default=None)
    p.add_argument("--augment", action="store_true")
    args = p.parse_args(argv)
    B = bench.select(args.bench)
    print(B.describe(), flush=True)
    folds = args.folds if args.folds is not None else [int(f["fold"]) for f in B.plan()["folds"]]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [
            pool.submit(run_fold, f, args.rounds, args.epochs, args.seed, args.augment, args.config)
            for f in folds
        ]
        for fut in futs:
            print(json.dumps(fut.result()), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
