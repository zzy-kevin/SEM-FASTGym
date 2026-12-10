"""One-call benchmarking helper for evaluating any controller or RL policy on SEM-FASTGym.

Evaluates either:
* A **simulator controller** ``controller(sim: SEMSimulator) -> None`` (classical
  search, Bayesian optimization, CNN, VLM, MAPFoSt, or ``afas_rl_v2``), OR
* A **Gymnasium RL policy** — either a callable ``policy(obs) -> action`` or any
  object with ``.predict(obs, deterministic=True)`` (e.g., Stable-Baselines3).

Uses the exact same step-counted open-world protocol (``open_world_margin=2``,
``max_steps=50``) and reports exact-optimum success rate, macro-averaged volume
success, mean steps, failure distance, and outcome breakdown.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np

from sem_fastgym.dataset import list_grid_ids
from sem_fastgym.gym_env import SEMFastGym
from sem_fastgym.simulator import (
    LEFT_AREA,
    SUCCESS,
    TRUNCATED,
    WRONG_STOP,
    EpisodeDone,
    EpisodeResult,
    SEMSimulator,
)

_DEFAULT_FOLDS_PATH = Path(__file__).resolve().parents[1] / "configs" / "folds_cv5.json"

_CSV_FIELDS = (
    "volume_id",
    "start_iz",
    "start_ix",
    "start_iy",
    "final_iz",
    "final_ix",
    "final_iy",
    "initial_distance",
    "final_distance",
    "steps",
    "outcome",
    "success",
    "max_steps",
)


def _resolve_volumes(
    dataset_root: Path,
    volumes: "str | Iterable[str]",
    fold: int | None,
    folds_path: "Path | str | None",
) -> list[str]:
    available = list_grid_ids(dataset_root)
    if fold is not None:
        fp = Path(folds_path) if folds_path is not None else _DEFAULT_FOLDS_PATH
        if not fp.is_file():
            raise FileNotFoundError(f"fold split file not found: {fp}")
        plan = json.loads(fp.read_text(encoding="utf-8"))
        entry = next((f for f in plan["folds"] if int(f["fold"]) == int(fold)), None)
        if entry is None:
            raise ValueError(f"fold {fold!r} not found in {fp}")
        selected = list(entry["val"])
    elif isinstance(volumes, str):
        if volumes != "all":
            selected = [volumes]
        else:
            selected = available
    else:
        selected = list(dict.fromkeys(volumes))

    missing = sorted(set(selected) - set(available))
    if missing:
        raise ValueError(f"requested volume(s) not found under {dataset_root}: {missing}")
    if not selected:
        raise ValueError("no volumes selected for evaluation")
    return selected


def _sample_starts(
    offsets: list[tuple[int, int, int]],
    max_starts: int | None,
    rng: np.random.Generator,
) -> list[tuple[int, int, int]]:
    if max_starts is None or max_starts >= len(offsets):
        return offsets
    if max_starts < 1:
        raise ValueError(f"max_starts_per_volume must be >= 1 or None, got {max_starts!r}")
    idx = sorted(int(i) for i in rng.choice(len(offsets), size=max_starts, replace=False))
    return [offsets[i] for i in idx]


def _aggregate(results: list[EpisodeResult]) -> dict[str, Any]:
    n = len(results)
    if n == 0:
        raise ValueError("no episodes were evaluated")

    def _rate(outcome: str) -> float:
        return sum(1 for r in results if r.outcome == outcome) / n

    failures = [r.final_distance for r in results if not r.success]
    by_vol: dict[str, list[EpisodeResult]] = {}
    for r in results:
        by_vol.setdefault(r.volume_id, []).append(r)

    per_volume: dict[str, dict[str, Any]] = {}
    for vid, vres in sorted(by_vol.items()):
        vn = len(vres)
        vfail = [r.final_distance for r in vres if not r.success]
        per_volume[vid] = {
            "n_episodes": vn,
            "exact_success": sum(1 for r in vres if r.success) / vn,
            "wrong_stop": sum(1 for r in vres if r.outcome == WRONG_STOP) / vn,
            "truncated": sum(1 for r in vres if r.outcome == TRUNCATED) / vn,
            "left_area": sum(1 for r in vres if r.outcome == LEFT_AREA) / vn,
            "mean_steps": float(np.mean([r.steps for r in vres])),
            "failure_distance": float(np.mean(vfail)) if vfail else 0.0,
        }

    return {
        "n_volumes": len(per_volume),
        "n_episodes": n,
        "exact_success": _rate(SUCCESS),
        "macro_success": float(np.mean([v["exact_success"] for v in per_volume.values()])),
        "wrong_stop": _rate(WRONG_STOP),
        "truncated": _rate(TRUNCATED),
        "left_area": _rate(LEFT_AREA),
        "mean_steps": float(np.mean([r.steps for r in results])),
        "failure_distance": float(np.mean(failures)) if failures else 0.0,
        "per_volume": per_volume,
        "episodes": [r.to_dict() for r in results],
    }


def _write_csv(path: Path, results: list[EpisodeResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(_CSV_FIELDS))
        w.writeheader()
        for r in results:
            w.writerow(
                {
                    "volume_id": r.volume_id,
                    "start_iz": r.start_offset[0],
                    "start_ix": r.start_offset[1],
                    "start_iy": r.start_offset[2],
                    "final_iz": r.final_offset[0],
                    "final_ix": r.final_offset[1],
                    "final_iy": r.final_offset[2],
                    "initial_distance": r.initial_distance,
                    "final_distance": r.final_distance,
                    "steps": r.steps,
                    "outcome": r.outcome,
                    "success": int(r.success),
                    "max_steps": r.max_steps,
                }
            )


def evaluate_controller(
    controller: Callable[..., Any] | Any,
    dataset_root: "Path | str",
    *,
    mode: str = "simulator",
    volumes: "str | Iterable[str]" = "all",
    fold: int | None = None,
    folds_path: "Path | str | None" = None,
    max_steps: int = 50,
    open_world_margin: int | None = 2,
    oob_fit_cache: "Path | str | None" = None,
    max_starts_per_volume: int | None = None,
    seed: int = 0,
    save_csv: "Path | str | None" = None,
    env_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Benchmark any simulator controller or Gymnasium RL policy on SEM-FASTGym.

    Parameters
    ----------
    controller:
        * When ``mode="simulator"`` (default): callable ``fn(sim: SEMSimulator)``.
          The simulator is already reset before ``fn(sim)`` is called. If ``fn``
          returns without calling ``sim.stop()`` (and hasn't terminated), ``sim.stop()``
          is called automatically. Any :class:`EpisodeDone` raised by ``sim.acquire``
          is caught cleanly.
        * When ``mode="gym"`` (or automatically when ``controller`` exposes ``.predict``):
          a Gymnasium policy callable ``action = controller(obs)`` or an SB3-style model
          with ``action, _ = controller.predict(obs, deterministic=True)``.
    dataset_root:
        Path to extracted SEM-FASTGym dataset (e.g. ``"data/sem_fastgym_v1"``).
    volumes:
        ``"all"``, a single volume id (e.g. ``"vol_01"``), or a list of volume ids.
        Ignored when ``fold`` is specified.
    fold:
        Optional fold index ``0..4`` from ``configs/folds_cv5.json`` (evaluates on
        that fold's 8 held-out volumes).
    max_steps:
        Per-episode acquisition budget (default ``50``).
    open_world_margin:
        Open-world Gaussian MTF boundary margin in lattice steps (default ``2``;
        ``None`` for closed-world clamping).
    max_starts_per_volume:
        ``None`` evaluates exhaustively from every recorded lattice coordinate;
        pass an integer (e.g. ``32``) for a fast seeded random subsample per volume.
    save_csv:
        Optional output CSV path for per-episode results.
    env_kwargs:
        Extra keyword arguments forwarded to :class:`SEMFastGym` when ``mode="gym"``.
    """
    root = Path(dataset_root)
    vol_list = _resolve_volumes(root, volumes, fold, folds_path)
    rng = np.random.default_rng(seed)

    effective_mode = mode
    if effective_mode == "simulator" and hasattr(controller, "predict"):
        effective_mode = "gym"
    if effective_mode not in ("simulator", "gym"):
        raise ValueError(f"mode must be 'simulator' or 'gym', got {mode!r}")

    results: list[EpisodeResult] = []
    if effective_mode == "simulator":
        sim = SEMSimulator(
            root,
            volume_ids=vol_list,
            max_steps=max_steps,
            open_world_margin=open_world_margin,
            oob_fit_cache=oob_fit_cache,
            seed=seed,
        )
        for vid in vol_list:
            starts = _sample_starts(sim.start_offsets(vid), max_starts_per_volume, rng)
            for start in starts:
                sim.reset(volume_id=vid, start=start)
                try:
                    controller(sim)
                except EpisodeDone:
                    pass
                res = sim.stop() if not sim.done else sim.result
                assert res is not None
                results.append(res)
    else:
        kwargs = dict(env_kwargs or {})
        env = SEMFastGym(
            root,
            volume_ids=vol_list,
            max_steps=max_steps,
            open_world_margin=open_world_margin,
            oob_fit_cache=oob_fit_cache,
            **kwargs,
        )
        has_predict = hasattr(controller, "predict")
        for vid in vol_list:
            starts = _sample_starts(env.sim.start_offsets(vid), max_starts_per_volume, rng)
            for start in starts:
                obs, _ = env.reset(options={"volume_id": vid, "start": start})
                terminated = truncated = False
                while not (terminated or truncated):
                    if has_predict:
                        action, _ = controller.predict(obs, deterministic=True)
                    else:
                        action = controller(obs)
                    obs, _, terminated, truncated, _ = env.step(action)
                res = env.sim.result if env.sim.done else env.sim.stop()
                assert res is not None
                results.append(res)
        env.close()

    if save_csv is not None:
        _write_csv(Path(save_csv), results)
    return _aggregate(results)
