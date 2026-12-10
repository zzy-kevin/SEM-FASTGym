"""Deterministic task-success evaluation and training callbacks.

Primary metric is exact-optimum completion (stopping at ``(0, 0, 0)`` on the
agent's own ``STOP`` action). Stable-Baselines3 is imported lazily inside the
callback factories so evaluation functions can be unit-tested with stub models.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from sem_fastgym.actions import NUM_ACTIONS, Action
from sem_fastgym.env import is_task_success

SUCCESS = "success"
WRONG_STOP = "wrong_stop"
TRUNCATED = "truncated"
LEFT_AREA = "left_area"


@dataclass
class EpisodeResult:
    """Scored outcome of one deterministic evaluation episode."""

    grid_id: str
    start: tuple[int, int, int]
    initial_distance: int
    outcome: str
    final_distance: int
    steps: int
    invalid_actions: int
    actions: list[int] = field(default_factory=list)

    @property
    def is_success(self) -> bool:
        return self.outcome == SUCCESS


def enumerate_starts(
    env: Any,
    *,
    max_per_grid: int | None = None,
    seed: int = 0,
) -> list[tuple[str, tuple[int, int, int]]]:
    """List ``(volume_id, (Z, X, Y))`` starting coordinates for evaluation."""
    base = env.unwrapped
    rng = np.random.default_rng(seed)
    starts: list[tuple[str, tuple[int, int, int]]] = []
    for grid_id in sorted(base.grids):
        grid = base.grids[grid_id]
        coords = [(z, x, y) for z in grid.z_vals for x in grid.x_vals for y in grid.y_vals]
        if max_per_grid is not None and len(coords) > max_per_grid:
            idx = rng.choice(len(coords), size=max_per_grid, replace=False)
            coords = [coords[i] for i in sorted(int(j) for j in idx)]
        starts.extend((grid_id, c) for c in coords)
    return starts


def run_episode(
    model: Any,
    env: Any,
    grid_id: str,
    start: tuple[int, int, int],
    *,
    deterministic: bool = True,
) -> EpisodeResult:
    """Run one episode from ``start`` and score it using privileged info."""
    obs, info = env.reset(options={"grid_id": grid_id, "start": start})
    initial_distance = int(info["distance"])
    actions: list[int] = []
    invalid = 0
    steps = 0
    terminated = truncated = False
    last_info = info

    while True:
        action, _ = model.predict(obs, deterministic=deterministic)
        step_action = int(np.asarray(action).reshape(-1)[0])
        obs, _reward, terminated, truncated, info = env.step(step_action)
        actions.append(step_action)
        if info.get("invalid_action"):
            invalid += 1
        steps += 1
        last_info = info
        if terminated or truncated:
            break

    if terminated and last_info.get("left_area"):
        outcome = LEFT_AREA
    elif terminated:
        outcome = SUCCESS if is_task_success(terminated, last_info) else WRONG_STOP
    else:
        outcome = TRUNCATED

    return EpisodeResult(
        grid_id=grid_id,
        start=tuple(int(s) for s in start),
        initial_distance=initial_distance,
        outcome=outcome,
        final_distance=int(last_info["distance"]),
        steps=steps,
        invalid_actions=invalid,
        actions=actions,
    )


def evaluate_model(
    model: Any,
    env: Any,
    *,
    deterministic: bool = True,
    max_per_grid: int | None = None,
    seed: int = 0,
) -> tuple[list[EpisodeResult], dict[str, Any]]:
    """Evaluate ``model`` from enumerated starts; return ``(episodes, metrics)``."""
    starts = enumerate_starts(env, max_per_grid=max_per_grid, seed=seed)
    episodes = [
        run_episode(model, env, gid, start, deterministic=deterministic)
        for gid, start in starts
    ]
    action_set = getattr(getattr(env, "unwrapped", env), "action_set", None)
    return episodes, compute_metrics(episodes, action_set)


def _rate(count: int, total: int) -> float:
    return float(count) / total if total else 0.0


def _group_metrics(episodes: list[EpisodeResult]) -> dict[str, Any]:
    n = len(episodes)
    succ = sum(e.outcome == SUCCESS for e in episodes)
    wrong = sum(e.outcome == WRONG_STOP for e in episodes)
    trunc = sum(e.outcome == TRUNCATED for e in episodes)
    left = sum(e.outcome == LEFT_AREA for e in episodes)
    finals = [e.final_distance for e in episodes]
    return {
        "n": n,
        "success_rate": _rate(succ, n),
        "wrong_stop_rate": _rate(wrong, n),
        "truncated_rate": _rate(trunc, n),
        "left_area_rate": _rate(left, n),
        "mean_final_distance": float(statistics.fmean(finals)) if finals else 0.0,
    }


def compute_metrics(
    episodes: list[EpisodeResult], action_set: "Any | None" = None
) -> dict[str, Any]:
    """Aggregate per-episode results into the comparable evaluation metric schema."""
    n = len(episodes)
    succ = [e for e in episodes if e.outcome == SUCCESS]
    wrong = [e for e in episodes if e.outcome == WRONG_STOP]
    trunc = [e for e in episodes if e.outcome == TRUNCATED]
    left = [e for e in episodes if e.outcome == LEFT_AREA]

    finals = [e.final_distance for e in episodes]
    total_steps = sum(e.steps for e in episodes)
    total_invalid = sum(e.invalid_actions for e in episodes)

    n_actions = action_set.n_actions if action_set is not None else NUM_ACTIONS
    action_names = (
        action_set.names()
        if action_set is not None
        else {a: Action(a).name for a in range(NUM_ACTIONS)}
    )
    action_freq = {a: 0 for a in range(n_actions)}
    for e in episodes:
        for a in e.actions:
            action_freq[a] = action_freq.get(a, 0) + 1

    by_distance = {
        d: _group_metrics([e for e in episodes if e.initial_distance == d])
        for d in sorted({e.initial_distance for e in episodes})
    }
    by_grid = {
        gid: _group_metrics([e for e in episodes if e.grid_id == gid])
        for gid in sorted({e.grid_id for e in episodes})
    }
    grid_rates = {gid: m["success_rate"] for gid, m in by_grid.items()}
    if grid_rates:
        mean_grid_success = float(statistics.fmean(grid_rates.values()))
        worst_gid = min(grid_rates, key=lambda g: grid_rates[g])
        worst_grid = {"grid_id": worst_gid, "success_rate": grid_rates[worst_gid]}
    else:
        mean_grid_success = 0.0
        worst_grid = {"grid_id": None, "success_rate": 0.0}

    return {
        "n_episodes": n,
        "success": {"count": len(succ), "rate": _rate(len(succ), n)},
        "wrong_stop": {"count": len(wrong), "rate": _rate(len(wrong), n)},
        "truncated": {"count": len(trunc), "rate": _rate(len(trunc), n)},
        "left_area": {"count": len(left), "rate": _rate(len(left), n)},
        "final_distance": {
            "mean": float(statistics.fmean(finals)) if finals else 0.0,
            "median": float(statistics.median(finals)) if finals else 0.0,
        },
        "successful_steps_mean": (
            float(statistics.fmean([e.steps for e in succ])) if succ else None
        ),
        "invalid_action": {
            "count": total_invalid,
            "rate": _rate(total_invalid, total_steps),
        },
        "total_steps": total_steps,
        "by_initial_distance": by_distance,
        "by_grid": by_grid,
        "mean_grid_success_rate": mean_grid_success,
        "worst_grid": worst_grid,
        "action_frequency": action_freq,
        "action_names": action_names,
    }


def episodes_to_rows(episodes: Iterable[EpisodeResult]) -> list[dict[str, Any]]:
    return [
        {
            "grid_id": e.grid_id,
            "start_z": e.start[0],
            "start_x": e.start[1],
            "start_y": e.start[2],
            "initial_distance": e.initial_distance,
            "outcome": e.outcome,
            "final_distance": e.final_distance,
            "steps": e.steps,
            "invalid_actions": e.invalid_actions,
        }
        for e in episodes
    ]


TRAIN_EPISODE_FIELDS: tuple[str, ...] = (
    "timesteps",
    "wall_time_s",
    "grid_id",
    "outcome",
    "final_distance",
    "steps",
)


def make_train_episode_logger(
    csv_path: "Path | str", *, flush_every: int = 200, verbose: int = 0
):
    """Build an SB3 callback logging every completed training episode to CSV."""
    import csv
    import time

    from stable_baselines3.common.callbacks import BaseCallback

    class _TrainEpisodeLogger(BaseCallback):
        def __init__(self) -> None:
            super().__init__(verbose=verbose)
            self.csv_path = Path(csv_path)
            self.flush_every = int(flush_every)
            self.rows: list[dict[str, Any]] = []
            self._written = 0
            self._start_time: float | None = None

        def _on_training_start(self) -> None:
            self._start_time = time.time()
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            with self.csv_path.open("w", newline="", encoding="utf-8") as fh:
                csv.DictWriter(fh, fieldnames=list(TRAIN_EPISODE_FIELDS)).writeheader()

        def _flush(self) -> None:
            pending = self.rows[self._written:]
            if not pending:
                return
            with self.csv_path.open("a", newline="", encoding="utf-8") as fh:
                csv.DictWriter(fh, fieldnames=list(TRAIN_EPISODE_FIELDS)).writerows(pending)
            self._written = len(self.rows)

        def _on_step(self) -> bool:
            for done, info in zip(self.locals["dones"], self.locals["infos"]):
                if not done:
                    continue
                if info.get("left_area"):
                    outcome = LEFT_AREA
                elif info.get("success") is not None:
                    outcome = SUCCESS if info["success"] else WRONG_STOP
                else:
                    outcome = TRUNCATED
                self.rows.append(
                    {
                        "timesteps": int(self.num_timesteps),
                        "wall_time_s": round(time.time() - self._start_time, 3),
                        "grid_id": info["grid_id"],
                        "outcome": outcome,
                        "final_distance": int(info["distance"]),
                        "steps": int(info["steps"]),
                    }
                )
            if len(self.rows) - self._written >= self.flush_every:
                self._flush()
            return True

        def _on_training_end(self) -> None:
            self._flush()

    return _TrainEpisodeLogger()


def make_validation_callback(
    eval_env: Any,
    *,
    eval_freq: int,
    deterministic: bool,
    max_per_grid: int | None,
    best_model_path: "Path | str | None" = None,
    seed: int = 0,
    verbose: int = 1,
):
    """Build an SB3 callback recording periodic held-out task-success validation."""
    from stable_baselines3.common.callbacks import BaseCallback

    class _ValidationCallback(BaseCallback):
        def __init__(self) -> None:
            super().__init__(verbose=verbose)
            self.eval_env = eval_env
            self.eval_freq = int(eval_freq)
            self.deterministic = bool(deterministic)
            self.max_per_grid = max_per_grid
            self.best_model_path = str(best_model_path) if best_model_path is not None else None
            self.seed = int(seed)
            self.best_success_rate = -1.0
            self.best_timesteps: int | None = None
            self.history: list[dict[str, Any]] = []

        def _maybe_eval(self) -> None:
            _episodes, metrics = evaluate_model(
                self.model,
                self.eval_env,
                deterministic=self.deterministic,
                max_per_grid=self.max_per_grid,
                seed=self.seed,
            )
            success_rate = metrics["success"]["rate"]
            self.history.append({"timesteps": int(self.num_timesteps), "metrics": metrics})
            if self.verbose:
                print(
                    f"[validation @ {self.num_timesteps} steps] "
                    f"success={success_rate:.3f} "
                    f"wrong_stop={metrics['wrong_stop']['rate']:.3f} "
                    f"truncated={metrics['truncated']['rate']:.3f} "
                    f"mean_grid_success={metrics['mean_grid_success_rate']:.3f}"
                )
            if success_rate > self.best_success_rate:
                self.best_success_rate = success_rate
                self.best_timesteps = int(self.num_timesteps)
                if self.best_model_path is not None:
                    self.model.save(self.best_model_path)

        def _on_step(self) -> bool:
            if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
                self._maybe_eval()
            return True

        def _on_training_end(self) -> None:
            if not self.history or self.history[-1]["timesteps"] != int(self.num_timesteps):
                self._maybe_eval()

    return _ValidationCallback()
