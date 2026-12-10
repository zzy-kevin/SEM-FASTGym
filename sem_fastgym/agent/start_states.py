"""Training start-state sampling over real and synthetic focus-stigmation volumes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np

if TYPE_CHECKING:
    from sem_fastgym.agent.config import StartStateConfig
    from sem_fastgym.env import Grid


class StartStateSampler:
    """Choose a start coordinate ``(Z, X, Y)`` for one training episode."""

    def sample(self, grid: "Grid", rng: np.random.Generator) -> tuple[int, int, int]:
        raise NotImplementedError


class UniformCoordinateSampler(StartStateSampler):
    """Uniform random start coordinate across every lattice point in the volume."""

    def sample(self, grid: "Grid", rng: np.random.Generator) -> tuple[int, int, int]:
        z = grid.z_vals[int(rng.integers(len(grid.z_vals)))]
        x = grid.x_vals[int(rng.integers(len(grid.x_vals)))]
        y = grid.y_vals[int(rng.integers(len(grid.y_vals)))]
        return (z, x, y)


def make_start_sampler(config: "StartStateConfig") -> StartStateSampler:
    if config.strategy == "uniform_coordinate":
        return UniformCoordinateSampler()
    raise ValueError(f"unsupported start-state strategy {config.strategy!r}")


class StartStateResetWrapper(gym.Wrapper):
    """Sample a real or synthetic training volume and uniform start coordinate on reset."""

    def __init__(
        self,
        env: gym.Env,
        sampler: StartStateSampler,
        *,
        seed: int | None = None,
        real_grid_ids: "list[str] | None" = None,
        synthetic_grid_ids: "list[str] | None" = None,
        synthetic_prob: float = 0.5,
    ) -> None:
        super().__init__(env)
        self._sampler = sampler
        self._rng = np.random.default_rng(seed)
        base = env.unwrapped
        if not hasattr(base, "grids") or not hasattr(base, "_grid_ids"):
            raise TypeError("StartStateResetWrapper requires a SEMGridEnv at the base")
        self._base = base
        self._real_grid_ids = (
            list(real_grid_ids) if real_grid_ids is not None else list(base._grid_ids)
        )
        self._synthetic_grid_ids = list(synthetic_grid_ids) if synthetic_grid_ids else []
        if (
            isinstance(synthetic_prob, bool)
            or not isinstance(synthetic_prob, (int, float, np.floating))
            or not np.isfinite(synthetic_prob)
            or not 0.0 <= float(synthetic_prob) <= 1.0
        ):
            raise ValueError(f"synthetic_prob must be in [0, 1], got {synthetic_prob!r}")
        self._synthetic_prob = float(synthetic_prob)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        options = dict(options or {})
        grid_id = options.get("grid_id")
        if grid_id is None:
            if self._synthetic_grid_ids and (self._rng.random() < self._synthetic_prob):
                grid_id = self._synthetic_grid_ids[
                    int(self._rng.integers(len(self._synthetic_grid_ids)))
                ]
            else:
                grid_id = self._real_grid_ids[
                    int(self._rng.integers(len(self._real_grid_ids)))
                ]
            options["grid_id"] = grid_id
        if "start" not in options:
            grid = self._base.grids[grid_id]
            options["start"] = self._sampler.sample(grid, self._rng)
        return self.env.reset(seed=seed, options=options)
