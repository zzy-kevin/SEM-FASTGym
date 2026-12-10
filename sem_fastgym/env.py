"""Offline Gymnasium environment and 47-D relative trajectory observation wrapper.

:class:`SEMGridEnv` serves recorded 3-D SEM focus-stigmation volumes (with optional
2-step open-world Gaussian MTF beam-model margins and precomputed synthetic blended
volumes during training). :class:`PlainTrajectoryWrapper` builds the 47-D relative
trajectory observation seen by the PPO policy without exposing hidden coordinates.
"""

from __future__ import annotations

import dataclasses
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from sem_fastgym.actions import (
    AXES,
    FOCUS,
    STIG_X,
    STIG_Y,
    Action,
    ActionSet,
    get_action_set,
)
from sem_fastgym.dataset import image_shape, iter_records, load_image
from sem_fastgym.features import (
    DEFAULT_FEATURE_CONFIG,
    FeatureConfig,
    extract_observation,
)
from sem_fastgym.rewards import (
    OracleRewardConfig,
    calculate_oracle_reward,
    manhattan_index_distance,
)

OUT_OF_BOUNDS_MODES = ("block", "infinite_bound_beam")


@dataclass
class Grid:
    """One SEM focus-stigmation volume indexed by ``(Z, X, Y)`` DAC offsets."""

    grid_id: str
    coords: dict[tuple[int, int, int], Path]
    z_vals: list[int]
    x_vals: list[int]
    y_vals: list[int]

    def path(self, z: int, x: int, y: int) -> Path:
        try:
            return self.coords[(z, x, y)]
        except KeyError:
            raise KeyError(
                f"volume {self.grid_id!r} has no image at (Z={z}, X={x}, Y={y})"
            ) from None


def build_grids(dataset_root: "Path | str") -> dict[str, Grid]:
    """Index all SEM volumes under ``dataset_root``."""
    paths: dict[str, dict[tuple[int, int, int], Path]] = defaultdict(dict)
    for record in iter_records(Path(dataset_root)):
        coord = (record.F, record.X, record.Y)
        if coord in paths[record.region_id]:
            raise ValueError(
                f"volume {record.region_id!r} has duplicate coordinate {coord}: "
                f"{paths[record.region_id][coord]} and {record.image_path}"
            )
        paths[record.region_id][coord] = record.image_path

    grids: dict[str, Grid] = {}
    for grid_id, coords in paths.items():
        z_vals = sorted({z for z, _, _ in coords})
        x_vals = sorted({x for _, x, _ in coords})
        y_vals = sorted({y for _, _, y in coords})
        for axis, values in zip(AXES, (z_vals, x_vals, y_vals)):
            if 0 not in values:
                raise ValueError(
                    f"volume {grid_id!r} has no {axis}=0 coordinate (optimum center required)"
                )
        if (0, 0, 0) not in coords:
            raise ValueError(f"volume {grid_id!r} is missing center image (Z=0, X=0, Y=0)")
        grids[grid_id] = Grid(grid_id, coords, z_vals, x_vals, y_vals)

    if not grids:
        raise ValueError(f"no SEM volumes found under {dataset_root}")
    return grids


def build_observation(
    grid: Grid,
    current_z: int,
    current_x: int,
    current_y: int,
    *,
    config: FeatureConfig = DEFAULT_FEATURE_CONFIG,
    validate: bool = True,
) -> np.ndarray:
    """Load one micrograph and extract its raw sharpness feature vector."""
    path = grid.path(current_z, current_x, current_y)
    image = load_image(path)
    try:
        return extract_observation(image, config=config, validate=validate).astype(np.float32)
    except (TypeError, ValueError) as exc:
        actual = tuple(image.shape) if isinstance(image, np.ndarray) else None
        raise ValueError(
            f"feature extraction failed for volume {grid.grid_id!r} at "
            f"(Z={current_z}, X={current_x}, Y={current_y}); path={path}; "
            f"expected_image_shape={config.expected_image_shape}; actual_shape={actual}: {exc}"
        ) from exc


class SEMGridEnv(gym.Env):
    """Gymnasium environment over recorded 3-D SEM focus-stigmation volumes.

    * **Observation**: raw sharpness feature vector (no coordinates or volume IDs).
    * **Action**: 13 discrete actions (fine/coarse +/- along Z, X, Y, plus STOP).
    * **Boundary**: ``"infinite_bound_beam"`` serves 2-step open-world Gaussian MTF
      beam-model tables and terminates with ``left_area=True`` past ``area_margin``;
      ``"block"`` keeps the state clamped to the lattice.
    """

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        dataset_root: "Path | str",
        *,
        grid_ids: Iterable[str] | None = None,
        reward_config: OracleRewardConfig | None = None,
        feature_config: FeatureConfig | None = None,
        max_steps: int = 50,
        render_mode: str | None = None,
        cache_observations: bool = True,
        validate_all_image_shapes: bool = True,
        action_set: "str | ActionSet | None" = None,
        out_of_bounds: str = "infinite_bound_beam",
        area_margin: int | None = 2,
    ) -> None:
        super().__init__()

        if out_of_bounds not in OUT_OF_BOUNDS_MODES:
            raise ValueError(
                f"out_of_bounds must be one of {OUT_OF_BOUNDS_MODES}, got {out_of_bounds!r}"
            )
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError(f"max_steps must be an integer >= 1, got {max_steps!r}")
        if reward_config is not None and not isinstance(reward_config, OracleRewardConfig):
            raise ValueError(f"reward_config must be OracleRewardConfig or None, got {reward_config!r}")
        if feature_config is not None and not isinstance(feature_config, FeatureConfig):
            raise ValueError(f"feature_config must be FeatureConfig or None, got {feature_config!r}")
        if not isinstance(cache_observations, bool):
            raise ValueError(f"cache_observations must be a bool, got {cache_observations!r}")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"unsupported render_mode {render_mode!r}")
        if not Path(dataset_root).is_dir():
            raise FileNotFoundError(
                f"dataset_root must be an existing directory, got {dataset_root!r}"
            )

        self.out_of_bounds = out_of_bounds
        self._oob_tables: dict[str, tuple[np.ndarray, int]] = {}
        self.area_margin = area_margin
        self._left_area = False

        self.grids = build_grids(dataset_root)
        if grid_ids is not None:
            if isinstance(grid_ids, str):
                raise ValueError("grid_ids must be a collection of volume ids, not a single string")
            allow = list(dict.fromkeys(grid_ids))
            if not allow:
                raise ValueError("grid_ids must contain at least one volume id")
            missing = [g for g in allow if g not in self.grids]
            if missing:
                raise ValueError(f"grid_ids not found under {dataset_root!r}: {missing}")
            self.grids = {g: self.grids[g] for g in allow}

        self._grid_ids = sorted(self.grids)

        base_config = feature_config if feature_config is not None else DEFAULT_FEATURE_CONFIG
        if validate_all_image_shapes:
            self.feature_config = self._resolve_config_validating_all_shapes(base_config)
        elif base_config.expected_image_shape is None:
            inferred = self._infer_image_shape()
            self.feature_config = dataclasses.replace(base_config, expected_image_shape=inferred)
        else:
            self.feature_config = base_config

        self._obs_cache: dict[tuple[str, int, int, int], np.ndarray] | None = (
            {} if cache_observations else None
        )
        self._synthetic_tables: dict[str, np.ndarray] = {}
        self.max_steps = max_steps
        self.reward_config = reward_config or OracleRewardConfig()

        self.action_set = get_action_set(action_set)
        self.action_space = spaces.Discrete(self.action_set.n_actions)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.feature_config.n_features,),
            dtype=np.float32,
        )
        self.render_mode = render_mode

        self.grid: Grid | None = None
        self._distance_scale = 1.0
        self._index: dict[str, int] = {}
        self._center: dict[str, int] = {}
        self._size: dict[str, int] = {}
        self._steps = 0
        self._invalid = False
        self._success: bool | None = None
        self._episode_over = False
        self._center_bonus_given = False

    def _infer_image_shape(self) -> tuple[int, int]:
        for grid_id in self._grid_ids:
            grid = self.grids[grid_id]
            for coord in sorted(grid.coords):
                image = load_image(grid.coords[coord])
                if isinstance(image, np.ndarray) and image.ndim == 2:
                    return (int(image.shape[0]), int(image.shape[1]))
        raise ValueError("could not infer image shape: no valid 2-D image found")

    def _collect_image_shapes(self) -> dict[str, dict[tuple[int, int], list[Path]]]:
        shapes: dict[str, dict[tuple[int, int], list[Path]]] = {}
        for grid_id in self._grid_ids:
            grid = self.grids[grid_id]
            per_shape: dict[tuple[int, int], list[Path]] = defaultdict(list)
            for coord in sorted(grid.coords):
                per_shape[image_shape(grid.coords[coord])].append(grid.coords[coord])
            shapes[grid_id] = dict(per_shape)
        return shapes

    def _resolve_config_validating_all_shapes(self, base_config: FeatureConfig) -> FeatureConfig:
        shapes_by_grid = self._collect_image_shapes()
        all_shapes = {shape for per in shapes_by_grid.values() for shape in per}
        expected = base_config.expected_image_shape
        if expected is not None:
            if all_shapes != {expected}:
                raise ValueError(
                    f"image shapes {sorted(all_shapes)} do not match expected {expected}"
                )
            return base_config
        if len(all_shapes) != 1:
            raise ValueError(f"inconsistent image shapes across volumes: {sorted(all_shapes)}")
        (resolved,) = tuple(all_shapes)
        return dataclasses.replace(base_config, expected_image_shape=resolved)

    def _inside(self) -> bool:
        return all(0 <= self._index[a] < self._size[a] for a in (FOCUS, STIG_X, STIG_Y))

    def set_out_of_bounds_tables(self, tables: "dict[str, tuple[np.ndarray, int]]") -> None:
        """Attach precomputed Gaussian MTF open-world feature tables per volume."""
        for gid, (features, margin) in tables.items():
            if gid not in self.grids:
                continue
            want = tuple(
                len(v) + 2 * int(margin)
                for v in (self.grids[gid].z_vals, self.grids[gid].x_vals, self.grids[gid].y_vals)
            )
            if features.shape[:3] != want or features.shape[-1] != self.feature_config.n_features:
                raise ValueError(
                    f"OOB table for {gid!r} has shape {features.shape}, "
                    f"expected {want + (self.feature_config.n_features,)}"
                )
            if not np.all(np.isfinite(features)):
                raise ValueError(f"OOB table for {gid!r} has non-finite values")
            self._oob_tables[gid] = (np.asarray(features, dtype=np.float32), int(margin))

    def _out_of_bounds_obs(self) -> np.ndarray:
        entry = self._oob_tables.get(self.grid.grid_id)
        if entry is None:
            raise KeyError(
                f"no OOB table for volume {self.grid.grid_id!r} "
                "(out_of_bounds='infinite_bound_beam' requires set_out_of_bounds_tables)"
            )
        features, margin = entry
        i, j, k = (
            min(max(self._index[a] + margin, 0), features.shape[n] - 1)
            for n, a in enumerate((FOCUS, STIG_X, STIG_Y))
        )
        return features[i, j, k].copy()

    def _get_obs(self) -> np.ndarray:
        if not self._inside():
            return self._out_of_bounds_obs()
        if self.grid.grid_id in self._synthetic_tables:
            table = self._synthetic_tables[self.grid.grid_id]
            return table[
                self._index[FOCUS], self._index[STIG_X], self._index[STIG_Y]
            ].astype(np.float32).copy()
        z = self.grid.z_vals[self._index[FOCUS]]
        x = self.grid.x_vals[self._index[STIG_X]]
        y = self.grid.y_vals[self._index[STIG_Y]]
        if self._obs_cache is None:
            return build_observation(self.grid, z, x, y, config=self.feature_config)
        key = (self.grid.grid_id, z, x, y)
        obs = self._obs_cache.get(key)
        if obs is None:
            if not self.grid.coords:
                raise KeyError(f"synthetic volume {self.grid.grid_id!r} missing from cache")
            obs = build_observation(self.grid, z, x, y, config=self.feature_config)
            self._obs_cache[key] = obs
        return obs.copy()

    def add_synthetic_grids(
        self,
        synthetic_grids: "dict[str, Grid]",
        synthetic_features: "dict[str, np.ndarray]",
    ) -> None:
        """Register precomputed feature-only synthetic volumes for training."""
        if set(synthetic_grids.keys()) != set(synthetic_features.keys()):
            diff = sorted(set(synthetic_grids.keys()) ^ set(synthetic_features.keys()))
            raise ValueError(f"mismatched synthetic_grids / synthetic_features keys: {diff}")
        for gid, grid in synthetic_grids.items():
            if gid in self.grids:
                raise ValueError(f"volume id collision: {gid!r}")
            features = np.array(synthetic_features[gid], dtype=np.float32, copy=True)
            expected_spatial = (len(grid.z_vals), len(grid.x_vals), len(grid.y_vals))
            if features.ndim != 4 or features.shape[:3] != expected_spatial:
                raise ValueError(f"synthetic table {gid!r} shape {features.shape} != {expected_spatial}")
            if features.shape[-1] != self.feature_config.n_features:
                raise ValueError(f"synthetic table {gid!r} channel mismatch")
            if not np.all(np.isfinite(features)):
                raise ValueError(f"synthetic table {gid!r} contains non-finite values")
            if 0 not in grid.z_vals or 0 not in grid.x_vals or 0 not in grid.y_vals:
                raise ValueError(f"synthetic volume {gid!r} missing 0 center coordinate")
            features.flags.writeable = False
            self.grids[gid] = grid
            if gid not in self._grid_ids:
                self._grid_ids.append(gid)
            self._synthetic_tables[gid] = features
        self._grid_ids.sort()

    def clear_observation_cache(self) -> None:
        if self._obs_cache is not None:
            self._obs_cache.clear()

    def prefill_observation_cache(
        self, entries: "dict[tuple[str, int, int, int], np.ndarray]"
    ) -> int:
        if self._obs_cache is None:
            raise ValueError("env must be constructed with cache_observations=True to prefill")
        for key, obs in entries.items():
            self._obs_cache[key] = np.asarray(obs, dtype=np.float32)
        return len(entries)

    @property
    def grid_ids(self) -> list[str]:
        return list(self._grid_ids)

    def coordinates(self, grid_id: str) -> list[tuple[int, int, int]]:
        if grid_id not in self.grids:
            raise KeyError(f"unknown volume {grid_id!r}")
        g = self.grids[grid_id]
        return [(z, x, y) for z in g.z_vals for x in g.x_vals for y in g.y_vals]

    @property
    def current_index(self) -> tuple[int, int, int]:
        return self._current_index()

    @property
    def center_index(self) -> tuple[int, int, int]:
        return self._center_index()

    def _current_index(self) -> tuple[int, int, int]:
        return (self._index[FOCUS], self._index[STIG_X], self._index[STIG_Y])

    def _center_index(self) -> tuple[int, int, int]:
        return (self._center[FOCUS], self._center[STIG_X], self._center[STIG_Y])

    def _compute_distance_scale(self) -> float:
        target = self.reward_config.shaping_normalize_to
        if target <= 0.0:
            return 1.0
        farthest = sum(
            max(self._center[axis], self._size[axis] - 1 - self._center[axis])
            for axis in (FOCUS, STIG_X, STIG_Y)
        )
        return float(target) / float(farthest) if farthest > 0 else 1.0

    @staticmethod
    def _axis_value(vals: list[int], index: int) -> float:
        if 0 <= index < len(vals):
            return vals[index]
        value = vals[0] + index * (vals[-1] - vals[0]) / (len(vals) - 1)
        return int(value) if float(value).is_integer() else value

    def _get_info(self) -> dict[str, Any]:
        distance = manhattan_index_distance(self._current_index(), self._center_index())
        info: dict[str, Any] = {
            "grid_id": self.grid.grid_id,
            "z": self._axis_value(self.grid.z_vals, self._index[FOCUS]),
            "x": self._axis_value(self.grid.x_vals, self._index[STIG_X]),
            "y": self._axis_value(self.grid.y_vals, self._index[STIG_Y]),
            "out_of_bounds": not self._inside(),
            "z_index": self._index[FOCUS],
            "x_index": self._index[STIG_X],
            "y_index": self._index[STIG_Y],
            "distance": distance,
            "steps": self._steps,
            "invalid_action": self._invalid,
            "oracle_success": distance == 0,
        }
        if self._success is not None:
            info["success"] = self._success
            info["distance_at_stop"] = distance
        if self._left_area:
            info["left_area"] = True
        return info

    @staticmethod
    def _coerce_action(action: Any) -> int:
        if isinstance(action, bool):
            raise ValueError(f"action must not be a bool, got {action!r}")
        if isinstance(action, (int, np.integer)):
            return int(action)
        raise ValueError(f"action must be an int or Action, got {type(action).__name__}")

    def _maybe_center_bonus(self) -> float:
        bonus = self.reward_config.center_entry_bonus
        if bonus <= 0.0 or self._center_bonus_given:
            return 0.0
        if manhattan_index_distance(self._current_index(), self._center_index()) != 0:
            return 0.0
        self._center_bonus_given = True
        return bonus

    def _apply_action(self, action: int) -> bool:
        axis, change = self.action_set.move(action)
        new_index = self._index[axis] + change
        if self.out_of_bounds != "block" or 0 <= new_index < self._size[axis]:
            self._index[axis] = new_index
            return False
        return True

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}
        if options.get("clear_cache"):
            self.clear_observation_cache()

        grid_id = options.get("grid_id")
        if grid_id is None:
            grid_id = self._grid_ids[int(self.np_random.integers(len(self._grid_ids)))]
        elif grid_id not in self.grids:
            raise ValueError(f"unknown grid_id {grid_id!r}")
        self.grid = self.grids[grid_id]

        start = options.get("start")
        if start is None:
            self._index = {
                FOCUS: int(self.np_random.integers(len(self.grid.z_vals))),
                STIG_X: int(self.np_random.integers(len(self.grid.x_vals))),
                STIG_Y: int(self.np_random.integers(len(self.grid.y_vals))),
            }
        else:
            z, x, y = start
            try:
                self._index = {
                    FOCUS: self.grid.z_vals.index(z),
                    STIG_X: self.grid.x_vals.index(x),
                    STIG_Y: self.grid.y_vals.index(y),
                }
            except ValueError:
                raise ValueError(f"start {start!r} is not a coordinate of volume {grid_id!r}") from None

        self._center = {
            FOCUS: self.grid.z_vals.index(0),
            STIG_X: self.grid.x_vals.index(0),
            STIG_Y: self.grid.y_vals.index(0),
        }
        self._size = {
            FOCUS: len(self.grid.z_vals),
            STIG_X: len(self.grid.x_vals),
            STIG_Y: len(self.grid.y_vals),
        }
        self._steps = 0
        self._invalid = False
        self._success = None
        self._episode_over = False
        self._left_area = False
        self._center_bonus_given = False
        self._distance_scale = self._compute_distance_scale()
        return self._get_obs(), self._get_info()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.grid is None:
            raise RuntimeError("call reset() before step()")
        if self._episode_over:
            raise RuntimeError("step() called after episode ended; call reset() first")
        action = self._coerce_action(action)
        if not self.action_space.contains(action):
            raise ValueError(
                f"invalid action {action!r}; expected 0..{self.action_set.n_actions - 1}"
            )

        current_obs = self._get_obs()
        current_index = self._current_index()
        center_index = self._center_index()

        if action == self.action_set.stop_id:
            result = calculate_oracle_reward(
                current_index, current_index, center_index, Action.STOP, False, self.reward_config
            )
            self._invalid = False
            self._success = result.success
            self._steps += 1
            self._episode_over = True
            reward = float(result.reward) + self._maybe_center_bonus()
            return current_obs, reward, True, False, self._get_info()

        self._invalid = self._apply_action(action)
        self._success = None
        next_index = self._current_index()
        next_obs = self._get_obs()

        result = calculate_oracle_reward(
            current_index,
            next_index,
            center_index,
            action,
            self._invalid,
            self.reward_config,
            distance_scale=self._distance_scale,
        )
        reward = float(result.reward) + self._maybe_center_bonus()

        if not self._inside():
            m = self.area_margin
            if (
                m is not None
                and self.out_of_bounds != "block"
                and any(not -m <= self._index[a] < self._size[a] + m for a in (FOCUS, STIG_X, STIG_Y))
            ):
                self._left_area = True
                self._success = False
                self._steps += 1
                self._episode_over = True
                reward -= self.reward_config.left_area_penalty
                return next_obs, reward, True, False, self._get_info()

        self._steps += 1
        truncated = self._steps >= self.max_steps
        if truncated:
            self._episode_over = True
            reward -= self.reward_config.truncation_penalty
        return next_obs, reward, False, truncated, self._get_info()

    def render(self) -> str | None:
        if self.render_mode != "ansi" or self.grid is None:
            return None
        info = self._get_info()
        return (
            f"volume={info['grid_id']} step={info['steps']}/{self.max_steps} "
            f"pos=(Z={info['z']}, X={info['x']}, Y={info['y']}) dist={info['distance']}"
        )


@dataclass(frozen=True)
class ObservationSample:
    """One raw feature sample paired with its source volume and coordinate."""

    grid_id: str
    z: int
    x: int
    y: int
    observation: np.ndarray


def collect_observations(
    env: SEMGridEnv, grid_ids: Iterable[str] | None = None
) -> list[ObservationSample]:
    """Collect raw observations over every coordinate of the selected volumes."""
    selected = list(env.grid_ids) if grid_ids is None else list(grid_ids)
    samples: list[ObservationSample] = []
    for gid in selected:
        grid = env.grids[gid]
        for z in grid.z_vals:
            for x in grid.x_vals:
                for y in grid.y_vals:
                    obs = build_observation(grid, z, x, y, config=env.feature_config)
                    samples.append(ObservationSample(gid, z, x, y, obs))
    return samples


def is_task_success(terminated: bool, info: dict[str, Any]) -> bool:
    """True only when the agent called STOP at the exact optimum ``(0, 0, 0)``."""
    return (
        terminated
        and info.get("distance_at_stop") == 0
        and info.get("success") is True
    )


class PlainTrajectoryWrapper(gym.Wrapper):
    """47-D relative trajectory observation wrapper for the SEM-FASTGym PPO agent.

    For ``n`` sharpness channels (default ``n = 2``: ``steer_lmin_s2``, ``polar_total``)
    and ``L = 5`` history slots (with ``relative=True``, ``ratio=True``, ``filled=False``):

    * **Current frame** (4 floats): z-scored ``log f_t`` (2) and ``log(f_t / f_0)`` (2).
    * **6 immediate lattice neighbours** (18 floats): ``(-Z, +Z, -X, +X, -Y, +Y)`` x
      ``(visited flag, log f_nb - log f_t)``.
    * **Last 5 steps** (25 floats, most recent first): ``(log f_past - log f_t, dZ, dX, dY)``.

    Episode-relative position is accumulated solely from commanded moves; true volume
    coordinates are never read.
    """

    _DIRS = ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))
    _AXES = (FOCUS, STIG_X, STIG_Y)

    def __init__(
        self,
        env: gym.Env,
        mean,
        std,
        history_length: int = 5,
        relative: bool = True,
        trend: bool = False,
        ratio: bool = True,
        filled: bool = False,
        neighbours: bool = True,
        channels=None,
        current: bool = True,
        zscore: bool = True,
    ) -> None:
        super().__init__(env)
        self._relative = relative
        self._trend = trend
        self._ratio = ratio
        self._filled = filled
        self._neighbours = neighbours
        self._zscore = zscore
        obs_space = env.observation_space
        if not isinstance(obs_space, spaces.Box) or len(obs_space.shape) != 1 or obs_space.shape[0] < 1:
            raise TypeError(f"PlainTrajectoryWrapper needs a 1-D Box observation, got {obs_space!r}")
        if isinstance(history_length, bool) or not isinstance(history_length, int) or history_length < 0:
            raise ValueError(f"history_length must be an int >= 0, got {history_length!r}")
        if trend and ratio:
            raise ValueError("trend already includes ratio; set at most one")
        if not current and trend:
            raise ValueError("trend requires current=True")
        raw_n = int(obs_space.shape[0])
        self._channels = (
            np.arange(raw_n) if channels is None else np.asarray(channels, dtype=int).reshape(-1)
        )
        if (
            self._channels.size < 1
            or len(set(self._channels.tolist())) != self._channels.size
            or not ((self._channels >= 0) & (self._channels < raw_n)).all()
        ):
            raise ValueError(f"channels must be distinct indices below {raw_n}, got {channels!r}")
        self._n = int(self._channels.size)
        self._mean = np.asarray(mean, np.float64).reshape(-1)
        self._std = np.asarray(std, np.float64).reshape(-1)
        if self._mean.shape != (raw_n,) or self._std.shape != (raw_n,) or not (self._std > 0).all():
            raise ValueError(f"mean/std must be {raw_n} values with std > 0")
        self._mean, self._std = self._mean[self._channels], self._std[self._channels]
        self._L = history_length
        self._action_set = env.unwrapped.action_set
        self._z = self._n if current else 0
        self._current = self._z + self._n * (3 if trend else 1 if ratio else 0)
        self._nb_width = len(self._DIRS) * (1 + self._n) if neighbours else 0
        self._flag = 1 if filled else 0
        self._slot = self._flag + self._n + 3
        dim = self._current + self._nb_width + history_length * self._slot
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(dim,), dtype=np.float32)
        self._reset_state()

    def _reset_state(self) -> None:
        self._u = (0, 0, 0)
        self._best: np.ndarray | None = None
        self._seen: dict[tuple[int, int, int], np.ndarray] = {}
        self._past: list[tuple[tuple[int, int, int], np.ndarray]] = []

    def _shown(self, log_f: np.ndarray, log_f_now: np.ndarray) -> np.ndarray:
        if self._relative:
            return log_f - log_f_now
        return (log_f - self._mean) / self._std if self._zscore else log_f

    def _observe(self, obs: np.ndarray) -> np.ndarray:
        raw = np.asarray(obs, dtype=np.float64).reshape(-1)
        if not (np.isfinite(raw).all() and (raw > 0.0).all()):
            raise ValueError(
                f"PlainTrajectoryWrapper requires finite positive raw features, "
                f"got {raw!r} at episode position {self._u}"
            )
        log_f = np.log(raw)[self._channels]
        u, n = self._u, self._n
        out = np.zeros(self.observation_space.shape[0], dtype=np.float32)
        if self._z:
            out[:n] = (log_f - self._mean) / self._std if self._zscore else log_f
        if (self._trend or self._ratio) and self._past:
            out[self._z:self._z + n] = log_f - self._past[0][1]
        if self._trend and self._past:
            out[2 * n:3 * n] = np.sign(log_f - self._past[-1][1])
            out[3 * n:4 * n] = np.sign(log_f - self._best)
        self._best = log_f if self._best is None else np.maximum(self._best, log_f)
        if self._neighbours:
            for k, d in enumerate(self._DIRS):
                nb = self._seen.get((u[0] + d[0], u[1] + d[1], u[2] + d[2]))
                if nb is not None:
                    off = self._current + k * (1 + n)
                    out[off] = 1.0
                    out[off + 1:off + 1 + n] = self._shown(nb, log_f)
        base = self._current + self._nb_width
        recent = self._past[-self._L:] if self._L else []
        for i, (spot, values) in enumerate(reversed(recent)):
            off = base + i * self._slot
            if self._filled:
                out[off] = 1.0
            off += self._flag
            out[off:off + n] = self._shown(values, log_f)
            out[off + n:off + n + 3] = [p - q for p, q in zip(spot, u)]
        self._seen[u] = log_f
        self._past.append((u, log_f))
        return out

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._reset_state()
        return self._observe(obs), info

    def step(self, action):
        a = int(np.asarray(action).reshape(-1)[0])
        obs, reward, terminated, truncated, info = self.env.step(action)
        if a != self._action_set.stop_id and not info.get("invalid_action", False):
            axis, change = self._action_set.move(a)
            k = self._AXES.index(axis)
            self._u = tuple(c + change if i == k else c for i, c in enumerate(self._u))
        return self._observe(obs), reward, terminated, truncated, info
