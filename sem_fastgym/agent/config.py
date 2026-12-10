"""Typed, validated, JSON-serializable run configuration for SEM-FASTGym."""

from __future__ import annotations

import json
import math
import numbers
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from sem_fastgym.actions import DEFAULT_ACTION_SET, get_action_set
from sem_fastgym.agent.algorithms import SUPPORTED_ALGORITHMS
from sem_fastgym.features import DEFAULT_POLAR_CONFIG, FeatureConfig, PolarConfig
from sem_fastgym.rewards import OracleRewardConfig

_RUN_CONFIG_FORMAT_VERSION = 1

SUPPORTED_DEVICES: tuple[str, ...] = ("cpu", "cuda", "auto")
SUPPORTED_START_STRATEGIES: tuple[str, ...] = ("uniform_coordinate",)
SUPPORTED_MODES: tuple[str, ...] = ("selection", "final_fit", "train_val")


def _is_int(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, numbers.Integral)


def _json_scalar_ok(value: Any) -> bool:
    if value is None or isinstance(value, (bool, int, float, str)):
        return True
    if isinstance(value, (list, tuple)):
        return all(_json_scalar_ok(v) for v in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and _json_scalar_ok(v) for k, v in value.items())
    return False


def _check_kwargs_mapping(name: str, mapping: Any) -> dict[str, Any]:
    if not isinstance(mapping, dict):
        raise ValueError(f"{name} must be a dict, got {type(mapping).__name__}")
    for key, value in mapping.items():
        if not isinstance(key, str):
            raise ValueError(f"{name} keys must be strings, got {key!r}")
        if not _json_scalar_ok(value):
            raise ValueError(
                f"{name}[{key!r}] must be JSON-serializable, got {type(value).__name__}"
            )
    return dict(mapping)


@dataclass(frozen=True)
class StartStateConfig:
    """Training start-state sampling strategy (uniform across all lattice coordinates)."""

    strategy: str = "uniform_coordinate"
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.strategy not in SUPPORTED_START_STRATEGIES:
            raise ValueError(
                f"unsupported start-state strategy {self.strategy!r}; "
                f"supported: {SUPPORTED_START_STRATEGIES}"
            )
        object.__setattr__(self, "params", _check_kwargs_mapping("start_state.params", self.params))

    def to_dict(self) -> dict[str, Any]:
        return {"strategy": self.strategy, "params": dict(self.params)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StartStateConfig":
        if not isinstance(data, dict):
            raise ValueError("start_state must be a JSON object")
        return cls(
            strategy=data.get("strategy", "uniform_coordinate"),
            params=dict(data.get("params", {})),
        )


@dataclass(frozen=True)
class RunConfig:
    """Authoritative, serializable configuration for one PPO training/evaluation run."""

    algorithm: str = "ppo"
    dataset_path: str = "data/sem_fastgym_v1"
    polar: dict[str, Any] = field(default_factory=lambda: DEFAULT_POLAR_CONFIG.to_dict())
    action_set: str = DEFAULT_ACTION_SET
    out_of_bounds: str = "infinite_bound_beam"
    oob_tables_path: str | None = "outputs/feature_tables/oob_beam_lmin_ptot/raw"
    area_margin: int | None = 2

    # PlainTrajectoryWrapper layout (default = 47-D headline observation)
    plain_history: int = 5
    plain_relative: bool = True
    plain_trend: bool = False
    plain_ratio: bool = True
    plain_no_filled: bool = True
    plain_no_neighbours: bool = False
    plain_no_history: bool = False
    plain_no_current: bool = False
    plain_no_zscore: bool = False
    plain_channels: tuple[int, ...] | None = None

    # Training augmentations and precomputed tables
    spatial_aug: dict[str, "float | list[float]"] | None = None
    feature_tables_path: str | None = "outputs/feature_tables/lmin_ptot"
    synthetic_tables_path: str | None = None
    synthetic_prob: float = 0.5

    # Split and seeds
    grid_split_path: str = "configs/folds_cv5.json"
    fold: int = 0
    seed: int = 0

    # Episode and reward
    max_episode_steps: int = 50
    reward: OracleRewardConfig = field(default_factory=OracleRewardConfig)
    start_state: StartStateConfig = field(default_factory=StartStateConfig)

    # Workflow mode: "train_val" (CV fold), "final_fit" (all 40 volumes), or "selection"
    mode: str = "train_val"
    select_best_on_val: bool = False
    val_grids: tuple[str, ...] | None = None

    # Training / evaluation schedule
    total_timesteps: int = 3_500_000
    eval_interval: int = 20_000
    checkpoint_interval: int = 100_000
    eval_max_starts_per_grid: int | None = 64
    eval_deterministic: bool = True

    # Policy network and PPO hyperparameters
    device: str = "cpu"
    net_arch: tuple[int, ...] = (64, 64, 32)
    policy_kwargs: dict[str, Any] = field(default_factory=lambda: {"activation_fn": "tanh"})
    algo_kwargs: dict[str, Any] = field(
        default_factory=lambda: {
            "learning_rate": 3e-4,
            "gamma": 0.99,
            "ent_coef": 0.01,
            "vf_coef": 0.5,
            "max_grad_norm": 0.5,
            "n_steps": 1024,
            "batch_size": 256,
            "n_epochs": 10,
            "gae_lambda": 0.95,
            "clip_range": 0.2,
            "normalize_advantage": True,
        }
    )
    n_envs: int = 1
    vec_env: str = "subproc"

    # Output
    output_dir: str = "outputs/runs"
    run_name: str | None = None
    notes: str | None = None

    def __post_init__(self) -> None:
        if self.algorithm not in SUPPORTED_ALGORITHMS:
            raise ValueError(
                f"unsupported algorithm {self.algorithm!r}; supported: {SUPPORTED_ALGORITHMS}"
            )
        if not isinstance(self.dataset_path, str) or not self.dataset_path:
            raise ValueError("dataset_path must be a non-empty string")
        if not isinstance(self.grid_split_path, str) or not self.grid_split_path:
            raise ValueError("grid_split_path must be a non-empty string")

        polar_probe = PolarConfig.from_dict(self.polar)
        FeatureConfig(polar=polar_probe)
        object.__setattr__(self, "polar", polar_probe.to_dict())

        get_action_set(self.action_set)

        if self.out_of_bounds not in ("block", "infinite_bound_beam"):
            raise ValueError(
                f"out_of_bounds must be 'block' or 'infinite_bound_beam', got {self.out_of_bounds!r}"
            )
        if (self.out_of_bounds == "infinite_bound_beam") != (self.oob_tables_path is not None):
            raise ValueError(
                "oob_tables_path is required with, and only with, out_of_bounds='infinite_bound_beam'"
            )
        if self.oob_tables_path is not None and (
            not isinstance(self.oob_tables_path, str) or not self.oob_tables_path
        ):
            raise ValueError("oob_tables_path must be a non-empty string or None")
        if self.area_margin is not None:
            if not _is_int(self.area_margin) or int(self.area_margin) < 0:
                raise ValueError(f"area_margin must be an int >= 0 or None, got {self.area_margin!r}")
            if self.out_of_bounds == "block":
                raise ValueError("area_margin requires out_of_bounds='infinite_bound_beam'")
            object.__setattr__(self, "area_margin", int(self.area_margin))

        if not _is_int(self.plain_history) or int(self.plain_history) < 1:
            raise ValueError(f"plain_history must be an int >= 1, got {self.plain_history!r}")
        object.__setattr__(self, "plain_history", int(self.plain_history))

        for name in (
            "plain_relative",
            "plain_trend",
            "plain_ratio",
            "plain_no_filled",
            "plain_no_neighbours",
            "plain_no_history",
            "plain_no_current",
            "plain_no_zscore",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool, got {getattr(self, name)!r}")
        if self.plain_ratio and self.plain_trend:
            raise ValueError("plain_trend already includes ratio; set at most one")
        if self.plain_no_current and self.plain_trend:
            raise ValueError("plain_trend requires plain_no_current=False")
        if self.plain_no_current and self.plain_no_neighbours and self.plain_no_history:
            raise ValueError("at least one observation block must remain enabled")

        if self.plain_channels is not None:
            ch = tuple(int(c) for c in self.plain_channels)
            if (
                not ch
                or len(set(ch)) != len(ch)
                or not all(0 <= c < self.n_features for c in ch)
            ):
                raise ValueError(f"plain_channels must be distinct valid indices, got {self.plain_channels!r}")
            object.__setattr__(self, "plain_channels", ch)

        if self.spatial_aug is not None:
            if not isinstance(self.spatial_aug, dict) or set(self.spatial_aug) != {
                "contrast_sd",
                "noise_sd",
            }:
                raise ValueError(
                    f"spatial_aug must be {{'contrast_sd', 'noise_sd'}}, got {self.spatial_aug!r}"
                )

        if self.feature_tables_path is not None and (
            not isinstance(self.feature_tables_path, str) or not self.feature_tables_path
        ):
            raise ValueError("feature_tables_path must be a non-empty string or None")
        if self.synthetic_tables_path is not None and (
            not isinstance(self.synthetic_tables_path, str) or not self.synthetic_tables_path
        ):
            raise ValueError("synthetic_tables_path must be a non-empty string or None")
        if (
            isinstance(self.synthetic_prob, bool)
            or not isinstance(self.synthetic_prob, numbers.Real)
            or not math.isfinite(self.synthetic_prob)
            or not 0.0 <= float(self.synthetic_prob) <= 1.0
        ):
            raise ValueError(f"synthetic_prob must be in [0, 1], got {self.synthetic_prob!r}")
        object.__setattr__(self, "synthetic_prob", float(self.synthetic_prob))

        for name in ("fold", "seed"):
            v = getattr(self, name)
            if not _is_int(v) or int(v) < 0:
                raise ValueError(f"{name} must be an int >= 0, got {v!r}")
            object.__setattr__(self, name, int(v))

        for name in ("max_episode_steps", "total_timesteps", "eval_interval", "checkpoint_interval"):
            v = getattr(self, name)
            if not _is_int(v) or int(v) < 1:
                raise ValueError(f"{name} must be an int >= 1, got {v!r}")
            object.__setattr__(self, name, int(v))

        if self.eval_max_starts_per_grid is not None:
            if not _is_int(self.eval_max_starts_per_grid) or int(self.eval_max_starts_per_grid) < 1:
                raise ValueError("eval_max_starts_per_grid must be an int >= 1 or None")
            object.__setattr__(self, "eval_max_starts_per_grid", int(self.eval_max_starts_per_grid))
        if not isinstance(self.eval_deterministic, bool):
            raise ValueError("eval_deterministic must be a bool")

        if self.mode not in SUPPORTED_MODES:
            raise ValueError(f"mode must be one of {SUPPORTED_MODES}, got {self.mode!r}")
        if not isinstance(self.select_best_on_val, bool):
            raise ValueError("select_best_on_val must be a bool")
        if self.mode == "final_fit" and self.select_best_on_val:
            raise ValueError("final_fit mode requires select_best_on_val=False")

        if self.val_grids is not None:
            grids = tuple(self.val_grids)
            if not grids or any(not isinstance(g, str) or not g for g in grids):
                raise ValueError(f"val_grids must be non-empty strings, got {self.val_grids!r}")
            if len(set(grids)) != len(grids):
                raise ValueError(f"val_grids must not contain duplicates, got {self.val_grids!r}")
            object.__setattr__(self, "val_grids", grids)
        if self.mode == "train_val" and self.val_grids is None:
            raise ValueError("train_val mode requires val_grids")
        if self.mode != "train_val" and self.val_grids is not None:
            raise ValueError(f"val_grids is only valid in train_val mode, not {self.mode!r}")

        if self.device not in SUPPORTED_DEVICES:
            raise ValueError(f"device must be one of {SUPPORTED_DEVICES}, got {self.device!r}")

        net_arch = tuple(self.net_arch)
        if not net_arch or any(not _is_int(u) or int(u) < 1 for u in net_arch):
            raise ValueError(f"net_arch must be positive ints, got {self.net_arch!r}")
        object.__setattr__(self, "net_arch", tuple(int(u) for u in net_arch))

        if not isinstance(self.reward, OracleRewardConfig):
            raise ValueError("reward must be an OracleRewardConfig")
        if not isinstance(self.start_state, StartStateConfig):
            raise ValueError("start_state must be a StartStateConfig")

        object.__setattr__(
            self, "policy_kwargs", _check_kwargs_mapping("policy_kwargs", self.policy_kwargs)
        )
        object.__setattr__(
            self, "algo_kwargs", _check_kwargs_mapping("algo_kwargs", self.algo_kwargs)
        )

        if not _is_int(self.n_envs) or int(self.n_envs) < 1:
            raise ValueError(f"n_envs must be an int >= 1, got {self.n_envs!r}")
        object.__setattr__(self, "n_envs", int(self.n_envs))
        if self.vec_env not in ("subproc", "dummy"):
            raise ValueError(f"vec_env must be 'subproc' or 'dummy', got {self.vec_env!r}")

        if self.run_name is not None and not isinstance(self.run_name, str):
            raise ValueError("run_name must be a string or None")
        if self.notes is not None and not isinstance(self.notes, str):
            raise ValueError("notes must be a string or None")
        if not isinstance(self.output_dir, str) or not self.output_dir:
            raise ValueError("output_dir must be a non-empty string")

    def feature_config(self, expected_image_shape: tuple[int, int] | None = None) -> FeatureConfig:
        return FeatureConfig(
            polar=PolarConfig.from_dict(self.polar),
            expected_image_shape=expected_image_shape,
        )

    @property
    def n_features(self) -> int:
        return self.feature_config().n_features

    @property
    def observation_dim(self) -> int:
        n = len(self.plain_channels) if self.plain_channels is not None else self.n_features
        cur = (0 if self.plain_no_current else n) + n * (
            3 if self.plain_trend else 1 if self.plain_ratio else 0
        )
        nb = 0 if self.plain_no_neighbours else 6 * (1 + n)
        hist = (
            0
            if self.plain_no_history
            else int(self.plain_history) * ((3 if self.plain_no_filled else 4) + n)
        )
        return cur + nb + hist

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_version": _RUN_CONFIG_FORMAT_VERSION,
            "algorithm": self.algorithm,
            "dataset_path": self.dataset_path,
            "polar": dict(self.polar),
            "action_set": self.action_set,
            "out_of_bounds": self.out_of_bounds,
            "oob_tables_path": self.oob_tables_path,
            "area_margin": self.area_margin,
            "plain_history": self.plain_history,
            "plain_relative": self.plain_relative,
            "plain_trend": self.plain_trend,
            "plain_ratio": self.plain_ratio,
            "plain_no_filled": self.plain_no_filled,
            "plain_no_neighbours": self.plain_no_neighbours,
            "plain_no_history": self.plain_no_history,
            "plain_no_current": self.plain_no_current,
            "plain_no_zscore": self.plain_no_zscore,
            "plain_channels": list(self.plain_channels) if self.plain_channels is not None else None,
            "spatial_aug": dict(self.spatial_aug) if self.spatial_aug is not None else None,
            "feature_tables_path": self.feature_tables_path,
            "synthetic_tables_path": self.synthetic_tables_path,
            "synthetic_prob": self.synthetic_prob,
            "grid_split_path": self.grid_split_path,
            "fold": self.fold,
            "seed": self.seed,
            "max_episode_steps": self.max_episode_steps,
            "reward": asdict(self.reward),
            "start_state": self.start_state.to_dict(),
            "mode": self.mode,
            "select_best_on_val": self.select_best_on_val,
            "val_grids": list(self.val_grids) if self.val_grids is not None else None,
            "total_timesteps": self.total_timesteps,
            "eval_interval": self.eval_interval,
            "checkpoint_interval": self.checkpoint_interval,
            "eval_max_starts_per_grid": self.eval_max_starts_per_grid,
            "eval_deterministic": self.eval_deterministic,
            "device": self.device,
            "net_arch": list(self.net_arch),
            "policy_kwargs": dict(self.policy_kwargs),
            "algo_kwargs": dict(self.algo_kwargs),
            "n_envs": self.n_envs,
            "vec_env": self.vec_env,
            "output_dir": self.output_dir,
            "run_name": self.run_name,
            "notes": self.notes,
        }

    def save(self, path: "Path | str") -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RunConfig":
        if not isinstance(data, dict):
            raise ValueError("run config must be a JSON object")
        if data.get("format_version") != _RUN_CONFIG_FORMAT_VERSION:
            raise ValueError(
                f"unsupported run config format_version {data.get('format_version')!r}; "
                f"expected {_RUN_CONFIG_FORMAT_VERSION}"
            )
        kwargs = {k: v for k, v in data.items() if k != "format_version"}
        if "reward" in kwargs and isinstance(kwargs["reward"], dict):
            kwargs["reward"] = OracleRewardConfig(**kwargs["reward"])
        if "start_state" in kwargs and isinstance(kwargs["start_state"], dict):
            kwargs["start_state"] = StartStateConfig.from_dict(kwargs["start_state"])
        if kwargs.get("val_grids") is not None:
            kwargs["val_grids"] = tuple(kwargs["val_grids"])
        if kwargs.get("net_arch") is not None:
            kwargs["net_arch"] = tuple(kwargs["net_arch"])
        if kwargs.get("plain_channels") is not None:
            kwargs["plain_channels"] = tuple(kwargs["plain_channels"])
        return cls(**kwargs)

    @classmethod
    def load(cls, path: "Path | str") -> "RunConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def with_overrides(self, **overrides: Any) -> "RunConfig":
        return replace(self, **overrides)
