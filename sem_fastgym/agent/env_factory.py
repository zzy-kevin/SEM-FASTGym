"""Canonical environment construction path for training, validation, and evaluation.

Guarantees:

* The log-feature z-score normalizer is fit on **training volumes only** and frozen
  for validation/evaluation.
* Train and held-out volume ids are verified disjoint (zero volume leakage).
* Training optionally adds precomputed pairwise synthetic volumes and per-episode
  log-contrast/jitter augmentation; evaluation always runs on unperturbed real volumes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from sem_fastgym.actions import get_action_set
from sem_fastgym.agent.config import RunConfig
from sem_fastgym.agent.start_states import StartStateResetWrapper, make_start_sampler
from sem_fastgym.dataset import GridSplit, leave_one_grid_out_folds, list_grid_ids
from sem_fastgym.env import (
    Grid,
    PlainTrajectoryWrapper,
    SEMGridEnv,
    collect_observations,
)
from sem_fastgym.feature_aug import LogContrastNoiseWrapper
from sem_fastgym.features import FeatureConfig, ObservationNormalizer


def load_feature_tables(
    tables_path: "Path | str", grid_ids: "list[str]"
) -> "dict[str, dict[str, np.ndarray]]":
    """Load precomputed per-volume feature tables as ``{vol_id: {...}}``."""
    root = Path(tables_path)
    if not root.is_dir():
        raise FileNotFoundError(
            f"feature_tables_path must be an existing directory, got {tables_path!r}"
        )
    tables: dict[str, dict[str, np.ndarray]] = {}
    for grid_id in grid_ids:
        table_file = root / f"{grid_id}.npz"
        if not table_file.is_file():
            raise FileNotFoundError(
                f"feature table missing for volume {grid_id!r}: {table_file}"
            )
        with np.load(table_file, allow_pickle=True) as data:
            tables[grid_id] = {
                "features": np.asarray(data["features"], dtype=np.float32),
                "z_vals": np.asarray(data["z_vals"], dtype=np.int64),
                "x_vals": np.asarray(data["x_vals"], dtype=np.int64),
                "y_vals": np.asarray(data["y_vals"], dtype=np.int64),
            }
    return tables


def load_oob_tables(
    tables_path: "Path | str", grid_ids: "list[str]"
) -> "dict[str, tuple[np.ndarray, int]]":
    """Load precomputed Gaussian MTF OOB tables as ``{vol_id: (features, margin)}``."""
    root = Path(tables_path)
    tables: dict[str, tuple[np.ndarray, int]] = {}
    for grid_id in grid_ids:
        table_file = root / f"{grid_id}.npz"
        if not table_file.is_file():
            raise FileNotFoundError(
                f"out-of-bounds table missing for volume {grid_id!r}: {table_file}"
            )
        with np.load(table_file) as data:
            tables[grid_id] = (np.asarray(data["features"], dtype=np.float32), int(data["margin"]))
    return tables


def synthetic_oob_tables(
    synthetic_tables_path: "Path | str",
    parent_oob: "dict[str, tuple[np.ndarray, int]]",
    synthetic_features: "dict[str, np.ndarray]",
    *,
    fold: "int | None" = None,
) -> "dict[str, tuple[np.ndarray, int]]":
    """Blend parent OOB tables over the shared crop widened by margin for synthetic volumes."""
    from sem_fastgym.interpolation import blend_feature_arrays, resolve_synthetic_manifest_path

    manifest_path, _ = resolve_synthetic_manifest_path(synthetic_tables_path, fold=fold)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    out: dict[str, tuple[np.ndarray, int]] = {}
    for entry in manifest["synthetic_grids"]:
        gid = entry["grid_id"]
        if gid not in synthetic_features:
            continue
        (fa, ma), (fb, mb) = parent_oob[entry["parent_a"]], parent_oob[entry["parent_b"]]
        if ma != mb:
            raise ValueError(
                f"{gid}: parents' OOB tables have different margins ({ma}, {mb})"
            )
        n = [stop - start for start, stop in entry["parent_a_crop"]]
        cut = lambda f, crop: f[
            tuple(slice(start, start + size + 2 * ma) for (start, _), size in zip(crop, n))
        ]
        blend = blend_feature_arrays(
            cut(fa, entry["parent_a_crop"]),
            cut(fb, entry["parent_b_crop"]),
            float(entry["weight"]),
        )
        inside = blend[ma:ma + n[0], ma:ma + n[1], ma:ma + n[2]]
        if not np.allclose(
            inside, synthetic_features[gid], rtol=1e-4, atol=1e-6 * float(np.abs(inside).max())
        ):
            raise ValueError(
                f"{gid}: blended OOB table disagrees with synthetic interior features"
            )
        out[gid] = (blend, ma)
    return out


def _cache_entries(tables: "dict[str, dict[str, np.ndarray]]") -> dict:
    entries: dict[tuple[str, int, int, int], np.ndarray] = {}
    for grid_id, table in tables.items():
        features = table["features"]
        for iz, z in enumerate(table["z_vals"]):
            for ix, x in enumerate(table["x_vals"]):
                for iy, y in enumerate(table["y_vals"]):
                    entries[(grid_id, int(z), int(x), int(y))] = features[iz, ix, iy]
    return entries


def _is_valid_fold_index(fold: int, n_folds: int) -> bool:
    return isinstance(fold, int) and not isinstance(fold, bool) and 0 <= fold < n_folds


def load_fold(grid_split_path: "Path | str", fold: int, dataset_root: "Path | str") -> GridSplit:
    """Load one fold from ``configs/folds_cv5.json`` (or fallback leave-one-volume-out split)."""
    dataset_ids = set(list_grid_ids(dataset_root))
    split_path = Path(grid_split_path)
    if split_path.is_file():
        data = json.loads(split_path.read_text(encoding="utf-8"))
        folds = data.get("folds", [])
        if not isinstance(folds, list) or not folds:
            raise ValueError(f"split file {split_path} has no folds")
        if not _is_valid_fold_index(fold, len(folds)):
            raise ValueError(f"fold {fold!r} out of range (0..{len(folds) - 1})")
        entry = next((f for f in folds if f.get("fold") == fold), folds[fold])
        split = GridSplit(
            train=list(entry["train"]),
            val=list(entry["val"]),
            test=list(entry.get("test", ())),
        )
    else:
        folds = leave_one_grid_out_folds(sorted(dataset_ids))
        if not _is_valid_fold_index(fold, len(folds)):
            raise ValueError(f"fold {fold!r} out of range (0..{len(folds) - 1})")
        split = folds[fold]

    all_ids = list(split.train) + list(split.val) + list(split.test)
    missing = sorted(set(all_ids) - dataset_ids)
    if missing:
        raise ValueError(f"fold references volumes missing from dataset: {missing}")
    tr, va, te = set(split.train), set(split.val), set(split.test)
    if (tr & va) or (tr & te) or (va & te):
        raise ValueError("train/val/test volume splits overlap")
    if not split.train:
        raise ValueError("fold must have non-empty train volumes")
    return split


@dataclass
class EnvFactory:
    """Builds training and evaluation environments with a shared frozen normalizer."""

    config: RunConfig
    split: GridSplit
    feature_config: FeatureConfig
    normalizer: ObservationNormalizer

    @staticmethod
    def _resolve_train_only(
        config: RunConfig, dataset_root: Path, train_ids: list[str]
    ) -> tuple[FeatureConfig, ObservationNormalizer]:
        train_base = SEMGridEnv(
            dataset_root,
            grid_ids=train_ids,
            reward_config=config.reward,
            feature_config=config.feature_config(),
            max_steps=config.max_episode_steps,
            action_set=config.action_set,
            out_of_bounds=config.out_of_bounds,
            area_margin=config.area_margin,
        )
        feature_config = train_base.feature_config
        if config.feature_tables_path is not None:
            tables = load_feature_tables(config.feature_tables_path, train_ids)
            mat = np.concatenate(
                [
                    tables[gid]["features"].reshape(-1, feature_config.n_features)
                    for gid in train_ids
                ],
                axis=0,
            ).astype(np.float64)
        else:
            samples = collect_observations(train_base)
            mat = np.asarray([s.observation for s in samples], dtype=np.float64)
        mat = np.log(mat)
        normalizer = ObservationNormalizer.fit(
            mat, feature_names=feature_config.active_feature_names
        )
        return feature_config, normalizer

    @classmethod
    def from_config(cls, config: RunConfig) -> "EnvFactory":
        dataset_root = Path(config.dataset_path)
        if not dataset_root.is_dir():
            raise FileNotFoundError(f"dataset_path not found: {dataset_root}")
        split = load_fold(config.grid_split_path, config.fold, dataset_root)
        feature_config, normalizer = cls._resolve_train_only(config, dataset_root, split.train)
        return cls(
            config=config,
            split=split,
            feature_config=feature_config,
            normalizer=normalizer,
        )

    @classmethod
    def from_explicit_split(
        cls, config: RunConfig, *, train, val=(), test=()
    ) -> "EnvFactory":
        dataset_root = Path(config.dataset_path)
        if not dataset_root.is_dir():
            raise FileNotFoundError(f"dataset_path not found: {dataset_root}")
        train, val, test = list(train), list(val), list(test)
        if not train:
            raise ValueError("from_explicit_split requires non-empty train volume list")
        s_tr, s_v, s_te = set(train), set(val), set(test)
        if (s_tr & s_v) or (s_tr & s_te) or (s_v & s_te):
            raise ValueError("explicit split train/val/test overlap (volume leakage)")
        feature_config, normalizer = cls._resolve_train_only(config, dataset_root, train)
        return cls(
            config=config,
            split=GridSplit(train=train, val=val, test=test),
            feature_config=feature_config,
            normalizer=normalizer,
        )

    @classmethod
    def from_loaded_run(cls, loaded) -> "EnvFactory":
        info = loaded.split_info
        split = GridSplit(
            train=list(info["train"]), val=list(info["val"]), test=list(info["test"])
        )
        return cls(
            config=loaded.config,
            split=split,
            feature_config=loaded.feature_config,
            normalizer=loaded.normalizer,
        )

    def grid_ids(self, split_name: str) -> list[str]:
        mapping = {"train": self.split.train, "val": self.split.val, "test": self.split.test}
        if split_name not in mapping:
            raise ValueError(f"split must be one of {sorted(mapping)}, got {split_name!r}")
        return list(mapping[split_name])

    def _make_base_env(self, grid_ids: list[str]) -> SEMGridEnv:
        env = SEMGridEnv(
            self.config.dataset_path,
            grid_ids=grid_ids,
            reward_config=self.config.reward,
            feature_config=self.feature_config,
            max_steps=self.config.max_episode_steps,
            action_set=self.config.action_set,
            out_of_bounds=self.config.out_of_bounds,
            area_margin=self.config.area_margin,
        )
        if self.config.feature_tables_path is not None:
            env.prefill_observation_cache(
                _cache_entries(load_feature_tables(self.config.feature_tables_path, grid_ids))
            )
        if self.config.oob_tables_path is not None:
            env.set_out_of_bounds_tables(load_oob_tables(self.config.oob_tables_path, grid_ids))
        return env

    def _wrap(self, base_env: SEMGridEnv, *, augment_seed: int | None = None) -> gym.Env:
        source: gym.Env = base_env
        if augment_seed is not None and self.config.spatial_aug is not None:
            source = LogContrastNoiseWrapper(
                base_env, **self.config.spatial_aug, seed=augment_seed
            )
        return PlainTrajectoryWrapper(
            source,
            mean=self.normalizer.mean,
            std=self.normalizer.std + self.normalizer.eps,
            history_length=0 if self.config.plain_no_history else self.config.plain_history,
            relative=self.config.plain_relative,
            trend=self.config.plain_trend,
            ratio=self.config.plain_ratio,
            filled=not self.config.plain_no_filled,
            neighbours=not self.config.plain_no_neighbours,
            channels=self.config.plain_channels,
            current=not self.config.plain_no_current,
            zscore=not self.config.plain_no_zscore,
        )

    def make_eval_env(self, split_name: str) -> gym.Env:
        """Build a clean, deterministic evaluation environment for ``split_name``."""
        return self._wrap(self._make_base_env(self.grid_ids(split_name)))

    def make_train_env(self, *, monitor: bool = True):
        """Build a vectorized Stable-Baselines3 training environment."""
        from stable_baselines3.common.monitor import Monitor
        from stable_baselines3.common.vec_env import DummyVecEnv

        sampler = make_start_sampler(self.config.start_state)
        seed = self.config.seed
        real_train_ids = self.grid_ids("train")

        synthetic_grids: dict[str, Grid] = {}
        synthetic_features: dict[str, np.ndarray] = {}
        if self.config.synthetic_tables_path is not None:
            from sem_fastgym.interpolation import load_synthetic_tables

            held_out = list(self.split.val) + list(self.split.test)
            tables = load_synthetic_tables(
                self.config.synthetic_tables_path,
                fold_train_ids=real_train_ids,
                fold_held_out_ids=held_out,
                expected_feature_names=list(self.feature_config.active_feature_names),
                parent_tables=(
                    load_feature_tables(self.config.feature_tables_path, real_train_ids)
                    if self.config.feature_tables_path is not None
                    else None
                ),
                n_features=self.feature_config.n_features,
                fold=self.config.fold,
            )
            for gid, table in tables.items():
                synthetic_grids[gid] = Grid(
                    grid_id=gid,
                    coords={},
                    z_vals=[int(z) for z in table["z_vals"]],
                    x_vals=[int(x) for x in table["x_vals"]],
                    y_vals=[int(y) for y in table["y_vals"]],
                )
                synthetic_features[gid] = table["features"]

        synthetic_grid_ids = sorted(synthetic_grids.keys()) if synthetic_grids else None
        synthetic_oob = (
            synthetic_oob_tables(
                self.config.synthetic_tables_path,
                load_oob_tables(self.config.oob_tables_path, real_train_ids),
                synthetic_features,
                fold=self.config.fold,
            )
            if synthetic_grids and self.config.oob_tables_path is not None
            else None
        )

        def _make_thunk(env_idx: int):
            def _thunk() -> gym.Env:
                base = self._make_base_env(real_train_ids)
                if synthetic_grids:
                    base.add_synthetic_grids(synthetic_grids, synthetic_features)
                    if synthetic_oob:
                        base.set_out_of_bounds_tables(synthetic_oob)
                wrapped = self._wrap(base, augment_seed=seed + 10_000 + env_idx)
                start_wrapped = StartStateResetWrapper(
                    wrapped,
                    sampler,
                    seed=seed + env_idx,
                    real_grid_ids=real_train_ids,
                    synthetic_grid_ids=synthetic_grid_ids,
                    synthetic_prob=self.config.synthetic_prob,
                )
                return Monitor(start_wrapped) if monitor else start_wrapped

            return _thunk

        n_envs = self.config.n_envs
        if n_envs > 1 and self.config.vec_env == "subproc":
            from stable_baselines3.common.vec_env import SubprocVecEnv

            vec = SubprocVecEnv([_make_thunk(i) for i in range(n_envs)])
        else:
            vec = DummyVecEnv([_make_thunk(i) for i in range(n_envs)])
        vec.seed(seed)
        return vec

    def observation_layout(self) -> dict[str, Any]:
        """Machine-readable specification of the 47-D (or configured) observation vector."""
        n = (
            len(self.config.plain_channels)
            if self.config.plain_channels is not None
            else self.feature_config.n_features
        )
        a = get_action_set(self.config.action_set).n_actions
        P = 0 if self.config.plain_no_history else self.config.plain_history
        c = (0 if self.config.plain_no_current else n) + n * (
            3 if self.config.plain_trend else 1 if self.config.plain_ratio else 0
        )
        h = c + (0 if self.config.plain_no_neighbours else 6 * (1 + n))
        flag = 0 if self.config.plain_no_filled else 1
        slot = flag + n + 3
        total = h + P * slot
        segments = {
            "current": [0, c],
            "neighbours": []
            if self.config.plain_no_neighbours
            else [
                {
                    "direction": d,
                    "visited": [c + k * (1 + n), c + k * (1 + n) + 1],
                    "features": [c + k * (1 + n) + 1, c + (k + 1) * (1 + n)],
                }
                for k, d in enumerate(("-Z", "+Z", "-X", "+X", "-Y", "+Y"))
            ],
            "history_slots": [
                {
                    "slot": i + 1,
                    "filled": [h + i * slot, h + i * slot + flag],
                    "features": [h + i * slot + flag, h + i * slot + flag + n],
                    "offset_zxy": [h + i * slot + flag + n, h + (i + 1) * slot],
                }
                for i in range(P)
            ],
        }
        return {
            "n_features": n,
            "feature_names": list(self.feature_config.active_feature_names),
            "n_actions": a,
            "plain_history": P,
            "plain_relative": self.config.plain_relative,
            "plain_trend": self.config.plain_trend,
            "plain_ratio": self.config.plain_ratio,
            "plain_no_filled": self.config.plain_no_filled,
            "plain_no_neighbours": self.config.plain_no_neighbours,
            "plain_no_history": self.config.plain_no_history,
            "plain_no_current": self.config.plain_no_current,
            "plain_no_zscore": self.config.plain_no_zscore,
            "plain_channels": (
                list(self.config.plain_channels)
                if self.config.plain_channels is not None
                else None
            ),
            "observation_dim": total,
            "segments": segments,
        }
