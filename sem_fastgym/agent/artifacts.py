"""Versioned run-directory artifacts and consistency-checked reload."""

from __future__ import annotations

import json
import platform
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sem_fastgym.actions import get_action_set
from sem_fastgym.agent.config import RunConfig
from sem_fastgym.features import FeatureConfig, ObservationNormalizer

_SPLIT_INFO_FORMAT_VERSION = 1
_LAYOUT_FORMAT_VERSION = 1

MODEL_FILENAME = "model.zip"
BEST_MODEL_FILENAME = "best_model.zip"
RUN_CONFIG_FILENAME = "run_config.json"
FEATURE_CONFIG_FILENAME = "feature_config.json"
NORMALIZER_FILENAME = "normalizer.json"
SPLIT_INFO_FILENAME = "split_info.json"
LAYOUT_FILENAME = "observation_layout.json"
ACTION_MAPPING_FILENAME = "action_mapping.json"
VERSIONS_FILENAME = "versions.json"
TRAINING_SUMMARY_FILENAME = "training_summary.json"
VALIDATION_SUMMARY_FILENAME = "validation_summary.json"
TRAIN_EPISODES_FILENAME = "train_episodes.csv"


def _repo_commit_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(Path(__file__).resolve().parent),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        sha = out.stdout.strip()
        return sha or None
    except (OSError, subprocess.SubprocessError):
        return None


def collect_software_versions() -> dict[str, Any]:
    versions: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "commit": _repo_commit_sha(),
    }
    for label, module in (
        ("numpy", "numpy"),
        ("gymnasium", "gymnasium"),
        ("torch", "torch"),
        ("stable_baselines3", "stable_baselines3"),
    ):
        try:
            mod = __import__(module)
            versions[label] = getattr(mod, "__version__", None)
        except ImportError:
            versions[label] = None
    return versions


def build_action_mapping(action_set: "str | None" = None) -> dict[str, Any]:
    resolved = get_action_set(action_set)
    return {
        "action_set": resolved.name,
        "num_actions": resolved.n_actions,
        "stop_action": resolved.stop_id,
        "actions": resolved.names(),
        "moves": {
            resolved.members[i].name: {"axis": axis, "delta": delta}
            for i, (axis, delta) in resolved.moves().items()
        },
    }


def build_split_info(config: RunConfig, split) -> dict[str, Any]:
    return {
        "format_version": _SPLIT_INFO_FORMAT_VERSION,
        "protocol": "whole_volume_cv",
        "dataset_path": config.dataset_path,
        "grid_split_path": config.grid_split_path,
        "fold": config.fold,
        "seed": config.seed,
        "train": list(split.train),
        "val": list(split.val),
        "test": list(split.test),
    }


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def save_static_artifacts(
    run_dir: "Path | str",
    *,
    config: RunConfig,
    feature_config: FeatureConfig,
    normalizer: ObservationNormalizer,
    split,
    observation_layout: dict[str, Any],
) -> Path:
    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    config.save(run_path / RUN_CONFIG_FILENAME)
    feature_config.save(run_path / FEATURE_CONFIG_FILENAME)
    normalizer.save(run_path / NORMALIZER_FILENAME)
    _write_json(run_path / SPLIT_INFO_FILENAME, build_split_info(config, split))
    _write_json(
        run_path / LAYOUT_FILENAME, {"format_version": _LAYOUT_FORMAT_VERSION, **observation_layout}
    )
    _write_json(run_path / ACTION_MAPPING_FILENAME, build_action_mapping(config.action_set))
    _write_json(run_path / VERSIONS_FILENAME, collect_software_versions())
    return run_path


def write_summary(run_dir: "Path | str", name: str, data: dict[str, Any]) -> None:
    _write_json(Path(run_dir) / name, data)


def verify_consistency(
    config: RunConfig,
    feature_config: FeatureConfig,
    normalizer: ObservationNormalizer,
    layout: dict[str, Any],
) -> None:
    cfg_names = config.feature_config().active_feature_names
    fc_names = feature_config.active_feature_names
    norm_names = tuple(normalizer.feature_names)

    if cfg_names != fc_names:
        raise ValueError(f"feature mismatch: run_config {cfg_names} != feature_config {fc_names}")
    if norm_names != fc_names:
        raise ValueError(f"feature mismatch: normalizer {norm_names} != feature_config {fc_names}")
    if tuple(layout.get("feature_names", ())) != fc_names:
        raise ValueError(
            f"feature mismatch: layout {tuple(layout.get('feature_names', ()))} != {fc_names}"
        )
    if layout.get("observation_dim") != config.observation_dim:
        raise ValueError(
            f"observation_dim mismatch: layout {layout.get('observation_dim')} != {config.observation_dim}"
        )
    if normalizer.n_features != feature_config.n_features:
        raise ValueError("normalizer channel count disagrees with feature_config")


@dataclass
class LoadedRun:
    run_dir: Path
    config: RunConfig
    feature_config: FeatureConfig
    normalizer: ObservationNormalizer
    layout: dict[str, Any]
    split_info: dict[str, Any]
    versions: dict[str, Any]
    action_mapping: dict[str, Any]

    @property
    def model_path(self) -> Path:
        return self.run_dir / MODEL_FILENAME

    @property
    def best_model_path(self) -> Path:
        return self.run_dir / BEST_MODEL_FILENAME


def load_run(run_dir: "Path | str") -> LoadedRun:
    run_path = Path(run_dir)
    required = [
        RUN_CONFIG_FILENAME,
        FEATURE_CONFIG_FILENAME,
        NORMALIZER_FILENAME,
        SPLIT_INFO_FILENAME,
        LAYOUT_FILENAME,
    ]
    missing = [name for name in required if not (run_path / name).is_file()]
    if missing:
        raise FileNotFoundError(f"run directory {run_path} is missing artifacts: {missing}")

    config = RunConfig.load(run_path / RUN_CONFIG_FILENAME)
    feature_config = FeatureConfig.load(run_path / FEATURE_CONFIG_FILENAME)
    normalizer = ObservationNormalizer.load(run_path / NORMALIZER_FILENAME)
    layout = json.loads((run_path / LAYOUT_FILENAME).read_text(encoding="utf-8"))
    split_info = json.loads((run_path / SPLIT_INFO_FILENAME).read_text(encoding="utf-8"))

    def _maybe(name: str) -> dict[str, Any]:
        p = run_path / name
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}

    verify_consistency(config, feature_config, normalizer, layout)
    return LoadedRun(
        run_dir=run_path,
        config=config,
        feature_config=feature_config,
        normalizer=normalizer,
        layout=layout,
        split_info=split_info,
        versions=_maybe(VERSIONS_FILENAME),
        action_mapping=_maybe(ACTION_MAPPING_FILENAME),
    )
