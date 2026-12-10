"""Reload a trained run directory for offline replay or deterministic inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sem_fastgym.agent import algorithms, artifacts
from sem_fastgym.agent.artifacts import LoadedRun
from sem_fastgym.agent.env_factory import EnvFactory


@dataclass
class AgentInference:
    """A reloaded PPO policy paired with its verified static observation metadata."""

    loaded: LoadedRun
    model: Any

    @classmethod
    def load(
        cls,
        run_dir: "Path | str",
        *,
        prefer_best: bool = False,
        device: str | None = None,
    ) -> "AgentInference":
        loaded = artifacts.load_run(run_dir)
        best = loaded.best_model_path
        path = best if (prefer_best and best.is_file()) else loaded.model_path
        if not path.is_file():
            raise FileNotFoundError(
                f"no model file found in {loaded.run_dir} (looked for {path.name})"
            )
        model = algorithms.load_model(
            loaded.config.algorithm, str(path), device=device or loaded.config.device
        )
        return cls(loaded=loaded, model=model)

    @property
    def observation_dim(self) -> int:
        return int(self.loaded.layout["observation_dim"])

    def predict(self, observation, *, deterministic: bool = True) -> int:
        obs = np.asarray(observation, dtype=np.float32)
        if obs.shape[-1] != self.observation_dim:
            raise ValueError(
                f"observation has width {obs.shape[-1]}, expected {self.observation_dim}"
            )
        action, _ = self.model.predict(obs, deterministic=deterministic)
        return int(np.asarray(action).reshape(-1)[0])

    def evaluation_env(self, split: str = "val"):
        return EnvFactory.from_loaded_run(self.loaded).make_eval_env(split)
