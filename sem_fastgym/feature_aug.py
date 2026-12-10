"""Training-only log-feature augmentation and empirical response calibration.

During training, :class:`LogContrastNoiseWrapper` perturbs raw sharpness features
in log space with a per-episode contrast slope and per-step reading jitter
calibrated from the training volumes via :func:`measure_log_response`. Evaluation
and deployment always observe unperturbed micrographs.
"""

from __future__ import annotations

import numbers
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

LOCAL_SCALE_KEY = "local_scale"
FEATURES_KEY = "features"
FEATURE_NAMES_KEY = "feature_names"


def local_adjacent_scale(table: np.ndarray) -> np.ndarray:
    """Per-point, per-channel mean absolute difference to immediate axis neighbours."""
    values = np.asarray(table, dtype=np.float64)
    if values.ndim != 4:
        raise ValueError(
            f"feature table must be 4-D (n_z, n_x, n_y, n_features), got {values.shape}"
        )

    diff_sum = np.zeros_like(values)
    n_neighbours = np.zeros(values.shape[:3] + (1,), dtype=np.float64)
    for axis in range(3):
        length = values.shape[axis]
        if length < 2:
            continue
        lo: list[Any] = [slice(None)] * 4
        hi: list[Any] = [slice(None)] * 4
        lo[axis] = slice(0, length - 1)
        hi[axis] = slice(1, length)
        lo_idx, hi_idx = tuple(lo), tuple(hi)
        step = np.abs(values[hi_idx] - values[lo_idx])
        diff_sum[lo_idx] += step
        diff_sum[hi_idx] += step
        n_neighbours[lo_idx] += 1.0
        n_neighbours[hi_idx] += 1.0

    return diff_sum / np.maximum(n_neighbours, 1.0)


def measure_log_response(
    tables_path: "Path | str", grid_ids: "list[str]", channel: int = 0
) -> dict[str, float]:
    """Measure empirical contrast and per-step noise spreads of ``log(feature)``.

    Pass training volume ids only to prevent validation leakage.

    * ``contrast_sd`` -- standard deviation across volumes of ``log(max(log f) - min(log f))``.
    * ``noise_sd`` -- median across volumes of ``1.4826 * MAD(d2(log f)) / sqrt(6)``
      over axis-aligned second differences.
    """
    root = Path(tables_path)
    steep, noise = [], []
    for gid in grid_ids:
        with np.load(root / f"{gid}.npz", allow_pickle=True) as data:
            log_f = np.log(
                np.maximum(np.asarray(data[FEATURES_KEY], dtype=np.float64)[..., channel], 1e-12)
            )
        steep.append(log_f.max() - log_f.min())
        d2 = np.concatenate([np.diff(log_f, 2, axis=a).ravel() for a in range(3)])
        noise.append(1.4826 * np.median(np.abs(d2 - np.median(d2))) / np.sqrt(6.0))
    return {"contrast_sd": float(np.std(np.log(steep))), "noise_sd": float(np.median(noise))}


class LogContrastNoiseWrapper(gym.Wrapper):
    """Training-only log-contrast scaling and per-step Gaussian reading jitter.

    Applies ``log f -> a * (log f - log f_0) + log f_0 + e`` on the leading
    raw sharpness channels before :class:`~sem_fastgym.env.PlainTrajectoryWrapper`:

    * ``log a ~ N(0, contrast_sd)`` drawn once per episode (steeper or flatter response);
    * ``e ~ N(0, noise_sd)`` drawn fresh at every query (frame-to-frame noise).
    """

    def __init__(
        self,
        env: gym.Env,
        contrast_sd: "float | list[float]",
        noise_sd: "float | list[float]",
        seed: int | None = None,
    ) -> None:
        super().__init__(env)
        sds = [np.atleast_1d(np.asarray(v, dtype=np.float64)) for v in (contrast_sd, noise_sd)]
        for name, value, arr in (("contrast_sd", contrast_sd, sds[0]), ("noise_sd", noise_sd, sds[1])):
            vals = value if isinstance(value, (list, tuple)) else [value]
            if (
                not vals
                or any(isinstance(v, bool) or not isinstance(v, numbers.Real) for v in vals)
                or arr.ndim != 1
                or not np.isfinite(arr).all()
                or (arr < 0).any()
            ):
                raise ValueError(
                    f"{name} must be a finite number >= 0 or a list of them, got {value!r}"
                )
        self._shared_contrast = (
            not isinstance(contrast_sd, (list, tuple)) and isinstance(noise_sd, (list, tuple))
        )
        if not self._shared_contrast and sds[0].shape != sds[1].shape:
            raise ValueError(
                f"contrast_sd and noise_sd need one value per channel each, "
                f"got {contrast_sd!r}, {noise_sd!r}"
            )
        self._k = len(sds[1])
        shape = env.observation_space.shape
        if len(shape) != 1 or shape[0] < self._k:
            raise TypeError(
                f"LogContrastNoiseWrapper perturbs {self._k} leading raw features, "
                f"got {env.observation_space!r}"
            )
        self.contrast_sd, self.noise_sd = sds
        self._rng = np.random.default_rng(seed)
        self._a = np.ones(self._k)
        self._log_f0 = np.zeros(self._k)

    def _perturb(self, obs: np.ndarray) -> np.ndarray:
        out = np.array(obs, dtype=np.float32).reshape(-1)
        log_f = np.log(np.maximum(out[: self._k].astype(np.float64), 1e-12))
        noise = self._rng.normal(0.0, self.noise_sd, size=self._k)
        out[: self._k] = np.exp(self._a * (log_f - self._log_f0) + self._log_f0 + noise)
        if not (np.isfinite(out[: self._k]).all() and (out[: self._k] > 0).all()):
            raise ValueError(
                f"LogContrastNoiseWrapper produced {out!r} from {obs!r} (a={self._a})"
            )
        return out

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._a = np.exp(self._rng.normal(0.0, self.contrast_sd))
        lf0 = np.log(np.maximum(np.asarray(obs, dtype=np.float64).reshape(-1)[: self._k], 1e-12))
        self._log_f0 = float(lf0.mean()) if self._shared_contrast else lf0
        return self._perturb(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._perturb(obs), reward, terminated, truncated, info
