"""Public raw-image Gymnasium RL environment (``SEMFastGym`` / ``"SEM-FASTGym-v1"``).

Wraps :class:`~sem_fastgym.simulator.SEMSimulator` into a standard Gymnasium
environment so external researchers can train any RL algorithm (PPO, SAC, TD3,
DQN, custom PyTorch policies, CNNs, ViTs) directly on real SEM micrographs with
open-world Gaussian MTF boundary synthesis enabled by default
(``open_world_margin=2``).

For reproducing the paper's lightweight 2-feature PPO pipeline using precomputed
feature tables, see :class:`~sem_fastgym.env.SEMGridEnv`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from sem_fastgym.actions import Action, ActionSet, get_action_set
from sem_fastgym.features import DEFAULT_FEATURE_CONFIG, FeatureConfig, extract_observation
from sem_fastgym.rewards import OracleRewardConfig, calculate_oracle_reward
from sem_fastgym.simulator import LEFT_AREA, TRUNCATED, SEMSimulator

IMAGE_FORMATS = ("hwc", "chw", "2d")
OBS_MODES = ("image", "features", "custom")
ACTION_MODES = ("discrete13", "delta_box")


class SEMFastGym(gym.Env):
    """Standard Gymnasium environment for SEM autofocus and autostigmation.

    Defaults:
    * **Observation**: raw ``(388, 388, 1)`` ``uint8`` micrograph (``obs_mode="image"``,
      ``image_format="hwc"``) ready for Stable-Baselines3 ``CnnPolicy`` or custom CNNs.
      Pass ``obs_fn`` for custom features, or ``obs_mode="features"`` for the paper's
      2-D ``[steer_lmin_s2, polar_total]`` vector.
    * **Action**: canonical 13-action discrete space (``action_mode="discrete13"``:
      ``STOP`` + ``+/-1`` and ``+/-2`` steps along Z, X, Y), or continuous 4-D
      ``action_mode="delta_box"`` (``[dz, dx, dy, stop_signal]``) for SAC/TD3/DDPG.
    * **Open-world physics**: ``open_world_margin=2`` using bundled Gaussian MTF beam
      parameters for all 40 V1.0 volumes (instantaneous, zero precomputation needed).
    """

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        dataset_root: "Path | str",
        *,
        volume_ids: Iterable[str] | None = None,
        volume_id: str | None = None,
        max_steps: int = 50,
        open_world_margin: int | None = 2,
        oob_fit_cache: "Path | str | None" = None,
        obs_mode: str = "image",
        image_format: str = "hwc",
        obs_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        feature_config: FeatureConfig | None = None,
        action_mode: str = "discrete13",
        action_set: "str | ActionSet | None" = None,
        reward_config: OracleRewardConfig | None = None,
        reward_fn: Callable[[dict[str, Any]], float] | None = None,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if obs_fn is not None:
            obs_mode = "custom"
        if obs_mode not in OBS_MODES:
            raise ValueError(f"obs_mode must be one of {OBS_MODES}, got {obs_mode!r}")
        if image_format not in IMAGE_FORMATS:
            raise ValueError(f"image_format must be one of {IMAGE_FORMATS}, got {image_format!r}")
        if action_mode not in ACTION_MODES:
            raise ValueError(f"action_mode must be one of {ACTION_MODES}, got {action_mode!r}")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"unsupported render_mode {render_mode!r}")

        self.sim = SEMSimulator(
            dataset_root,
            volume_ids=volume_ids,
            volume_id=volume_id,
            max_steps=max_steps,
            open_world_margin=open_world_margin,
            oob_fit_cache=oob_fit_cache,
        )
        self.obs_mode = obs_mode
        self.image_format = image_format
        self._obs_fn = obs_fn
        self._feature_config = feature_config or DEFAULT_FEATURE_CONFIG
        self.action_mode = action_mode
        self.action_set = get_action_set(action_set or "full13")
        self.reward_config = reward_config or OracleRewardConfig()
        self._reward_fn = reward_fn
        self.render_mode = render_mode

        # Action space
        if action_mode == "discrete13":
            self.action_space = spaces.Discrete(self.action_set.n_actions)
        else:
            # Symmetric normalized [-1, 1]^4 Box (SB3/SAC/TD3 convention):
            # a[:3] * 2 rounded -> integer (dz, dx, dy) in {-2..+2}; a[3] > 0 -> STOP.
            self.action_space = spaces.Box(
                low=-1.0,
                high=1.0,
                shape=(4,),
                dtype=np.float32,
            )

        # Observation space
        h, w = self.sim.image_shape
        if obs_mode == "image":
            shape = (h, w, 1) if image_format == "hwc" else (1, h, w) if image_format == "chw" else (h, w)
            self.observation_space = spaces.Box(low=0, high=255, shape=shape, dtype=np.uint8)
        elif obs_mode == "features":
            self.observation_space = spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(self._feature_config.n_features,),
                dtype=np.float32,
            )
        else:
            assert self._obs_fn is not None
            probe = np.asarray(
                self._obs_fn(self.sim._get_grid_images(self.sim.volume_ids[0]).image((0, 0, 0)))
            )
            dtype = probe.dtype if np.issubdtype(probe.dtype, np.number) else np.float32
            if np.issubdtype(dtype, np.integer):
                info_t = np.iinfo(dtype)
                low, high = info_t.min, info_t.max
            else:
                low, high = -np.inf, np.inf
            self.observation_space = spaces.Box(low=low, high=high, shape=probe.shape, dtype=dtype)

        self._center_bonus_given = False
        self._distance_scale = 1.0

    def _format_obs(self, image: np.ndarray) -> np.ndarray:
        if self.obs_mode == "image":
            if self.image_format == "hwc":
                return image[:, :, None]
            if self.image_format == "chw":
                return image[None, :, :]
            return image
        if self.obs_mode == "features":
            return extract_observation(
                image, config=self._feature_config, validate=False
            ).astype(np.float32)
        assert self._obs_fn is not None
        return np.asarray(self._obs_fn(image), dtype=self.observation_space.dtype)

    def _compute_distance_scale(self) -> float:
        target = self.reward_config.shaping_normalize_to
        if target <= 0.0 or self.sim._grid_images is None:
            return 1.0
        farthest = int(sum(self.sim._grid_images.half))
        return float(target) / float(farthest) if farthest > 0 else 1.0

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}
        sim_seed = int(self.np_random.integers(0, 2**31 - 1))
        img = self.sim.reset(
            volume_id=options.get("volume_id"),
            start=options.get("start"),
            seed=sim_seed,
        )
        self._center_bonus_given = False
        self._distance_scale = self._compute_distance_scale()
        return self._format_obs(img), self.sim._safe_info()

    def _decode_action(self, action: Any) -> tuple[bool, tuple[int, int, int]]:
        if self.action_mode == "discrete13":
            a = int(np.asarray(action).reshape(-1)[0])
            if not self.action_space.contains(a):
                raise ValueError(f"invalid discrete action {a!r}")
            if a == self.action_set.stop_id:
                return True, (0, 0, 0)
            axis, delta = self.action_set.move(a)
            if axis == "Z":
                return False, (delta, 0, 0)
            if axis == "X":
                return False, (0, delta, 0)
            return False, (0, 0, delta)

        vec = np.asarray(action, dtype=np.float32).reshape(-1)
        if vec.shape != (4,):
            raise ValueError(f"delta_box action must have shape (4,), got {vec.shape}")
        if float(vec[3]) > 0.0:
            return True, (0, 0, 0)
        dz, dx, dy = (int(np.clip(round(2.0 * float(v)), -2, 2)) for v in vec[:3])
        return False, (dz, dx, dy)

    def step(
        self, action: Any
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        prev_offset = self.sim._pos_offset
        prev_dist = self.sim._oracle_distance()
        is_stop, (dz, dx, dy) = self._decode_action(action)

        if is_stop:
            res = self.sim.stop()
            img = self.sim.image
            info = self.sim._safe_info()
            if self._reward_fn is not None:
                reward = float(
                    self._reward_fn(
                        {
                            "prev_distance": prev_dist,
                            "next_distance": res.final_distance,
                            "stopped": True,
                            "success": res.success,
                            "left_area": False,
                            "truncated": False,
                            "invalid_action": False,
                            "steps": res.steps,
                            "image": img,
                        }
                    )
                )
            else:
                out = calculate_oracle_reward(
                    prev_offset,
                    prev_offset,
                    (0, 0, 0),
                    Action.STOP,
                    False,
                    self.reward_config,
                    distance_scale=self._distance_scale,
                )
                reward = float(out.reward)
                if (
                    self.reward_config.center_entry_bonus > 0.0
                    and not self._center_bonus_given
                    and res.final_distance == 0
                ):
                    self._center_bonus_given = True
                    reward += self.reward_config.center_entry_bonus
            return self._format_obs(img), reward, True, False, info

        img, done, info = self.sim.step(dz=dz, dx=dx, dy=dy)
        next_offset = self.sim._pos_offset
        next_dist = self.sim._oracle_distance()
        left_area = self.sim.outcome == LEFT_AREA
        truncated = self.sim.outcome == TRUNCATED
        terminated = left_area
        invalid = bool(info.get("invalid_action", False))

        if self._reward_fn is not None:
            reward = float(
                self._reward_fn(
                    {
                        "prev_distance": prev_dist,
                        "next_distance": next_dist,
                        "stopped": False,
                        "success": False,
                        "left_area": left_area,
                        "truncated": truncated,
                        "invalid_action": invalid,
                        "steps": self.sim.steps,
                        "image": img,
                    }
                )
            )
        else:
            out = calculate_oracle_reward(
                prev_offset,
                next_offset,
                (0, 0, 0),
                Action.FOCUS_POS_FINE,  # non-STOP movement reward depends only on positions & invalid flag
                invalid,
                self.reward_config,
                distance_scale=self._distance_scale,
            )
            reward = float(out.reward)
            if (
                self.reward_config.center_entry_bonus > 0.0
                and not self._center_bonus_given
                and next_dist == 0
            ):
                self._center_bonus_given = True
                reward += self.reward_config.center_entry_bonus
            if left_area:
                reward -= self.reward_config.left_area_penalty
            elif truncated:
                reward -= self.reward_config.truncation_penalty

        return self._format_obs(img), reward, terminated, truncated, info

    def render(self) -> np.ndarray | None:
        if self.render_mode == "rgb_array":
            gray = self.sim.image
            return np.repeat(gray[:, :, None], 3, axis=2)
        return None


def register_gym_env() -> None:
    """Register ``"SEM-FASTGym-v1"`` with Gymnasium if not already registered."""
    if "SEM-FASTGym-v1" not in gym.envs.registry:
        gym.register(
            id="SEM-FASTGym-v1",
            entry_point="sem_fastgym.gym_env:SEMFastGym",
        )
