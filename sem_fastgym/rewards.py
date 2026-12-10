"""Privileged oracle reward for offline SEM autofocus and autostigmation training.

Each recorded focus-stigmation volume has a known expert-tuned optimum at
``(Z=0, X=0, Y=0)``. Offline training uses a potential-based Manhattan distance
shaping reward plus step, first-arrival, stop, truncation, and out-of-bounds terms.
Deployment runs a frozen policy and never computes rewards.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass

import numpy as np

from sem_fastgym.actions import NUM_ACTIONS, Action


@dataclass(frozen=True)
class OracleRewardConfig:
    """Validated, immutable reward magnitudes for the oracle distance reward."""

    step_penalty: float = 0.05
    invalid_action_penalty: float = 1.0
    correct_stop_reward: float = 10.0
    wrong_stop_penalty: float = 8.0
    wrong_stop_distance_penalty: float = 0.5
    center_entry_bonus: float = 2.0
    truncation_penalty: float = 8.0
    shaping_normalize_to: float = 15.0
    left_area_penalty: float = 8.0

    def __post_init__(self) -> None:
        fields = (
            "step_penalty",
            "invalid_action_penalty",
            "correct_stop_reward",
            "wrong_stop_penalty",
            "wrong_stop_distance_penalty",
            "center_entry_bonus",
            "truncation_penalty",
            "shaping_normalize_to",
            "left_area_penalty",
        )
        for name in fields:
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, numbers.Real)
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
            object.__setattr__(self, name, float(value))


@dataclass(frozen=True)
class OracleRewardResult:
    """Outcome of one reward calculation."""

    reward: float
    success: bool
    previous_distance: int
    next_distance: int


def _coerce_index(value: object, name: str) -> tuple[int, int, int]:
    """Return ``value`` as a 3-tuple of plain ints, rejecting malformed input."""
    if type(value) is tuple and len(value) == 3:
        z, x, y = value
        if (
            type(z) is int
            and type(x) is int
            and type(y) is int
            and not isinstance(z, bool)
            and not isinstance(x, bool)
            and not isinstance(y, bool)
        ):
            return value
    if isinstance(value, (str, bytes)) or not isinstance(value, (tuple, list, np.ndarray)):
        raise ValueError(f"{name} must be a length-3 sequence of ints, got {value!r}")
    seq = list(value)
    if len(seq) != 3:
        raise ValueError(f"{name} must contain exactly three values, got {value!r}")
    out: list[int] = []
    for component in seq:
        if isinstance(component, bool) or not isinstance(component, (int, np.integer)):
            raise ValueError(f"{name} must contain only integers, got {value!r}")
        out.append(int(component))
    return (out[0], out[1], out[2])


def _coerce_action(action: object) -> int:
    """Return ``action`` as a valid integer action id."""
    if isinstance(action, bool):
        raise ValueError(f"action must not be a bool, got {action!r}")
    if type(action) is int:
        if 0 <= action < NUM_ACTIONS:
            return action
        raise ValueError(f"action {action!r} is out of range 0..{NUM_ACTIONS - 1}")
    if not isinstance(action, (int, np.integer)):
        raise ValueError(
            f"action must be an int, np.integer, or Action; got {type(action).__name__}"
        )
    value = int(action)
    if not 0 <= value < NUM_ACTIONS:
        raise ValueError(f"action {value!r} is out of range 0..{NUM_ACTIONS - 1}")
    return value


def manhattan_index_distance(
    index: tuple[int, int, int],
    center_index: tuple[int, int, int],
) -> int:
    """Return the Manhattan distance in discrete lattice-index steps."""
    z, x, y = _coerce_index(index, "index")
    cz, cx, cy = _coerce_index(center_index, "center_index")
    return abs(z - cz) + abs(x - cx) + abs(y - cy)


def calculate_oracle_reward(
    current_index: tuple[int, int, int],
    next_index: tuple[int, int, int],
    center_index: tuple[int, int, int],
    action: int,
    invalid_action: bool,
    config: OracleRewardConfig,
    distance_scale: float = 1.0,
) -> OracleRewardResult:
    """Compute the oracle reward for one environment step.

    Movement action::

        reward = distance_scale * (previous_distance - next_distance) - step_penalty
        if invalid_action: reward -= invalid_action_penalty

    STOP action::

        reward = +correct_stop_reward                          if previous_distance == 0
        reward = -(wrong_stop_penalty + wrong_stop_distance_penalty * previous_distance)
    """
    if not isinstance(config, OracleRewardConfig):
        raise TypeError(f"config must be an OracleRewardConfig, got {type(config).__name__}")
    action_id = _coerce_action(action)
    previous_distance = manhattan_index_distance(current_index, center_index)
    next_distance = manhattan_index_distance(next_index, center_index)

    if action_id == int(Action.STOP):
        if previous_distance == 0:
            return OracleRewardResult(
                config.correct_stop_reward, True, previous_distance, next_distance
            )
        penalty = (
            config.wrong_stop_penalty
            + config.wrong_stop_distance_penalty * float(previous_distance)
        )
        return OracleRewardResult(-penalty, False, previous_distance, next_distance)

    reward = (
        float(previous_distance - next_distance) * float(distance_scale)
        - config.step_penalty
    )
    if invalid_action:
        reward -= config.invalid_action_penalty
    return OracleRewardResult(reward, False, previous_distance, next_distance)
