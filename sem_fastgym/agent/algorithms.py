"""PPO model construction and reload via Stable-Baselines3.

Stable-Baselines3 and PyTorch are imported lazily so configuration validation
and lightweight tests do not pull in heavy ML dependencies.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sem_fastgym.agent.config import RunConfig

SUPPORTED_ALGORITHMS: tuple[str, ...] = ("ppo",)
_ACTIVATIONS: tuple[str, ...] = ("tanh", "relu", "elu", "leaky_relu", "gelu")


@dataclass(frozen=True)
class AlgorithmSpec:
    name: str
    class_path: str
    default_policy: str


ALGORITHM_SPECS: dict[str, AlgorithmSpec] = {
    "ppo": AlgorithmSpec("ppo", "stable_baselines3:PPO", "MlpPolicy"),
}


def get_spec(algorithm: str) -> AlgorithmSpec:
    try:
        return ALGORITHM_SPECS[algorithm]
    except KeyError:
        raise ValueError(
            f"unsupported algorithm {algorithm!r}; supported: {SUPPORTED_ALGORITHMS}"
        ) from None


def import_algo_class(algorithm: str):
    """Lazily import and return the Stable-Baselines3 algorithm class."""
    spec = get_spec(algorithm)
    try:
        if algorithm == "ppo":
            from stable_baselines3 import PPO

            return PPO
    except ImportError as exc:
        raise ImportError(
            f"could not import {spec.class_path}; install with `pip install -e .[agent]`: {exc}"
        ) from exc
    raise ValueError(f"unsupported algorithm {algorithm!r}")


def _allowed_constructor_kwargs(algo_cls) -> set[str]:
    params = inspect.signature(algo_cls.__init__).parameters
    return set(params) - {"self", "policy", "env"}


def validate_algo_kwargs(algorithm: str, algo_kwargs: dict) -> None:
    """Reject any ``algo_kwargs`` key not accepted by the SB3 constructor."""
    algo_cls = import_algo_class(algorithm)
    allowed = _allowed_constructor_kwargs(algo_cls)
    unknown = sorted(k for k in algo_kwargs if k not in allowed)
    if unknown:
        raise ValueError(
            f"algo_kwargs {unknown} are not constructor parameters of "
            f"{algorithm!r} ({algo_cls.__name__}); accepted: {sorted(allowed)}"
        )


def _resolve_activation(name: str):
    import torch.nn as nn

    mapping = {
        "tanh": nn.Tanh,
        "relu": nn.ReLU,
        "elu": nn.ELU,
        "leaky_relu": nn.LeakyReLU,
        "gelu": nn.GELU,
    }
    if name not in mapping:
        raise ValueError(f"unsupported activation_fn {name!r}; supported: {_ACTIVATIONS}")
    return mapping[name]


def build_model(config: "RunConfig", env: Any, *, verbose: int = 0):
    """Construct an untrained Stable-Baselines3 PPO model from ``config``."""
    spec = get_spec(config.algorithm)
    algo_cls = import_algo_class(config.algorithm)
    validate_algo_kwargs(config.algorithm, config.algo_kwargs)

    policy_kwargs: dict[str, Any] = dict(config.policy_kwargs)
    if config.net_arch:
        policy_kwargs.setdefault("net_arch", list(config.net_arch))
    activation = policy_kwargs.get("activation_fn")
    if isinstance(activation, str):
        policy_kwargs["activation_fn"] = _resolve_activation(activation)

    return algo_cls(
        spec.default_policy,
        env,
        seed=config.seed,
        device=config.device,
        policy_kwargs=policy_kwargs,
        verbose=verbose,
        **dict(config.algo_kwargs),
    )


def load_model(algorithm: str, model_path: str, *, device: str = "cpu", env: Any = None):
    """Load a saved Stable-Baselines3 model."""
    algo_cls = import_algo_class(algorithm)
    return algo_cls.load(model_path, env=env, device=device)
