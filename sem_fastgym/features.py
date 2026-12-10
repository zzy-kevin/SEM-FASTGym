"""Sharpness feature extraction and per-channel log-feature normalization.

Extracts the two scalar sharpness features used by the SEM-FASTGym RL agent:

1. ``steer_lmin_s2`` -- weakest-direction gradient energy (smaller eigenvalue of
   the 2x2 Sobel gradient structure tensor after Gaussian smoothing with
   ``sigma = 2.0`` pixels).
2. ``polar_total`` -- total 2-D Fourier magnitude within the mid-frequency
   annulus ``6 <= ||k|| <= 63`` after 7x7 median filtering and a 2-D Hann window.

Also provides :class:`PolarConfig`, :class:`FeatureConfig`, image validation,
and JSON-serializable :class:`ObservationNormalizer`.
"""

from __future__ import annotations

import json
import math
import numbers
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

MIN_IMAGE_SIDE = 16
LOG_FLOOR = 1e-12
_FEATURE_CONFIG_FORMAT_VERSION = 1
_NORMALIZER_FORMAT_VERSION = 1

DEFAULT_POLAR_EDGES: tuple[int, ...] = (6, 13, 29, 63)
TOTAL_MEASURES: tuple[str, ...] = ("fft", "steer_lmin_s2")


@dataclass(frozen=True)
class PolarConfig:
    """Configuration for mid-frequency Fourier and gradient-eigenvalue sharpness features."""

    band_edges: tuple[int, ...] = DEFAULT_POLAR_EDGES
    n_slices: int = 4
    use_power: bool = False
    window: bool = True
    share_normalize: bool = False
    include_total: bool = True
    median_ksize: int = 7
    log_polar: bool = False
    total_only: bool = True
    total_measure: str = "fft"
    lmin_first: bool = True

    def __post_init__(self) -> None:
        edges = tuple(self.band_edges)
        if len(edges) < 2 or any(
            isinstance(e, bool) or not isinstance(e, (int, np.integer)) or e < 1
            for e in edges
        ):
            raise ValueError(
                f"band_edges must be >= 2 integers >= 1, got {self.band_edges!r}"
            )
        if any(b <= a for a, b in zip(edges, edges[1:])):
            raise ValueError(f"band_edges must be strictly increasing, got {edges!r}")
        object.__setattr__(self, "band_edges", tuple(int(e) for e in edges))
        if isinstance(self.n_slices, bool) or not isinstance(self.n_slices, int) or self.n_slices < 1:
            raise ValueError(f"n_slices must be a positive integer, got {self.n_slices!r}")
        for name in (
            "use_power",
            "window",
            "share_normalize",
            "include_total",
            "log_polar",
            "total_only",
            "lmin_first",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool, got {getattr(self, name)!r}")
        if (
            isinstance(self.median_ksize, bool)
            or not isinstance(self.median_ksize, int)
            or self.median_ksize < 1
            or self.median_ksize % 2 == 0
        ):
            raise ValueError(
                f"median_ksize must be a positive odd integer, got {self.median_ksize!r}"
            )
        if self.log_polar and self.share_normalize:
            raise ValueError("log_polar is only valid with share_normalize=False")
        if self.total_only and not self.include_total:
            raise ValueError("total_only requires include_total")
        if self.total_measure not in TOTAL_MEASURES:
            raise ValueError(
                f"total_measure must be one of {TOTAL_MEASURES}, got {self.total_measure!r}"
            )
        if self.total_measure != "fft" and not self.total_only:
            raise ValueError("a total_measure other than 'fft' requires total_only")
        if self.lmin_first and (self.total_measure != "fft" or self.log_polar):
            raise ValueError("lmin_first requires total_measure='fft' and log_polar=False")

    @property
    def n_bands(self) -> int:
        return len(self.band_edges) - 1

    @property
    def n_regions(self) -> int:
        return self.n_slices * self.n_bands

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Deterministic channel names."""
        if self.total_only:
            if self.total_measure == "fft":
                return ("steer_lmin_s2", "polar_total") if self.lmin_first else ("polar_total",)
            return (self.total_measure,)
        names = ["steer_lmin_s2"] if self.lmin_first else []
        names += [f"polar_s{s}_b{b}" for s in range(self.n_slices) for b in range(self.n_bands)]
        if self.include_total:
            names.append("polar_total")
        return tuple(names)

    @property
    def n_features(self) -> int:
        return len(self.feature_names)

    def to_dict(self) -> dict:
        out = {
            "band_edges": list(self.band_edges),
            "n_slices": self.n_slices,
            "use_power": self.use_power,
            "window": self.window,
            "share_normalize": self.share_normalize,
            "include_total": self.include_total,
            "median_ksize": self.median_ksize,
            "log_polar": self.log_polar,
        }
        if self.total_only:
            out["total_only"] = True
        if self.total_measure != "fft":
            out["total_measure"] = self.total_measure
        if self.lmin_first:
            out["lmin_first"] = True
        return out

    @classmethod
    def from_dict(cls, data: dict) -> "PolarConfig":
        if not isinstance(data, dict):
            raise ValueError("polar config must be a JSON object")
        known = {
            "band_edges",
            "n_slices",
            "use_power",
            "window",
            "share_normalize",
            "include_total",
            "median_ksize",
            "log_polar",
            "total_only",
            "total_measure",
            "lmin_first",
        }
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"polar config has unknown keys: {unknown}")
        kwargs = dict(data)
        if "band_edges" in kwargs:
            kwargs["band_edges"] = tuple(kwargs["band_edges"])
        # Preserve explicit False defaults when omitted from older dicts
        kwargs.setdefault("total_only", False)
        kwargs.setdefault("lmin_first", False)
        return cls(**kwargs)


DEFAULT_POLAR_CONFIG = PolarConfig()


def _parse_polar_names(names: "tuple[str, ...]") -> "PolarConfig | None":
    """Return a minimal PolarConfig whose layout matches ``names``, else None."""
    if not names or not all(isinstance(n, str) for n in names):
        return None
    if names[0] == "steer_lmin_s2" and len(names) > 1:
        rest = _parse_polar_names(tuple(names[1:]))
        if rest is None or rest.total_measure != "fft":
            return None
        return PolarConfig(
            band_edges=rest.band_edges,
            n_slices=rest.n_slices,
            include_total=rest.include_total,
            total_only=rest.total_only,
            lmin_first=True,
        )
    if tuple(names) == ("polar_total",):
        return PolarConfig(total_only=True, lmin_first=False)
    if len(names) == 1 and names[0] in TOTAL_MEASURES and names[0] != "fft":
        return PolarConfig(total_only=True, total_measure=names[0], lmin_first=False)
    include_total = names[-1] == "polar_total"
    region_names = names[:-1] if include_total else names
    if not region_names:
        return None
    matches = [re.fullmatch(r"polar_s(\d+)_b(\d+)", n) for n in region_names]
    if any(m is None for m in matches):
        return None
    valid_matches = [m for m in matches if m is not None]
    n_slices = max(int(m.group(1)) for m in valid_matches) + 1
    n_bands = max(int(m.group(2)) for m in valid_matches) + 1
    edges = (
        DEFAULT_POLAR_EDGES
        if len(DEFAULT_POLAR_EDGES) - 1 == n_bands
        else tuple(range(6, 6 + n_bands + 1))
    )
    try:
        probe = PolarConfig(
            band_edges=edges,
            n_slices=n_slices,
            include_total=include_total,
            total_only=False,
            lmin_first=False,
        )
    except ValueError:
        return None
    return probe if probe.feature_names == tuple(names) else None


_POLAR_LABEL_CACHE: dict[tuple, np.ndarray] = {}
_HANN_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _polar_region_labels(shape: tuple[int, int], polar: PolarConfig) -> np.ndarray:
    """Label image mapping each pixel to its (slice, band) region id, -1 outside."""
    key = (shape[0], shape[1], polar.band_edges, polar.n_slices)
    cached = _POLAR_LABEL_CACHE.get(key)
    if cached is not None:
        return cached
    h, w = shape
    cy, cx = h // 2, w // 2
    Y, X = np.ogrid[:h, :w]
    dy = (Y - cy).astype(np.float64)
    dx = (X - cx).astype(np.float64)
    r = np.sqrt(dx * dx + dy * dy)
    theta = np.mod(np.arctan2(dy, dx), np.pi)
    width = np.pi / polar.n_slices
    slice_idx = (np.floor((theta + width / 2) / width).astype(np.int64)) % polar.n_slices
    edges = np.asarray(polar.band_edges, dtype=np.float64)
    band_idx = np.clip(np.searchsorted(edges, r, side="right") - 1, 0, polar.n_bands - 1)
    valid = (r >= edges[0]) & (r <= edges[-1])
    labels = np.where(valid, slice_idx * polar.n_bands + band_idx, -1).astype(np.int64)
    _POLAR_LABEL_CACHE[key] = labels
    return labels


def _hann2d(shape: tuple[int, int]) -> np.ndarray:
    win = _HANN_CACHE.get(shape)
    if win is None:
        win = np.outer(np.hanning(shape[0]), np.hanning(shape[1]))
        _HANN_CACHE[shape] = win
    return win


def steer_lmin(img: np.ndarray, sigma: float = 2.0) -> float:
    """Weakest-direction gradient energy: smaller eigenvalue of E[grad I grad I^T]."""
    src = img.astype(np.float32)
    if sigma > 0:
        src = cv2.GaussianBlur(src, (0, 0), sigma)
    gx = cv2.Sobel(src, cv2.CV_32F, 1, 0, ksize=3).astype(np.float64)
    gy = cv2.Sobel(src, cv2.CV_32F, 0, 1, ksize=3).astype(np.float64)
    a, b, c = (gx * gx).mean(), (gx * gy).mean(), (gy * gy).mean()
    return float(np.linalg.eigvalsh(np.array([[a, b], [b, c]]))[0])


def fft_polar_features(img: np.ndarray, *, polar: PolarConfig) -> np.ndarray:
    """Compute the sharpness feature vector specified by ``polar`` from a grayscale uint8 image."""
    img_u8 = img if img.dtype == np.uint8 else img.astype(np.uint8)
    if polar.total_only and polar.total_measure == "steer_lmin_s2":
        return np.array([steer_lmin(img_u8, 2.0)], dtype=np.float64)
    if polar.lmin_first:
        fft = fft_polar_features(img_u8, polar=replace(polar, lmin_first=False))
        return np.concatenate([[steer_lmin(img_u8, 2.0)], fft]).astype(np.float64)
    if polar.median_ksize > 1:
        img_u8 = cv2.medianBlur(img_u8, polar.median_ksize)
    img_f = img_u8.astype(np.float32)
    if polar.window:
        img_f = img_f * _hann2d(img_f.shape)
    mag = np.abs(np.fft.fftshift(np.fft.fft2(img_f)))
    if polar.use_power:
        mag = mag ** 2
    labels = _polar_region_labels(mag.shape, polar)
    flat_labels = labels.ravel()
    valid = flat_labels >= 0
    sums = np.bincount(
        flat_labels[valid], weights=mag.ravel()[valid], minlength=polar.n_regions
    )[: polar.n_regions]
    annulus_total = float(sums.sum())
    if polar.share_normalize:
        regions = sums / max(annulus_total, LOG_FLOOR)
        total = annulus_total / max(float(mag.sum()), LOG_FLOOR)
    else:
        regions = sums
        total = annulus_total
    if polar.total_only:
        vec = np.array([total])
    else:
        vec = np.append(regions, total) if polar.include_total else regions
    if polar.log_polar:
        vec = np.log(np.maximum(vec, LOG_FLOOR))
    return vec.astype(np.float64)


@dataclass(frozen=True)
class FeatureConfig:
    """Validated, immutable preprocessing configuration for micrograph feature extraction."""

    polar: PolarConfig = DEFAULT_POLAR_CONFIG
    min_image_side: int = MIN_IMAGE_SIDE
    expected_image_shape: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.polar, PolarConfig):
            raise ValueError(f"polar must be a PolarConfig, got {self.polar!r}")
        if (
            isinstance(self.min_image_side, bool)
            or not isinstance(self.min_image_side, int)
            or self.min_image_side < 1
        ):
            raise ValueError(f"min_image_side must be a positive int, got {self.min_image_side!r}")
        if self.expected_image_shape is not None:
            shape = tuple(self.expected_image_shape)
            if len(shape) != 2 or any(
                isinstance(s, bool) or not isinstance(s, int) or s < 1 for s in shape
            ):
                raise ValueError(
                    f"expected_image_shape must be two positive ints, got {shape!r}"
                )
            object.__setattr__(self, "expected_image_shape", shape)

    @property
    def required_min_side(self) -> int:
        return max(self.min_image_side, 2 * self.polar.band_edges[-1])

    @property
    def active_feature_names(self) -> tuple[str, ...]:
        return self.polar.feature_names

    @property
    def n_features(self) -> int:
        return self.polar.n_features

    def save(self, path: "Path | str") -> None:
        shape = self.expected_image_shape
        data = {
            "format_version": _FEATURE_CONFIG_FORMAT_VERSION,
            "feature_names": list(self.active_feature_names),
            "min_image_side": self.min_image_side,
            "expected_image_shape": list(shape) if shape is not None else None,
            "polar": self.polar.to_dict(),
        }
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: "Path | str") -> "FeatureConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("feature config file must contain a JSON object")
        if data.get("format_version") != _FEATURE_CONFIG_FORMAT_VERSION:
            raise ValueError(
                f"unsupported feature config format_version {data.get('format_version')!r}; "
                f"expected {_FEATURE_CONFIG_FORMAT_VERSION}"
            )
        polar = PolarConfig.from_dict(data["polar"])
        if tuple(data.get("feature_names", ())) != polar.feature_names:
            raise ValueError("saved feature_names do not match polar configuration")
        shape = data.get("expected_image_shape")
        return cls(
            polar=polar,
            min_image_side=data.get("min_image_side", MIN_IMAGE_SIDE),
            expected_image_shape=tuple(shape) if shape is not None else None,
        )


DEFAULT_FEATURE_CONFIG = FeatureConfig()


def validate_image_for_features(
    image: np.ndarray, config: FeatureConfig = DEFAULT_FEATURE_CONFIG
) -> None:
    """Validate that ``image`` matches ``config`` before computing FFT/gradient features."""
    if not isinstance(image, np.ndarray):
        raise TypeError(f"image must be a numpy.ndarray, got {type(image).__name__}")
    if not np.issubdtype(image.dtype, np.number):
        raise TypeError(f"image dtype must be numeric, got {image.dtype}")
    if image.ndim != 2:
        raise ValueError(f"image must be 2-D grayscale, got shape {image.shape}")
    if np.issubdtype(image.dtype, np.floating) and not np.all(np.isfinite(image)):
        raise ValueError("image contains NaN or infinite values")
    h, w = image.shape
    if config.expected_image_shape is not None and (h, w) != config.expected_image_shape:
        raise ValueError(
            f"image shape {(h, w)} does not match expected_image_shape "
            f"{config.expected_image_shape}"
        )
    if min(h, w) < config.required_min_side:
        raise ValueError(
            f"image side {min(h, w)} is too small for FFT outer radius "
            f"{config.polar.band_edges[-1]} (need >= {config.required_min_side})"
        )


def to_grayscale_uint8(
    image: np.ndarray, *, config: FeatureConfig = DEFAULT_FEATURE_CONFIG
) -> np.ndarray:
    """Validate a 2-D grayscale image and return a uint8 copy."""
    if not isinstance(image, np.ndarray):
        raise TypeError(f"image must be a numpy.ndarray, got {type(image).__name__}")
    if image.size == 0:
        raise ValueError("image is empty (size 0)")
    if not np.issubdtype(image.dtype, np.number):
        raise TypeError(f"image dtype must be numeric, got {image.dtype}")
    if image.ndim != 2:
        raise ValueError(f"image must be a 2-D grayscale array, got shape {image.shape}")
    if np.issubdtype(image.dtype, np.floating) and not np.all(np.isfinite(image)):
        raise ValueError("image contains NaN or infinite values")
    h, w = image.shape
    if h < config.min_image_side or w < config.min_image_side:
        raise ValueError(
            f"image is too small ({h}x{w}); each side must be >= {config.min_image_side} px"
        )
    if image.dtype == np.uint8:
        return image.copy()
    if image.dtype == np.uint16:
        return (image // 256).astype(np.uint8)
    img_f = image.astype(np.float64)
    lo, hi = float(img_f.min()), float(img_f.max())
    if hi - lo < 1e-12:
        return np.zeros_like(img_f, dtype=np.uint8)
    return ((img_f - lo) / (hi - lo) * 255.0).astype(np.uint8)


def extract_observation(
    image: np.ndarray,
    *,
    config: FeatureConfig = DEFAULT_FEATURE_CONFIG,
    validate: bool = True,
) -> np.ndarray:
    """Extract the sharpness feature vector from a single 2-D grayscale micrograph."""
    if validate:
        validate_image_for_features(image, config)
    gray = to_grayscale_uint8(image, config=config)
    observation = fft_polar_features(gray, polar=config.polar)
    if not np.all(np.isfinite(observation)):
        raise ValueError(f"observation contains non-finite values: {observation}")
    return observation


class ObservationNormalizer:
    """Per-channel z-score normalizer serialized to JSON."""

    def __init__(
        self,
        mean: np.ndarray,
        std: np.ndarray,
        eps: float = 1e-8,
        feature_names: "Sequence[str] | None" = None,
    ) -> None:
        self.mean = np.array(mean, dtype=np.float64, copy=True)
        self.std = np.array(std, dtype=np.float64, copy=True)
        if isinstance(eps, bool) or not isinstance(eps, numbers.Real):
            raise ValueError(f"eps must be a real number, got {eps!r}")
        self.eps = float(eps)
        if self.mean.ndim != 1 or self.std.shape != self.mean.shape:
            raise ValueError(
                f"mean and std must be matching 1-D arrays, got {self.mean.shape} and {self.std.shape}"
            )
        if feature_names is None:
            if self.mean.shape[0] != DEFAULT_POLAR_CONFIG.n_features:
                raise ValueError(
                    f"feature_names is required for a {self.mean.shape[0]}-channel normalizer"
                )
            names = DEFAULT_POLAR_CONFIG.feature_names
        else:
            names = tuple(feature_names)
            if len(names) != self.mean.shape[0]:
                raise ValueError(
                    f"feature_names has {len(names)} names but mean/std have {self.mean.shape[0]}"
                )
            if _parse_polar_names(names) is None:
                raise ValueError(f"unrecognized feature_names layout: {names!r}")
        self.feature_names = names
        if not np.all(np.isfinite(self.mean)) or not np.all(np.isfinite(self.std)):
            raise ValueError("mean and std must be finite")
        if np.any(self.std < 0):
            raise ValueError("std must be nonnegative")
        if not math.isfinite(self.eps) or self.eps <= 0:
            raise ValueError(f"eps must be finite and strictly positive, got {self.eps!r}")

    @property
    def n_features(self) -> int:
        return int(self.mean.shape[0])

    @classmethod
    def fit(
        cls,
        observations: np.ndarray,
        eps: float = 1e-8,
        feature_names: "Sequence[str] | None" = None,
    ) -> "ObservationNormalizer":
        obs = np.asarray(observations, dtype=np.float64)
        if obs.ndim != 2 or len(obs) == 0:
            raise ValueError(f"observations must be non-empty 2-D (N, C), got {obs.shape}")
        if not np.all(np.isfinite(obs)):
            raise ValueError("observations contain non-finite values")
        return cls(obs.mean(axis=0), obs.std(axis=0), eps, feature_names)

    def transform(self, observation: np.ndarray) -> np.ndarray:
        obs = np.asarray(observation, dtype=np.float64)
        n = self.n_features
        if obs.ndim not in (1, 2) or obs.shape[-1] != n:
            raise ValueError(f"observation must have shape ({n},) or (N, {n}), got {obs.shape}")
        if not np.all(np.isfinite(obs)):
            raise ValueError("observation contains non-finite values")
        return ((obs - self.mean) / (self.std + self.eps)).astype(np.float32)

    def save(self, path: "Path | str") -> None:
        data = {
            "format_version": _NORMALIZER_FORMAT_VERSION,
            "feature_names": list(self.feature_names),
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "eps": self.eps,
        }
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: "Path | str") -> "ObservationNormalizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format_version") != _NORMALIZER_FORMAT_VERSION:
            raise ValueError(
                f"unsupported normalizer format_version {data.get('format_version')!r}; "
                f"expected {_NORMALIZER_FORMAT_VERSION}"
            )
        return cls(data["mean"], data["std"], data["eps"], tuple(data.get("feature_names", ())))
