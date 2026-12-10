"""Hardware-agnostic ONNX runtime controller for the SEM-FASTGym RL policy.

Drives focus and stigmation with the exported 47-D ``plain47`` ``[64, 64, 32]``
PPO policy using only ``numpy``, ``opencv-python``, and ``onnxruntime`` (no
PyTorch, Gymnasium, or Stable-Baselines3 required at inference time).

To connect a microscope controller or an offline simulator (the bundled ONNX
policy was trained on the SEM-FASTGym V1.0 dataset collected on a Hitachi
SU7000 SEM), pass an object implementing :class:`SEMInterface` and an image
acquisition callback ``grab_image_fn(roi_coords) -> np.ndarray`` to
:func:`run_rl_pipeline`.

Run offline self-check without microscope hardware::

    python scripts/afas_rl_v2.py --self-check
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Callable, Protocol

import cv2
import numpy as np
import onnxruntime as ort

_HERE = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_BUNDLE = os.path.abspath(
    os.path.join(_HERE, "..", "pretrained", "plain47_64_64_32")
)


# =============================================================================
# ABSTRACT MICROSCOPE INTERFACE
# =============================================================================

class SEMInterface(Protocol):
    """Minimal hardware protocol expected by :func:`run_rl_pipeline`."""

    def get_focus(self) -> tuple[float, float]:
        """Return ``(coarse_focus_dac, fine_focus_dac)``."""
        ...

    def set_focus_safe(self, coarse_dac: float, fine_dac: float) -> None:
        """Command objective lens coarse/fine DAC values safely."""
        ...

    def get_stigmation(self) -> tuple[float, float]:
        """Return ``(stig_x_dac, stig_y_dac)``."""
        ...

    def set_stigmation(self, stig_x_dac: float, stig_y_dac: float) -> None:
        """Command stigmator X and Y DAC values."""
        ...

    def get_mag(self) -> float:
        """Return current magnification (e.g., ``20000.0`` for 20,000x)."""
        ...


# =============================================================================
# CONFIGURATION
# =============================================================================

focus_DAC_scaling_factor = 1.0
stig_DAC_scaling_factor = 1.0

CONFIG = {
    # Step size in instrument DAC units per 1 lattice step (coarse action = 2x).
    # None uses the magnification power-law fit calibrated for Hitachi SU7000
    # (13 kV, WD = 7 mm); set explicit floats for other instruments/beam settings.
    "Z_STEP_DAC": None,
    "STIG_STEP_DAC": None,
    "STEP_DAC_MIN": 8.0,
    "STEP_DAC_MAX": 120.0,
    # Episode limits
    "MAX_STEPS_TO_TAKE": 50,
    "MAX_TIME_SEC": 120.0,
    # Actuator safety rails
    "STIG_MAX_DAC": 2000.0,
    "FOCUS_MIN_DAC": 0.0,
    "FOCUS_MAX_DAC": 65535.0,
    # Coil settle delay model (set SETTLE_T_MIN=0, SETTLE_ALPHA=0 for offline mocks)
    "SETTLE_T_MIN": 0.15,
    "SETTLE_ALPHA": 0.005,
    "SETTLE_MAX": 2.0,
    # Default ONNX deployment bundle
    "BUNDLE_DIR": _DEFAULT_BUNDLE,
    "VERBOSE": True,
}


# =============================================================================
# OBSERVATION PIPELINE (mirrors sem_fastgym.features & PlainTrajectoryWrapper)
# =============================================================================

_HANN_CACHE: dict[tuple[int, int], np.ndarray] = {}
_LABEL_CACHE: dict[tuple, np.ndarray] = {}
_LOG_FLOOR = 1e-12


def _hann2d(shape: tuple[int, int]) -> np.ndarray:
    win = _HANN_CACHE.get(shape)
    if win is None:
        win = np.outer(np.hanning(shape[0]), np.hanning(shape[1]))
        _HANN_CACHE[shape] = win
    return win


def _polar_region_labels(shape: tuple[int, int], band_edges, n_slices: int) -> np.ndarray:
    key = (shape[0], shape[1], tuple(band_edges), n_slices)
    cached = _LABEL_CACHE.get(key)
    if cached is not None:
        return cached
    h, w = shape
    cy, cx = h // 2, w // 2
    Y, X = np.ogrid[:h, :w]
    dy = (Y - cy).astype(np.float64)
    dx = (X - cx).astype(np.float64)
    r = np.sqrt(dx * dx + dy * dy)
    theta = np.mod(np.arctan2(dy, dx), np.pi)
    width = np.pi / n_slices
    slice_idx = (np.floor((theta + width / 2) / width).astype(np.int64)) % n_slices
    edges = np.asarray(band_edges, dtype=np.float64)
    n_bands = len(edges) - 1
    band_idx = np.clip(np.searchsorted(edges, r, side="right") - 1, 0, n_bands - 1)
    valid = (r >= edges[0]) & (r <= edges[-1])
    labels = np.where(valid, slice_idx * n_bands + band_idx, -1).astype(np.int64)
    _LABEL_CACHE[key] = labels
    return labels


def steer_lmin_s2(img_u8: np.ndarray, sigma: float = 2.0) -> float:
    """Weakest-direction gradient energy: smaller eigenvalue of E[grad I grad I^T]."""
    src = img_u8.astype(np.float32)
    if sigma > 0:
        src = cv2.GaussianBlur(src, (0, 0), sigma)
    gx = cv2.Sobel(src, cv2.CV_32F, 1, 0, ksize=3).astype(np.float64)
    gy = cv2.Sobel(src, cv2.CV_32F, 0, 1, ksize=3).astype(np.float64)
    a, b, c = (gx * gx).mean(), (gx * gy).mean(), (gy * gy).mean()
    return float(np.linalg.eigvalsh(np.array([[a, b], [b, c]]))[0])


def fft_polar_features(img_u8: np.ndarray, polar: dict) -> np.ndarray:
    """Compute the bundle's sharpness feature vector (mirrors sem_fastgym.features)."""
    img_u8 = img_u8 if img_u8.dtype == np.uint8 else img_u8.astype(np.uint8)
    total_only = bool(polar.get("total_only", False))
    total_measure = polar.get("total_measure", "fft")
    if total_only and total_measure == "steer_lmin_s2":
        return np.array([steer_lmin_s2(img_u8, 2.0)], dtype=np.float64)
    if polar.get("lmin_first", False):
        fft = fft_polar_features(img_u8, {**polar, "lmin_first": False})
        return np.concatenate([[steer_lmin_s2(img_u8, 2.0)], fft]).astype(np.float64)

    if polar["median_ksize"] > 1:
        img_u8 = cv2.medianBlur(img_u8, polar["median_ksize"])
    img_f = img_u8.astype(np.float32)
    if polar["window"]:
        img_f = img_f * _hann2d(img_f.shape)
    mag = np.abs(np.fft.fftshift(np.fft.fft2(img_f)))
    if polar["use_power"]:
        mag = mag ** 2

    labels = _polar_region_labels(mag.shape, polar["band_edges"], polar["n_slices"])
    flat = labels.ravel()
    valid = flat >= 0
    n_bands = len(polar["band_edges"]) - 1
    n_regions = polar["n_slices"] * n_bands
    sums = np.bincount(flat[valid], weights=mag.ravel()[valid], minlength=n_regions)[:n_regions]
    annulus_total = float(sums.sum())

    if polar["share_normalize"]:
        regions = sums / max(annulus_total, _LOG_FLOOR)
        total = annulus_total / max(float(mag.sum()), _LOG_FLOOR)
    else:
        regions = sums
        total = annulus_total

    if total_only:
        vec = np.array([total])
    else:
        vec = np.append(regions, total) if polar["include_total"] else regions
    if polar.get("log_polar", False):
        vec = np.log(np.maximum(vec, _LOG_FLOOR))
    return vec.astype(np.float64)


def prepare_roi(img: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    """Convert and center-crop a micrograph ROI to the bundle's exact training size."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    target_h, target_w = target_hw
    h, w = img.shape[:2]
    if h < target_h or w < target_w:
        scale = max(target_h / float(h), target_w / float(w))
        new_w, new_h = int(np.ceil(w * scale)), int(np.ceil(h * scale))
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        h, w = img.shape[:2]
    top = (h - target_h) // 2
    left = (w - target_w) // 2
    crop = img[top:top + target_h, left:left + target_w]
    if crop.dtype == np.uint16:
        crop = (crop // 256).astype(np.uint8)
    elif crop.dtype != np.uint8:
        crop = np.clip(np.rint(crop), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(crop)


class ObservationBuilder:
    """Stateful builder mirroring ``PlainTrajectoryWrapper`` (47-D for plain47)."""

    _DIRS = ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))
    _AXIS_IDX = {"Z": 0, "X": 1, "Y": 2}

    def __init__(self, meta: dict):
        layout = meta.get("observation_layout") or {}
        plain_history = int(layout.get("plain_history", 0))
        if plain_history <= 0:
            raise ValueError("afas_rl_v2 requires a plain-trajectory bundle (plain_history > 0)")
        raw_n = int(meta["n_features"])
        channels_cfg = layout.get("plain_channels")
        self._channels = (
            np.arange(raw_n, dtype=int)
            if channels_cfg is None
            else np.asarray(channels_cfg, dtype=int).reshape(-1)
        )
        self._n = int(self._channels.size)
        mean = np.asarray(meta["normalizer"]["mean"], dtype=np.float64).reshape(-1)
        std = (
            np.asarray(meta["normalizer"]["std"], dtype=np.float64).reshape(-1)
            + float(meta["normalizer"]["eps"])
        )
        if mean.shape != (raw_n,) or std.shape != (raw_n,) or not (std > 0).all():
            raise ValueError(f"normalizer mean/std must have {raw_n} entries with std > 0")
        self._mean = mean[self._channels]
        self._std = std[self._channels]

        self._L = 0 if layout.get("plain_no_history", False) else plain_history
        self._relative = bool(layout.get("plain_relative", True))
        self._trend = bool(layout.get("plain_trend", False))
        self._ratio = bool(layout.get("plain_ratio", True))
        self._filled = not bool(layout.get("plain_no_filled", True))
        self._neighbours = not bool(layout.get("plain_no_neighbours", False))
        self._current = not bool(layout.get("plain_no_current", False))
        self._zscore = not bool(layout.get("plain_no_zscore", False))
        self.stop_action = int(meta["stop_action"])
        self.moves = {int(k): (v[0], int(v[1])) for k, v in meta["moves"].items()}

        self._z = self._n if self._current else 0
        self._cur_width = self._z + self._n * (3 if self._trend else 1 if self._ratio else 0)
        self._nb_width = len(self._DIRS) * (1 + self._n) if self._neighbours else 0
        self._flag = 1 if self._filled else 0
        self._slot = self._flag + self._n + 3
        self.dim = self._cur_width + self._nb_width + self._L * self._slot
        if self.dim != int(meta["observation_dim"]):
            raise ValueError(
                f"computed observation_dim {self.dim} != bundle metadata {meta['observation_dim']}"
            )
        self.reset()

    def reset(self) -> None:
        self._u = (0, 0, 0)
        self._best = None
        self._seen: dict[tuple[int, int, int], np.ndarray] = {}
        self._past: list[tuple[tuple[int, int, int], np.ndarray]] = []

    def _shown(self, log_f: np.ndarray, log_f_now: np.ndarray) -> np.ndarray:
        if self._relative:
            return log_f - log_f_now
        return (log_f - self._mean) / self._std if self._zscore else log_f

    def build(self, features, last_action=None, step_delta=None) -> np.ndarray:
        if step_delta is not None:
            self._u = (
                self._u[0] + int(step_delta[0]),
                self._u[1] + int(step_delta[1]),
                self._u[2] + int(step_delta[2]),
            )
        elif last_action is not None and int(last_action) != self.stop_action:
            axis, change = self.moves[int(last_action)]
            k = self._AXIS_IDX[axis]
            self._u = tuple(c + change if i == k else c for i, c in enumerate(self._u))

        raw = np.asarray(features, dtype=np.float64).reshape(-1)
        if not (np.isfinite(raw).all() and (raw > 0.0).all()):
            raise RuntimeError(
                f"non-positive or non-finite sharpness features {raw.tolist()} (blank ROI?)"
            )
        log_f = np.log(raw)[self._channels]
        u, n = self._u, self._n
        out = np.zeros(self.dim, dtype=np.float32)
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
                    off = self._cur_width + k * (1 + n)
                    out[off] = 1.0
                    out[off + 1:off + 1 + n] = self._shown(nb, log_f)
        base = self._cur_width + self._nb_width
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


# =============================================================================
# ONNX POLICY
# =============================================================================

class RLPolicy:
    """Exported ONNX actor mapping a 47-D observation vector to a deterministic action."""

    def __init__(self, bundle_dir: str | os.PathLike | None = None):
        bundle = os.path.abspath(bundle_dir or CONFIG["BUNDLE_DIR"])
        meta_path = os.path.join(bundle, "deploy_meta.json")
        onnx_path = os.path.join(bundle, "policy.onnx")
        for path in (meta_path, onnx_path):
            if not os.path.isfile(path):
                raise FileNotFoundError(f"deployment bundle incomplete: missing {path}")
        with open(meta_path, "r", encoding="utf-8") as fh:
            self.meta = json.load(fh)
        self.bundle_dir = bundle
        self.session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.obs_dim = int(self.meta["observation_dim"])
        self.stop_action = int(self.meta["stop_action"])
        self.action_names = {int(k): v for k, v in self.meta["actions"].items()}
        self.moves = {int(k): (v[0], int(v[1])) for k, v in self.meta["moves"].items()}
        shape = self.meta.get("expected_image_shape")
        self.image_hw = tuple(shape) if shape else None
        self.polar = dict(self.meta["polar"])
        self.polar["band_edges"] = tuple(self.polar["band_edges"])

    def features(self, img_u8: np.ndarray) -> np.ndarray:
        return fft_polar_features(img_u8, self.polar)

    def act(self, observation: np.ndarray) -> int:
        if observation.shape[-1] != self.obs_dim:
            raise ValueError(
                f"observation is {observation.shape[-1]}-D, policy expects {self.obs_dim}"
            )
        logits = self.session.run(
            None, {self.input_name: observation.reshape(1, -1).astype(np.float32)}
        )[0]
        return int(np.argmax(logits[0]))


# =============================================================================
# STEP SCALING & CLOSED-LOOP PIPELINE
# =============================================================================

_FOCUS_POW_A = 183.40371332855995
_FOCUS_POW_B = 0.6584962500721168
_STIG_POW_A = 156.13890309516043
_STIG_POW_B = 0.5584962500721166


def resolve_step_dac(mag: float | None) -> tuple[float, float]:
    """Return ``(z_step_dac, stig_step_dac)`` for magnification ``mag``."""
    m_val = float(mag) if mag is not None and float(mag) > 0 else 25000.0
    m_kx = m_val / 1000.0
    lo, hi = float(CONFIG["STEP_DAC_MIN"]), float(CONFIG["STEP_DAC_MAX"])
    f_scale, s_scale = float(focus_DAC_scaling_factor), float(stig_DAC_scaling_factor)

    if CONFIG["Z_STEP_DAC"] is not None:
        z_dac = float(CONFIG["Z_STEP_DAC"]) * f_scale
    else:
        z_dac = float(np.clip(_FOCUS_POW_A * (m_kx ** (-_FOCUS_POW_B)), lo, hi)) * f_scale

    if CONFIG["STIG_STEP_DAC"] is not None:
        s_dac = float(CONFIG["STIG_STEP_DAC"]) * s_scale
    else:
        s_dac = float(np.clip(_STIG_POW_A * (m_kx ** (-_STIG_POW_B)), lo, hi)) * s_scale

    return max(z_dac, 1.0), max(s_dac, 1.0)


def dynamic_settle(delta_dac: float, mag: float = 25000.0) -> None:
    """Pause for objective/stigmator coils to settle after a DAC move."""
    delta = abs(float(delta_dac))
    if delta == 0 or (CONFIG["SETTLE_T_MIN"] <= 0 and CONFIG["SETTLE_ALPHA"] <= 0):
        return
    mag_scalar = max(1.0, mag / 25000.0)
    delay = CONFIG["SETTLE_T_MIN"] + (delta * CONFIG["SETTLE_ALPHA"] * mag_scalar)
    if delay > 0:
        time.sleep(min(delay, CONFIG["SETTLE_MAX"]))


def run_rl_pipeline(
    sem: SEMInterface,
    roi_coords=None,
    *,
    grab_image_fn: Callable[[object], np.ndarray],
    bundle_dir: str | os.PathLike | None = None,
    mag: float | None = None,
    policy: RLPolicy | None = None,
    stats: dict | None = None,
) -> tuple[float, float, float]:
    """Run closed-loop focus and stigmation tuning via ``sem`` and ``grab_image_fn``.

    Returns the final ``(z_dac, stig_x_dac, stig_y_dac)`` left on the instrument.
    """
    if policy is None:
        policy = RLPolicy(bundle_dir or CONFIG["BUNDLE_DIR"])
    builder = ObservationBuilder(policy.meta)
    verbose = CONFIG["VERBOSE"]

    cur_z, cur_f = sem.get_focus()
    cur_sx, cur_sy = sem.get_stigmation()
    if mag is None:
        try:
            mag = float(sem.get_mag())
        except Exception:
            mag = 25000.0

    start_state = (cur_z, cur_sx, cur_sy)
    z_dac, s_dac = resolve_step_dac(mag)
    if verbose:
        print(
            f"[SEM-FASTGym RL] start Z={cur_z:.1f} StigX={cur_sx:.1f} StigY={cur_sy:.1f} "
            f"| mag={mag:g} step=({z_dac:.1f}, {s_dac:.1f}) DAC/idx"
        )

    t_start = time.time()
    last_action = None
    step_delta = None
    stop_reason = "max_steps"
    steps_taken = 0

    for step in range(CONFIG["MAX_STEPS_TO_TAKE"] + 1):
        if time.time() - t_start >= CONFIG["MAX_TIME_SEC"]:
            stop_reason = "timeout"
            break

        raw = grab_image_fn(roi_coords)
        img = prepare_roi(raw, policy.image_hw) if policy.image_hw else raw
        features = policy.features(img)
        obs = builder.build(features, last_action=last_action, step_delta=step_delta)
        action = policy.act(obs)

        if action == policy.stop_action:
            stop_reason = "agent_stop"
            if verbose:
                print(f"  [{step:02d}] STOP after {steps_taken} moves")
            break
        if step == CONFIG["MAX_STEPS_TO_TAKE"]:
            stop_reason = "max_steps"
            break

        axis, delta = policy.moves[action]
        if axis == "Z":
            prev = cur_z
            target = float(
                np.clip(cur_z + delta * z_dac, CONFIG["FOCUS_MIN_DAC"], CONFIG["FOCUS_MAX_DAC"])
            )
            sem.set_focus_safe(target, cur_f)
            dynamic_settle(abs(target - cur_z), mag=mag)
            cur_z = target
            step_delta = (int(round((target - prev) / z_dac)), 0, 0)
        elif axis == "X":
            prev = cur_sx
            target = float(
                np.clip(cur_sx + delta * s_dac, -CONFIG["STIG_MAX_DAC"], CONFIG["STIG_MAX_DAC"])
            )
            sem.set_stigmation(target, cur_sy)
            dynamic_settle(abs(target - cur_sx), mag=mag)
            cur_sx = target
            step_delta = (0, int(round((target - prev) / s_dac)), 0)
        else:
            prev = cur_sy
            target = float(
                np.clip(cur_sy + delta * s_dac, -CONFIG["STIG_MAX_DAC"], CONFIG["STIG_MAX_DAC"])
            )
            sem.set_stigmation(cur_sx, target)
            dynamic_settle(abs(target - cur_sy), mag=mag)
            cur_sy = target
            step_delta = (0, 0, int(round((target - prev) / s_dac)))

        steps_taken += 1
        last_action = action
        if verbose:
            print(
                f"  [{step:02d}] {policy.action_names[action]:<18s} "
                f"Z={cur_z:8.1f} StigX={cur_sx:7.1f} StigY={cur_sy:7.1f}"
            )

    elapsed = time.time() - t_start
    if stats is not None:
        stats.update(
            {
                "stop_reason": stop_reason,
                "moves": steps_taken,
                "elapsed_sec": round(elapsed, 2),
                "mag": mag,
                "z_step_dac": round(z_dac, 2),
                "stig_step_dac": round(s_dac, 2),
                "start_z": start_state[0],
                "start_sx": start_state[1],
                "start_sy": start_state[2],
                "final_z": cur_z,
                "final_sx": cur_sx,
                "final_sy": cur_sy,
            }
        )
    return cur_z, cur_sx, cur_sy


def self_check(bundle_dir: str | os.PathLike | None = None) -> int:
    """Verify bundle loading, 47-D observation construction, and ONNX inference offline."""
    policy = RLPolicy(bundle_dir or CONFIG["BUNDLE_DIR"])
    builder = ObservationBuilder(policy.meta)
    h, w = policy.image_hw or (388, 388)

    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:h, :w]
    sharp = (
        128.0
        + 45.0 * np.sin(0.22 * xx) * np.cos(0.19 * yy)
        + 25.0 * np.sin(0.41 * xx + 0.37 * yy)
        + rng.normal(0.0, 6.0, size=(h, w))
    )
    sharp_u8 = np.clip(sharp, 0, 255).astype(np.uint8)
    frames = [
        cv2.GaussianBlur(sharp_u8, (15, 15), 4.0),
        cv2.GaussianBlur(sharp_u8, (15, 5), sigmaX=3.5, sigmaY=0.8),
        cv2.GaussianBlur(sharp_u8, (9, 9), 2.0),
        sharp_u8,
        cv2.GaussianBlur(sharp_u8, (5, 5), 1.0),
        sharp_u8,
    ]
    scripted_actions = [None, 3, 2, 7, 6, 11]
    actions_out = []
    for raw, act_prev in zip(frames, scripted_actions):
        roi = prepare_roi(raw, (h, w))
        feats = policy.features(roi)
        obs = builder.build(feats, last_action=act_prev)
        assert obs.shape == (policy.obs_dim,), (obs.shape, policy.obs_dim)
        assert np.all(np.isfinite(obs))
        act = policy.act(obs)
        assert act in policy.action_names
        actions_out.append(policy.action_names[act])

    print(f"Bundle   : {policy.bundle_dir}")
    print(f"Features : {policy.meta.get('feature_names')} (obs_dim={policy.obs_dim})")
    print(f"Actions  : {actions_out}")
    print("SELF-CHECK OK")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Hardware-agnostic SEM-FASTGym ONNX RL autofocus/autostigmation controller"
    )
    parser.add_argument("--bundle", type=str, default=None, help="ONNX deployment bundle directory")
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="verify ONNX inference and 47-D observation pipeline offline without microscope hardware",
    )
    args = parser.parse_args(argv)
    if args.self_check:
        return self_check(bundle_dir=args.bundle)
    parser.print_help()
    print(
        "\nImport `run_rl_pipeline` and pass your microscope's `SEMInterface` adapter and "
        "`grab_image_fn`, or run with `--self-check` to verify the pretrained ONNX bundle."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
