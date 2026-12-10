"""Offline raw-image SEM digital twin (``SEMSimulator``) with open-world beam physics.

Provides a microscope-like simulator over SEM-FASTGym volumes so any autofocus /
autostigmation algorithm (classical search, Bayesian optimization, CNNs, VLMs,
RL policies, or live controllers using :class:`~scripts.afas_rl_v2.SEMInterface`)
can be developed and benchmarked offline on real micrographs.

Coordinates exposed during an episode are strictly **episode-relative** (starting
at ``(0, 0, 0)``) so the ground-truth expert optimum is never leaked. Setpoints
up to ``open_world_margin`` (default ``2``) lattice steps beyond any face of the
recorded volume are synthesized on the fly via the fitted Gaussian MTF beam model;
stepping farther out ends the episode immediately as ``"left_area"``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sem_fastgym.dataset import list_grid_ids, load_volume_manifest
from sem_fastgym.oob_synth import GridFit, GridImages, GridSynth, fit_grid, load_bundled_fit, load_fit

SUCCESS = "success"
WRONG_STOP = "wrong_stop"
TRUNCATED = "truncated"
LEFT_AREA = "left_area"

_DEFAULT_DAC_STEPS = (40.0, 60.0, 60.0)
_DEFAULT_MAG = 25000.0
_NEUTRAL_FOCUS_DAC = 30000.0


@dataclass(frozen=True)
class EpisodeResult:
    """Final evaluation summary returned when a simulator episode terminates."""

    volume_id: str
    outcome: str
    success: bool
    steps: int
    initial_distance: int
    final_distance: int
    start_offset: tuple[int, int, int]
    final_offset: tuple[int, int, int]
    max_steps: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EpisodeDone(Exception):
    """Raised by :meth:`SEMSimulator.acquire` (or post-termination calls) when an episode ends."""

    def __init__(self, result: EpisodeResult) -> None:
        super().__init__(
            f"Episode ended with outcome={result.outcome!r} after {result.steps} steps "
            f"(final_distance={result.final_distance})"
        )
        self.result = result


class SEMSimulator:
    """Offline SEM focus-and-stigmation digital twin returning raw ``uint8`` micrographs.

    Example::

        from sem_fastgym import SEMSimulator

        sim = SEMSimulator("data/sem_fastgym_v1", volume_id="vol_01")
        img = sim.reset()
        img, done, info = sim.step(dz=+1, dx=0, dy=0)
        result = sim.stop()
    """

    def __init__(
        self,
        dataset_root: "Path | str",
        *,
        volume_ids: Iterable[str] | None = None,
        volume_id: str | None = None,
        max_steps: int = 50,
        open_world_margin: int | None = 2,
        oob_fit_cache: "Path | str | None" = None,
        seed: int | None = None,
    ) -> None:
        root = Path(dataset_root)
        if not root.is_dir():
            raise FileNotFoundError(f"dataset_root does not exist: {root}")
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError(f"max_steps must be an int >= 1, got {max_steps!r}")
        if open_world_margin is not None:
            if (
                isinstance(open_world_margin, bool)
                or not isinstance(open_world_margin, int)
                or open_world_margin < 0
            ):
                raise ValueError(
                    f"open_world_margin must be an int >= 0 or None, got {open_world_margin!r}"
                )

        manifest = load_volume_manifest(root)
        if manifest and all((root / vid).is_dir() for vid in manifest):
            available = sorted(manifest.keys())
        else:
            available = list_grid_ids(root)
        if not available:
            raise ValueError(f"no SEM volumes found under {root}")

        if volume_id is not None and volume_ids is not None:
            raise ValueError("pass either volume_id or volume_ids, not both")
        if volume_id is not None:
            selected = [volume_id]
        elif volume_ids is not None:
            if isinstance(volume_ids, str):
                raise ValueError("volume_ids must be an iterable of volume ids, not a string")
            selected = list(dict.fromkeys(volume_ids))
        else:
            selected = available

        if not selected:
            raise ValueError("volume_ids must contain at least one volume")
        missing = sorted(set(selected) - set(available))
        if missing:
            raise ValueError(f"unknown volume id(s) under {root}: {missing}")

        self.dataset_root = root
        self.volume_ids: list[str] = selected
        self.max_steps = int(max_steps)
        self.open_world_margin = open_world_margin
        self._oob_fit_cache = Path(oob_fit_cache) if oob_fit_cache is not None else None
        self._manifest = manifest
        self._rng = np.random.default_rng(seed)

        self._images_cache: dict[str, GridImages] = {}
        self._synth_cache: dict[str, GridSynth] = {}

        # Active episode state
        self._volume_id: str | None = None
        self._grid_images: GridImages | None = None
        self._synth: GridSynth | None = None
        self._start_offset: tuple[int, int, int] = (0, 0, 0)
        self._pos_offset: tuple[int, int, int] = (0, 0, 0)
        self._image: np.ndarray | None = None
        self._steps: int = 0
        self._done: bool = False
        self._outcome: str | None = None
        self._result: EpisodeResult | None = None
        self._invalid_action: bool = False

        # DAC state for SEMInterface compatibility (anchored at neutral baseline: zero leakage)
        self._dac_steps: tuple[float, float, float] = _DEFAULT_DAC_STEPS
        self._mag: float = _DEFAULT_MAG
        self._fine_focus_dac: float = 0.0

    # ------------------------------------------------------------------ #
    # Volume loading & image shape introspection
    # ------------------------------------------------------------------ #

    def _get_grid_images(self, vid: str) -> GridImages:
        gi = self._images_cache.get(vid)
        if gi is None:
            gi = GridImages(self.dataset_root, vid)
            self._images_cache[vid] = gi
        return gi

    def _get_synth(self, vid: str) -> GridSynth:
        synth = self._synth_cache.get(vid)
        if synth is not None:
            return synth
        gi = self._get_grid_images(vid)
        fit: GridFit | None = load_bundled_fit(vid, expected_n_images=len(gi._files) - 1)
        if fit is None:
            if self._oob_fit_cache is not None:
                fit = load_fit(gi, self._oob_fit_cache, exclude_outer=False)
            else:
                fit = fit_grid(gi, exclude_outer=False)
        synth = GridSynth(gi, fit)
        self._synth_cache[vid] = synth
        return synth

    @property
    def image_shape(self) -> tuple[int, int]:
        """``(height, width)`` of micrographs in the first configured volume."""
        gi = self._get_grid_images(self.volume_ids[0])
        h, w = gi.image((0, 0, 0)).shape
        return (int(h), int(w))

    def start_offsets(self, volume_id: str) -> list[tuple[int, int, int]]:
        """All centered integer lattice coordinates ``(iz, ix, iy)`` recorded in ``volume_id``."""
        return self._get_grid_images(volume_id).offsets()

    def _dac_params(self, vid: str) -> tuple[tuple[float, float, float], float]:
        entry = self._manifest.get(vid) or {}
        dz = float(entry.get("step_dz_dac") or entry.get("step_z_dac") or _DEFAULT_DAC_STEPS[0])
        dx = float(entry.get("step_dsx_dac") or entry.get("step_x_dac") or _DEFAULT_DAC_STEPS[1])
        dy = float(entry.get("step_dsy_dac") or entry.get("step_y_dac") or _DEFAULT_DAC_STEPS[2])
        mag = float(entry.get("magnification_x") or _DEFAULT_MAG)
        return (dz, dx, dy), mag

    # ------------------------------------------------------------------ #
    # Read-only episode state (safe: zero ground-truth optimum leakage)
    # ------------------------------------------------------------------ #

    @property
    def volume_id(self) -> str | None:
        return self._volume_id

    @property
    def rel_pos(self) -> tuple[int, int, int]:
        """Episode-relative lattice position ``(rz, rx, ry)`` starting at ``(0, 0, 0)``."""
        return (
            self._pos_offset[0] - self._start_offset[0],
            self._pos_offset[1] - self._start_offset[1],
            self._pos_offset[2] - self._start_offset[2],
        )

    @property
    def steps(self) -> int:
        """Total micrograph acquisitions taken so far (start frame = 1)."""
        return self._steps

    @property
    def steps_remaining(self) -> int:
        """Remaining move acquisitions before ``max_steps`` is exhausted."""
        return max(0, self.max_steps - self._steps)

    @property
    def done(self) -> bool:
        return self._done

    @property
    def outcome(self) -> str | None:
        return self._outcome

    @property
    def result(self) -> EpisodeResult | None:
        return self._result

    @property
    def image(self) -> np.ndarray:
        if self._image is None:
            raise RuntimeError("call reset() before reading sim.image")
        return self._image.copy()

    def _distance(self, offset: tuple[int, int, int]) -> int:
        return int(abs(offset[0]) + abs(offset[1]) + abs(offset[2]))

    def _inside_recorded(self, offset: tuple[int, int, int]) -> bool:
        assert self._grid_images is not None
        return self._grid_images.inside(offset)

    def _inside_open_area(self, offset: tuple[int, int, int]) -> bool:
        assert self._grid_images is not None
        if self.open_world_margin is None:
            return True
        m = self.open_world_margin
        return all(abs(offset[a]) <= self._grid_images.half[a] + m for a in range(3))

    def _finalize(self, outcome: str) -> EpisodeResult:
        assert self._volume_id is not None
        res = EpisodeResult(
            volume_id=self._volume_id,
            outcome=outcome,
            success=(outcome == SUCCESS),
            steps=self._steps,
            initial_distance=self._distance(self._start_offset),
            final_distance=self._distance(self._pos_offset),
            start_offset=self._start_offset,
            final_offset=self._pos_offset,
            max_steps=self.max_steps,
        )
        self._done = True
        self._outcome = outcome
        self._result = res
        return res

    def _safe_info(self) -> dict[str, Any]:
        in_rec = self._inside_recorded(self._pos_offset)
        info: dict[str, Any] = {
            "volume_id": self._volume_id,
            "rel_pos": self.rel_pos,
            "steps": self._steps,
            "in_bounds": in_rec,
            "out_of_bounds": not in_rec,
            "invalid_action": self._invalid_action,
            "done": self._done,
            "left_area": self._outcome == LEFT_AREA,
            "truncated": self._outcome == TRUNCATED,
            "outcome": self._outcome,
        }
        if self._result is not None:
            info["success"] = self._result.success
            info["initial_distance"] = self._result.initial_distance
            info["final_distance"] = self._result.final_distance
        return info

    def _oracle_distance(self) -> int:
        """Internal ground-truth Manhattan distance to optimum (used by SEMFastGym reward)."""
        return self._distance(self._pos_offset)

    # ------------------------------------------------------------------ #
    # Core digital-twin control API
    # ------------------------------------------------------------------ #

    def reset(
        self,
        *,
        volume_id: str | None = None,
        start: tuple[int, int, int] | None = None,
        seed: int | None = None,
    ) -> np.ndarray:
        """Start a new episode and return the initial ``(H, W)`` ``uint8`` micrograph."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        if volume_id is None:
            idx = int(self._rng.integers(len(self.volume_ids)))
            vid = self.volume_ids[idx]
        else:
            if volume_id not in self.volume_ids:
                raise ValueError(f"volume_id {volume_id!r} not in configured volumes {self.volume_ids}")
            vid = volume_id

        gi = self._get_grid_images(vid)
        offsets = gi.offsets()
        if start is None:
            start_off = offsets[int(self._rng.integers(len(offsets)))]
        else:
            start_off = (int(start[0]), int(start[1]), int(start[2]))
            if not gi.inside(start_off):
                raise ValueError(
                    f"start offset {start_off!r} is outside recorded lattice for {vid!r} "
                    f"(half-extents={gi.half})"
                )

        self._volume_id = vid
        self._grid_images = gi
        self._synth = None
        self._start_offset = start_off
        self._pos_offset = start_off
        self._image = gi.image(start_off)
        self._steps = 1
        self._done = False
        self._outcome = None
        self._result = None
        self._invalid_action = False
        self._dac_steps, self._mag = self._dac_params(vid)
        self._fine_focus_dac = 0.0
        return self._image.copy()

    def _render_at(self, offset: tuple[int, int, int]) -> np.ndarray:
        assert self._grid_images is not None and self._volume_id is not None
        if self._grid_images.inside(offset):
            return self._grid_images.image(offset)
        if self._synth is None:
            self._synth = self._get_synth(self._volume_id)
        img, _ = self._synth.frame(offset)
        return img

    def step(
        self, dz: int = 0, dx: int = 0, dy: int = 0
    ) -> tuple[np.ndarray, bool, dict[str, Any]]:
        """Apply a relative integer lattice move ``(dz, dx, dy)`` and acquire a new micrograph.

        Returns ``(image, done, info)``.
        """
        if self._grid_images is None or self._image is None:
            raise RuntimeError("call reset() before step()")
        if self._done:
            assert self._result is not None
            raise EpisodeDone(self._result)

        if self._steps >= self.max_steps:
            self._finalize(TRUNCATED)
            return self._image.copy(), True, self._safe_info()

        move = (int(dz), int(dx), int(dy))
        target = (
            self._pos_offset[0] + move[0],
            self._pos_offset[1] + move[1],
            self._pos_offset[2] + move[2],
        )

        self._invalid_action = False
        if self.open_world_margin is None:
            clamped = self._grid_images.clamp(target)
            self._invalid_action = clamped != target
            self._pos_offset = clamped
            self._image = self._render_at(clamped)
            self._steps += 1
            return self._image.copy(), self._done, self._safe_info()

        # Open-world mode: stepping beyond open_world_margin ends immediately as left_area
        if not self._inside_open_area(target):
            self._pos_offset = target
            self._steps += 1
            self._finalize(LEFT_AREA)
            return self._image.copy(), True, self._safe_info()

        self._pos_offset = target
        self._image = self._render_at(target)
        self._steps += 1
        return self._image.copy(), self._done, self._safe_info()

    def move_to(
        self, rz: int, rx: int, ry: int
    ) -> tuple[np.ndarray, bool, dict[str, Any]]:
        """Jump to episode-relative lattice coordinates ``(rz, rx, ry)`` and acquire a micrograph."""
        cur = self.rel_pos
        return self.step(int(rz) - cur[0], int(rx) - cur[1], int(ry) - cur[2])

    def acquire(self, rz: int, rx: int, ry: int) -> np.ndarray:
        """Optimizer-friendly acquisition at episode-relative ``(rz, rx, ry)``.

        Raises :class:`EpisodeDone` immediately if the request leaves the open-world
        boundary or exhausts ``max_steps``.
        """
        img, done, _ = self.move_to(rz, rx, ry)
        if done:
            assert self._result is not None
            raise EpisodeDone(self._result)
        return img

    def stop(self) -> EpisodeResult:
        """Declare convergence at the current setpoint and return :class:`EpisodeResult`."""
        if self._grid_images is None:
            raise RuntimeError("call reset() before stop()")
        if self._done and self._result is not None:
            return self._result
        outcome = SUCCESS if self._pos_offset == (0, 0, 0) else WRONG_STOP
        return self._finalize(outcome)

    # ------------------------------------------------------------------ #
    # SEMInterface compatibility (lets scripts/afas_rl_v2.py drive sim directly)
    # ------------------------------------------------------------------ #

    def get_focus(self) -> tuple[float, float]:
        """Return episode-relative ``(coarse_focus_dac, fine_focus_dac)``."""
        rz = self.rel_pos[0]
        return (_NEUTRAL_FOCUS_DAC + rz * self._dac_steps[0], self._fine_focus_dac)

    def set_focus_safe(self, coarse_dac: float, fine_dac: float) -> None:
        """Move focus by rounding the requested DAC change to integer lattice steps."""
        self._fine_focus_dac = float(fine_dac)
        if self._done:
            return
        cur_z, _ = self.get_focus()
        dz = int(round((float(coarse_dac) - cur_z) / self._dac_steps[0]))
        if dz != 0:
            self.step(dz=dz)

    def get_stigmation(self) -> tuple[float, float]:
        """Return episode-relative ``(stig_x_dac, stig_y_dac)``."""
        _, rx, ry = self.rel_pos
        return (rx * self._dac_steps[1], ry * self._dac_steps[2])

    def set_stigmation(self, stig_x_dac: float, stig_y_dac: float) -> None:
        """Move stigmators by rounding the requested DAC change to integer lattice steps."""
        if self._done:
            return
        cur_sx, cur_sy = self.get_stigmation()
        dx = int(round((float(stig_x_dac) - cur_sx) / self._dac_steps[1]))
        dy = int(round((float(stig_y_dac) - cur_sy) / self._dac_steps[2]))
        if dx != 0 or dy != 0:
            self.step(dx=dx, dy=dy)

    def get_mag(self) -> float:
        """Return nominal magnification of the active volume (from ``volumes.csv``)."""
        return self._mag

    def grab_image(self, _roi_coords=None) -> np.ndarray:
        """Capture callback compatible with ``scripts/afas_rl_v2.py::run_rl_pipeline``."""
        return self.image
