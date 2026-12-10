"""Gaussian MTF beam-model synthesis for open-world boundary margins.

Fits MAPFoSt's Gaussian modulation transfer function (Binding, Mikula & Denk 2013,
Microsc. Microanal. 19:38, eq. 4) to each recorded focus-stigmation volume using
Whittle maximum likelihood over Moisan (2011) periodic-component periodograms:

    |MTF(f)|^2 = exp(-4 pi^2 f' M^2 f),    M = [[a + b, c], [c, a - b]],
    a = s_z z,    (b, c) = s_a R(phi) diag(1, h) (x, y).

For setpoints outside the recorded cubic lattice (up to the open-world margin),
:class:`GridSynth` blurs the nearest boundary micrograph by the incremental beam
covariance ``M(p)^2 - M(q)^2`` (projected to PSD) and restores the attenuated
white-noise power so detector noise remains constant.
"""

from __future__ import annotations

import json
import re
import threading
import zlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

FIT_VERSION = 10

_NAME = re.compile(r"img_Z(-?\d+)_X(-?\d+)_Y(-?\d+)\.png$")
_CHUNK = 64


def _load_u8(path: Path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"could not decode {path}")
    return img


class GridImages:
    """Lazy index of one volume's images addressed by centered integer lattice offset."""

    def __init__(self, root: Path, grid_id: str, cache_size: int = 256):
        self.grid_id = grid_id
        self.dir = Path(root) / grid_id
        vals: tuple[set, set, set] = (set(), set(), set())
        files = {}
        for f in self.dir.glob("img_Z*_X*_Y*.png"):
            m = _NAME.search(f.name)
            if m:
                zxy = tuple(int(v) for v in m.groups())
                files[zxy] = f
                for axis, v in enumerate(zxy):
                    vals[axis].add(v)
        if not files:
            raise FileNotFoundError(f"no volume images in {self.dir}")
        self.values = [sorted(v) for v in vals]
        self.center = [v.index(0) for v in self.values]
        self.size = [len(v) for v in self.values]
        self.half = [(n - 1) // 2 for n in self.size]
        self._files = {
            tuple(self.values[a].index(zxy[a]) - self.center[a] for a in range(3)): f
            for zxy, f in files.items()
        }
        self._cache: dict[tuple, np.ndarray] = {}
        self._cache_size = cache_size
        self._lock = threading.Lock()

    def offsets(self) -> list[tuple[int, int, int]]:
        return sorted(self._files)

    def inside(self, d) -> bool:
        return tuple(d) in self._files

    def clamp(self, d) -> tuple[int, int, int]:
        return tuple(int(np.clip(d[a], -self.half[a], self.half[a])) for a in range(3))

    def on_outer_layer(self, d) -> list[int]:
        return [a for a in range(3) if abs(d[a]) == self.half[a]]

    def raw_value(self, axis: int, step: int) -> float:
        """Raw setpoint offset for a step index, extrapolated with the volume spacing."""
        v = self.values[axis]
        return step * (v[-1] - v[0]) / (len(v) - 1)

    def image(self, d) -> np.ndarray:
        d = tuple(int(x) for x in d)
        with self._lock:
            img = self._cache.get(d)
        if img is None:
            img = _load_u8(self._files[d])
            with self._lock:
                if len(self._cache) >= self._cache_size:
                    self._cache.pop(next(iter(self._cache)))
                self._cache[d] = img
        return img


def _periodic(img: np.ndarray) -> np.ndarray:
    """Periodic component of Moisan's periodic-plus-smooth decomposition."""
    u = img.astype(np.float64)
    h, w = u.shape
    v = np.zeros_like(u)
    v[0, :] += u[-1, :] - u[0, :]
    v[-1, :] += u[0, :] - u[-1, :]
    v[:, 0] += u[:, -1] - u[:, 0]
    v[:, -1] += u[:, 0] - u[:, -1]
    denom = (
        2 * np.cos(2 * np.pi * np.arange(h) / h)[:, None]
        + 2 * np.cos(2 * np.pi * np.arange(w) / w)[None, :]
        - 4
    )
    denom[0, 0] = 1.0
    s = np.fft.fft2(v) / denom
    s[0, 0] = 0.0
    return u - np.fft.ifft2(s).real


def _freqs(shape):
    """Spatial frequencies (cycles/pixel) in rfft2 layout."""
    return np.fft.rfftfreq(shape[1])[None, :], np.fft.fftfreq(shape[0])[:, None]


def _basis(shape) -> np.ndarray:
    fx, fy = _freqs(shape)
    fx, fy = np.broadcast_arrays(fx, fy)
    return 4 * np.pi ** 2 * np.stack([fx ** 2 + fy ** 2, fx ** 2 - fy ** 2, 2 * fx * fy])


def _rot(phi):
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[c, -s], [s, c]])


def _abc(theta: np.ndarray, h: int, d: np.ndarray) -> np.ndarray:
    s_z, s_a, phi = theta
    v = np.stack([d[:, 1], h * d[:, 2]])
    bc = s_a * (_rot(phi) @ v)
    return np.column_stack([s_z * d[:, 0], bc[0], bc[1]])


def _abc_jac(theta: np.ndarray, h: int, d: np.ndarray) -> np.ndarray:
    s_z, s_a, phi = theta
    J = np.zeros((len(d), 3, 3))
    J[:, 0, 0] = d[:, 0]
    v = np.stack([d[:, 1], h * d[:, 2]])
    dR = np.array([[-np.sin(phi), -np.cos(phi)], [np.cos(phi), -np.sin(phi)]])
    J[:, 1:, 1] = (_rot(phi) @ v).T
    J[:, 1:, 2] = (s_a * (dR @ v)).T
    return J


def _alpha(abc: np.ndarray) -> np.ndarray:
    a, b, c = abc.T
    return np.column_stack([a * a + b * b + c * c, 2 * a * b, 2 * a * c])


def _alpha_jac(abc: np.ndarray) -> np.ndarray:
    a, b, c = abc.T
    z = np.zeros_like(a)
    return np.stack(
        [
            np.stack([2 * a, 2 * b, 2 * c], -1),
            np.stack([2 * b, 2 * a, z], -1),
            np.stack([2 * c, z, 2 * a], -1),
        ],
        1,
    )


def _beam_cov(theta, h, d) -> np.ndarray:
    a, b, c = _abc(np.asarray(theta, float), h, np.asarray([d], float))[0]
    m = np.array([[a + b, c], [c, a - b]])
    return m @ m


def _spectrum(img: np.ndarray) -> np.ndarray:
    return np.abs(np.fft.rfft2(_periodic(img))) ** 2


class _Whittle:
    """Whittle likelihood of the micrographs given the reference optimum periodogram."""

    def __init__(self, spectra: np.ndarray, ref: np.ndarray, basis: np.ndarray, offsets: np.ndarray):
        self.P = spectra
        self.R = ref
        self.B = basis
        self.d = offsets

    def __call__(self, x: np.ndarray, h: int) -> tuple[float, np.ndarray]:
        theta, n_level = x[:3], float(np.exp(x[3]))
        S = np.maximum(self.R - n_level, 0).astype(np.float32)
        dS = -(self.R > n_level).astype(np.float32)
        abc = _abc(theta, h, self.d)
        alpha = _alpha(abc).astype(np.float32)
        nll, g_n, g_alpha = 0.0, 0.0, np.zeros((len(self.P), 3))
        for i in range(0, len(self.P), _CHUNK):
            sl = slice(i, i + _CHUNK)
            T = np.exp(-(alpha[sl] @ self.B))
            mu = S * T + n_level
            P = self.P[sl]
            nll += float(np.log(mu).sum(dtype=np.float64) + (P / mu).sum(dtype=np.float64))
            r = (1.0 - P / mu) / mu
            g_alpha[sl] = -((r * S * T) @ self.B.T)
            g_n += float((r * (1.0 + dS * T)).sum(dtype=np.float64))
        g_abc = np.einsum("nj,njk->nk", g_alpha, _alpha_jac(abc))
        g = np.append(np.einsum("nk,nkt->t", g_abc, _abc_jac(theta, h, self.d)), g_n * n_level)
        return nll / self.P.size, g / self.P.size


@dataclass
class GridFit:
    theta: np.ndarray
    h: int
    noise: float
    nll: float
    nll_no_blur: float
    n_images: int
    exclude_outer: bool

    def add_cov(self, p, q) -> np.ndarray:
        """Extra beam spread to go from real image ``q`` to setpoint ``p``, clipped to PSD."""
        s = _beam_cov(self.theta, self.h, p) - _beam_cov(self.theta, self.h, q)
        w, v = np.linalg.eigh(s)
        return (v * np.clip(w, 0.0, None)) @ v.T

    def to_npz(self, path: Path) -> None:
        np.savez_compressed(
            path,
            version=FIT_VERSION,
            theta=self.theta,
            h=self.h,
            noise=self.noise,
            nll=self.nll,
            nll_no_blur=self.nll_no_blur,
            n_images=self.n_images,
            exclude_outer=self.exclude_outer,
        )

    @classmethod
    def from_npz(cls, path: Path) -> "GridFit | None":
        with np.load(path) as z:
            if "version" not in z or int(z["version"]) != FIT_VERSION:
                return None
            return cls(
                theta=np.array(z["theta"]),
                h=int(z["h"]),
                noise=float(z["noise"]),
                nll=float(z["nll"]),
                nll_no_blur=float(z["nll_no_blur"]),
                n_images=int(z["n_images"]),
                exclude_outer=bool(z["exclude_outer"]),
            )


def fit_grid(images: GridImages, exclude_outer: bool = False, progress=None) -> GridFit:
    """Maximum-likelihood fit of the beam-calibration parameters and noise floor."""
    from scipy.optimize import minimize

    pts = [
        d
        for d in images.offsets()
        if d != (0, 0, 0) and not (exclude_outer and images.on_outer_layer(d))
    ]
    ref = _spectrum(images.image((0, 0, 0)))
    keep = np.ones(ref.shape, bool)
    keep[0, 0] = False
    spectra = np.empty((len(pts), int(keep.sum())), np.float32)
    for i, d in enumerate(pts):
        spectra[i] = _spectrum(images.image(d))[keep]
        if progress and i % 50 == 0:
            progress(f"spectra {i}/{len(pts)}")
    shape = images.image((0, 0, 0)).shape
    model = _Whittle(
        spectra, ref[keep], _basis(shape)[:, keep].astype(np.float32), np.array(pts, float)
    )

    fx, fy = _freqs(shape)
    fine = (np.hypot(fx, fy) > 0.4)[keep]
    log_n0 = float(np.log(np.median(spectra[:, fine]) / np.log(2)))

    starts = []
    for h in (1, -1):
        for phi in np.radians(np.arange(0, 360, 30)):
            x0 = np.array([2.0, 2.0, phi, log_n0])
            starts.append((model(x0, h)[0], h, x0))
            if progress:
                progress(f"start grid {len(starts)}/24")
    _, h, x0 = min(starts, key=lambda s: s[0])

    it = [0]

    def f(x):
        it[0] += 1
        if progress and it[0] % 5 == 0:
            progress(f"refine: likelihood evaluation {it[0]}")
        return model(x, h)

    sol = minimize(f, x0, jac=True, method="L-BFGS-B", options={"maxiter": 200})
    nll_no_blur = model(np.array([0.0, 0.0, 0.0, sol.x[3]]), h)[0]
    theta = sol.x[:3].copy()
    theta[2] = np.mod(theta[2], 2 * np.pi)
    if progress:
        progress("fit done")
    return GridFit(
        theta=theta,
        h=h,
        noise=float(np.exp(sol.x[3])),
        nll=float(sol.fun),
        nll_no_blur=float(nll_no_blur),
        n_images=len(pts),
        exclude_outer=exclude_outer,
    )


def _seed(*parts) -> int:
    return zlib.crc32("|".join(str(p) for p in parts).encode())


def _transfer2(cov: np.ndarray, shape) -> np.ndarray:
    fx, fy = _freqs(shape)
    return np.exp(
        -4 * np.pi ** 2 * (cov[0, 0] * fx ** 2 + cov[1, 1] * fy ** 2 + 2 * cov[0, 1] * fx * fy)
    )


def _gauss_blur(img: np.ndarray, cov: np.ndarray) -> np.ndarray:
    sd = float(np.sqrt(max(np.linalg.eigvalsh(cov).max(), 0.0)))
    if sd < 1e-3:
        return img.copy()
    pad = int(min(max(img.shape), np.ceil(4 * sd)))
    x = np.pad(img, pad, mode="symmetric")
    out = np.fft.irfft2(np.fft.rfft2(x) * np.sqrt(_transfer2(cov, x.shape)), s=x.shape)
    return out[pad:pad + img.shape[0], pad:pad + img.shape[1]]


def _colored_noise(power, shape, rng: np.random.Generator) -> np.ndarray:
    w = rng.standard_normal(shape)
    n = shape[0] * shape[1]
    return np.fft.irfft2(np.fft.rfft2(w) * np.sqrt(np.clip(power, 0, None) / n), s=shape)


class GridSynth:
    """Frames at any setpoint of one volume: real inside the lattice, synthetic in the margin."""

    def __init__(self, images: GridImages, fit: GridFit, fit_inner: GridFit | None = None):
        self.images = images
        self.fit = fit
        self.fit_inner = fit_inner

    def detector_sd(self) -> float:
        shape = self.images.image((0, 0, 0)).shape
        return float(np.sqrt(self.fit.noise / (shape[0] * shape[1])))

    def _synth(self, fit: GridFit, p, q, draw: int):
        src = self.images.image(q).astype(np.float64)
        rng = np.random.default_rng(_seed(self.images.grid_id, p, q, draw, fit.exclude_outer))
        cov = fit.add_cov(p, q)
        mu = src.mean()
        out = _gauss_blur(src - mu, cov) + mu
        out += _colored_noise(fit.noise * (1 - _transfer2(cov, src.shape)), src.shape, rng)
        info = {
            "source": list(q),
            "steps_outside": int(sum(abs(a - b) for a, b in zip(p, q))),
            "added_blur_sd_px": [
                float(np.sqrt(max(e, 0))) for e in np.linalg.eigvalsh(cov)[::-1]
            ],
        }
        return np.clip(np.rint(out), 0, 255).astype(np.uint8), info

    def frame(self, p, draw: int = 0):
        """Return ``(frame, info)`` at lattice offset ``p``."""
        p = tuple(int(v) for v in p)
        if self.images.inside(p):
            return self.images.image(p), {"source": list(p), "steps_outside": 0, "real": True}
        img, info = self._synth(self.fit, p, self.images.clamp(p), draw)
        info["real"] = False
        return img, info

    def heldout_frame(self, p, draw: int = 0):
        """Rebuild a real outer-layer point from one layer in using the inner-only fit."""
        p = tuple(int(v) for v in p)
        outer = self.images.on_outer_layer(p)
        if not outer or self.fit_inner is None or not self.images.inside(p):
            return None
        img, info = self._synth(self.fit_inner, p, inner_neighbour(self.images, p), draw)
        info["real"] = False
        return img, info


def inner_neighbour(images: GridImages, p) -> tuple[int, int, int]:
    """Step one index toward the center along every axis on the outer layer."""
    outer = images.on_outer_layer(p)
    return tuple(int(v - np.sign(v)) if a in outer else int(v) for a, v in enumerate(p))


_BUNDLED_FITS_PATH = Path(__file__).resolve().parent / "data" / "oob_beam_fits_v1.json"
_BUNDLED_FITS_CACHE: dict[str, dict] | None = None


def load_bundled_fit(grid_id: str, expected_n_images: int | None = None) -> GridFit | None:
    """Load pre-fitted Gaussian MTF parameters bundled for SEM-FASTGym V1.0 volumes."""
    global _BUNDLED_FITS_CACHE
    if _BUNDLED_FITS_CACHE is None:
        if _BUNDLED_FITS_PATH.is_file():
            payload = json.loads(_BUNDLED_FITS_PATH.read_text(encoding="utf-8"))
            if int(payload.get("fit_version", -1)) == FIT_VERSION:
                _BUNDLED_FITS_CACHE = dict(payload.get("fits", {}))
            else:
                _BUNDLED_FITS_CACHE = {}
        else:
            _BUNDLED_FITS_CACHE = {}
    entry = _BUNDLED_FITS_CACHE.get(grid_id)
    if entry is None:
        return None
    if expected_n_images is not None and int(entry["n_images"]) != int(expected_n_images):
        return None
    return GridFit(
        theta=np.asarray(entry["theta"], dtype=np.float64),
        h=int(entry["h"]),
        noise=float(entry["noise"]),
        nll=float(entry["nll"]),
        nll_no_blur=float(entry["nll_no_blur"]),
        n_images=int(entry["n_images"]),
        exclude_outer=bool(entry["exclude_outer"]),
    )


def load_fit(images: GridImages, cache_dir: Path, exclude_outer: bool, progress=None) -> GridFit:
    """Load or fit-and-cache the beam model for one volume."""
    if not exclude_outer:
        bundled = load_bundled_fit(images.grid_id, expected_n_images=len(images._files) - 1)
        if bundled is not None:
            return bundled
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{images.grid_id}__{'inner' if exclude_outer else 'full'}.npz"
    fit = GridFit.from_npz(path) if path.is_file() else None
    if fit is None:
        fit = fit_grid(images, exclude_outer=exclude_outer, progress=progress)
        fit.to_npz(path)
    return fit


def fit_summary(fit: GridFit | None) -> dict | None:
    if fit is None:
        return None
    s_z, s_a, phi = fit.theta
    return {
        "defocus_scale_px_per_step": round(float(s_z), 4),
        "astig_scale_px_per_step": round(float(s_a), 4),
        "stig_rotation_deg": round(float(np.degrees(phi)), 1),
        "stig_y_sign": fit.h,
        "noise_power_per_bin": round(fit.noise, 2),
        "nll_per_bin": round(fit.nll, 5),
        "nll_no_blur": round(fit.nll_no_blur, 5),
        "n_images": fit.n_images,
    }


def describe(images: GridImages) -> dict:
    return {
        "grid_id": images.grid_id,
        "half": images.half,
        "values": images.values,
        "size": images.size,
    }


if __name__ == "__main__":
    import sys

    imgs = GridImages(Path(sys.argv[1]), sys.argv[2])
    cache = Path("outputs/oob_fit_cache")
    out = {
        k: fit_summary(load_fit(imgs, cache, inner, progress=print))
        for k, inner in (("full", False), ("inner", True))
    }
    print(json.dumps(out, indent=1))
