"""Classical, spectral, Bayesian, and supervised baseline policies on SEM-FASTGym.

Every non-learned baseline implements ``fn(ep, params, rng) -> final setpoint``
using only the start frame and micrographs it explicitly requests through
:class:`~baselines.episode.Episode` (never reading volume shape or optimum
coordinates). Hyperparameters are selected on each fold's training volumes only.
"""

from __future__ import annotations

import warnings
from itertools import product

import numpy as np
from scipy.optimize import minimize

from .episode import OutOfFrames  # noqa: F401

MEASURES = ("variance", "normvar", "tenengrad", "laplacian", "brenner", "polar_total")
AXES = (0, 1, 2)


def _v(ep, measure: str, pos) -> float:
    return float(ep.value("measure__" + measure, pos))


def _offset(pos, axis: int, delta) -> tuple:
    out = list(pos)
    out[axis] += delta
    return tuple(out)


# --------------------------------------------------------------------------- #
# Reference floors
# --------------------------------------------------------------------------- #

def stop_at_start(ep, p, rng):
    """Declare the starting setpoint optimal without moving."""
    return ep.pos


def random_sampling(ep, p, rng):
    """Sample ``k`` random setpoints within +/- ``w`` of the start and select the sharpest."""
    m, w = p["measure"], p["w"]
    start = ep.pos
    best, best_v = start, _v(ep, m, start)
    offsets = [d for d in product(range(-w, w + 1), repeat=3) if any(d)]
    for i in rng.permutation(len(offsets))[: p["k"]]:
        pos = tuple(s + d for s, d in zip(start, offsets[i]))
        val = _v(ep, m, pos)
        if val > best_v:
            best, best_v = pos, val
    return best


# --------------------------------------------------------------------------- #
# Classical local & line searches
# --------------------------------------------------------------------------- #

def hill_climb(ep, p, rng):
    """Greedy steepest ascent over the 6 axis neighbours, coarse to fine."""
    m = p["measure"]
    pos = ep.pos
    cur = _v(ep, m, pos)
    for step in p["steps"]:
        while True:
            best, best_v = pos, cur
            for axis in AXES:
                for sign in (-1, 1):
                    nb = _offset(pos, axis, sign * step)
                    val = _v(ep, m, nb)
                    if val > best_v:
                        best, best_v = nb, val
            if best == pos:
                break
            pos, cur = ep.move(best), best_v
    return pos


def _parabola_vertex(xs, ys):
    a, b, _ = np.polyfit(np.asarray(xs, float), np.asarray(ys, float), 2)
    if a >= -1e-12:
        return None
    return -b / (2.0 * a)


def quadratic_line_search(ep, p, rng):
    """Cycle Z/X/Y: probe offsets along each axis and jump to the fitted parabola vertex."""
    m = p["measure"]
    pos = list(ep.pos)
    visited = {tuple(pos)}
    for _ in range(12):
        moved = False
        for axis in AXES:
            here = pos[axis]
            xs = [here + d for d in (0,) + tuple(p["offsets"])]
            ys = [_v(ep, m, _offset(pos, axis, x - here)) for x in xs]
            target = _parabola_vertex(xs, ys)
            if target is None or not min(xs) <= target <= max(xs):
                target = xs[int(np.argmax(ys))]
            nxt = int(round(target))
            if nxt != here:
                pos[axis] = nxt
                moved = True
            ep.move(pos)
        if not moved or tuple(pos) in visited:
            break
        visited.add(tuple(pos))
    return tuple(pos)


def coordinate_sweep(ep, p, rng):
    """Fixed-step per-axis sweep (Batten 2000) using 3x3 median-filtered variance."""
    pos = list(ep.pos)
    for _ in range(p["passes"]):
        for axis in (0, 1, 2):
            here = pos[axis]
            xs = list(range(here - p["w"], here + p["w"] + 1))
            vals = [_v(ep, "variance_med3", _offset(pos, axis, x - here)) for x in xs]
            pos[axis] = xs[int(np.argmax(vals))]
            ep.move(pos)
    return tuple(pos)


def nelder_mead(ep, p, rng):
    """Nelder-Mead simplex over (Z, X, Y) maximizing normalized variance (Rudnaya et al. 2011)."""
    x0 = np.asarray(ep.pos, float)
    scale = abs(_v(ep, "normvar", ep.pos)) or 1.0

    def objective(x):
        pos = ep.move(x)
        return -_v(ep, "normvar", pos) / scale

    simplex = [x0] + [x0 + p["init_step"] * np.eye(3)[i] for i in AXES]
    res = minimize(
        objective,
        x0,
        method="Nelder-Mead",
        options={
            "initial_simplex": np.asarray(simplex),
            "xatol": p["xatol"],
            "fatol": 1e-3,
            "maxfev": 10_000,
            "maxiter": 10_000,
        },
    )
    return ep.clip(res.x)


# --------------------------------------------------------------------------- #
# Bayesian optimization (BEACON, Pattison et al. 2025) and GP regression
# --------------------------------------------------------------------------- #

def _box(center, r: int) -> np.ndarray:
    return np.asarray(center, int) + np.array(list(product(range(-r, r + 1), repeat=3)), int)


def beacon(ep, p, rng):
    """BEACON GP-BO with anisotropic Matern 3/2 kernel and UCB acquisition (Pattison et al. 2025)."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern

    r, start = p["r"], ep.pos
    cand = _box(start, r)
    scaled = (cand - np.asarray(start)) / r

    def image(pos):
        ep.move(pos)
        return _v(ep, "normvar", pos)

    norm_vals = [
        image(tuple(np.asarray(start) - r)),
        _v(ep, "normvar", start),
        image(tuple(np.asarray(start) + r)),
    ]
    norm_min, norm_range = min(norm_vals), (max(norm_vals) - min(norm_vals)) or 1.0
    X, y = [], []

    def add(i):
        X.append(scaled[i])
        y.append((image(tuple(cand[i])) - norm_min) / norm_range)

    for _ in range(p["init_size"]):
        add(int(rng.integers(len(cand))))
    kernel = ConstantKernel(1.0, (1e-2, 2.0)) * Matern(
        length_scale=np.ones(3), length_scale_bounds=(1e-2, 1.0), nu=1.5
    )
    noise = p["noise_level"] / norm_range
    gp = None
    for it in range(p["iterations"] + 1):
        ya = np.asarray(y)
        train = it % 10 == 0 and it < p["iterations"]
        gp = GaussianProcessRegressor(
            kernel if train or gp is None else gp.kernel_,
            alpha=noise,
            optimizer="fmin_l_bfgs_b" if train else None,
            n_restarts_optimizer=4 if train else 0,
            random_state=int(rng.integers(2 ** 31)),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gp.fit(np.asarray(X), ya - ya.mean())
        if it == p["iterations"]:
            break
        mu, sd = gp.predict(scaled, return_std=True)
        add(int(np.argmax(mu + p["ucb"] * sd)))
    mu = gp.predict(scaled)
    return tuple(int(v) for v in cand[int(np.argmax(mu))])


def gpr_exploit(ep, p, rng):
    """Exploitation-only RBF Gaussian process regression within a re-centered +/- w box."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel

    w = p["w"]
    X = [tuple(ep.pos)]
    y = [_v(ep, "normvar", ep.pos)]
    offs = [d for d in _box((0, 0, 0), w) if d.any()]
    for i in rng.choice(len(offs), size=p["n_init"], replace=False):
        pos = tuple(int(v) for v in np.asarray(X[0]) + offs[i])
        ep.move(pos)
        X.append(pos)
        y.append(_v(ep, "normvar", pos))
    while True:
        gp = GaussianProcessRegressor(ConstantKernel() * RBF())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gp.fit(np.asarray(X, float), np.asarray(y))
        cand = _box(X[int(np.argmax(y))], w)
        best = tuple(int(v) for v in cand[int(np.argmax(gp.predict(cand.astype(float))))])
        if best in X:
            return best
        ep.move(best)
        X.append(best)
        y.append(_v(ep, "normvar", best))


# --------------------------------------------------------------------------- #
# FFT-sector rule (Ong, Phang & Thong 1997; Holburn et al. 2023)
# --------------------------------------------------------------------------- #

def ong1997(ep, p, rng):
    """Thresholded FFT-sector autofocus and autostigmation rule (Ong et al. 1997)."""
    t = p["t1_index"]
    sf, sx, sy = p["signs"]
    pos = list(ep.pos)
    while True:
        over, under = _offset(pos, 0, p["k"]), _offset(pos, 0, -p["k"])
        Po, Pu = ep.value("ong3__P", over)[t], ep.value("ong3__P", under)[t]
        T, io, iu = ep.table, ep.index(over), ep.index(under)
        if Po + Pu <= 0:
            return tuple(pos)
        R = (Po - Pu) / (Po + Pu)
        pct = lambda name, i, P: 100.0 * T["ong3__" + name][i][t] / max(P, 1.0)
        dR12 = pct("R12", io, Po) - pct("R12", iu, Pu)
        dR34 = pct("R34", io, Po) - pct("R34", iu, Pu)
        dS12 = pct("S12", io, Po) - pct("S12", iu, Pu)
        dS34 = pct("S34", io, Po) - pct("S34", iu, Pu)
        Ax, Ay = abs(dR12 - dR34) / 2.0, abs(dS12 - dS34) / 2.0
        if abs(R) >= p["t2"]:
            pos[0] += sf if R > 0 else -sf
        else:
            x_done = abs(dR12) < p["t3"] and abs(dR34) < p["t3"] and Ax < p["t4"]
            y_done = abs(dS12) < p["t3"] and abs(dS34) < p["t3"] and Ay < p["t4"]
            if x_done and y_done:
                return tuple(pos)
            if y_done or (not x_done and Ax >= Ay):
                pos[1] += sx if dR12 > 0 > dR34 else -sx if dR12 < 0 < dR34 else 0
            else:
                pos[2] += sy if dS12 > 0 > dS34 else -sy if dS12 < 0 < dS34 else 0
        pos = list(ep.move(pos))


# --------------------------------------------------------------------------- #
# Registry of the 13 published benchmark baselines
# --------------------------------------------------------------------------- #

def _grid(**axes):
    keys = list(axes)
    return [dict(zip(keys, combo)) for combo in product(*(axes[k] for k in keys))]


SIGNS3 = list(product((-1, 1), repeat=3))
LINE_OFFSETS = [
    (-1, 1),
    (-2, 2),
    (-3, 3),
    (-4, 4),
    (-2, -1, 1, 2),
    (-3, -1, 1, 3),
    (-4, -2, 2, 4),
    (-6, -3, 3, 6),
    (-4, -2, -1, 1, 2, 4),
    (-5, -3, -1, 1, 3, 5),
]
ONG_THRESHOLD_INDICES = (0, 2, 3, 4, 6, 8, 10, 12, 14)

METHODS = {
    "stop_at_start": dict(
        fn=stop_at_start,
        grid=[{}],
        paper=True,
        label="Stop at start",
        ref="Reference floor",
    ),
    "random_sampling": dict(
        fn=random_sampling,
        grid=_grid(measure=MEASURES, w=(1, 2), k=(10, 25, 49)),
        paper=True,
        label="Random sampling",
        ref="Reference floor",
    ),
    "coordinate_sweep": dict(
        fn=coordinate_sweep,
        grid=_grid(w=(1, 2, 3, 4), passes=(1, 2)),
        paper=True,
        label="Fixed-step sweep (Batten 2000)",
        ref="Batten (2000); Erasmus & Smith (1982)",
    ),
    "hill_climb": dict(
        fn=hill_climb,
        grid=_grid(measure=MEASURES, steps=((1,), (2, 1))),
        paper=True,
        label="Greedy hill climbing",
        ref="Local coordinate ascent on sharpness",
    ),
    "quadratic_line_search": dict(
        fn=quadratic_line_search,
        grid=_grid(measure=MEASURES + ("fft_midpass",), offsets=LINE_OFFSETS),
        paper=True,
        label="Quadratic line search",
        ref="Per-axis parabolic fit (cf. AutoRASOR, Zhang et al. 2026)",
    ),
    "nelder_mead": dict(
        fn=nelder_mead,
        grid=_grid(init_step=(1, 2, 3), xatol=(0.5, 1.0)),
        paper=True,
        label="Nelder-Mead simplex (Rudnaya 2011)",
        ref="Rudnaya et al., Ultramicroscopy (2011)",
    ),
    "ong1997": dict(
        fn=ong1997,
        grid=_grid(
            t1_index=ONG_THRESHOLD_INDICES,
            k=(1, 2),
            t2=(0.02, 0.05, 0.08, 0.1),
            t3=(1.0, 2.0, 4.0),
            t4=(0.5, 1.0, 2.0),
            signs=SIGNS3,
        ),
        paper=True,
        label="FFT-sector rule (Ong 1997)",
        ref="Ong, Phang & Thong, Scanning (1997); Holburn et al. (2023)",
    ),
    "beacon": dict(
        fn=beacon,
        grid=_grid(
            r=(2, 3),
            iterations=(15, 25, 35, 42),
            init_size=(5,),
            ucb=(2.0,),
            noise_level=(0.001, 0.01, 0.1),
        ),
        paper=True,
        label="BEACON (GP-BO)",
        ref="Pattison et al. (2025)",
        heavy=True,
    ),
    "gpr_exploit": dict(
        fn=gpr_exploit,
        grid=_grid(w=(2,), n_init=(5,)),
        paper=True,
        label="GP regression (exploitation only)",
        ref="scikit-learn GaussianProcessRegressor (ConstantKernel * RBF)",
        heavy=True,
    ),
}

from . import mapfost_method  # noqa: E402

METHODS["mapfost"] = dict(
    fn=mapfost_method.mapfost,
    fit=mapfost_method.fit,
    grid=None,
    paper=True,
    label="MAPFoSt (Binding 2013)",
    ref="Binding, Mikula & Denk, Microsc. Microanal. (2013)",
)

from . import deepfocus_style  # noqa: E402

METHODS["deepfocus_pair"] = dict(
    fn=deepfocus_style.closed_loop,
    fit=deepfocus_style.make_fit("pair"),
    grid=None,
    paper=True,
    script="python -m baselines.deepfocus_style --arms pair",
    label="DeepFocus (focus-pair CNN)",
    ref="Schubert, Saxena & Kornfeld, Nat. Commun. (2024)",
)

METHODS["imitation_dagger"] = dict(
    fn=None,
    grid=None,
    paper=True,
    script="python -m baselines.imitation",
    label="Imitation (DAgger)",
    ref="Ross et al. (2011); Milletari et al. (2019)",
)

METHODS["imitation_dagger_aug"] = dict(
    fn=None,
    grid=None,
    paper=True,
    script="python -m baselines.imitation --augment",
    label="Imitation (DAgger) + augmentation",
    ref="DAgger trained with synthetic volume blending and log-contrast/jitter augmentation",
)
