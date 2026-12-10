"""MAPFoSt closed-loop baseline calibrated per fold on training volumes only.

Fits an affine calibration mapping MAPFoSt's ``(defocus, astig_on, astig_diag)``
estimates to lattice step offsets on each fold's training volumes and iterates
closed-loop corrections in the open-world harness. Magnification metadata, when
inspected, is read from ``volumes.csv`` via :func:`sem_fastgym.dataset.load_volume_manifest`.
"""

from __future__ import annotations

import numpy as np

from baselines import bench
from sem_fastgym.dataset import load_volume_manifest

from .mapfost_tables import KS, load as load_mapfost, nas

_EST: dict[str, dict] = {}
_MANIFEST_CACHE: dict[str, dict] = {}


def family(grid_id: str) -> str:
    """Nominal magnification family read from ``volumes.csv`` (never regex-parsed)."""
    B = bench.active()
    key = str(B.dataset)
    if key not in _MANIFEST_CACHE:
        _MANIFEST_CACHE[key] = load_volume_manifest(B.dataset)
    entry = _MANIFEST_CACHE[key].get(grid_id) or {}
    mag = entry.get("magnification_x")
    if mag is None:
        return "unrecorded"
    mag_i = int(mag)
    if mag_i in (30000, 35000):
        return "30000-35000x"
    return f"{mag_i}x"


def estimates(grid_id: str) -> dict:
    if grid_id not in _EST:
        _EST[grid_id] = load_mapfost(grid_id)
    return _EST[grid_id]


def _inside(m: dict, a: np.ndarray) -> np.ndarray:
    if "margin" not in m:
        return a
    M = int(m["margin"])
    n = [int(s) for s in m["grid_shape"]]
    return a[M:M + n[0], M:M + n[1], M:M + n[2]]


def _design(grid_id: str, ki: int, ni: int):
    m = estimates(grid_id)
    est, ok = _inside(m, m["est"][ki, ni]), _inside(m, m["ok"][ki, ni])
    zs, xs, ys = m["z_vals"], m["x_vals"], m["y_vals"]
    Z, X, Y = np.meshgrid(zs, xs, ys, indexing="ij")
    offset = np.stack([Z, X, Y], -1)[ok].astype(float)
    feats = np.concatenate([est[ok], np.ones((ok.sum(), 1))], 1)
    steps = np.array([zs[1] - zs[0], xs[1] - xs[0], ys[1] - ys[0]], float)
    if "margin" in m:
        offset, steps = offset / steps, np.ones(3)
    return feats, offset, steps


def _fit(grids: list[str], ki: int, ni: int):
    F, Y, W, S = [], [], [], []
    for g in grids:
        f, y, steps = _design(g, ki, ni)
        F.append(f)
        Y.append(y)
        W.append(np.full(len(f), 1.0 / len(f)))
        S.append(np.broadcast_to(steps, y.shape))
    F, Y, W, S = (np.concatenate(a) for a in (F, Y, W, S))
    sw = np.sqrt(W)[:, None]
    A, *_ = np.linalg.lstsq(F * sw, Y * sw, rcond=None)
    resid_steps = (Y - F @ A) / S
    mse = float(np.sum(W[:, None] * resid_steps ** 2) / np.sum(W))
    return A.T, mse


def fit(train: list[str]) -> list[dict]:
    """Fit one pooled calibration over all training volumes of the active fold."""
    fams: dict[str, list[str]] = {"all": list(train)}
    NAS = nas()
    configs = []
    for ki, k in enumerate(KS):
        calib = {}
        for fam, grids in fams.items():
            best = min(
                ((ni, *_fit(grids, ki, ni)) for ni in range(len(NAS))),
                key=lambda r: r[2],
            )
            calib[fam] = {
                "na": NAS[best[0]],
                "na_index": best[0],
                "A": np.round(best[1], 6).tolist(),
                "fit_mse_steps": best[2],
            }
        for max_iter in (3, 5):
            configs.append({"k": k, "k_index": ki, "max_iter": max_iter, "calib": calib})
    return configs


def mapfost(ep, p, rng):
    grid_id = ep.table["__grid_id"]
    cal = p["calib"].get(family(grid_id), p["calib"]["all"])
    m = estimates(grid_id)
    est = m["est"][p["k_index"], cal["na_index"]]
    ok = m["ok"][p["k_index"], cal["na_index"]]
    A = np.asarray(cal["A"])
    steps = np.ones(3)
    M = int(m["margin"]) if "margin" in m else 0
    pos = ep.pos
    for _ in range(p["max_iter"]):
        lo = (pos[0] - p["k"], pos[1], pos[2])
        hi = (pos[0] + p["k"], pos[1], pos[2])
        ep.acquire(lo)
        ep.acquire(hi)
        i = tuple(a + M for a in pos)
        if not ok[i]:
            break
        offset = A @ np.append(est[i], 1.0)
        target = ep.clip(np.asarray(pos) - np.round(offset / steps))
        if target == pos:
            break
        pos = ep.move(target)
    return pos
