"""Open-world step-counted evaluation harness shared by all benchmark baselines.

Every acquisition request costs one step (revisits included), matching the RL
agent. Setpoints up to ``margin`` (2) lattice steps outside the recorded volume
are served from the fitted Gaussian MTF beam model; stepping farther out ends
the episode immediately as ``left_area``. Exact success requires returning the
expert-tuned optimum ``(0, 0, 0)``.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SUCCESS, WRONG_STOP, TRUNCATED, LEFT_AREA = "success", "wrong_stop", "truncated", "left_area"
CALL_FACTOR = 4

CSV_FIELDS = [
    "grid_id",
    "start_z",
    "start_x",
    "start_y",
    "initial_distance",
    "outcome",
    "final_distance",
    "steps",
    "invalid_actions",
    "frames",
    "final_iz",
    "final_ix",
    "final_iy",
    "budget",
]


class OutOfFrames(Exception):
    """Raised when the step budget is exhausted."""


class LeftArea(Exception):
    """Raised when a method queries or moves beyond the open-world boundary margin."""

    def __init__(self, pos):
        super().__init__(pos)
        self.pos = tuple(int(p) for p in pos)


def grid_shape(table: dict) -> tuple[int, int, int]:
    """Return the recorded interior lattice shape (excluding the open-world margin)."""
    if "grid_shape" in table:
        return tuple(int(s) for s in table["grid_shape"])
    return tuple(int(s) for s in table["measure__variance"].shape)


class Episode:
    """Budget-charged access to one volume's open-world measurement table."""

    def __init__(self, table: dict, start, budget: int, accounting: str | None = None):
        self.table = table
        self.shape = grid_shape(table)
        self.center = tuple(s // 2 for s in self.shape)
        self.margin = int(table["margin"]) if "margin" in table else None
        self.budget = int(budget)
        if accounting is None:
            from baselines import bench

            accounting = bench.active().accounting
        if accounting not in ("frames", "steps"):
            raise ValueError(f"unknown accounting {accounting!r}")
        self.accounting = accounting
        self.seen: set[tuple[int, int, int]] = set()
        self.calls = 0
        self.pos = self.start = self.clip(start)
        self.acquire(self.pos)
        # Start image counts as step 1; the method's first read of start reuses it.
        self._start_unread = True

    def clip(self, pos) -> tuple[int, int, int]:
        """Round continuous coordinates to the lattice (no box clipping in open world)."""
        if self.margin is not None:
            return tuple(int(round(float(p))) for p in pos)
        return tuple(
            int(np.clip(int(round(float(p))), 0, s - 1)) for p, s in zip(pos, self.shape)
        )

    def inside(self, pos) -> bool:
        return all(0 <= int(p) < s for p, s in zip(pos, self.shape))

    def in_area(self, pos) -> bool:
        if self.margin is None:
            return True
        m = self.margin
        return all(-m <= int(p) < s + m for p, s in zip(pos, self.shape))

    def _check_area(self, key) -> None:
        if not self.in_area(key):
            raise LeftArea(key)

    @property
    def frames(self) -> int:
        return len(self.seen)

    @property
    def steps(self) -> int:
        return self.calls

    @property
    def cost(self) -> int:
        return self.steps if self.accounting == "steps" else self.frames

    def acquire(self, pos) -> tuple[int, int, int]:
        key = self.clip(pos)
        self._check_area(key)
        if getattr(self, "_start_unread", False) and key == self.start:
            self._start_unread = False
            return key
        if self.accounting == "steps":
            if self.calls >= self.budget:
                raise OutOfFrames
            self.calls += 1
            self.seen.add(key)
            return key
        self.calls += 1
        if self.calls > CALL_FACTOR * self.budget:
            raise OutOfFrames
        if key not in self.seen:
            if len(self.seen) >= self.budget:
                raise OutOfFrames
            self.seen.add(key)
        return key

    def value(self, name: str, pos):
        key = self.acquire(pos)
        return self.table[name][self.index(key)]

    def index(self, key) -> tuple[int, int, int]:
        if self.margin is None:
            return key
        return tuple(int(k) + self.margin for k in key)

    def move(self, pos) -> tuple[int, int, int]:
        key = self.clip(pos)
        self._check_area(key)
        self.pos = key
        return self.pos

    def finish(self, answer) -> tuple[tuple[int, int, int], str]:
        final = self.clip(answer)
        if not self.in_area(final):
            return final, LEFT_AREA
        return final, SUCCESS if final == self.center else WRONG_STOP


@dataclass
class Result:
    grid_id: str
    start: tuple[int, int, int]
    final: tuple[int, int, int]
    outcome: str
    frames: int
    budget: int
    offsets: tuple[np.ndarray, np.ndarray, np.ndarray]
    distinct: int = 0
    requests: int = 0

    @property
    def center(self):
        return tuple(len(o) // 2 for o in self.offsets)

    def distance(self, pos) -> int:
        return int(sum(abs(a - b) for a, b in zip(pos, self.center)))

    def row(self) -> dict:
        zs, xs, ys = self.offsets
        return {
            "grid_id": self.grid_id,
            "start_z": int(zs[self.start[0]]),
            "start_x": int(xs[self.start[1]]),
            "start_y": int(ys[self.start[2]]),
            "initial_distance": self.distance(self.start),
            "outcome": self.outcome,
            "final_distance": self.distance(self.final),
            "steps": self.frames,
            "invalid_actions": 0,
            "frames": self.distinct or self.frames,
            "final_iz": self.final[0],
            "final_ix": self.final[1],
            "final_iy": self.final[2],
            "budget": self.budget,
        }


def run_episode(
    method, params: dict, grid_id: str, table: dict, start, budget: int, rng: np.random.Generator
) -> Result:
    ep = Episode(table, start, budget)
    start = ep.pos
    try:
        final, outcome = ep.finish(method(ep, params, rng))
    except OutOfFrames:
        final = ep.pos
        outcome = TRUNCATED
    except LeftArea as exc:
        final = exc.pos
        outcome = LEFT_AREA
    offsets = (table["z_vals"], table["x_vals"], table["y_vals"])
    return Result(
        grid_id, start, final, outcome, ep.cost, budget, offsets, distinct=ep.frames, requests=ep.steps
    )


def all_starts(table: dict) -> list[tuple[int, int, int]]:
    nz, nx, ny = grid_shape(table)
    return [(z, x, y) for z in range(nz) for x in range(nx) for y in range(ny)]


def write_csv(results: list[Result], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for r in results:
            writer.writerow(r.row())


def summarize(results: list[Result]) -> dict:
    by_grid: dict[str, list[Result]] = {}
    for r in results:
        by_grid.setdefault(r.grid_id, []).append(r)
    per = {}
    for g, rs in by_grid.items():
        n = len(rs)
        d = [r.distance(r.final) for r in rs]
        per[g] = {
            "success": sum(r.outcome == SUCCESS for r in rs) / n,
            "within_1": sum(r.outcome == WRONG_STOP and di == 1 for r, di in zip(rs, d)) / n,
            "wrong_spot": sum(r.outcome == WRONG_STOP and di > 1 for r, di in zip(rs, d)) / n,
            "never_terminate": sum(r.outcome == TRUNCATED for r in rs) / n,
            "left_area": sum(r.outcome == LEFT_AREA for r in rs) / n,
            "landed": sum(di == 0 for di in d) / n,
            "mean_frames": float(np.mean([r.frames for r in rs])),
            "mean_distinct": float(np.mean([r.distinct for r in rs])),
            "mean_requests": float(np.mean([r.requests for r in rs])),
            "n": n,
        }
    keys = (
        "success",
        "within_1",
        "wrong_spot",
        "never_terminate",
        "left_area",
        "landed",
        "mean_frames",
        "mean_distinct",
        "mean_requests",
    )
    macro = {k: float(np.mean([v[k] for v in per.values()])) for k in keys}
    return {"macro": macro, "per_grid": per}
