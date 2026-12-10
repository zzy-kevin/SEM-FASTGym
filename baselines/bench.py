"""Canonical benchmark paths and protocol settings for SEM-FASTGym V1.0.

All baseline scripts read :func:`active` for dataset, fold split, cache, and
output paths. Every method is evaluated in the identical open-world step-counted
environment (2-step Gaussian MTF margin, every micrograph request costs 1 step).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

BUDGETS = (5, 10, 15, 20, 25, 30, 50, 100)
CAPS = (50, 25)
HEADLINE_CAP = 50

ENV_VAR = "SEM_FASTGYM_BENCH"


@dataclass(frozen=True)
class Bench:
    name: str
    dataset: Path
    plan_path: Path
    root: Path
    feature_tables: Path
    oob_tables: Path
    rl_refs: dict = field(default_factory=dict)
    imitation_config: Path = REPO / "configs/cv5_plain47_64_64_32.json"
    accounting: str = "steps"
    area_margin: int = 2

    @property
    def tables_dir(self) -> Path:
        return self.root / "tables_open"

    @property
    def grid_tables_dir(self) -> Path:
        return self.root / "tables"

    @property
    def mapfost_dir(self) -> Path:
        return self.root / "tables_mapfost_open"

    @property
    def deepfocus_dir(self) -> Path:
        return self.root / "tables_deepfocus_open"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    def methods_dir(self, cap: int) -> Path:
        return self.root / ("methods" if cap == HEADLINE_CAP else f"methods_b{cap}")

    def comparison_dir(self, cap: int) -> Path:
        return self.root / ("comparison" if cap == HEADLINE_CAP else f"comparison_b{cap}")

    def rl_dir(self, cap: int) -> Path:
        return self.root / f"rl_b{cap}"

    def rl_stage_dir(self, key: str) -> Path:
        return REPO / self.rl_refs[key][1]

    def plan(self) -> dict:
        return json.loads(self.plan_path.read_text(encoding="utf-8"))

    def fold(self, k: int) -> dict:
        return next(f for f in self.plan()["folds"] if int(f["fold"]) == int(k))

    def grids(self) -> list[str]:
        return sorted(
            p.name
            for p in self.dataset.iterdir()
            if p.is_dir() and (p / "dataset_labels.csv").is_file()
        )

    def describe(self) -> str:
        n = len(self.grids()) if self.dataset.is_dir() else 0
        return (
            f"benchmark {self.name}: {n} volumes from {self.dataset}, "
            f"plan {self.plan_path}, outputs {self.root}"
        )


def v1() -> Bench:
    """Canonical SEM-FASTGym V1.0 benchmark (40 volumes, 5 folds of 8, open world)."""
    return Bench(
        name="v1",
        dataset=REPO / "data/sem_fastgym_v1",
        plan_path=REPO / "configs/folds_cv5.json",
        root=REPO / "outputs/baselines",
        feature_tables=REPO / "outputs/feature_tables/lmin_ptot",
        oob_tables=REPO / "outputs/feature_tables/oob_beam_lmin_ptot/raw",
        rl_refs={
            f"rl_plain47_s{s}": (
                f"RL agent (plain47 [64,64,32], seed {s})",
                f"outputs/runs/cv5_plain47_64_64_32/seed{s}",
            )
            for s in (0, 1, 2)
        },
        accounting="steps",
        area_margin=2,
    )


def get(name: str) -> Bench:
    if name == "v1":
        return v1()
    raise ValueError(f"unknown benchmark {name!r}; expected 'v1'")


def active() -> Bench:
    return get(os.environ.get(ENV_VAR, "v1"))


def select(name: str | None) -> Bench:
    if name:
        get(name)
        os.environ[ENV_VAR] = name
    return active()
