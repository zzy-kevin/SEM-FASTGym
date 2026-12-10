"""Five-panel training and held-out validation curves per fold.

Reads ``train_episodes.csv`` (rolling episode success) and
``validation_summary.json`` (periodic deterministic held-out macro success) from
each fold's run directory and draws one horizontal five-panel figure.

Example::

    python scripts/plot_cv5_curves.py \
        --run-root outputs/runs/cv5_plain47_64_64_32/seed0 \
        --out outputs/runs/cv5_plain47_64_64_32/seed0/cv5_curves.png
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]


def load_train_episodes(run_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    path = run_dir / "train_episodes.csv"
    if not path.is_file():
        return np.array([]), np.array([])
    steps, ok = [], []
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            steps.append(int(row["timesteps"]))
            ok.append(1.0 if row["outcome"] == "success" else 0.0)
    return np.asarray(steps, dtype=np.float64), np.asarray(ok, dtype=np.float64)


def load_val_history(run_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    path = run_dir / "validation_summary.json"
    if not path.is_file():
        return np.array([]), np.array([])
    data = json.loads(path.read_text(encoding="utf-8"))
    hist = data.get("history", [])
    steps = [int(h["timesteps"]) for h in hist]
    vals = [float(h["metrics"]["mean_grid_success_rate"]) for h in hist]
    return np.asarray(steps, dtype=np.float64), np.asarray(vals, dtype=np.float64)


def rolling(values: np.ndarray, window: int) -> np.ndarray:
    if values.size == 0:
        return values
    w = max(1, min(window, values.size))
    cs = np.cumsum(np.insert(values, 0, 0.0))
    out = np.empty_like(values)
    for i in range(values.size):
        lo = max(0, i + 1 - w)
        out[i] = (cs[i + 1] - cs[lo]) / (i + 1 - lo)
    return out


def draw_cv5_curves(
    fold_dirs: list[tuple[int, Path]],
    out_path: Path,
    *,
    window: int = 500,
    dpi: int = 160,
    title: str | None = None,
) -> None:
    fig, axes = plt.subplots(1, len(fold_dirs), figsize=(3.4 * len(fold_dirs), 4.0), sharey=True)
    if len(fold_dirs) == 1:
        axes = [axes]

    for ax_i, (fold_idx, run_dir) in enumerate(fold_dirs):
        tr_steps, tr_ok = load_train_episodes(run_dir)
        va_steps, va_ok = load_val_history(run_dir)
        if tr_steps.size > 0:
            curve = rolling(tr_ok, window)
            ax = axes[ax_i]
            ax.plot(
                tr_steps / 1e6,
                curve,
                color="#1f6fb4",
                linewidth=1.8,
                label="train (rolling)" if ax_i == 0 else None,
            )
        if va_steps.size > 0:
            axes[ax_i].plot(
                va_steps / 1e6,
                va_ok,
                color="#e66101",
                linewidth=1.8,
                marker="o",
                markersize=3.0,
                label="held-out val (macro)" if ax_i == 0 else None,
            )
        axes[ax_i].set_title(f"Fold {fold_idx}", fontsize=10.5)
        axes[ax_i].set_xlabel("steps (millions)", fontsize=9.5)
        axes[ax_i].set_ylim(-0.02, 1.04)
        axes[ax_i].grid(alpha=0.25, linewidth=0.7)
        axes[ax_i].spines["top"].set_visible(False)
        axes[ax_i].spines["right"].set_visible(False)
        if ax_i == 0:
            axes[ax_i].set_ylabel("exact-optimum success rate", fontsize=10.0)

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.05)
        )
    fig.suptitle(title or "SEM-FASTGym 5-fold training and held-out validation curves", fontsize=11.5, y=1.03)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--plan", type=Path, default=REPO / "configs/folds_cv5.json")
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--window", type=int, default=500)
    p.add_argument("--dpi", type=int, default=160)
    p.add_argument("--title", type=str, default=None)
    args = p.parse_args(argv)

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    fold_dirs = []
    for entry in sorted(plan["folds"], key=lambda e: int(e["fold"])):
        f = int(entry["fold"])
        matches = sorted(p for p in args.run_root.glob(f"*fold{f}*") if p.is_dir())
        if not matches:
            raise FileNotFoundError(f"no fold {f} run directory under {args.run_root}")
        fold_dirs.append((f, matches[0]))
    draw_cv5_curves(fold_dirs, args.out, window=args.window, dpi=args.dpi, title=args.title)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
