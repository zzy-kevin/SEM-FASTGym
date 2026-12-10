"""Summarize and plot SEM-FASTGym benchmark results across methods and step budgets.

Writes ``results.csv``, ``results.md``, ``plot_summary.json``,
``outcomes_by_method.png``, and per-method 5-panel outcome figures.

Example::

    python scripts/plot_baselines.py --budget 50
    python scripts/plot_baselines.py --budget 25
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SCRIPT_DIR))

from baselines import bench  # noqa: E402
from baselines.methods import METHODS  # noqa: E402
from plot_cv5_outcomes import (  # noqa: E402
    CATEGORIES,
    CATEGORY_COLOR,
    CATEGORY_LABEL,
    fig_per_grid,
    load_val_fractions,
)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--bench", default=None, help="benchmark name (default: v1)")
    p.add_argument("--budget", type=int, default=50)
    p.add_argument("--dpi", type=int, default=160)
    p.add_argument("--folds", nargs="*", type=int, default=None)
    return p.parse_args(argv)


def per_grid_rows(entries: list[dict]) -> dict[str, list[dict]]:
    rows: dict[str, list[dict]] = defaultdict(list)
    for e in entries:
        with (Path(e["run_dir"]) / "eval_val_final.csv").open(newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["grid_id"] in e["val"]:
                    rows[r["grid_id"]].append(r)
    return rows


def composition(entries: list[dict]) -> dict:
    fr = {}
    for e in entries:
        fr.update({g: v for g, v in load_val_fractions(Path(e["run_dir"])).items() if g in e["val"]})
    macro = {c: float(np.mean([v[c] for v in fr.values()])) for c in CATEGORIES}
    rows = per_grid_rows(entries)
    gm = lambda fn: float(np.mean([fn(rs) for rs in rows.values()]))
    macro["mean_steps"] = gm(lambda rs: np.mean([int(r["steps"]) for r in rs]))
    macro["landed"] = gm(lambda rs: np.mean([int(r["final_distance"]) == 0 for r in rs]))
    fail = {
        g: [int(r["final_distance"]) for r in rs if r["outcome"] != "success"]
        for g, rs in rows.items()
    }
    fail = {g: d for g, d in fail.items() if d}
    macro["fail_mean_distance"] = (
        float(np.mean([np.mean(d) for d in fail.values()])) if fail else 0.0
    )
    return {"macro": macro, "per_grid": {g: v["success"] for g, v in fr.items()}}


def plot_outcomes_bar(results: dict[str, dict], out_path: Path, budget: int, dpi: int) -> None:
    keys = sorted(results, key=lambda k: results[k]["macro"]["success"])
    labels = [results[k]["label"] for k in keys]
    ys = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(10.5, max(4.0, 0.45 * len(keys) + 1.4)), layout="constrained")
    left = np.zeros(len(keys), dtype=np.float64)
    for cat in CATEGORIES:
        vals = np.array([results[k]["macro"][cat] for k in keys], dtype=np.float64)
        ax.barh(
            ys,
            vals,
            left=left,
            height=0.68,
            color=CATEGORY_COLOR[cat],
            edgecolor="white",
            linewidth=0.5,
            label=CATEGORY_LABEL[cat],
        )
        left += vals
    for y, k in zip(ys, keys):
        m = results[k]["macro"]
        ax.text(
            1.01,
            y,
            f"{m['success']:.3f} ({m['mean_steps']:.1f} steps)",
            va="center",
            ha="left",
            fontsize=8.5,
        )
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=9.0)
    ax.set_xlim(0.0, 1.24)
    ax.set_xlabel("macro fraction of held-out episodes")
    ax.set_title(f"SEM-FASTGym V1.0 benchmark outcomes (step budget {budget})")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower center", ncol=len(CATEGORIES), frameon=False, bbox_to_anchor=(0.45, -0.18))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main(argv=None) -> int:
    args = parse_args(argv)
    B = bench.select(args.bench)
    plan = B.plan()
    folds = [
        f
        for f in sorted(plan["folds"], key=lambda x: int(x["fold"]))
        if args.folds is None or int(f["fold"]) in set(args.folds)
    ]
    methods_dir = B.methods_dir(args.budget)
    comp_dir = B.comparison_dir(args.budget)
    comp_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict] = {}
    for key, spec in METHODS.items():
        entries = [
            {"fold": int(f["fold"]), "val": f["val"], "run_dir": methods_dir / key / f"fold{f['fold']}"}
            for f in folds
        ]
        if not all((Path(e["run_dir"]) / "eval_val_final.csv").is_file() for e in entries):
            continue
        comp = composition(entries)
        results[key] = {"label": spec["label"], "kind": "baseline", **comp}
        fig_per_grid(
            entries,
            methods_dir / key / f"cv5_outcomes_{key}.png",
            dpi=args.dpi,
            title=f"{spec['label']} (budget {args.budget}, macro {comp['macro']['success']:.3f})",
        )

    for key, (label, _) in B.rl_refs.items():
        entries = []
        ok = True
        for f in folds:
            if args.budget == bench.HEADLINE_CAP:
                matches = sorted(p for p in B.rl_stage_dir(key).glob(f"*fold{f['fold']}*") if p.is_dir())
                d = matches[0] if matches else None
            else:
                d = B.rl_dir(args.budget) / key / f"fold{f['fold']}"
            if d is None or not (d / "eval_val_final.csv").is_file():
                ok = False
                break
            entries.append({"fold": int(f["fold"]), "val": f["val"], "run_dir": d})
        if ok:
            comp = composition(entries)
            results[key] = {"label": label, "kind": "rl", **comp}

    if not results:
        print("No completed method results found to plot.")
        return 0

    plot_outcomes_bar(results, comp_dir / "outcomes_by_method.png", args.budget, args.dpi)

    csv_fields = [
        "key",
        "label",
        "kind",
        "success",
        "within_1",
        "wrong_spot",
        "never_terminate",
        "left_area",
        "landed",
        "mean_steps",
        "fail_mean_distance",
    ]
    ordered = sorted(results.items(), key=lambda kv: -kv[1]["macro"]["success"])
    with (comp_dir / "results.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=csv_fields)
        w.writeheader()
        for key, res in ordered:
            m = res["macro"]
            w.writerow(
                {
                    "key": key,
                    "label": res["label"],
                    "kind": res["kind"],
                    **{c: round(m[c], 6) for c in csv_fields[3:]},
                }
            )

    md_lines = [
        f"# SEM-FASTGym V1.0 Benchmark Summary (budget {args.budget})",
        "",
        "| Method | Success | Within 1 | Wrong >=2 | Never term | OOB | Mean steps | Fail dist |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, res in ordered:
        m = res["macro"]
        md_lines.append(
            f"| {res['label']} | {m['success']:.3f} | {m['within_1']:.3f} | "
            f"{m['wrong_spot']:.3f} | {m['never_terminate']:.3f} | {m['left_area']:.3f} | "
            f"{m['mean_steps']:.1f} | {m['fail_mean_distance']:.2f} |"
        )
    (comp_dir / "results.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    (comp_dir / "plot_summary.json").write_text(
        json.dumps({"budget": args.budget, "results": results}, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote benchmark comparison outputs -> {comp_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
