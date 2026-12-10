"""Precompute fold-specific pairwise interpolated synthetic feature volumes.

Reads ``configs/folds_cv5.json`` and precomputed real feature tables,
blends every unordered training volume pair across weights ``(1/6, 2/6, 3/6,
4/6, 5/6)``, and verifies strict non-leakage of held-out volumes.

Example::

    python scripts/precompute_interpolation_tables.py
    python scripts/precompute_interpolation_tables.py --all-volumes --output-dir outputs/synthetic_tables/deploy_all40_lmin_ptot
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sem_fastgym.dataset import list_grid_ids  # noqa: E402
from sem_fastgym.feature_aug import LOCAL_SCALE_KEY, local_adjacent_scale  # noqa: E402
from sem_fastgym.interpolation import (  # noqa: E402
    INTERPOLATION_WEIGHTS,
    blend_grid_pair,
    compute_array_hash,
    validate_synthetic_manifest,
)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", type=Path, default=REPO / "configs/folds_cv5.json")
    parser.add_argument("--dataset", type=Path, default=REPO / "data/sem_fastgym_v1")
    parser.add_argument(
        "--feature-tables", type=Path, default=REPO / "outputs/feature_tables/lmin_ptot"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=REPO / "outputs/synthetic_tables/cv5_lmin_ptot"
    )
    parser.add_argument("--folds", type=int, nargs="+", default=None)
    parser.add_argument(
        "--all-volumes",
        action="store_true",
        help="blend all volumes together into fold0/ (for final all-40 deployment fit)",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def load_real_tables_with_provenance(
    tables_dir: Path, grid_ids: list[str]
) -> dict[str, dict[str, Any]]:
    tables: dict[str, dict[str, Any]] = {}
    for gid in grid_ids:
        table_path = tables_dir / f"{gid}.npz"
        if not table_path.is_file():
            raise FileNotFoundError(f"real feature table missing for {gid!r}: {table_path}")
        with np.load(table_path, allow_pickle=True) as data:
            feat = np.asarray(data["features"], dtype=np.float32)
            z = np.asarray(data["z_vals"], dtype=np.int64)
            x = np.asarray(data["x_vals"], dtype=np.int64)
            y = np.asarray(data["y_vals"], dtype=np.int64)
            names = [str(n) for n in data["feature_names"]] if "feature_names" in data else None
            scale = (
                np.asarray(data[LOCAL_SCALE_KEY], dtype=np.float32)
                if LOCAL_SCALE_KEY in data
                else local_adjacent_scale(feat).astype(np.float32)
            )
            tables[gid] = {
                "features": feat,
                "local_scale": scale,
                "z_vals": z,
                "x_vals": x,
                "y_vals": y,
                "feature_names": names,
            }
    return tables


def precompute_fold_synthetic_tables(
    fold_entry: dict[str, Any],
    real_tables_dir: Path,
    output_dir: Path,
    *,
    force: bool = False,
    plan_held_out: list[str] | None = None,
) -> dict[str, Any]:
    fold_idx = int(fold_entry["fold"])
    train_ids = sorted(fold_entry["train"])
    held_out_ids = sorted(
        set(fold_entry.get("val", []))
        | set(fold_entry.get("test", []))
        | set(plan_held_out or [])
    )
    overlap = sorted(set(train_ids) & set(held_out_ids))
    if overlap:
        raise ValueError(f"fold {fold_idx} has train/held-out overlap: {overlap}")

    real_tables = load_real_tables_with_provenance(real_tables_dir, train_ids)
    fold_dir = output_dir / f"fold{fold_idx}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    first_table = next(iter(real_tables.values()))
    n_features = int(first_table["features"].shape[-1])
    feature_names = first_table.get("feature_names")

    synthetic_grids: list[dict[str, Any]] = []
    written_count = 0
    skipped_existing = 0
    start_time = time.time()

    for i, p1 in enumerate(train_ids):
        for p2 in train_ids[i + 1:]:
            t1, t2 = real_tables[p1], real_tables[p2]
            for weight_idx, w in enumerate(INTERPOLATION_WEIGHTS):
                blend = blend_grid_pair(p1, t1, p2, t2, w, weight_idx)
                gid = blend["grid_id"]
                fn = f"{gid}.npz"
                npz_path = fold_dir / fn
                synthetic_grids.append(
                    {
                        "grid_id": gid,
                        "filename": fn,
                        "parent_a": blend["parent_a"],
                        "parent_b": blend["parent_b"],
                        "weight": blend["weight"],
                        "weight_str": blend["weight_str"],
                        "shape": blend["shape"],
                        "center": blend["center"],
                        "parent_a_crop": blend["parent_a_crop"],
                        "parent_b_crop": blend["parent_b_crop"],
                        "parent_a_hash": blend["parent_a_hash"],
                        "parent_b_hash": blend["parent_b_hash"],
                        "content_hash": blend["content_hash"],
                    }
                )
                can_reuse = False
                if npz_path.is_file() and not force:
                    try:
                        with np.load(npz_path, allow_pickle=True) as existing:
                            if (
                                str(existing.get("parent_a")) == blend["parent_a"]
                                and str(existing.get("parent_b")) == blend["parent_b"]
                                and abs(float(existing.get("weight", 0.0)) - blend["weight"]) < 1e-5
                                and str(existing.get("parent_a_hash")) == blend["parent_a_hash"]
                                and str(existing.get("parent_b_hash")) == blend["parent_b_hash"]
                                and compute_array_hash(existing["features"])
                                == str(existing.get("content_hash"))
                            ):
                                can_reuse = True
                    except Exception:
                        can_reuse = False
                if can_reuse:
                    skipped_existing += 1
                    continue

                np.savez_compressed(
                    npz_path,
                    features=blend["features"],
                    local_scale=blend["local_scale"],
                    z_vals=blend["z_vals"],
                    x_vals=blend["x_vals"],
                    y_vals=blend["y_vals"],
                    parent_a=blend["parent_a"],
                    parent_b=blend["parent_b"],
                    weight=blend["weight"],
                    parent_a_hash=blend["parent_a_hash"],
                    parent_b_hash=blend["parent_b_hash"],
                    content_hash=blend["content_hash"],
                    parent_a_crop=np.asarray(blend["parent_a_crop"], dtype=np.int64),
                    parent_b_crop=np.asarray(blend["parent_b_crop"], dtype=np.int64),
                    feature_names=(
                        np.asarray(blend["feature_names"], dtype=object)
                        if blend["feature_names"] is not None
                        else None
                    ),
                )
                written_count += 1

    manifest = {
        "format_version": 2,
        "fold": fold_idx,
        "train_parents": train_ids,
        "held_out_ids": held_out_ids,
        "n_features": n_features,
        "feature_names": feature_names,
        "weights": [float(w) for w in INTERPOLATION_WEIGHTS],
        "synthetic_grids": synthetic_grids,
        "incompatible_pairs": [],
    }
    (fold_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    validate_synthetic_manifest(
        manifest,
        fold_train_ids=train_ids,
        fold_held_out_ids=held_out_ids,
        expected_feature_names=feature_names,
        n_features=n_features,
        directory=fold_dir,
        parent_tables=real_tables,
    )
    elapsed = time.time() - start_time
    print(
        f"[fold {fold_idx}] {len(synthetic_grids)} blends "
        f"({written_count} written, {skipped_existing} reused) in {elapsed:.1f}s"
    )
    return manifest


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.all_volumes:
        all_ids = sorted(list_grid_ids(args.dataset))
        entries = [{"fold": 0, "train": all_ids, "val": [], "test": []}]
        plan_held_out: list[str] = []
    else:
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        entries = plan["folds"]
        if args.folds is not None:
            wanted = set(args.folds)
            entries = [e for e in entries if e["fold"] in wanted]
        plan_held_out = list(plan.get("test", []))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for entry in entries:
        precompute_fold_synthetic_tables(
            entry,
            args.feature_tables,
            args.output_dir,
            force=args.force,
            plan_held_out=plan_held_out,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
