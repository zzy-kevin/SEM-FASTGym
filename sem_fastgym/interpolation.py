"""Pairwise volume feature interpolation for training-time augmentation.

Precomputes synthetic feature volumes by blending unordered training parent
pairs across five interior weights (1/6, 2/6, 3/6, 4/6, 5/6) in array-index
coordinates over their shared central extent.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from sem_fastgym.feature_aug import local_adjacent_scale

INTERPOLATION_WEIGHTS: tuple[float, ...] = (
    1.0 / 6.0,
    2.0 / 6.0,
    3.0 / 6.0,
    4.0 / 6.0,
    5.0 / 6.0,
)
WEIGHT_STRINGS: tuple[str, ...] = ("1_6", "2_6", "3_6", "4_6", "5_6")


def compute_array_hash(arr: np.ndarray) -> str:
    """Compute a deterministic 16-character SHA-256 hex digest for a NumPy array."""
    contiguous = np.ascontiguousarray(arr)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()[:16]


def make_synthetic_grid_id(parent_a: str, parent_b: str, weight_idx: int) -> str:
    """Format canonical synthetic volume id for an unordered pair and weight index."""
    p1, p2 = sorted([parent_a, parent_b])
    w_str = WEIGHT_STRINGS[weight_idx]
    return f"synth_{p1}__{p2}__w{w_str}"


def blend_feature_arrays(
    features_a: np.ndarray, features_b: np.ndarray, weight: float
) -> np.ndarray:
    """Blend two feature volumes by array index: ``(1 - w) * A + w * B``."""
    feat_a = np.asarray(features_a, dtype=np.float32)
    feat_b = np.asarray(features_b, dtype=np.float32)
    if feat_a.shape != feat_b.shape:
        raise ValueError(
            f"feature array shapes mismatch: {feat_a.shape} vs {feat_b.shape}"
        )
    w = float(weight)
    return ((1.0 - w) * feat_a + w * feat_b).astype(np.float32)


def compute_shared_central_crop(
    z1: list[int] | np.ndarray,
    x1: list[int] | np.ndarray,
    y1: list[int] | np.ndarray,
    z2: list[int] | np.ndarray,
    x2: list[int] | np.ndarray,
    y2: list[int] | np.ndarray,
) -> tuple[
    tuple[slice, slice, slice],
    tuple[slice, slice, slice],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[list[int]],
    list[list[int]],
    list[int],
]:
    """Compute shared central crop slices and centered integer coordinates for two parents."""
    axes = (
        ("Z", list(z1), list(z2)),
        ("X", list(x1), list(x2)),
        ("Y", list(y1), list(y2)),
    )
    slices_1: list[slice] = []
    slices_2: list[slice] = []
    synth_coords: list[np.ndarray] = []
    crop_1: list[list[int]] = []
    crop_2: list[list[int]] = []
    center_synth: list[int] = []

    for axis_name, v1, v2 in axes:
        if 0 not in v1:
            raise ValueError(f"parent 1 axis {axis_name} missing 0 center coordinate: {v1}")
        if 0 not in v2:
            raise ValueError(f"parent 2 axis {axis_name} missing 0 center coordinate: {v2}")

        c1 = v1.index(0)
        c2 = v2.index(0)

        neg = min(c1, c2)
        pos = min(len(v1) - 1 - c1, len(v2) - 1 - c2)

        start_1, stop_1 = c1 - neg, c1 + pos + 1
        start_2, stop_2 = c2 - neg, c2 + pos + 1

        slices_1.append(slice(start_1, stop_1))
        slices_2.append(slice(start_2, stop_2))
        crop_1.append([start_1, stop_1])
        crop_2.append([start_2, stop_2])

        synth_coords.append(np.arange(-neg, pos + 1, dtype=np.int64))
        center_synth.append(neg)

    return (
        (slices_1[0], slices_1[1], slices_1[2]),
        (slices_2[0], slices_2[1], slices_2[2]),
        synth_coords[0],
        synth_coords[1],
        synth_coords[2],
        crop_1,
        crop_2,
        center_synth,
    )


def blend_grid_pair(
    parent_a_id: str,
    parent_a_table: dict[str, Any],
    parent_b_id: str,
    parent_b_table: dict[str, Any],
    weight: float,
    weight_idx: int,
) -> dict[str, Any]:
    """Blend two parent tables over their shared central extent."""
    if parent_a_id == parent_b_id:
        raise ValueError(f"cannot blend volume with itself: {parent_a_id}")

    p1, p2 = sorted([parent_a_id, parent_b_id])
    t1 = parent_a_table if p1 == parent_a_id else parent_b_table
    t2 = parent_b_table if p1 == parent_a_id else parent_a_table

    features_1 = np.asarray(t1["features"], dtype=np.float32)
    features_2 = np.asarray(t2["features"], dtype=np.float32)
    if not isinstance(weight_idx, int) or not 0 <= weight_idx < len(INTERPOLATION_WEIGHTS):
        raise ValueError("weight_idx must identify one of the five interior blends")
    if not np.isfinite(weight) or abs(weight - INTERPOLATION_WEIGHTS[weight_idx]) > 1e-8:
        raise ValueError("weight must match its canonical weight_idx")

    if not np.all(np.isfinite(features_1)):
        raise ValueError(f"parent volume {p1} features contain non-finite values")
    if not np.all(np.isfinite(features_2)):
        raise ValueError(f"parent volume {p2} features contain non-finite values")
    if features_1.ndim != 4 or features_2.ndim != 4:
        raise ValueError(
            f"features arrays must be 4-D, got {features_1.shape} for {p1} and {features_2.shape} for {p2}"
        )
    if features_1.shape[-1] != features_2.shape[-1]:
        raise ValueError(
            f"cannot blend volumes with different channel counts: {p1} has {features_1.shape[-1]}, {p2} has {features_2.shape[-1]}"
        )

    for gid, table, features in ((p1, t1, features_1), (p2, t2, features_2)):
        for axis, name in enumerate(("z_vals", "x_vals", "y_vals")):
            values = np.asarray(table[name])
            if (
                values.ndim != 1
                or len(values) != features.shape[axis]
                or np.count_nonzero(values == 0) != 1
                or np.any(np.diff(values) <= 0)
            ):
                raise ValueError(f"invalid {name} geometry in parent {gid}")

    names_1 = t1.get("feature_names")
    names_2 = t2.get("feature_names")
    if names_1 is not None and names_2 is not None:
        list_names_1 = [str(n) for n in names_1]
        list_names_2 = [str(n) for n in names_2]
        if list_names_1 != list_names_2:
            raise ValueError(
                f"feature channel order mismatch between parents {p1} and {p2}: {list_names_1} vs {list_names_2}"
            )
        feature_names = list_names_1
    else:
        feature_names = (
            [str(n) for n in names_1]
            if names_1 is not None
            else ([str(n) for n in names_2] if names_2 is not None else None)
        )

    s1, s2, z_vals, x_vals, y_vals, crop_1, crop_2, center = compute_shared_central_crop(
        t1["z_vals"],
        t1["x_vals"],
        t1["y_vals"],
        t2["z_vals"],
        t2["x_vals"],
        t2["y_vals"],
    )

    feat_1_cropped = features_1[s1[0], s1[1], s1[2], :]
    feat_2_cropped = features_2[s2[0], s2[1], s2[2], :]

    features_blend = blend_feature_arrays(feat_1_cropped, feat_2_cropped, weight)
    scale_blend = local_adjacent_scale(features_blend).astype(np.float32)

    hash_a = compute_array_hash(features_1)
    hash_b = compute_array_hash(features_2)
    content_hash = compute_array_hash(features_blend)
    grid_id = make_synthetic_grid_id(p1, p2, weight_idx)

    return {
        "grid_id": grid_id,
        "features": features_blend,
        "local_scale": scale_blend,
        "z_vals": z_vals,
        "x_vals": x_vals,
        "y_vals": y_vals,
        "parent_a": p1,
        "parent_b": p2,
        "weight": float(weight),
        "weight_str": WEIGHT_STRINGS[weight_idx],
        "feature_names": feature_names,
        "parent_a_hash": hash_a,
        "parent_b_hash": hash_b,
        "content_hash": content_hash,
        "parent_a_crop": crop_1,
        "parent_b_crop": crop_2,
        "center": center,
        "shape": list(features_blend.shape[:3]),
    }


def validate_synthetic_manifest(
    manifest_data: dict[str, Any],
    *,
    fold_train_ids: list[str] | None = None,
    fold_held_out_ids: list[str] | None = None,
    fold_val_ids: list[str] | None = None,
    expected_feature_names: list[str] | None = None,
    n_features: int | None = None,
    directory: Path | None = None,
    parent_tables: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Validate that a synthetic manifest and its NPZ payloads contain no leakage."""
    if not isinstance(manifest_data, dict):
        raise ValueError("manifest data must be a JSON dictionary")

    grids_list = manifest_data.get("synthetic_grids")
    if not isinstance(grids_list, list) or not grids_list:
        raise ValueError("synthetic manifest has no synthetic_grids entries")

    manifest_train = set(manifest_data.get("train_parents", []))
    if fold_train_ids is not None:
        expected_train = set(fold_train_ids)
        if manifest_train != expected_train:
            raise ValueError(
                f"synthetic manifest train_parents does not match fold train IDs: "
                f"{sorted(manifest_train)} vs {sorted(expected_train)}"
            )

    held_out_set = (
        set(fold_held_out_ids or [])
        | set(fold_val_ids or [])
        | set(manifest_data.get("held_out_ids", []))
    )
    leaked_in_parents = manifest_train & held_out_set
    if leaked_in_parents:
        raise ValueError(
            f"held-out parent leakage detected in train_parents: {sorted(leaked_in_parents)}"
        )

    expected_n_features = n_features
    manifest_n_features = manifest_data.get("n_features")
    if expected_n_features is not None and manifest_n_features is not None:
        if int(manifest_n_features) != int(expected_n_features):
            raise ValueError(
                f"channel count mismatch: manifest declares {manifest_n_features}, expected {expected_n_features}"
            )

    if (
        expected_feature_names is not None
        and "feature_names" in manifest_data
        and manifest_data["feature_names"] is not None
    ):
        if list(manifest_data["feature_names"]) != list(expected_feature_names):
            raise ValueError(
                f"manifest feature_names {manifest_data['feature_names']} != expected {expected_feature_names}"
            )

    seen_ids: set[str] = set()
    for entry in grids_list:
        if not isinstance(entry, dict):
            raise ValueError(f"invalid synthetic grid entry: {entry!r}")
        gid = entry.get("grid_id")
        if not gid or gid in seen_ids:
            raise ValueError(f"duplicate or missing synthetic grid_id: {gid!r}")
        seen_ids.add(gid)

        p1 = entry.get("parent_a")
        p2 = entry.get("parent_b")
        w = entry.get("weight")
        if not p1 or not p2:
            raise ValueError(f"synthetic entry {gid} missing parent_a or parent_b")
        if p1 == p2:
            raise ValueError(f"synthetic entry {gid} blends identical parent with itself: {p1}")
        if p1 in held_out_set or p2 in held_out_set:
            raise ValueError(f"held-out parent leakage detected in synthetic grid {gid}")
        if fold_train_ids is not None and (p1 not in expected_train or p2 not in expected_train):
            raise ValueError(
                f"synthetic grid {gid} has parent outside fold train IDs: parent_a={p1}, parent_b={p2}"
            )

        w_idx = None
        for idx, iw in enumerate(INTERPOLATION_WEIGHTS):
            if abs(float(w) - float(iw)) < 1e-4:
                w_idx = idx
                break
        if w_idx is None:
            raise ValueError(f"synthetic grid {gid} has unrecognized weight: {w}")

        expected_id = make_synthetic_grid_id(p1, p2, w_idx)
        if gid != expected_id:
            raise ValueError(f"synthetic grid id {gid} is not canonical; expected {expected_id}")

        if parent_tables is not None:
            for parent, key in ((p1, "parent_a_hash"), (p2, "parent_b_hash")):
                if parent not in parent_tables:
                    raise ValueError(f"missing real source table for parent {parent}")
                if entry.get(key) != compute_array_hash(parent_tables[parent]["features"]):
                    raise ValueError(f"stale manifest: parent {parent} source hash changed")

        if directory is not None:
            fn = entry.get("filename") or f"{gid}.npz"
            npz_path = directory / fn
            if not npz_path.is_file():
                raise FileNotFoundError(f"synthetic table file missing: {npz_path}")
            with np.load(npz_path, allow_pickle=True) as data:
                npz_p1 = str(data["parent_a"]) if "parent_a" in data else None
                npz_p2 = str(data["parent_b"]) if "parent_b" in data else None
                npz_w = float(data["weight"]) if "weight" in data else None
                if npz_p1 != p1 or npz_p2 != p2:
                    raise ValueError(
                        f"payload {npz_path.name} parents ({npz_p1}, {npz_p2}) != manifest ({p1}, {p2})"
                    )
                if npz_w is None or abs(npz_w - float(w)) > 1e-5:
                    raise ValueError(
                        f"payload {npz_path.name} weight {npz_w} != manifest {w}"
                    )

                feat = data["features"]
                scale = data["local_scale"]
                z, x, y = data["z_vals"], data["x_vals"], data["y_vals"]
                if not np.all(np.isfinite(feat)) or not np.all(np.isfinite(scale)):
                    raise ValueError(f"payload {npz_path.name} contains non-finite values")
                if not np.array_equal(scale, local_adjacent_scale(feat).astype(np.float32)):
                    raise ValueError(f"payload {npz_path.name} local_scale disagrees with features")
                if feat.ndim != 4 or scale.shape != feat.shape:
                    raise ValueError(f"payload {npz_path.name} invalid shapes {feat.shape}, {scale.shape}")
                if feat.shape[:3] != (len(z), len(x), len(y)):
                    raise ValueError(f"payload {npz_path.name} spatial shape mismatch")
                if "shape" in entry and list(feat.shape[:3]) != entry["shape"]:
                    raise ValueError(f"payload {npz_path.name} shape != manifest")
                if 0 not in z or 0 not in x or 0 not in y:
                    raise ValueError(f"payload {npz_path.name} missing 0 coordinate")
                center = [list(z).index(0), list(x).index(0), list(y).index(0)]
                if "center" in entry and center != entry["center"]:
                    raise ValueError(f"payload {npz_path.name} center != manifest")
                if expected_n_features is not None and feat.shape[-1] != expected_n_features:
                    raise ValueError(f"payload {npz_path.name} channel count mismatch")
                if "feature_names" in data and data["feature_names"] is not None:
                    npz_names = [str(n) for n in data["feature_names"]]
                    if manifest_data.get("feature_names") is not None and npz_names != list(manifest_data["feature_names"]):
                        raise ValueError(f"payload {npz_path.name} feature_names != manifest")
                    if expected_feature_names is not None and npz_names != list(expected_feature_names):
                        raise ValueError(f"payload {npz_path.name} feature_names != expected")

                computed_hash = compute_array_hash(feat)
                if "content_hash" in entry and entry["content_hash"] != computed_hash:
                    raise ValueError(f"payload {npz_path.name} content_hash mismatch")
                if "content_hash" in data and str(data["content_hash"]) != computed_hash:
                    raise ValueError(f"payload {npz_path.name} embedded content_hash mismatch")


def resolve_synthetic_manifest_path(
    tables_path_or_dir: "Path | str",
    fold: int | None = None,
) -> tuple[Path, Path]:
    """Resolve ``(manifest_file, directory)`` from a manifest path or directory."""
    target = Path(tables_path_or_dir)
    if target.is_file():
        return target, target.parent
    if not target.is_dir():
        raise FileNotFoundError(f"synthetic tables path does not exist: {target}")

    if fold is not None:
        for sub in (f"fold{fold}", f"fold_{fold}"):
            candidate = target / sub / "manifest.json"
            if candidate.is_file():
                return candidate, candidate.parent

    candidate_root = target / "manifest.json"
    if candidate_root.is_file():
        return candidate_root, target

    raise FileNotFoundError(
        f"no manifest.json found under {target} (checked root and fold{fold if fold is not None else ''})"
    )


def load_synthetic_tables(
    tables_path_or_dir: "Path | str",
    *,
    fold_train_ids: list[str] | None = None,
    fold_held_out_ids: list[str] | None = None,
    fold_val_ids: list[str] | None = None,
    expected_feature_names: list[str] | None = None,
    n_features: int | None = None,
    fold: int | None = None,
    parent_tables: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Load and validate all synthetic tables for one fold."""
    manifest_file, directory = resolve_synthetic_manifest_path(tables_path_or_dir, fold=fold)
    manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
    if fold is not None and manifest_data.get("fold") != fold:
        raise ValueError("synthetic manifest fold does not match the active fold")

    validate_synthetic_manifest(
        manifest_data,
        fold_train_ids=fold_train_ids,
        fold_held_out_ids=fold_held_out_ids,
        fold_val_ids=fold_val_ids,
        expected_feature_names=expected_feature_names,
        n_features=n_features,
        directory=directory,
        parent_tables=parent_tables,
    )

    tables: dict[str, dict[str, Any]] = {}
    for entry in manifest_data["synthetic_grids"]:
        gid = entry["grid_id"]
        fn = entry.get("filename") or f"{gid}.npz"
        npz_path = directory / fn
        with np.load(npz_path, allow_pickle=True) as data:
            feat = np.asarray(data["features"], dtype=np.float32)
            scale = np.asarray(data["local_scale"], dtype=np.float32)
            feat.flags.writeable = False
            scale.flags.writeable = False

            tables[gid] = {
                "features": feat,
                "local_scale": scale,
                "z_vals": np.asarray(data["z_vals"], dtype=np.int64),
                "x_vals": np.asarray(data["x_vals"], dtype=np.int64),
                "y_vals": np.asarray(data["y_vals"], dtype=np.int64),
                "parent_a": str(data["parent_a"]) if "parent_a" in data else entry.get("parent_a"),
                "parent_b": str(data["parent_b"]) if "parent_b" in data else entry.get("parent_b"),
                "weight": float(data["weight"]) if "weight" in data else float(entry.get("weight", 0.5)),
                "parent_a_crop": entry.get("parent_a_crop"),
                "parent_b_crop": entry.get("parent_b_crop"),
                "parent_a_hash": entry.get("parent_a_hash"),
                "parent_b_hash": entry.get("parent_b_hash"),
                "content_hash": entry.get("content_hash"),
            }
    return tables
