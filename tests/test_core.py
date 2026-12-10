"""Core offline unit tests for sem_fastgym, baselines, and ONNX deployment."""

from __future__ import annotations

from dataclasses import replace
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from baselines import bench
from baselines.episode import Episode, LeftArea, OutOfFrames
from baselines.mapfost_method import family as mapfost_family
from baselines.methods import coordinate_sweep, hill_climb, quadratic_line_search, stop_at_start
from sem_fastgym.actions import Action, get_action_set
from sem_fastgym.agent.config import RunConfig
from sem_fastgym.agent.env_factory import EnvFactory
from sem_fastgym.dataset import (
    list_grid_ids,
    load_image,
    load_volume_manifest,
    parse_offsets,
    split_grids,
)
from sem_fastgym.env import PlainTrajectoryWrapper, SEMGridEnv, build_grids
from sem_fastgym.feature_aug import LogContrastNoiseWrapper, measure_log_response
from sem_fastgym.features import (
    DEFAULT_POLAR_CONFIG,
    ObservationNormalizer,
    PolarConfig,
    fft_polar_features,
    steer_lmin,
)
from sem_fastgym.interpolation import INTERPOLATION_WEIGHTS, blend_grid_pair
from sem_fastgym.oob_synth import GridImages, GridSynth, fit_grid
from sem_fastgym.rewards import OracleRewardConfig, calculate_oracle_reward, manhattan_index_distance

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_afas_module():
    spec = importlib.util.spec_from_file_location(
        "afas_rl_v2_test", REPO_ROOT / "scripts" / "afas_rl_v2.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_actions_full13():
    aset = get_action_set("full13")
    assert aset.n_actions == 13
    assert aset.stop_id == int(Action.STOP)
    assert aset.to_action(0) is Action.STOP
    assert aset.move(1) == ("Z", -2)
    assert aset.move(12) == ("Y", 2)


def test_dataset_discovery_and_manifest(synthetic_dataset: Path):
    assert parse_offsets("img_Z-80_X60_Y0.png") == (-80, 60, 0)
    assert parse_offsets("F_40_X_-60_Y_120.tif") == (40, -60, 120)
    with pytest.raises(ValueError):
        parse_offsets("bad_name.png")

    gids = list_grid_ids(synthetic_dataset)
    assert gids == ["vol_01", "vol_02", "vol_03"]

    manifest = load_volume_manifest(synthetic_dataset)
    assert manifest["vol_01"]["magnification_x"] == 10000
    assert manifest["vol_02"]["magnification_x"] == 20000
    assert manifest["vol_03"]["magnification_x"] is None

    split = split_grids(gids, seed=0)
    assert sorted(split.train + split.val + split.test) == gids
    assert set(split.train).isdisjoint(split.val)
    assert set(split.train).isdisjoint(split.test)


def test_features_and_polar_roundtrip(synthetic_dataset: Path, tmp_path: Path):
    cfg = DEFAULT_POLAR_CONFIG
    assert cfg.feature_names == ("steer_lmin_s2", "polar_total")
    rebuilt = PolarConfig.from_dict(cfg.to_dict())
    assert rebuilt == cfg

    grids = build_grids(synthetic_dataset)
    center = load_image(grids["vol_01"].path(0, 0, 0))
    defocused = load_image(grids["vol_01"].path(80, 120, 120))
    f_center = fft_polar_features(center, polar=cfg)
    f_defoc = fft_polar_features(defocused, polar=cfg)

    assert f_center.shape == (2,)
    assert np.all(np.isfinite(f_center)) and np.all(f_center > 0)
    assert steer_lmin(center) > steer_lmin(defocused)
    assert f_center[0] > f_defoc[0] and f_center[1] > f_defoc[1]

    norm = ObservationNormalizer.fit(np.log(np.vstack([f_center, f_defoc])))
    z = norm.transform(np.log(f_center))
    assert z.shape == (2,) and np.all(np.isfinite(z))
    norm_path = tmp_path / "norm.json"
    norm.save(norm_path)
    loaded_norm = ObservationNormalizer.load(norm_path)
    assert loaded_norm.mean.tolist() == pytest.approx(norm.mean.tolist())


def test_rewards_monotonic_and_terminal():
    cfg = OracleRewardConfig()
    center = (2, 2, 2)
    assert manhattan_index_distance((0, 0, 0), (2, -1, 1)) == 4

    r_closer = calculate_oracle_reward((0, 2, 2), (1, 2, 2), center, Action.FOCUS_POS_FINE, False, cfg)
    r_farther = calculate_oracle_reward((1, 2, 2), (0, 2, 2), center, Action.FOCUS_NEG_FINE, False, cfg)
    assert r_closer.reward > r_farther.reward

    r_ok = calculate_oracle_reward(center, center, center, Action.STOP, False, cfg)
    r_bad = calculate_oracle_reward((0, 2, 2), (0, 2, 2), center, Action.STOP, False, cfg)
    assert r_ok.success is True and r_ok.reward > 0
    assert r_bad.success is False and r_bad.reward < 0


def test_env_and_plain47_wrapper(synthetic_dataset: Path):
    env = SEMGridEnv(
        dataset_root=synthetic_dataset,
        grid_ids=["vol_01", "vol_02"],
        action_set="full13",
        max_steps=20,
        out_of_bounds="block",
    )
    wrapped = PlainTrajectoryWrapper(
        env,
        mean=[3.5, 15.0],
        std=[1.0, 0.5],
        history_length=5,
        relative=True,
        ratio=True,
        filled=False,
    )
    assert wrapped.observation_space.shape == (47,)

    obs, info = wrapped.reset(seed=0, options={"grid_id": "vol_01", "start": (-40, -60, -60)})
    assert obs.shape == (47,)
    assert np.all(np.isfinite(obs))
    assert info["z_index"] == 1 and info["x_index"] == 1 and info["y_index"] == 1
    # All 6 neighbour visited flags start at 0
    for n_idx in range(6):
        assert obs[4 + n_idx * 3] == 0.0

    # Take a +Z fine step (action 3 -> Z +1)
    obs1, reward1, term1, trunc1, info1 = wrapped.step(3)
    assert obs1.shape == (47,) and np.all(np.isfinite(obs1))
    assert not term1 and not trunc1
    assert info1["z_index"] == 2
    # Neighbour -Z (direction index 0) is now visited because we just came from it
    assert obs1[4] == 1.0

    obs2, _, term2, _, _ = wrapped.step(0)  # STOP
    assert obs2.shape == (47,)
    assert term2 is True
    wrapped.close()


def test_interpolation_and_oob_synth(synthetic_dataset: Path, synthetic_feature_tables: Path):
    def _load(name: str) -> dict:
        with np.load(synthetic_feature_tables / f"{name}.npz", allow_pickle=True) as z:
            return {k: z[k] for k in z.files}

    a = _load("vol_01")
    b = _load("vol_02")
    blend = blend_grid_pair("vol_01", a, "vol_02", b, INTERPOLATION_WEIGHTS[2], 2)
    assert blend["features"].shape == a["features"].shape
    assert np.all(np.isfinite(blend["features"])) and np.all(blend["features"] > 0)

    gi = GridImages(synthetic_dataset, "vol_01")
    fit = fit_grid(gi, exclude_outer=False)
    synth = GridSynth(gi, fit)
    img_oob, info = synth.frame((3, 0, 0))
    assert img_oob.shape == (160, 160)
    assert img_oob.dtype == np.uint8
    assert info["real"] is False and info["steps_outside"] == 1

    stats = measure_log_response(synthetic_feature_tables, ["vol_01", "vol_02"], channel=0)
    assert stats["contrast_sd"] >= 0.0 and stats["noise_sd"] >= 0.0


def test_env_factory_and_config_roundtrip(
    synthetic_dataset: Path, synthetic_feature_tables: Path
):
    cfg = RunConfig(
        dataset_path=str(synthetic_dataset),
        feature_tables_path=str(synthetic_feature_tables),
        out_of_bounds="block",
        oob_tables_path=None,
        area_margin=None,
        val_grids=("vol_03",),
        total_timesteps=512,
    )
    cfg2 = RunConfig.from_dict(cfg.to_dict())
    assert cfg2.net_arch == cfg.net_arch
    assert PolarConfig.from_dict(cfg2.polar) == DEFAULT_POLAR_CONFIG

    factory = EnvFactory.from_explicit_split(cfg, train=["vol_01", "vol_02"], val=["vol_03"])
    assert factory.observation_layout()["observation_dim"] == 47
    eval_env = factory.make_eval_env("val")
    obs, _ = eval_env.reset(seed=0)
    assert obs.shape == (47,) and np.all(np.isfinite(obs))
    eval_env.close()


def test_baselines_episode_and_classical_methods(
    synthetic_dataset: Path, synthetic_feature_tables: Path, monkeypatch: pytest.MonkeyPatch
):
    with np.load(synthetic_feature_tables / "vol_01.npz") as z:
        feat = np.array(z["features"])
    score = feat[..., 0].astype(np.float64)
    table = {
        "grid_shape": np.array(score.shape, dtype=np.int64),
        "margin": np.array(0, dtype=np.int64),
        "measure__variance": score,
        "measure__variance_med3": score,
        "measure__steer_lmin_s2": score,
    }
    ep = Episode(table, start=(0, 0, 0), budget=10, accounting="steps")
    assert ep.pos == (0, 0, 0)
    with pytest.raises(LeftArea):
        ep.value("measure__variance", (-1, 0, 0))

    ep_budget = Episode(table, start=(0, 0, 0), budget=2, accounting="steps")
    ep_budget.value("measure__variance", (0, 0, 1))
    with pytest.raises(OutOfFrames):
        ep_budget.value("measure__variance", (0, 1, 0))

    rng = np.random.default_rng(0)
    ep_stop = Episode(table, start=(0, 0, 0), budget=25, accounting="steps")
    assert stop_at_start(ep_stop, {}, rng) == (0, 0, 0)

    ep_hc = Episode(table, start=(1, 1, 1), budget=40, accounting="steps")
    final_hc = hill_climb(ep_hc, {"measure": "variance", "steps": (1,)}, rng)
    assert final_hc == (2, 2, 2)

    ep_qls = Episode(table, start=(1, 1, 1), budget=40, accounting="steps")
    final_qls = quadratic_line_search(ep_qls, {"measure": "variance", "offsets": (-1, 1)}, rng)
    assert all(0 <= c < 5 for c in final_qls)

    ep_sw = Episode(table, start=(1, 1, 1), budget=40, accounting="steps")
    final_sw = coordinate_sweep(ep_sw, {"passes": 1, "w": 1}, rng)
    assert all(0 <= c < 5 for c in final_sw)

    # MAPFoSt magnification family reads volumes.csv (never regex-parses volume names)
    prev = bench.active()
    from baselines import mapfost_method

    monkeypatch.setattr(bench, "active", lambda: replace(prev, dataset=synthetic_dataset))
    mapfost_method._MANIFEST_CACHE.clear()
    assert mapfost_family("vol_01") == "10000x"
    assert mapfost_family("vol_02") == "20000x"
    assert mapfost_family("vol_03") == "unrecorded"
    mapfost_method._MANIFEST_CACHE.clear()


def test_afas_rl_v2_self_check_and_observation_parity(synthetic_dataset: Path):
    afas = _load_afas_module()
    assert afas.self_check() == 0

    policy = afas.RLPolicy()
    builder = afas.ObservationBuilder(policy.meta)
    nd = policy.meta["normalizer"]
    norm = ObservationNormalizer(nd["mean"], nd["std"], nd["eps"])

    # Verify exact numerical parity between PlainTrajectoryWrapper and afas_rl_v2.ObservationBuilder
    env = SEMGridEnv(
        dataset_root=synthetic_dataset,
        grid_ids=["vol_01"],
        action_set="full13",
        max_steps=20,
        out_of_bounds="block",
    )
    wrapped = PlainTrajectoryWrapper(
        env,
        mean=norm.mean,
        std=norm.std + norm.eps,
        history_length=5,
        relative=True,
        ratio=True,
        filled=False,
    )
    obs_env, _ = wrapped.reset(seed=0, options={"grid_id": "vol_01", "start": (-40, -60, -60)})
    grids = build_grids(synthetic_dataset)
    grid = grids["vol_01"]

    def _raw_feat_at(iz: int, ix: int, iy: int) -> np.ndarray:
        img = load_image(grid.path(grid.z_vals[iz], grid.x_vals[ix], grid.y_vals[iy]))
        return policy.features(img)

    obs_dep = builder.build(_raw_feat_at(1, 1, 1), last_action=None)
    np.testing.assert_allclose(obs_dep, obs_env, rtol=1e-5, atol=1e-5)

    # Test past 5 steps (history ring eviction) + coarse +/-2 moves
    for action in (3, 7, 11, 2, 6, 4, 8, 12, 1, 5):
        obs_env, _, _, _, info = wrapped.step(action)
        obs_dep = builder.build(
            _raw_feat_at(info["z_index"], info["x_index"], info["y_index"]),
            last_action=action,
            step_delta=(0, 0, 0) if info.get("invalid_action") else None,
        )
        np.testing.assert_allclose(obs_dep, obs_env, rtol=1e-5, atol=1e-5)
    wrapped.close()

    # Verify run_rl_pipeline against a mock SEMInterface (zero hardware, zero settle delay)
    class MockSEM:
        def __init__(self):
            self.z = 30000.0 + grid.z_vals[1]
            self.fine = 0.0
            self.sx = float(grid.x_vals[1])
            self.sy = float(grid.y_vals[1])

        def get_focus(self):
            return self.z, self.fine

        def set_focus_safe(self, coarse_dac, fine_dac):
            self.z, self.fine = float(coarse_dac), float(fine_dac)

        def get_stigmation(self):
            return self.sx, self.sy

        def set_stigmation(self, stig_x_dac, stig_y_dac):
            self.sx, self.sy = float(stig_x_dac), float(stig_y_dac)

        def get_mag(self):
            return 20000.0

    mock = MockSEM()
    old_cfg = dict(afas.CONFIG)
    try:
        afas.CONFIG.update(
            {
                "Z_STEP_DAC": 40.0,
                "STIG_STEP_DAC": 60.0,
                "MAX_STEPS_TO_TAKE": 8,
                "SETTLE_T_MIN": 0.0,
                "SETTLE_ALPHA": 0.0,
                "VERBOSE": False,
            }
        )

        def grab(_roi):
            iz = int(np.clip(round((mock.z - 30000.0) / 40.0) + 2, 0, 4))
            ix = int(np.clip(round(mock.sx / 60.0) + 2, 0, 4))
            iy = int(np.clip(round(mock.sy / 60.0) + 2, 0, 4))
            return load_image(grid.path(grid.z_vals[iz], grid.x_vals[ix], grid.y_vals[iy]))

        stats: dict = {}
        final_z, final_sx, final_sy = afas.run_rl_pipeline(
            mock, roi_coords=None, grab_image_fn=grab, stats=stats
        )
        assert np.isfinite([final_z, final_sx, final_sy]).all()
        assert stats["stop_reason"] in ("agent_stop", "max_steps")
        assert 0 <= stats["moves"] <= 8
    finally:
        afas.CONFIG.clear()
        afas.CONFIG.update(old_cfg)


def test_open_world_left_area_and_feature_aug(
    synthetic_dataset: Path, synthetic_feature_tables: Path
):
    with np.load(synthetic_feature_tables / "vol_01.npz") as z:
        interior = np.array(z["features"], dtype=np.float32)
    margin = 2
    padded = np.pad(
        interior,
        ((margin, margin), (margin, margin), (margin, margin), (0, 0)),
        mode="edge",
    )

    env = SEMGridEnv(
        dataset_root=synthetic_dataset,
        grid_ids=["vol_01"],
        action_set="full13",
        max_steps=20,
        out_of_bounds="infinite_bound_beam",
        area_margin=1,
    )
    env.set_out_of_bounds_tables({"vol_01": (padded, margin)})
    aug_env = LogContrastNoiseWrapper(env, contrast_sd=[0.2, 0.2], noise_sd=[0.02, 0.02], seed=0)

    obs0, _ = aug_env.reset(seed=0, options={"grid_id": "vol_01", "start": (80, 0, 0)})
    assert obs0.shape == (2,) and np.all(obs0 > 0) and np.all(np.isfinite(obs0))

    # Step +1 outside recorded lattice (within area_margin=1) -> allowed, out_of_bounds=True
    obs1, _, term1, trunc1, info1 = aug_env.step(3)
    assert obs1.shape == (2,) and np.all(obs1 > 0)
    assert not term1 and not trunc1 and info1["out_of_bounds"] is True

    # Step +1 again (exceeds area_margin=1) -> terminates immediately with left_area=True
    _, _, term2, trunc2, info2 = aug_env.step(3)
    assert term2 is True and not trunc2 and info2.get("left_area") is True
    aug_env.close()


def test_synthetic_oob_tables_fold_and_parent_dir(
    synthetic_feature_tables: Path, tmp_path: Path
):
    import json

    from sem_fastgym.agent.env_factory import synthetic_oob_tables

    def _load(gid: str) -> dict:
        with np.load(synthetic_feature_tables / f"{gid}.npz", allow_pickle=True) as z:
            return {k: z[k] for k in z.files}

    a, b = _load("vol_01"), _load("vol_02")
    blend = blend_grid_pair("vol_01", a, "vol_02", b, INTERPOLATION_WEIGHTS[2], 2)
    margin = 2
    parent_oob = {
        gid: (
            np.pad(
                tbl["features"],
                ((margin, margin), (margin, margin), (margin, margin), (0, 0)),
                mode="edge",
            ),
            margin,
        )
        for gid, tbl in (("vol_01", a), ("vol_02", b))
    }

    root_dir = tmp_path / "synth_root"
    fold_dir = root_dir / "fold0"
    fold_dir.mkdir(parents=True)
    manifest = {
        "fold": 0,
        "synthetic_grids": [
            {
                "grid_id": blend["grid_id"],
                "parent_a": blend["parent_a"],
                "parent_b": blend["parent_b"],
                "parent_a_crop": blend["parent_a_crop"],
                "parent_b_crop": blend["parent_b_crop"],
                "weight": blend["weight"],
            }
        ],
    }
    (fold_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    synth_feats = {blend["grid_id"]: blend["features"]}
    for path_arg in (fold_dir, root_dir):
        oob = synthetic_oob_tables(path_arg, parent_oob, synth_feats, fold=0)
        assert blend["grid_id"] in oob
        arr, m = oob[blend["grid_id"]]
        assert m == margin
        assert arr.shape[:3] == tuple(s + 2 * margin for s in blend["features"].shape[:3])
