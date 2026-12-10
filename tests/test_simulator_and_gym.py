"""Unit and real-data tests for the public SEMSimulator, SEMFastGym, and evaluate_controller API."""

from __future__ import annotations

import csv
import importlib.util
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import sem_fastgym
from sem_fastgym import (
    EpisodeDone,
    SEMFastGym,
    SEMSimulator,
    evaluate_controller,
)
from sem_fastgym.oob_synth import load_bundled_fit

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_DATA = REPO_ROOT / "data" / "sem_fastgym_v1"


def _load_afas_module():
    spec = importlib.util.spec_from_file_location(
        "afas_rl_v2_sim_test", REPO_ROOT / "scripts" / "afas_rl_v2.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_simulator_core_zero_leakage_and_open_world(synthetic_dataset: Path, tmp_path: Path):
    sim = SEMSimulator(
        synthetic_dataset,
        volume_id="vol_01",
        max_steps=5,
        open_world_margin=1,
        oob_fit_cache=tmp_path / "fits",
    )
    img0 = sim.reset(start=(2, 0, 0))
    assert img0.shape == (160, 160) and img0.dtype == np.uint8
    assert sim.steps == 1 and sim.steps_remaining == 4
    assert sim.rel_pos == (0, 0, 0)
    assert sim.done is False

    # Move +1 outside recorded lattice (2 -> 3, within open_world_margin=1)
    img1, done1, info1 = sim.step(dz=1)
    assert img1.shape == (160, 160) and img1.dtype == np.uint8
    assert done1 is False
    assert info1["out_of_bounds"] is True
    assert info1["rel_pos"] == (1, 0, 0)
    assert "final_distance" not in info1 and "success" not in info1

    # Move +1 again (3 -> 4, exceeds open_world_margin=1) -> left_area immediately
    _, done2, info2 = sim.step(dz=1)
    assert done2 is True
    assert sim.outcome == "left_area"
    assert info2["left_area"] is True and info2["success"] is False
    assert sim.result is not None and sim.result.final_distance == 4

    with pytest.raises(EpisodeDone):
        sim.step(dz=-1)


def test_simulator_budget_stop_and_acquire(synthetic_dataset: Path):
    sim = SEMSimulator(
        synthetic_dataset,
        volume_id="vol_01",
        max_steps=3,
        open_world_margin=None,
    )
    sim.reset(start=(-1, -1, 0))
    # Move 1 -> (0, -1, 0), steps == 2
    _, done1, _ = sim.move_to(1, 0, 0)
    assert not done1 and sim.steps == 2
    # Move 2 -> (0, 0, 0), steps == 3 (at budget, still allowed to inspect & stop!)
    _, done2, _ = sim.move_to(1, 1, 0)
    assert not done2 and sim.steps == 3 and sim.steps_remaining == 0
    res = sim.stop()
    assert res.success is True and res.outcome == "success" and res.steps == 3

    # Attempting an acquisition past max_steps truncates cleanly and raises EpisodeDone via acquire()
    sim.reset(start=(-1, -1, 0))
    img_a = sim.acquire(1, 0, 0)  # step 2
    assert img_a.shape == (160, 160)
    img_b = sim.acquire(1, 1, 0)  # step 3
    assert img_b.shape == (160, 160)
    with pytest.raises(EpisodeDone) as exc_info:
        sim.acquire(0, 0, 0)  # step 4 > max_steps=3 -> truncated
    assert exc_info.value.result.outcome == "truncated"
    assert exc_info.value.result.steps == 3


def test_simulator_drives_afas_rl_v2_directly(synthetic_dataset: Path):
    afas = _load_afas_module()
    sim = SEMSimulator(
        synthetic_dataset,
        volume_id="vol_01",
        max_steps=10,
        open_world_margin=None,
    )
    sim.reset(start=(-1, -1, -1))
    old_cfg = dict(afas.CONFIG)
    try:
        afas.CONFIG.update(
            {
                "Z_STEP_DAC": 40.0,
                "STIG_STEP_DAC": 60.0,
                "MAX_STEPS_TO_TAKE": 6,
                "SETTLE_T_MIN": 0.0,
                "SETTLE_ALPHA": 0.0,
                "VERBOSE": False,
            }
        )
        stats: dict = {}
        afas.run_rl_pipeline(sim, grab_image_fn=sim.grab_image, stats=stats)
        res = sim.stop()
        assert res.steps == 1 + stats["moves"]
        assert res.outcome in ("success", "wrong_stop", "truncated", "left_area")
    finally:
        afas.CONFIG.clear()
        afas.CONFIG.update(old_cfg)


def test_sem_fastgym_gymnasium_compliance_and_modes(synthetic_dataset: Path):
    # Default raw image HWC + discrete13 + gym.make registration
    env = gym.make(
        "SEM-FASTGym-v1",
        dataset_root=synthetic_dataset,
        volume_ids=["vol_01", "vol_02"],
        open_world_margin=None,
        max_steps=15,
    )
    assert env.observation_space.shape == (160, 160, 1)
    assert env.observation_space.dtype == np.uint8
    assert env.action_space.n == 13
    check_env(env.unwrapped, skip_render_check=True)
    env.close()

    # Continuous delta_box + CHW image format
    env_box = SEMFastGym(
        synthetic_dataset,
        volume_id="vol_01",
        open_world_margin=None,
        image_format="chw",
        action_mode="delta_box",
        max_steps=15,
    )
    assert env_box.observation_space.shape == (1, 160, 160)
    check_env(env_box, skip_render_check=True)
    obs, _ = env_box.reset(seed=0, options={"start": (0, 0, 0)})
    assert obs.shape == (1, 160, 160)
    # Positive 4th coordinate triggers STOP at (0, 0, 0) -> success
    _, reward, term, trunc, info = env_box.step(np.array([0.0, 0.0, 0.0, 0.8], dtype=np.float32))
    assert term is True and trunc is False and info["success"] is True and reward > 0
    env_box.close()

    # Custom obs_fn + custom reward_fn + 2d features
    env_custom = SEMFastGym(
        synthetic_dataset,
        volume_id="vol_01",
        open_world_margin=None,
        obs_fn=lambda img: np.array([float(img.mean()), float(img.var())], dtype=np.float32),
        reward_fn=lambda d: 1.0 if d["success"] else -0.1,
    )
    assert env_custom.observation_space.shape == (2,)
    obs_c, _ = env_custom.reset(options={"start": (0, 0, 0)})
    assert obs_c.shape == (2,) and np.all(np.isfinite(obs_c))
    _, r_c, term_c, _, _ = env_custom.step(0)
    assert term_c is True and r_c == pytest.approx(1.0)
    env_custom.close()


def test_evaluate_controller_simulator_and_gym(synthetic_dataset: Path, tmp_path: Path):
    # Simple greedy variance hill-climber written directly against SEMSimulator
    def greedy_var(sim: SEMSimulator) -> None:
        best_pos = (0, 0, 0)
        best_v = float(sim.image.astype(np.float64).var())
        for axis in range(3):
            for sign in (-1, 1):
                cand = list(best_pos)
                cand[axis] += sign
                img = sim.acquire(*cand)
                v = float(img.astype(np.float64).var())
                if v > best_v:
                    best_v = v
                    best_pos = tuple(cand)
        sim.acquire(*best_pos)
        sim.stop()

    csv_path = tmp_path / "eval_sim.csv"
    summary = evaluate_controller(
        greedy_var,
        synthetic_dataset,
        volumes=["vol_01"],
        max_steps=20,
        open_world_margin=None,
        max_starts_per_volume=8,
        seed=0,
        save_csv=csv_path,
    )
    assert summary["n_episodes"] == 8
    assert summary["n_volumes"] == 1
    assert 0.0 <= summary["exact_success"] <= 1.0
    assert csv_path.is_file()
    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 8

    # Gym policy mode (callable & SB3-like .predict object)
    class StopPolicy:
        def predict(self, obs, deterministic=True):
            assert obs.shape == (160, 160, 1)
            return 0, None

    gym_summary = evaluate_controller(
        StopPolicy(),
        synthetic_dataset,
        volumes=["vol_01"],
        max_steps=10,
        open_world_margin=None,
        max_starts_per_volume=5,
        seed=0,
    )
    assert gym_summary["n_episodes"] == 5
    assert gym_summary["mean_steps"] == pytest.approx(1.0)


@pytest.mark.real_data
def test_real_dataset_instant_open_world_and_bundled_fits():
    if not (REAL_DATA / "volumes.csv").is_file():
        pytest.skip("SEM-FASTGym V1.0 dataset not extracted under data/sem_fastgym_v1")

    # Verify all 40 bundled fits load cleanly
    for i in range(1, 41):
        fit = load_bundled_fit(f"vol_{i:02d}")
        assert fit is not None and fit.theta.shape == (3,)

    # Instant open_world_margin=2 synthesis on real vol_01 without any precomputation
    t0 = time.perf_counter()
    sim = SEMSimulator(REAL_DATA, volume_id="vol_01", max_steps=50, open_world_margin=2)
    img0 = sim.reset(start=(3, 0, 0))
    img_oob, done, info = sim.step(dz=1)  # 1 step outside vol_01's 7x7x7 lattice
    elapsed = time.perf_counter() - t0
    assert img0.shape == (388, 388) and img_oob.shape == (388, 388)
    assert img_oob.dtype == np.uint8
    assert done is False and info["out_of_bounds"] is True
    assert elapsed < 3.0, f"bundled open-world synthesis took too long: {elapsed:.2f}s"

    # Verify bundled fits also work instantaneously through SEMFastGym
    env = sem_fastgym.SEMFastGym(REAL_DATA, volume_id="vol_01", max_steps=50, open_world_margin=2)
    obs, _ = env.reset(seed=0, options={"start": (3, 0, 0)})
    assert obs.shape == (388, 388, 1)
    obs2, _, term, trunc, info2 = env.step(3)  # +Z fine -> out_of_bounds=True, within margin
    assert obs2.shape == (388, 388, 1) and not term and not trunc and info2["out_of_bounds"] is True
    env.close()
