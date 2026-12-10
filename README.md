# SEM-FASTGym

[![Dataset DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25042491.svg)](https://doi.org/10.5281/zenodo.25042491)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Dataset License: CC BY 4.0](https://img.shields.io/badge/Dataset%20License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

**SEM-FASTGym** (**S**canning **E**lectron **M**icroscope **F**ocus and **A**stigmatism **S**earch & **T**uning **Gym**) is a public benchmark dataset, offline Gymnasium environment, 13-baseline evaluation suite, and reinforcement learning (RL) agent for simultaneous autofocus and autostigmation on a scanning electron microscope.

The repository ships the complete `sem_fastgym` environment and PPO training pipeline, all 13 benchmark baselines under `baselines/`, a ready-to-run pretrained ONNX deployment bundle (`pretrained/plain47_64_64_32/`), and a hardware-agnostic live microscope controller (`scripts/afas_rl_v2.py`). The accompanying **SEM-FASTGym V1.0** dataset (40 real focus-stigmation volumes, 25,346 8-bit grayscale `388 × 388` micrographs across 10 materials science specimens, 3,500×–40,000× where recorded) is hosted on Zenodo under DOI [`10.5281/zenodo.25042491`](https://doi.org/10.5281/zenodo.25042491).

## Benchmark Results (5-Fold Cross-Validation, 40 Volumes)

Every method is evaluated exhaustively from all 25,346 recorded starting coordinates across the canonical 5-fold volume split ([`configs/folds_cv5.json`](configs/folds_cv5.json), 32 train / 8 held-out test volumes per fold) under a strict step-counted open-world harness with a 2-step Gaussian MTF beam-model boundary margin. Exact success requires stopping on the expert-tuned center `(0, 0, 0)`.

| Method | Exact success (cap 50) | Exact success (cap 25) | Mean steps (cap 50) | Failure dist. (cap 50) |
| :--- | :---: | :---: | :---: | :---: |
| Stop at start | 0.002 | 0.002 | 1.0 | 6.26 |
| Random sampling | 0.087 | 0.018 | 50.0 | 3.07 |
| Fixed-step sweep (Batten 2000) | 0.374 | 0.144 | 30.0 | 4.36 |
| Greedy hill climbing | 0.708 | 0.096 | 37.6 | 2.36 |
| Quadratic line search | 0.788 | 0.128 | 28.0 | 5.52 |
| Nelder–Mead (Rudnaya 2011) | 0.372 | 0.083 | 28.6 | 5.17 |
| FFT sectors (Ong 1997) | 0.201 | 0.195 | 37.8 | 3.54 |
| MAPFoSt (Binding 2013) | 0.074 | 0.074 | 9.3 | 3.20 |
| BEACON (GP-BO, Pattison 2025) | 0.246 | 0.116 | 22.8 | 11.18 |
| GP regression (exploitation only) | 0.157 | 0.157 | 10.3 | 4.72 |
| DeepFocus (focus-pair CNN, Schubert 2024) | 0.011 | 0.011 | 5.9 | 6.99 |
| Imitation (DAgger) | 0.448 | 0.418 | 15.1 | 2.17 |
| Imitation (DAgger) + augmentation | 0.490 | 0.481 | 12.2 | 1.78 |
| **RL agent (this work, `plain47` `[64, 64, 32]`)** | **0.805 ± 0.005** | **0.661 ± 0.006** | **22.6** | **2.48** |

## Installation

Python 3.11+ is required. Training the lightweight `[64, 64, 32]` PPO policy runs on CPU (no GPU needed; PyTorch GPU is only helpful for the optional DeepFocus CNN baseline).

```bash
git clone https://github.com/zzy-kevin/SEM-FASTGym.git
cd SEM-FASTGym

# Option A: pip editable install (core + RL agent + ONNX deploy + baselines + tests)
pip install -e ".[dev]"

# Option B: conda environment
conda env create -f environment.yml
conda activate sem-fastgym
pip install -e . --no-deps
```

For inference-only deployment on a microscope control PC (no PyTorch, Gymnasium, or Stable-Baselines3 needed), install only the minimal runtime dependencies:

```bash
pip install numpy opencv-python onnxruntime
```

## Quickstart: Pretrained ONNX Policy (No Dataset Required)

The pretrained all-40 deployment bundle is committed directly in [`pretrained/plain47_64_64_32/`](pretrained/plain47_64_64_32/) (`policy.onnx`, `deploy_meta.json`, `bundle_check.json`, ~40 KB total). Verify the full observation and ONNX inference pipeline offline with:

```bash
python scripts/afas_rl_v2.py --self-check
```

To drive any SEM (Hitachi, ZEISS, Thermo Fisher, JEOL, etc.) or an offline simulator, implement the 5-method `SEMInterface` protocol (`get_focus`, `set_focus_safe`, `get_stigmation`, `set_stigmation`, `get_mag`) and supply an image capture callback `grab_image_fn(roi_coords) -> np.ndarray`:

```python
import sys
sys.path.insert(0, "/path/to/SEM-FASTGym/scripts")  # or copy afas_rl_v2.py + pretrained/ to your control PC
from afas_rl_v2 import CONFIG, run_rl_pipeline

# Optional: override explicit DAC step sizes for your microscope/beam settings
CONFIG["Z_STEP_DAC"] = 40.0
CONFIG["STIG_STEP_DAC"] = 60.0

stats = {}
final_z, final_sx, final_sy = run_rl_pipeline(
    sem=my_sem_adapter,
    grab_image_fn=my_grab_image,
    roi_coords=None,
    stats=stats,
)
print(stats)
```

## Dataset Download (SEM-FASTGym V1.0)

Download `SEM-FASTGym_v1.0.zip` (~2.50 GB) from Zenodo (`10.5281/zenodo.25042491`), verify its checksum reported by Zenodo, and extract into `data/sem_fastgym_v1/`:

```bash
python scripts/download_dataset.py
```

If you have already downloaded `SEM-FASTGym_v1.0.zip` manually, point `--local-zip` at it:

```bash
python scripts/download_dataset.py --local-zip /path/to/SEM-FASTGym_v1.0.zip
```

The extracted dataset contains 40 sequentially numbered volumes (`vol_01/` through `vol_40/`), a standardized 10-column `dataset_labels.csv` inside each volume (`filename,iz,ix,iy,dZ,dSx,dSy,abs_Z,abs_Sx,abs_Sy`), and a top-level manifest [`volumes.csv`](https://doi.org/10.5281/zenodo.25042491) with acquisition dates, lattice dimensions, DAC step sizes, and nominal magnification (where recorded). The canonical 5-fold cross-validation split used for the benchmark tables lives in this repository at [`configs/folds_cv5.json`](configs/folds_cv5.json).

## Reproducing the Paper

All scripts run from the repository root and write derived caches, models, CSVs, and figures under `outputs/` (which is `.gitignore`d). On multi-core CPUs, keep `OMP_NUM_THREADS=1` (handled automatically by the orchestration scripts).

### 1. Precompute Feature, Open-World OOB, and Synthetic Blend Tables

```bash
# Extract [steer_lmin_s2, polar_total] feature tables for all 40 volumes
python scripts/build_feature_tables.py --workers 8

# Fit Gaussian MTF beam models and precompute open-world OOB margins
# (margin 3 covers coarse +/-2 actions stepping past the 2-step area_margin=2 boundary)
python scripts/build_oob_tables.py --margin 3 --workers 8

# Precompute leak-free per-fold pairwise interpolated synthetic volumes (for 5-fold CV)
python scripts/precompute_interpolation_tables.py
```

### 2. Five-Fold Cross-Validation of the Headline PPO Agent

```bash
# Full 3-seed x 5-fold cross-validation (3.5M steps/fold, automatic curves + 5-panel outcome plots)
python scripts/run_cv5.py --seeds 0 1 2 --workers 5

# Fast end-to-end smoke check (1 seed, 1 fold, 2,048 steps)
python scripts/run_cv5.py --seeds 0 --folds 0 --smoke
```

`scripts/run_cv5.py` measures train-only empirical log-contrast and jitter spreads per fold, trains the single-stage `plain47` `[64, 64, 32]` tanh PPO agent with 50% pairwise synthetic volume blends from step 0, evaluates exhaustively on all held-out volumes, and automatically generates both the 5-panel training/validation curve figure and the 5-panel per-volume outcome breakdown.

### 3. Train and Export the All-40 ONNX Deployment Model

```bash
python scripts/train_deploy_model.py
```

This blends all 40 volumes for `mode="final_fit"` training, fits the policy with no held-out split, exports `policy.onnx` + `deploy_meta.json`, verifies 100% action agreement between PyTorch/SB3 and ONNX Runtime, and writes diagnostic plots.

### 4. Run All 13 Benchmark Baselines

`scripts/run_benchmark.py` caches open-world rendered frames under `outputs/baselines/frames_open/` (~12 GB on disk) and automatically includes any trained 5-fold RL checkpoints in both cap-50 and cap-25 comparison tables.

```bash
# Full 13-baseline benchmark across all 5 folds at step caps 50 and 25
python scripts/run_benchmark.py --workers 8

# Omit the GPU-heavy DeepFocus CNN baseline when running CPU-only
python scripts/run_benchmark.py --workers 8 --skip-deepfocus

# Or re-evaluate trained 5-fold RL checkpoints standalone under cap 25
python -m baselines.rl_reeval --budget 25 --workers 5
```

## Running Tests

```bash
# Fast offline unit tests (synthetic 3-volume fixture + pretrained ONNX parity check)
pytest -m "not real_data"

# Full suite including SEM-FASTGym V1.0 dataset integrity checks (after downloading data)
pytest
```

## Repository Layout

```text
SEM-FASTGym/
├── sem_fastgym/              # Core Gymnasium environment, sharpness features, OOB MTF model, PPO agent
│   ├── actions.py            # 13-action discrete focus/stigmation action space (full13)
│   ├── dataset.py            # Volume discovery, volumes.csv manifest loader, filename parsing
│   ├── env.py                # SEMGridEnv + 47-D PlainTrajectoryWrapper (zero coordinate leakage)
│   ├── features.py           # steer_lmin_s2 + polar_total extractors and ObservationNormalizer
│   ├── feature_aug.py        # Empirical log-contrast scaling and additive observation jitter
│   ├── interpolation.py      # Leak-free pairwise synthetic volume blending
│   ├── oob_synth.py          # Gaussian MTF beam model for 2-step open-world boundary margins
│   ├── rewards.py            # Distance-shaped oracle reward with stop and out-of-area penalties
│   └── agent/                # RunConfig, PPO training, exhaustive evaluation, ONNX export & inference
├── baselines/                # All 13 paper baselines sharing the open-world step-counted harness
├── configs/                  # Canonical 5-fold split (folds_cv5.json), CV5 and all-40 PPO configs
├── pretrained/               # Ready-to-deploy 40 KB all-40 ONNX policy bundle (plain47_64_64_32)
├── scripts/                  # Dataset downloader, table builders, CV5/benchmark runners, afas_rl_v2.py
└── tests/                    # Synthetic unit tests + real-dataset integrity tests
```

## License

- **Code** (`sem_fastgym/`, `baselines/`, `scripts/`, `configs/`, `pretrained/`, `tests/`): [MIT License](LICENSE).
- **Dataset** (SEM-FASTGym V1.0 on Zenodo, DOI [`10.5281/zenodo.25042491`](https://doi.org/10.5281/zenodo.25042491)): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Citation

If you use the SEM-FASTGym code, pretrained policy, or V1.0 dataset in your research, please cite:

```bibtex
@misc{zhang2026semfastgym,
  author       = {Zhang, Kevin and Ma, Magnus and Menezes, Luke and Liu, Yutong and Zhu, Yin and Stanko, Masha and Wang, Zhi Yi and Yu, Dian and Howe, Jane and Hattrick-Simpers, Jason},
  title        = {{SEM-FASTGym}: Dataset and Reinforcement Learning Agent for Focus and Astigmatism Correction on Scanning Electron Microscope},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {1.0.0},
  doi          = {10.5281/zenodo.25042491},
  url          = {https://doi.org/10.5281/zenodo.25042491}
}
```
