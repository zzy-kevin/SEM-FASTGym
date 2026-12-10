# SEM-FASTGym

[![Dataset DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25042491.svg)](https://doi.org/10.5281/zenodo.25042491)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Dataset License: CC BY 4.0](https://img.shields.io/badge/Dataset%20License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

**SEM-FASTGym** (**F**ocus and **AST**igmation **Gym**) is a dataset and offline Gymnasium RL environment for scanning electron microscope (SEM) focus and stigmation correction. This repository also includes our RL agent and benchmark scripts to reproduce the paper *"SEM-FASTGym: Dataset and Reinforcement Learning Agent for Focus and Astigmatism Correction on Scanning Electron Microscope"*.

Dataset: [SEM-FASTGym V1.0 on Zenodo (`10.5281/zenodo.25042491`)](https://doi.org/10.5281/zenodo.25042491).

## Installation

Python 3.11+ is required (RL training runs on CPU; GPU is only helpful for the optional DeepFocus CNN baseline).

```bash
git clone https://github.com/zzy-kevin/SEM-FASTGym.git
cd SEM-FASTGym

# Option A: pip editable install
pip install -e ".[dev]"

# Option B: conda environment
conda env create -f environment.yml
conda activate sem-fastgym
pip install -e . --no-deps
```

For inference-only deployment (no PyTorch, Gymnasium, or Stable-Baselines3 needed):

```bash
pip install numpy opencv-python onnxruntime
```

## Pretrained ONNX Policy

The pretrained ONNX policy in [`pretrained/plain47_64_64_32/`](pretrained/plain47_64_64_32/) was trained on the SEM-FASTGym V1.0 dataset collected on a Hitachi SU7000 SEM. Verify inference offline with:

```bash
python scripts/afas_rl_v2.py --self-check
```

To connect a microscope controller or simulator, implement the `SEMInterface` protocol (`get_focus`, `set_focus_safe`, `get_stigmation`, `set_stigmation`, `get_mag`) and supply an image capture callback `grab_image_fn(roi_coords) -> np.ndarray`:

```python
import sys
sys.path.insert(0, "/path/to/SEM-FASTGym/scripts")
from afas_rl_v2 import CONFIG, run_rl_pipeline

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

## Dataset Download

Download and extract the dataset into `data/sem_fastgym_v1/` (see the [Zenodo record](https://doi.org/10.5281/zenodo.25042491) for full dataset details):

```bash
python scripts/download_dataset.py

# Or from a manually downloaded archive
python scripts/download_dataset.py --local-zip /path/to/SEM-FASTGym_v1.0.zip
```

## Reproducing the Paper

### 1. Featurization & Precomputation

```bash
python scripts/build_feature_tables.py --workers 8
python scripts/build_oob_tables.py --margin 3 --workers 8
python scripts/precompute_interpolation_tables.py
```

### 2. 5-Fold CV (RL Agent)

```bash
python scripts/run_cv5.py --seeds 0 1 2 --workers 5
```

### 3. Deployment ONNX Export (All 40 Volumes)

```bash
python scripts/train_deploy_model.py
```

### 4. Baselines

```bash
python scripts/run_benchmark.py --workers 8
# CPU-only (skip DeepFocus CNN)
python scripts/run_benchmark.py --workers 8 --skip-deepfocus
# Standalone cap-25 RL re-evaluation
python -m baselines.rl_reeval --budget 25 --workers 5
```

## Repository Layout

```text
SEM-FASTGym/
├── sem_fastgym/   # Gymnasium environment, features, OOB MTF model, PPO agent
├── baselines/     # Paper baselines and open-world evaluation harness
├── configs/       # 5-fold split (folds_cv5.json) and training configs
├── pretrained/    # Pretrained all-40 ONNX policy bundle (plain47_64_64_32)
├── scripts/       # Dataset downloader, precomputation, CV, benchmark, and afas_rl_v2.py
└── tests/         # Unit and dataset integrity tests
```

## License

- **Code:** [MIT License](LICENSE).
- **Dataset:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (DOI [`10.5281/zenodo.25042491`](https://doi.org/10.5281/zenodo.25042491)).

## Citation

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
