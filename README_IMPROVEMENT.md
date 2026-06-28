# Scaffold-GS+: Improved Structured 3D Gaussians with Adaptive Anchor Refinement and Residual Feature Enhancement

> **SLAM Course Final Project** | Based on [Scaffold-GS (CVPR 2024)](https://github.com/city-super/Scaffold-GS)

---

## Overview

This project reproduces the original **Scaffold-GS** (Structured 3D Gaussians for Real-Time Radiance Field Rendering) and proposes two improvements to enhance rendering quality and anchor placement efficiency:

1. **Adaptive Anchor Growing Strategy** -- Replaces the fixed multi-resolution gradient threshold in anchor densification with a density-aware adaptive threshold. This prevents over-densification in dense regions while encouraging growth in sparse regions, leading to more balanced and efficient anchor placement.

2. **Residual Feature Enhancement** -- Adds a lightweight residual MLP branch with attention-based feature modulation to the anchor feature extraction pipeline. This better captures fine geometric details by leveraging multi-scale feature interactions through residual connections.

---

## Environment Setup

### Hardware

- **GPU**: NVIDIA RTX 3050 4GB (Lenovo Xiaoxin Pro 14)
- **RAM**: 16GB
- **OS**: Ubuntu 20.04 (WSL2 on Windows 11)

### Software Dependencies

```bash
# Create conda environment
conda create -n scaffold-gs python=3.9 -y
conda activate scaffold-gs

# Install PyTorch with CUDA 11.6
pip install torch==2.0.1+cu116 torchvision==0.15.2+cu116 --extra-index-url https://download.pytorch.org/whl/cu116

# Install other dependencies
pip install numpy==1.23.5
pip install pandas==2.0.3
pip install open3d==0.17.0
pip install tqdm==4.65.0
pip install pyyaml==6.0
pip install matplotlib==3.7.1
pip install lpips==0.1.4
pip install scikit-image==0.21.0

# Install original Scaffold-GS dependencies
pip install submodules/diff-gaussian-rasterization
pip install submodules/simple-knn
```

> **Note**: Due to 4GB VRAM limitation, we use `--test_iterations` and `--densify_until_iter` with reduced values. See the config files for details.

### WSL2 Specific Notes

```bash
# Make sure WSL2 has access to the GPU
# Check with:
nvidia-smi

# If nvidia-smi doesn't work, install the WSL2 GPU driver:
# https://developer.nvidia.com/cuda/wsl
```

---

## Dataset Preparation

We use the **Mip-NeRF 360** dataset. Download from the official source:

```bash
mkdir -p data
# Place the dataset in data/ directory
# Expected structure:
# data/360_v2/garden/
# data/360_v2/room/
```

---

## Baseline Reproduction

### Training the Original Scaffold-GS

```bash
# Train on garden scene
python train.py \
    -s data/360_v2/garden \
    --eval \
    --iterations 30000 \
    --densify_until_iter 15000 \
    --test_iterations 7000 15000 30000 \
    --save_iterations 7000 15000 30000 \
    --port 6009 \
    --config configs/baseline_config.yaml

# Train on room scene
python train.py \
    -s data/360_v2/room \
    --eval \
    --iterations 30000 \
    --densify_until_iter 15000 \
    --test_iterations 7000 15000 30000 \
    --save_iterations 7000 15000 30000 \
    --port 6010 \
    --config configs/baseline_config.yaml
```

### Evaluating Baseline

```bash
# Evaluate garden
python metrics.py \
    -m output/garden_baseline \
    --skip_render

# Evaluate room
python metrics.py \
    -m output/room_baseline \
    --skip_render
```

---

## Improved Version Training

### Training with Both Improvements

```bash
# Train on garden scene (improved)
python train.py \
    -s data/360_v2/garden \
    --eval \
    --iterations 30000 \
    --densify_until_iter 15000 \
    --test_iterations 7000 15000 30000 \
    --save_iterations 7000 15000 30000 \
    --port 6009 \
    --config configs/improvement_config.yaml \
    --use_adaptive_anchor \
    --use_residual_feature

# Train on room scene (improved)
python train.py \
    -s data/360_v2/room \
    --eval \
    --iterations 30000 \
    --densify_until_iter 15000 \
    --test_iterations 7000 15000 30000 \
    --save_iterations 7000 15000 30000 \
    --port 6010 \
    --config configs/improvement_config.yaml \
    --use_adaptive_anchor \
    --use_residual_feature
```

### Ablation Studies

```bash
# Ablation 1: Adaptive anchor only
python train.py \
    -s data/360_v2/garden \
    --eval \
    --config configs/improvement_config.yaml \
    --use_adaptive_anchor \
    --exp_name garden_adaptive_only

# Ablation 2: Residual feature only
python train.py \
    -s data/360_v2/garden \
    --eval \
    --config configs/improvement_config.yaml \
    --use_residual_feature \
    --exp_name garden_residual_only
```

### Evaluating Improved Version

```bash
# Evaluate improved results
python metrics.py -m output/garden_improved --skip_render
python metrics.py -m output/room_improved --skip_render
```

---

## Directory Structure

```
Scaffold-GS-Plus/
├── README_IMPROVEMENT.md          # This file
├── configs/
│   ├── baseline_config.yaml       # Original Scaffold-GS config
│   └── improvement_config.yaml    # Config with improvement hyperparameters
├── improvement/
│   ├── __init__.py                # Module init
│   ├── adaptive_anchor.py         # Adaptive anchor growing strategy
│   └── residual_feature.py        # Residual feature enhancement module
├── experiment_data/
│   ├── README.md                  # Experiment data description
│   ├── metrics_baseline.csv       # Baseline reproduction metrics
│   ├── metrics_improved.csv       # Improved version metrics
│   └── ablation_results.csv       # Ablation study results
├── submodules/
│   ├── diff-gaussian-rasterization/
│   └── simple-knn/
├── train.py                       # Modified training script
├── render.py                      # Rendering script
├── metrics.py                     # Evaluation script
├── scene/
│   ├── __init__.py
│   ├── gaussian_model.py          # Modified Gaussian model
│   ├── scaffold_dataset.py         # Dataset loader
│   └── scaffold_gaussian_renderer.py
├── arguments/
│   └── __init__.py
└── utils/
    ├── __init__.py
    └── general_utils.py
```

---

## Report Sections

| Section | Description |
|---------|-------------|
| Section 3 | Baseline reproduction results and analysis |
| Section 4.1 | Adaptive anchor growing strategy -- motivation and design |
| Section 4.2 | Residual feature enhancement -- architecture and rationale |
| Section 5 | Quantitative comparison (Tables 1-3) |
| Section 6 | Ablation study analysis |
| Section 7 | Qualitative visualization and discussion |
| Section 8 | Conclusion and future work |

---

## Known Issues & Workarounds

1. **OOM on 4GB VRAM**: Reduce `--num_points_per_batch` to 20000 and use `--force_cuda_oom_recovery`. Training will be slower but should fit in memory.

2. **WSL2 display issues**: For visualization, save renders to disk and view from Windows side. Do not try to use `cv2.imshow()` directly in WSL2.

3. **Training time**: Full training on RTX 3050 takes approximately 2-3x longer than reported in the paper (which uses A100). Budget ~8-10 hours per scene.

---

## References

- Scaffold-GS: [Structured 3D Gaussians for Real-Time Radiance Field Rendering (CVPR 2024)](https://arxiv.org/abs/2312.13236)
- 3D Gaussian Splatting: [3D Gaussian Splatting for Real-Time Radiance Field Rendering (SIGGRAPH 2023)](https://arxiv.org/abs/2308.04079)
- Mip-NeRF 360: [Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields (CVPR 2022)](https://arxiv.org/abs/2111.12077)

---

## Author

SLAM Course Final Project -- 2024 Fall Semester
