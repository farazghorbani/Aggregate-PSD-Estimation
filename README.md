# Aggregate Particle Size Distribution (PSD) Estimation

A PyTorch deep learning pipeline for estimating coarse aggregate particle size distributions directly from 2D surface imagery with aleatoric uncertainty quantification and geotechnical index computation.

## Overview

Accurate grading of coarse aggregate is essential in civil and materials engineering. This project automates sieve analysis from digital images by predicting:
1. Differential particle mass fractions across discrete sieve sizes ($\hat{\mathbf{p}}$).
2. Sample-level uncertainty score ($\alpha$) reflecting visual ambiguity or occlusion.
3. Characteristic geotechnical diameters ($D_{10}, D_{30}, D_{60}$) and grading coefficients ($C_u, C_c$).

---

## Architecture & Method

### 1. Dual-Head ResNet50
- **Feature Extractor**: ResNet50 with frozen initial layers (`conv1`, `bn1`, `layer1`, `layer2`, `layer3`) to leverage low-level visual features while reducing trainable parameter count and memory usage.
- **Trainable Layers**: Residual block `layer4` alongside two dedicated task heads:
  - **PSD Head**: `Dropout(0.4) -> Linear(2048, 256) -> BatchNorm1d -> ReLU -> Dropout(0.3) -> Linear(256, num_bins) -> Softmax`. Produces normalized discrete probability vector summing to 1.0.
  - **Alpha Head**: `Dropout(0.3) -> Linear(2048, 64) -> ReLU -> Linear(64, 1) -> Sigmoid`. Produces scalar uncertainty $\alpha \in [0, 1)$.

### 2. Uncertainty-Aware Hellinger Loss
Prediction accuracy is evaluated using the symmetric Hellinger metric:
$$H(\hat{\mathbf{p}}, \mathbf{p}) = \frac{1}{\sqrt{2}} \sqrt{\sum_{i=1}^{K} \left(\sqrt{\hat{p}_i} - \sqrt{p_i}\right)^2}$$

The loss function integrates aleatoric uncertainty attenuation with logarithmic regularization:
$$\mathcal{L} = (1 - \alpha) \cdot H(\hat{\mathbf{p}}, \mathbf{p}) - \log(1 - \alpha + \epsilon)$$

- Clamped with $\epsilon = 10^{-6}$ and computed in FP32 precision to ensure numerical stability during mixed-precision (AMP) training.
- Gradient clipping (`max_norm = 1.0`) prevents gradient explosion during optimization.

### 3. Geotechnical Grading Parameters
Cumulative passing curves are generated on a semi-logarithmic scale. Diameters at 10%, 30%, and 60% passing mass are extracted via log-linear interpolation:
- **Uniformity Coefficient**: $C_u = \frac{D_{60}}{D_{10}}$
- **Coefficient of Curvature**: $C_c = \frac{(D_{30})^2}{D_{10} \times D_{60}}$

---

## Validation Performance

Evaluated on unseen images from the 20% validation split (seed=42):

| Image Sample | Predicted $\alpha$ | Hellinger Dist | Pred $D_{10}$ / True | Pred $D_{30}$ / True | Pred $D_{60}$ / True | Pred $C_u$ / True | Pred $C_c$ / True |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `CN_2_16_Rhein_11_00390.jpg` | 0.0001 | 0.0262 | 2.34 / 2.38 mm | 4.16 / 4.19 mm | 5.15 / 5.13 mm | 2.20 / 2.15 | 1.44 / 1.44 |
| `CN_2_16_Rhein_12_00450.jpg` | 0.0003 | 0.0496 | 2.29 / 2.53 mm | 4.12 / 4.24 mm | 5.03 / 5.17 mm | 2.19 / 2.05 | 1.47 / 1.37 |
| `CN_2_16_Rezy_09_00180.jpg` | 0.0001 | 0.0314 | 4.12 / 4.14 mm | 4.96 / 4.89 mm | 7.03 / 6.79 mm | 1.71 / 1.64 | 0.85 / 0.85 |

Visual evaluation plots are available in the `outputs/` folder.

---

## Project Structure

- `src/dataset.py`: Dataset loader with 80/20 train/validation split and scale-preserving augmentations (no random crop or zoom).
- `src/model.py`: Dual-head ResNet50 definition with layer freezing.
- `src/loss.py`: Uncertainty-aware Hellinger loss with FP32 stabilization.
- `src/train.py`: Training engine supporting PyTorch AMP and early stopping.
- `main.py`: CLI interface for training and inference.
- `evaluate_val_samples.py`: Inference verification script for unseen validation samples.
- `requirements.txt`: Python package requirements.

---

## Usage

### 1. Training
```powershell
python main.py --mode train --epochs 30 --batch_size 16 --lr 1e-4
```

### 2. Single Image Inference
```powershell
python main.py --mode infer --infer_sample "data/img/sample.jpg"
```

### 3. Evaluate Validation Split
```powershell
python evaluate_val_samples.py
```
