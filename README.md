# 🩺 Breast Ultrasound Classification — Depthwise CNN (MobileNetV2)

Classification of breast ultrasound images into **benign**, **malignant**, and **normal** using MobileNetV2 — a depthwise separable CNN pretrained on ImageNet.

---

##  Overview

| Item | Detail |
|------|--------|
| **Task** | 3-class breast ultrasound classification |
| **Model** | MobileNetV2 (depthwise separable CNN) |
| **Framework** | TensorFlow / Keras |
| **Dataset** | [BUSI — Breast Ultrasound Images Dataset](https://www.kaggle.com/datasets/subhajournal/busi-breast-ultrasound-images-dataset) |
| **Input Size** | 224 × 224 × 3 |
| **Batch Size** | 32 |

---

##  Dataset

- Downloaded automatically via `kagglehub`
- 3 classes: `benign` (0), `malignant` (1), `normal` (2)
- Mask images (`_mask` suffix) are excluded
- **80/20 stratified train/val split** (no separate test set)
- Balanced class weights computed via `sklearn` and applied during training

---

##  Image Preprocessing

- Read with **OpenCV** and resized to **224 × 224**
- Normalised by dividing by **255.0** (range [0, 1])
- Loaded via `tf.numpy_function` wrapped in a `tf.data` pipeline with `prefetch(AUTOTUNE)`

---

## Model Architecture

```
MobileNetV2 (pretrained, include_top=False)
       ↓
GlobalAveragePooling2D
       ↓
BatchNormalization
       ↓
Dense(128, ReLU)
       ↓
Dropout(0.5)
       ↓
Dense(3, Softmax)
```

---

##  Training — 2 Phases

**Phase 1 — Head only** (10 epochs)
- MobileNetV2 backbone fully frozen
- Optimizer: Adam (default LR)
- Loss: Sparse Categorical Crossentropy + class weights

**Phase 2 — Fine-tuning** (5 epochs)
- Last 30 layers of backbone unfrozen
- Optimizer: Adam (LR = 1e-5)
- Same loss + class weights

---

## Evaluation & Plots

- Final accuracy evaluated on validation set
- Two accuracy curve plots generated:
  - Initial training accuracy (train vs val)
  - Fine-tuning accuracy (train vs val)

---

##  How to Run

```bash
pip install kagglehub opencv-python
```

Then run all cells top to bottom. The dataset downloads automatically.

---

##  Requirements

```
tensorflow, opencv-python, kagglehub, scikit-learn, pandas, numpy, matplotlib
```
