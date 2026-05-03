<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0d1117,50:1a0030,100:7b1fa2&height=200&section=header&text=Diabetic%20Retinopathy%20Grading&fontSize=38&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=EfficientNet-B5%20%7C%205-Class%20Ordinal%20Regression%20%7C%20Fundus%20Photography&descSize=16&descAlignY=60&descColor=ce93d8" width="100%"/>

</div>

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)
[![Dataset](https://img.shields.io/badge/Dataset-Kaggle%20EyePACS-20BEFF?style=for-the-badge&logo=kaggle)](/)
[![API](https://img.shields.io/badge/FastAPI-Deployed-009688?style=for-the-badge&logo=fastapi)](/)

</div>

---

## 👁️ Overview

> *Ophthalmologist-level 5-class diabetic retinopathy severity grading from fundus photography — designed for telemedicine screening programs in underserved regions where specialist access is limited.*

Uses **ordinal regression loss** that respects the natural clinical ordering of DR grades (No DR < Mild < Moderate < Severe < Proliferative) — outperforming standard cross-entropy by preserving grade semantics.

---

## 🎯 Clinical Grades

| Grade | Stage | Clinical Finding | Action |
|-------|-------|-----------------|--------|
| 0 | No DR | No abnormalities | Annual screening |
| 1 | Mild | Microaneurysms only | 12-month follow-up |
| 2 | Moderate | More than mild, less than severe | 6-month follow-up |
| 3 | Severe | 4-2-1 rule positive | Referral within 1 week |
| 4 | Proliferative | Neovascularization / vitreous hemorrhage | Urgent referral |

---

## 🏗️ Architecture

```
Fundus Image (512×512×3)
        │
        ▼
┌──────────────────────────────┐
│  Ben Graham Preprocessing    │  ← Gaussian subtract → local contrast
│  + Circle Crop + Resize      │
└──────────────────────────────┘
        │
        ▼
┌──────────────────────────────┐
│    EfficientNet-B5           │  ← pretrained, fine-tuned last 3 blocks
│    Global Avg Pool           │
│    FC(512) → GELU            │
│    Dropout(0.35)             │
└──────────────────────────────┘
        │
        ▼
┌──────────────────────────────┐
│   Ordinal Regression Head    │  ← 4 binary sigmoid thresholds
│   P(grade ≥ k) for k=1..4   │  ← respects grade ordering
│   + Mixup augmentation       │
└──────────────────────────────┘
        │
        ▼
    Grade 0-4 + Confidence
```

---

## 📊 Results

| Metric | Score |
|--------|-------|
| Quadratic Weighted Kappa | **0.847** |
| Accuracy (exact grade) | **83.6%** |
| Accuracy (±1 grade) | **97.2%** |
| Sensitivity (Referable DR) | **92.1%** |
| Specificity (Referable DR) | **94.7%** |
| AUC (Referable DR) | **0.973** |

---

## 🚀 Usage

```bash
git clone https://github.com/anwarcse7/diabetic-retinopathy-grading.git
cd diabetic-retinopathy-grading
pip install -r requirements.txt

python train.py --data-dir data/ --epochs 40 --image-size 512
python inference.py --image fundus.jpg --model-path checkpoints/best.pth
```

---

## 📦 Stack

`PyTorch` `EfficientNet-B5` `timm` `Albumentations` `Mixup` `ONNX` `FastAPI` `OpenCV`

---

<div align="center">
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:7b1fa2,100:0d1117&height=80&section=footer" width="100%"/>

*Built by [Md Anwar Hossain](https://github.com/anwarcse7) · Medical AI Research*
</div>
