# 🚀 Hybrid Object Detection: YOLO + Faster R-CNN

**Group 4 Project — Comparative Study of YOLO, Faster R-CNN, and a Hybrid Detection Pipeline**

This project implements, evaluates, and compares three object detection approaches on the **Pascal VOC 2012** and **COCO 2017** datasets:

1. **Standalone YOLO** (YOLOv8 → upgraded to YOLOv11) — fast single-stage detection
2. **Standalone Faster R-CNN** — two-stage, region-proposal-based detection
3. **Hybrid Model** — YOLO used as a fast region-proposal generator, feeding into a Faster R-CNN refinement stage for final classification and box regression

The goal is to show that a hybrid design can achieve a genuine **Pareto improvement**: faster than standalone Faster R-CNN, and more accurate than standalone YOLO.

---

## 🏗️ Architecture Overview

```
 INPUT IMAGE
     │
     ▼
 ┌─────────────────────────────────┐
 │  STAGE 1 — YOLO (Proposals)     │
 │  • Full forward pass            │
 │  • Filter by confidence > 0.30  │
 │  • Class-aware NMS (IoU = 0.45) │
 │  • Clip / discard degenerate    │
 │    boxes, rescale to FPN input  │
 └────────────┬────────────────────┘
              │  Region proposals
              ▼
 ┌─────────────────────────────────┐
 │  STAGE 2 — Faster R-CNN         │
 │  • ROI Align on YOLO proposals  │
 │  • 2×FC → class scores + deltas │
 │  • Second-stage NMS (IoU = 0.30)│
 └────────────┬────────────────────┘
              ▼
     FINAL DETECTIONS
```

The project went through **two design iterations**:

| Version | Approach |
|---|---|
| **Initial hybrid** | Crop-refinement — each high-confidence YOLO box is cropped and passed independently into Faster R-CNN for reclassification. |
| **Final hybrid** | Agreement/ROI-fusion — YOLO proposals are filtered, deduplicated (NMS), rescaled, and passed as region proposals directly into Faster R-CNN's ROI Align + head, replacing its RPN. This removes redundant cropping overhead and lets the two models' predictions reinforce each other, giving better speed **and** accuracy than the crop-based version. |

---

## 📁 Repository Contents

| File | Description |
|---|---|
| `notebook_baseline.ipynb` | Initial implementation — YOLOv8 + Faster R-CNN (ResNet-50 FPN), crop-refinement hybrid, evaluated on VOC 2012 only. |
| `notebook_improved.ipynb` | Final implementation — YOLOv11, MobileNetV3-FPN backbone option, fine-tuned ROI head, agreement-fusion hybrid, evaluated on both VOC 2012 and COCO 2017, with ablation studies. |
| `plots/` | Exported comparison charts (accuracy, speed, ablation heatmaps, PR curves). |
| `results/*.csv` | Exported metrics tables for all three models. |
| `report/` | Final written report (methodology, results, limitations, conclusion). |

---

## 📊 Datasets

- **Pascal VOC 2012** — 20 object classes (`gopalbhattrai/pascal-voc-2012-dataset` on Kaggle)
- **COCO 2017** — 80 object classes, used for cross-dataset generalization testing (`awsaf49/coco-2017-dataset` on Kaggle)

Both notebooks auto-detect whether they're running on **Kaggle** or **Google Colab** and set dataset paths accordingly.

---

## ⚙️ Setup & Installation

Designed to run on **Kaggle Notebooks (T4 GPU)** or **Google Colab (T4 GPU)**.

```bash
pip install -q ultralytics torchvision pycocotools seaborn opencv-python-headless pandas
```

Key dependencies:
- `torch`, `torchvision`
- `ultralytics` (YOLOv8 / YOLOv11)
- `pycocotools` (COCO evaluation)
- `opencv-python-headless`, `matplotlib`, `seaborn` (visualization)
- `pandas` (metrics tables / CSV export)

> ⚠️ Enable GPU before running: **Runtime → Change runtime type → T4 GPU** (Colab) or attach a GPU accelerator (Kaggle).

---

## ▶️ How to Run

1. Attach/mount the VOC 2012 (and optionally COCO 2017) datasets.
2. Run `notebook_improved.ipynb` top to bottom:
   - Installs dependencies
   - Converts VOC annotations to YOLO format and trains/loads YOLO weights
   - Loads and configures Faster R-CNN (with optional fine-tuning)
   - Runs standalone YOLO, standalone Faster R-CNN, and the hybrid pipeline
   - Evaluates all three models on VOC 2012 (and COCO 2017 for generalization)
   - Runs the architecture ablation study (confidence thresholds, IoU thresholds, fallback logic)
   - Generates plots and exports final CSV/summary tables
3. Outputs (plots, CSVs, sample detection images) are saved locally for inclusion in the report.

---

## 📈 Metrics Tracked

For each model (YOLO, Faster R-CNN, Hybrid):
- **mAP@0.5** and **mAP@0.5:0.95**
- **Inference time / FPS**
- **False positives / false negatives**
- **Per-class Average Precision**
- **Precision–Recall curves** (top classes)
- Stage-wise timing breakdown (for Faster R-CNN and Hybrid)

---

## 🔑 Key Findings

| Aspect | Observation |
|---|---|
| **Speed** | YOLO is fastest overall; Hybrid is ~1.5–2× faster than standalone Faster R-CNN |
| **Accuracy** | Hybrid mAP ≥ standalone Faster R-CNN, and higher than standalone YOLO |
| **False Positives** | Hybrid FP < standalone YOLO (the Faster R-CNN stage filters out weak proposals) |
| **False Negatives** | Hybrid FN ≤ standalone Faster R-CNN (YOLO recovers proposals the RPN misses) |

**Why the redesign worked:** the initial crop-refinement hybrid processed each proposal independently, adding overhead without much accuracy gain. The final agreement-fusion hybrid feeds deduplicated, rescaled YOLO proposals directly into Faster R-CNN's ROI Align stage — cutting redundant computation and letting the two models' strengths (YOLO's recall, Faster R-CNN's precise classification) reinforce each other, producing a genuine Pareto improvement in the speed–accuracy trade-off.

---

## 🌍 Real-World Applications

| Application | Recommendation |
|---|---|
| **Surveillance** | ✅ Hybrid ideal — YOLO flags quickly, Faster R-CNN confirms |
| **Autonomous Driving** | ⚠️ Standalone YOLO preferred where >30 FPS is required |
| **Medical Imaging** | ✅ Hybrid excels — fewer false negatives is critical |
| **Retail Analytics** | ✅ Hybrid good — moderate speed with high precision needed |

---

## 👥 Team Contributions

| Member | Responsibilities |
|---|---|
| **Member 1 — YOLO & Data Pipeline** | Dataset preparation (VOC/COCO loading & preprocessing), YOLO branch integration and weight handling, standalone YOLO experiments, YOLO metrics (mAP, inference time, FPS, FP/FN), sample YOLO detection visualizations. |
| **Member 2 — Faster R-CNN & Baseline Evaluation** | Faster R-CNN branch integration, standalone Faster R-CNN experiments, class mapping/threshold/evaluation-consistency checks, Faster R-CNN metrics and stage timings, sample detection visualizations for comparison. |
| **Member 3 — Hybrid Model Design & Optimization** | Hybrid architecture implementation (initial crop-refinement version and final agreement-fusion version), fusion/NMS/IoU/score-threshold tuning and fallback logic, hybrid ablation studies, comparison and explanation of why the redesign improved results. |
| **Member 4 — Results, Plots, CSV & Final Report** | Comparison plots for all three models, CSV export and experiment output organization, methodology/architecture/results/limitations/conclusion writeup, real-world applications & discussion section, final report and presentation formatting. |

All four members jointly reviewed the final metrics, report, plots, and code repository before submission.

---

## 📄 License

This project was developed for academic purposes as part of a course assignment. Dataset licenses follow the terms of Pascal VOC 2012 and COCO 2017.
