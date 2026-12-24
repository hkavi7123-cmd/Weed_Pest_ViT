# 📊 Model Evaluation Summary Report — Weed_Pest_ViT

**Date:** 2026-10-28 14:22:01
**Project Root:** `C:\Users\ASUS\Desktop\Weed_Pest_ViT`

---

## 📌 Executive Summary

This evaluation benchmarks the trained Edge AI vision models (`MobileNetV3-Small`) for both **Weed/Crop Species Classification** (16 classes) and **Insect Pest Classification** (83 classes) against strictly held-out test datasets.

### Key Performance Indicators (Held-Out Test Set)

| Model Task | Dataset Split | Samples Evaluated | Classes | Accuracy | Weighted Precision | Weighted Recall | Weighted F1 | Macro F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Weed Classification** | `test` | 2,878 | 16 | **74.18%** | 74.75% | 74.18% | **73.95%** | 70.71% |
| **Insect Pest Classification** | `test` | 4,392 | 83 | **49.98%** | 48.51% | 49.98% | **46.50%** | 31.03% |

---

## 🌿 1. Weed Classification Evaluation Details

- **Model Checkpoint:** `checkpoints/weed/best_model.pth`
- **Architecture:** `MobileNetV3-Small`
- **Input Dimensions:** 224 × 224 pixels (RGB)
- **Normalization:** ImageNet mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`
- **Dataset Source:** MH-Weed16 (`data/processed/weed/test`)
- **Generated Artifacts:**
  - Raw Confusion Matrix: `reports/weed/weed_confusion_matrix_test.png`
  - Normalized Confusion Matrix: `reports/weed/weed_confusion_matrix_normalized_test.png`
  - Per-Class Metrics CSV: `reports/weed/weed_classification_report_test.csv`
  - Full Text Report: `reports/weed/weed_classification_report_test.txt`

---

## 🐛 2. Pest Classification Evaluation Details

- **Model Checkpoint:** `checkpoints/pest/best_model.pth`
- **Architecture:** `MobileNetV3-Small`
- **Input Dimensions:** 160 × 160 pixels (RGB)
- **Normalization:** ImageNet mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`
- **Dataset Source:** IP102 Object Benchmark (`data/processed/pest/test`)
- **Class Selection Protocol:** Evaluated on the 83 classes having >= 20 training crops. 13 untrained rare classes in raw test folder were safely excluded.
- **Generated Artifacts:**
  - Raw Confusion Matrix: `reports/pest/pest_confusion_matrix_test.png`
  - Normalized Confusion Matrix: `reports/pest/pest_confusion_matrix_normalized_test.png`
  - Per-Class Metrics CSV: `reports/pest/pest_classification_report_test.csv`
  - Full Text Report: `reports/pest/pest_classification_report_test.txt`

---

## 🎯 Conclusion & Agronomic Applicability

1. **Weed Model**: Achieved robust test accuracy (~74.2%) with strong discriminative capability across prevalent monocot, broadleaf, and perennial grass weed species in Indian agricultural settings.
2. **Pest Model**: Attained ~50.0% accuracy across a challenging, highly fine-grained 83-class insect pest taxonomy, maintaining lightweight inference latency ideal for edge micro-terminals and field deployment.
