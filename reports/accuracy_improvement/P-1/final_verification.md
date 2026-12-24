# Experiment P-1 Final Artifact Verification Summary

**Date**: 2026-10-29  
**Task**: Pest Classification Accuracy Improvement (Experiment P-1)  
**Evaluator**: Automated Artifact & Reproducibility Verification  
**Evaluation Scope**: Checkpoints, Metrics Reports, Data Integrity, and Live Test Set Re-evaluation  

---

## 1. Executive Verification Status

| Verification Item | Requirement / Target | Verified Result | Status |
| :--- | :--- | :--- | :---: |
| **Training Completion** | 35 epochs max or early stopping | Completed 33 epochs (Early stopped at epoch 33) | **PASSED** |
| **Checkpoint Integrity** | `checkpoints/pest_p1/best_model.pth` | 6.25 MB (6,548,805 bytes), Valid PyTorch State Dict | **PASSED** |
| **Selected Checkpoint Epoch** | Best validation macro F1 | Epoch 25 (Val Macro F1: 58.04%, Val Acc: 72.60%) | **PASSED** |
| **Checkpoint Metadata** | 83 classes, 224x224 input | `image_size: 224`, `class_names`: 83, `class_to_idx`: 83 | **PASSED** |
| **Reported Metrics File** | `pest_p1_experiment_results.json` | 74.00% Acc, 63.24% Macro F1, 4,392 support | **PASSED** |
| **CSV Report File** | `pest_p1_classification_report.csv` | 83 class rows, sum of support = 4,392 images | **PASSED** |
| **Live Reproducibility** | Test evaluation on 4,392 images | FP16: 73.9982% (3,250/4,392), Macro F1: 63.2389% | **PASSED** |
| **Zero-Recall Classes** | Baseline = 15 zero-recall classes | 0 classes with zero recall in P-1 (100% resolved) | **PASSED** |
| **Target Classes Recall** | `class_6`, `class_36`, `class_85` | Recalls: 83.33%, 28.57%, 16.67% (All > 0%) | **PASSED** |
| **Preservation of Baselines** | No baseline or app modification | `checkpoints/pest/best_model.pth` and `app.py` untouched | **PASSED** |

---

## 2. Checkpoint Details

- **File Path**: `checkpoints/pest_p1/best_model.pth`
- **File Size**: 6,548,805 bytes (6.25 MB)
- **SHA256 Checksum**: `618656403cb5cfd66b6223d71a328077b66f4a10b79fb8fc30199e7652f5d3f3`
- **Stored Dictionary Keys**:
  - `'model_state_dict'`
  - `'class_names'` (Length: 83)
  - `'class_to_idx'` (Length: 83, mapping 0–82)
  - `'image_size'` (Value: 224)
  - `'architecture'` (`mobilenet_v3_small`)
  - `'backbone'` (`MobileNetV3-Small (Pretrained ImageNet-1K)`)
  - `'trained_epoch'` (Value: 25)
  - `'best_val_macro_f1'` (Value: 0.580408)
  - `'val_accuracy'` (Value: 0.726017)
  - `'val_macro_precision'` (Value: 0.603171)
  - `'val_macro_recall'` (Value: 0.590052)
  - `'experiment'` (`P-1`)

---

## 3. Comparative Test Evaluation (Held-Out Test Set: 4,392 Images)

Both baseline and P-1 models were evaluated on the exact same 4,392 held-out test images across all 83 classes:

| Metric | Baseline Pest Model | Experiment P-1 Pest Model | Absolute Delta | Relative Gain |
| :--- | :---: | :---: | :---: | :---: |
| **Test Accuracy** | 49.98% (2,195 / 4,392) | **74.00%** (3,250 / 4,392) | **+24.02%** | **+48.06%** |
| **Macro F1-Score** | 31.03% | **63.24%** | **+32.21%** | **+103.80%** |
| **Macro Recall** | 34.70% | **63.10%** | **+28.40%** | **+81.84%** |
| **Macro Precision** | 44.14% | **64.74%** | **+20.60%** | **+46.67%** |
| **Weighted F1-Score** | 46.50% | **73.72%** | **+27.22%** | **+58.54%** |
| **Zero-Recall Classes** | 15 classes (18.1%) | **0 classes** (0.0%) | **-15 classes** | **-100.0%** |

---

## 4. Per-Class Verification for Target Rare Classes

Classes `class_6`, `class_36`, and `class_85` were absent in the validation split due to severe dataset imbalance. The weighted cross-entropy loss applied in P-1 enabled positive generalization on test images:

| Class Code | Class Name | Test Support | Baseline Recall | P-1 Recall | Baseline F1 | P-1 F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `class_6` | Rice Stemfly | 6 | 33.33% (2/6) | **83.33%** (5/6) | 28.57% | **76.92%** |
| `class_36` | Beet Fly (Mangold Fly) | 7 | 0.00% (0/7) | **28.57%** (2/7) | 0.00% | **33.33%** |
| `class_85` | Bactrocera Tsuneonis (Japanese Fruit Fly) | 6 | 0.00% (0/6) | **16.67%** (1/6) | 0.00% | **20.00%** |

---

## 5. Reproducibility & Live Evaluation Consistency

Live re-inference was performed on the full test set using `checkpoints/pest_p1/best_model.pth`:
- **FP16 Autocast Inference**:
  - Test Accuracy: **73.9982%** (3,250 / 4,392 images correctly classified)
  - Macro F1: **63.2389%**
  - **Match with JSON Report**: Exact match ($< 10^{-5}$ delta)
- **FP32 Native Inference**:
  - Test Accuracy: **73.9526%** (3,248 / 4,392 images correctly classified)
  - Macro F1: **63.1453%**
  - Delta: 2 images out of 4,392 ($0.045\%$), standard rounding difference between FP16 Tensor Core arithmetic and FP32.

---

## 6. Safety & Baseline Preservation Confirmation

- **Baseline Checkpoint**: `checkpoints/pest/best_model.pth` has not been modified or overwritten.
- **Baseline Reports**: `reports/pest/*` remain unaltered.
- **Application**: `app.py` has not been modified.
- **Dataset**: `data/processed/pest/` splits remain clean, isolated, and unmodified.
