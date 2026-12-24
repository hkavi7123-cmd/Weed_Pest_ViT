# 🐛 Experiment P-1: Pest Classification Results Report

**Model**: MobileNetV3-Small (ImageNet-1K Pretrained)  
**Input Resolution**: $224 \times 224$ pixels  
**Checkpoint Path**: `C:\Users\ASUS\Desktop\Weed_Pest_ViT\checkpoints\pest_p1\best_model.pth`  
**Training Duration**: 115.58 minutes across 33 epochs (Best model: Epoch 25)  

---

## 🎯 Comparative Metrics: Baseline vs Experiment P-1

| Metric | Baseline (Scratch, 160px) | Experiment P-1 (Pretrained, 224px, Weighted) | Absolute Improvement |
| :--- | :---: | :---: | :---: |
| **Overall Test Accuracy** | 49.98% | **74.00%** | **+24.02%** |
| **Macro F1-Score** | 31.03% | **63.24%** | **+32.21%** |
| **Macro Recall** | 34.70% | **63.10%** | **+28.40%** |
| **Macro Precision** | 44.14% | **64.74%** | **+20.60%** |
| **Weighted F1-Score** | 46.50% | **73.72%** | **+27.22%** |
| **Zero-Recall Classes** | 15 classes | **0 classes** | **-15 classes** |

---

## 📁 Generated Artifacts

- **Model Checkpoint**: `C:\Users\ASUS\Desktop\Weed_Pest_ViT\checkpoints\pest_p1\best_model.pth`
- **Training Curves**: `reports/accuracy_improvement/P-1/p1_training_curves.png`
- **Normalized Confusion Matrix**: `reports/accuracy_improvement/P-1/pest_p1_confusion_matrix_normalized.png`
- **Raw Counts Confusion Matrix**: `reports/accuracy_improvement/P-1/pest_p1_confusion_matrix_raw.png`
- **Classification Report CSV**: `reports/accuracy_improvement/P-1/pest_p1_classification_report.csv`
- **Classification Report TXT**: `reports/accuracy_improvement/P-1/pest_p1_classification_report.txt`
- **Summary JSON**: `reports/accuracy_improvement/P-1/pest_p1_experiment_results.json`
