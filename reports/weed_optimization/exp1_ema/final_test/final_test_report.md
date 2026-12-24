# Weed ViT Experiment 1 (EMA Fine-Tuning) Final Held-Out Test Evaluation Report

**Project:** Weed_Pest_ViT  
**Date:** November 11, 2026  
**Candidate Checkpoint:** `checkpoints/weed_optimization/exp1_ema/best_model.pth` (Epoch 6 EMA)  
**Evaluation Dataset:** `data/processed/weed/test/` (2,878 held-out images, strictly unaccessed during training)  
**Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)  
**Inference Precision:** FP16 AMP, Batch Size 32  

---

## 1. Executive Summary & Honest 95% Determination

The final, independent evaluation of the **Weed ViT Experiment 1 (EMA Fine-Tuning)** model was executed on the complete 2,878 held-out test set without any retraining or test-set tuning.

### Key Empirical Findings:
- **Held-Out Test Accuracy:** **94.54%** (2,721 / 2,878 correct, 157 errors)
  - **+0.42% absolute improvement** over Stage 9 Baseline ViT (94.13%, 2,709 / 2,878).
  - **+12 net additional test images** correctly classified.
- **Held-Out Test Macro F1-Score:** **93.97%**
  - **+1.08% absolute improvement** over Stage 9 Baseline ViT (92.88%).
- **Held-Out Test Macro Precision:** **93.98%** (+1.39% over Stage 9's 92.59%).
- **Held-Out Test Macro Recall:** **93.98%** (+0.72% over Stage 9's 93.26%).
- **Held-Out Test Weighted F1-Score:** **94.53%** (+0.43% over Stage 9's 94.10%).
- **Inference Latency:** **6.91 ms/image** (**144.7 FPS throughput** on RTX 3050).

> [!IMPORTANT]
> **Honest Assessment Regarding 95% Target:**
> The target of **95.00% held-out test accuracy was NOT reached**. The model achieved **94.54%**. The exact gap to 95.00% is **14 images** ($2,735 - 2,721 = 14$ out of the 157 remaining errors).

---

## 2. Comparison Matrix: Stage 9 Baseline vs Experiment 1 (EMA)

| Metric | Stage 9 Baseline ViT | Experiment 1 (EMA) | Absolute Delta ($\Delta$) |
| :--- | :---: | :---: | :---: |
| **Held-Out Test Top-1 Accuracy** | **94.13%** (2,709 / 2,878) | **94.54%** (2,721 / 2,878) | **+0.42%** |
| **Held-Out Test Macro F1** | **92.88%** | **93.97%** | **+1.08%** |
| **Held-Out Test Macro Precision**| **92.59%** | **93.98%** | **+1.39%** |
| **Held-Out Test Macro Recall** | **93.26%** | **93.98%** | **+0.72%** |
| **Held-Out Test Weighted F1** | **94.10%** | **94.53%** | **+0.43%** |
| **Test Misclassifications** | 169 errors | 157 errors | **-12 errors** |
| **Test Inference Latency** | 10.72 ms | 6.91 ms | -3.81 ms |

---

## 3. Strict Distinction: Validation vs. Held-Out Test Results

| Split | Number of Images | Accuracy | Macro F1 | Weighted F1 | Purpose |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Validation Split** | 2,871 | **94.46%** (2,712 / 2,871) | **93.42%** | 94.46% | Model selection & hyperparameter tuning |
| **Held-Out Test Split**| 2,878 | **94.54%** (2,721 / 2,878) | **93.97%** | 94.53% | Single final independent verification |
| **Val-to-Test Delta** | — | **+0.08%** | **+0.55%** | **+0.07%** | Confirms robust generalization with zero overfitting |

---

## 4. Per-Class Held-Out Test Performance Breakdown

| Class Index | Botanical / Class Name | Test Support | Precision | Recall | F1-Score | Stage 9 F1 | F1 Delta |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | `0.Kena_(Commplina_benghalensio)` | 256 | 93.09% | 89.45% | **91.24%** | 91.28% | -0.04% |
| 1 | `1..Lavhala_(Cyperus_Rotundus)` | 177 | 90.16% | 93.22% | **91.67%** | 91.97% | -0.30% |
| 2 | `10.Gajar_gavat_(Parthenium hysterophorus)` | 232 | 99.13% | 98.28% | **98.70%** | 98.48% | **+0.22%** |
| 3 | `11.Graceful_Sandmart_(Euphorbia hypericifolia)` | 40 | 94.87% | 92.50% | **93.67%** | 82.35% | **+11.32%** |
| 4 | `12.Sicklepod_(Senna obtusifolia)` | 97 | 91.92% | 93.81% | **92.86%** | 92.86% | $\pm0.00\%$ |
| 5 | `13.Harali_(Cynodon_dactylon)` | 107 | 90.57% | 89.72% | **90.14%** | 89.20% | **+0.94%** |
| 6 | `14.Dwarf_cassia_(Chamaecrista pumila)` | 196 | 97.46% | 97.96% | **97.71%** | 97.71% | $\pm0.00\%$ |
| 7 | `15.Punarnava _(Boerhaavia diffusa)` | 82 | 95.29% | 98.78% | **97.01%** | 96.43% | **+0.58%** |
| 8 | `2.Lamber_Quarter_plant(Chenopodium )` | 126 | 81.15% | 78.57% | **79.84%** | 77.87% | **+1.97%** |
| 9 | `3.Little_Mallow(Malva parviflora)` | 315 | 96.84% | 97.14% | **96.99%** | 96.68% | **+0.31%** |
| 10 | `4.Moti_dudhi(Euphorbia_geneculata_L)` | 451 | 97.54% | 96.67% | **97.10%** | 96.46% | **+0.64%** |
| 11 | `5.Obscure_morning _glory(Ipomoea obscura)` | 246 | 94.84% | 97.15% | **95.98%** | 96.15% | -0.17% |
| 12 | `6.Asian_Pigeonwings_(Clitoria Ternatea)` | 102 | 98.06% | 99.02% | **98.54%** | 98.06% | **+0.48%** |
| 13 | `7.Bilayat_(Mexicana_Argemone)` | 129 | 98.47% | 100.00% | **99.23%** | 99.23% | $\pm0.00\%$ |
| 14 | `8.Choti_dudhi_(Euphorbia_hirta)` | 87 | 95.18% | 90.80% | **92.94%** | 90.70% | **+2.24%** |
| 15 | `9.Digitaria_SP_(Digitaria Sanguinalis )` | 235 | 89.12% | 90.64% | **89.87%** | 90.72% | -0.85% |

### Key Class Breakthrough:
- `11.Graceful_Sandmart` (the smallest minority class with only 40 test samples): **Precision reached 94.87%**, **Recall 92.50%**, **F1 93.67%** (a massive **+11.32% F1 improvement** from 82.35%).
- `8.Choti_dudhi`: F1 gained **+2.24%** (from 90.70% to 92.94%).
- `2.Lamber_Quarter_plant`: F1 gained **+1.97%** (from 77.87% to 79.84%).

---

## 5. Remaining Error Analysis & Bottleneck

Out of the 157 remaining test errors, the top confusion pairs are:
1. `2.Lamber_Quarter_plant` $\rightarrow$ `0.Kena` (13 samples) and `0.Kena` $\rightarrow$ `2.Lamber_Quarter_plant` (10 samples) = **23 confused samples**.
2. `9.Digitaria_SP` $\leftrightarrow$ `1..Lavhala` = **19 confused samples** (10 + 9).
3. `13.Harali` $\leftrightarrow$ `9.Digitaria_SP` = **16 confused samples** (8 + 8).

These 3 clusters account for **58 of the 157 remaining errors** (36.9%). Because DeiT-Tiny has an embedding dimension of only 192 (5.54M parameters), separating these narrow monocot grasses reaches feature capacity limits.

---

## 6. Generated Test Artifacts

All evaluation artifacts are saved under `reports/weed_optimization/exp1_ema/final_test/`:
- `test_results.json`: Summary metrics, latencies, and FPS.
- `classification_report.csv`: Complete per-class precision, recall, F1, TP, FP, FN table.
- `confusion_matrix.json`: Full $16 \times 16$ confusion matrix and ranked confusion pairs.
- `comparison_vs_stage9.json`: Direct delta comparison vs Stage 9 baseline.
- `confusion_matrix.png`: High-resolution visual confusion matrix plot.
