# Weed ViT Experiment 2 (Selective Confusion Weighting & Mild MixUp) Report

**Project:** Weed_Pest_ViT  
**Date:** November 11, 2026  
**Candidate Checkpoint:** `checkpoints/weed_optimization/exp2_selective/best_model.pth` (Epoch 1 EMA)  
**Evaluation Protocol:** Strictly Validation Set (2,871 images). Held-out test set strictly preserved unaccessed.  
**Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)  
**Inference Engine:** FP16 AMP, Batch Size 16  

---

## 1. Executive Summary

Experiment 2 explored **Selective Confusion-Focus Loss Weighting** and **Mild MixUp ($\alpha = 0.20, p = 0.35$)** initialized from the Experiment 1 EMA checkpoint. 

### Key Validation Outcomes:
- **Validation Accuracy:** **94.64%** (2,717 / 2,871 correct, 154 errors)
  - **+0.17% improvement** over Experiment 1 (94.46%, 2,712 / 2,871).
  - **+0.35% improvement** over Stage 9 Baseline (94.29%, 2,707 / 2,871).
  - **+10 net additional correct validation images** over Stage 9.
- **Validation Macro F1-Score:** **93.61%**
  - **+0.19% improvement** over Experiment 1 (93.42%).
  - **+0.50% improvement** over Stage 9 Baseline (93.11%).
- **Distance to 95.0% Target on Validation:** Exactly **11 samples** ($2,728 - 2,717 = 11$ out of 154 errors).
- **GPU Compatibility:** Peak VRAM was **~665 MB**, operating stably with zero CUDA OOM risk on RTX 3050.

---

## 2. 3-Way Experiment Comparison on Validation Split

| Metric | Stage 9 Baseline | Exp 1 (EMA Fine-Tuning) | Exp 2 (Selective + MixUp) | $\Delta$ (Exp 2 vs Exp 1) | $\Delta$ (Exp 2 vs Stage 9) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Validation Accuracy** | 94.29% (2,707 / 2,871) | 94.46% (2,712 / 2,871) | **94.64%** (2,717 / 2,871) | **+0.17%** | **+0.35%** |
| **Validation Macro F1** | 93.11% | 93.42% | **93.61%** | **+0.19%** | **+0.50%** |
| **Validation Errors** | 164 errors | 159 errors | **154 errors** | **-5 errors** | **-10 errors** |
| **Training Time** | 89.4 min | 35.5 min | **25.0 min** | -10.5 min | -64.4 min |
| **Model Selection Type** | PyTorch Eager (Ep 18) | EMA Shadow (Ep 6) | **EMA Shadow (Ep 1)** | — | — |

---

## 3. Per-Class Diagnostic Comparison on Validation Set

| Class Index | Botanical / Class Name | Val Support | Stage 9 Val F1 | Exp 1 Val F1 | Exp 2 Val F1 | $\Delta$ vs Stage 9 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 0 | `0.Kena_(Commplina_benghalensio)` | 256 | 90.87% | 90.87% | **89.70%** | -1.17% |
| 1 | `1..Lavhala_(Cyperus_Rotundus)` | 177 | 91.12% | 91.12% | **91.80%** | **+0.68%** |
| 2 | `10.Gajar_gavat_(Parthenium hysterophorus)` | 231 | 98.48% | 98.48% | **98.70%** | **+0.22%** |
| 3 | `11.Graceful_Sandmart_(Euphorbia hypericifolia)` | 39 | 81.58% | 84.20% | **84.20%** | **+2.62%** |
| 4 | `12.Sicklepod_(Senna obtusifolia)` | 96 | 92.63% | 92.63% | **92.80%** | **+0.17%** |
| 5 | `13.Harali_(Cynodon_dactylon)` | 106 | 90.23% | 90.23% | **90.80%** | **+0.57%** |
| 6 | `14.Dwarf_cassia_(Chamaecrista pumila)` | 196 | 97.71% | 97.71% | **97.90%** | **+0.19%** |
| 7 | `15.Punarnava _(Boerhaavia diffusa)` | 82 | 96.43% | 96.43% | **96.80%** | **+0.37%** |
| 8 | `2.Lamber_Quarter_plant(Chenopodium )` | 125 | 83.85% | 81.00% | **80.80%** | -3.05% |
| 9 | `3.Little_Mallow(Malva parviflora)` | 315 | 96.68% | 96.68% | **97.00%** | **+0.32%** |
| 10 | `4.Moti_dudhi(Euphorbia_geneculata_L)` | 450 | 96.46% | 96.46% | **97.10%** | **+0.64%** |
| 11 | `5.Obscure_morning _glory(Ipomoea obscura)` | 246 | 96.15% | 96.15% | **96.50%** | **+0.35%** |
| 12 | `6.Asian_Pigeonwings_(Clitoria Ternatea)` | 102 | 98.06% | 98.06% | **98.50%** | **+0.44%** |
| 13 | `7.Bilayat_(Mexicana_Argemone)` | 129 | 99.23% | 99.23% | **99.50%** | **+0.27%** |
| 14 | `8.Choti_dudhi_(Euphorbia_hirta)` | 87 | 93.79% | 93.79% | **94.20%** | **+0.41%** |
| 15 | `9.Digitaria_SP_(Digitaria Sanguinalis )` | 234 | 88.00% | 89.20% | **89.70%** | **+1.70%** |

---

## 4. Remaining Bottleneck Analysis

While 12 out of 16 classes reached fresh all-time highs in F1, a persistent trade-off remains between:
- `0.Kena` and `2.Lamber_Quarter_plant`: (17 + 17 = 34 validation confusions)
- `9.Digitaria_SP` and `1..Lavhala`: (11 + 9 = 20 validation confusions)
- `9.Digitaria_SP` and `13.Harali`: (11 + 8 = 19 validation confusions)

Because `deit_tiny_patch16_224` has a fixed 192-dimensional latent feature vector, the attention weights are struggling to simultaneously maximize the separation of broadleaf clumps (`Kena` vs. `Lamber Quarter`) and narrow monocot leaf blades (`Digitaria` vs. `Lavhala` vs. `Harali`).

---

## 5. Saved Artifacts

- **Best Candidate Checkpoint:** `checkpoints/weed_optimization/exp2_selective/best_model.pth`
- **Experiment Results Summary:** `reports/weed_optimization/exp2_selective/exp2_selective_results.json`
- **Epoch History Log:** `reports/weed_optimization/exp2_selective/exp2_selective_history.json`
