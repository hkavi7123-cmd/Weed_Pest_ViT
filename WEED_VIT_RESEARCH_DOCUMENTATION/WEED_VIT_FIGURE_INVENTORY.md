# Weed ViT Figure Inventory

**Generated:** 2026-12-08 | **Project:** `C:\Users\ASUS\Desktop\Weed_Pest_ViT`

Every existing PNG figure under `reports/` was inspected programmatically using `Pillow (PIL 12.3.0)` for exact pixel dimensions, color mode, and file byte size.

---

## Part A: Existing Verified Figures in Repository (`reports/`)

### A.1 Weed ViT & Weed Baseline Figures (Primary IEEE Paper Scope)

| # | Figure File Path | Scope | Linked Experiment / Script | Dimensions (W × H px) | Color Mode | File Size | Paper Suitability | Status |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| 1 | `reports/weed/weed_confusion_matrix_test.png` | Weed Baseline CNN | `evaluate_models.py` (`test_results`, $N=2,878$) | `3923 × 3456` | RGBA | 612.3 KB (`627,010 B`) | Baseline reference / appendix comparison | VERIFIED |
| 2 | `reports/weed/weed_confusion_matrix_normalized_test.png` | Weed Baseline CNN | `evaluate_models.py` (`test_results`, $N=2,878$) | `3923 × 3456` | RGBA | 752.5 KB (`770,558 B`) | Normalized baseline matrix; sharp print resolution | VERIFIED |
| 3 | `reports/vit_migration/weed_vit_training_curves.png` | Stage 3 Weed ViT | `src/train_weed_vit.py` (11 epochs trained) | `2800 × 1000` | RGBA | 183.7 KB (`188,087 B`) | Shows loss/accuracy/Macro F1 convergence of first ViT migration | VERIFIED |
| 4 | `reports/vit_migration/weed_vit_confusion_matrix.png` | Stage 3 Weed ViT | `src/train_weed_vit.py` ($N=2,878$ test) | `2400 × 2000` | RGBA | 454.9 KB (`465,775 B`) | Pre-optimization ViT confusion baseline | VERIFIED |
| 5 | `reports/weed_optimization/exp1_ema/final_test/confusion_matrix.png` | **Weed Opt Exp 1 (Champion)** | `src/evaluate_weed_exp1_ema_test.py` ($N=2,878$) | `2228 × 1957` | RGBA | 174.3 KB (`178,526 B`) | **Essential primary test confusion matrix (94.54% Acc, 93.97% F1)** | VERIFIED |
| 6 | `reports/weed_optimization/exp2_selective/final_test/confusion_matrix.png` | Weed Opt Exp 2 | `src/evaluate_weed_exp2_selective_test.py` ($N=2,878$) | `2228 × 1957` | RGBA | 177.0 KB (`181,273 B`) | Ablation comparison matrix (94.23% Acc, 93.53% F1) | VERIFIED |
| 7 | `reports/weed_optimization/exp3_deit_small/validation_confusion_matrix.png` | Weed Opt Exp 3 (Val) | `src/train_weed_opt_exp3_deit_small.py` ($N=2,871$ val) | `2228 × 1957` | RGBA | 176.7 KB (`180,981 B`) | Validation-stage diagnostic for DeiT-Small | VERIFIED |
| 8 | `reports/weed_optimization/exp3_deit_small/final_test/confusion_matrix.png` | Weed Opt Exp 3 (Test) | `src/evaluate_weed_exp3_deit_small_test.py` ($N=2,878$) | `2228 × 1957` | RGBA | 177.4 KB (`181,691 B`) | Architectural scaling ablation matrix (93.85% Acc) | VERIFIED |

### A.2 Pest Benchmark Figures (Dual-System Workspace Context)

| # | Figure File Path | Scope | Linked Experiment | Dimensions (W × H px) | Color Mode | File Size | Status |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| 9 | `reports/pest/pest_confusion_matrix_test.png` | Pest Baseline CNN | `evaluate_models.py` (83 cls, $N=4,392$) | `6554 × 5930` | RGBA | 1,027.8 KB (`1,052,495 B`) | VERIFIED |
| 10 | `reports/pest/pest_confusion_matrix_normalized_test.png` | Pest Baseline CNN | `evaluate_models.py` (83 cls, $N=4,392$) | `6554 × 5930` | RGBA | 1,036.9 KB (`1,061,772 B`) | VERIFIED |
| 11 | `reports/accuracy_improvement/P-1/p1_training_curves.png` | Pest P-1 CNN | `src/train_pest_p1.py` | `2800 × 1000` | RGBA | 167.1 KB (`171,130 B`) | VERIFIED |
| 12 | `reports/accuracy_improvement/P-1/pest_p1_confusion_matrix_raw.png` | Pest P-1 CNN | `src/train_pest_p1.py` | `4800 × 4400` | RGBA | 355.8 KB (`364,297 B`) | VERIFIED |
| 13 | `reports/accuracy_improvement/P-1/pest_p1_confusion_matrix_normalized.png` | Pest P-1 CNN | `src/train_pest_p1.py` | `4800 × 4400` | RGBA | 367.5 KB (`376,296 B`) | VERIFIED |
| 14 | `reports/vit_migration/pest_vit_training_curves.png` | Stage 4 Pest ViT | `src/train_pest_vit.py` | `2800 × 1000` | RGBA | 168.9 KB (`172,927 B`) | VERIFIED |
| 15 | `reports/vit_migration/pest_vit_confusion_matrix.png` | Stage 4 Pest ViT | `src/train_pest_vit.py` | `3600 × 3200` | RGBA | 103.7 KB (`106,233 B`) | VERIFIED |

> **Note:** An additional non-report UI branding asset exists at `src/assets/sprout.png` (created during Stage 7 to replace the CDN icon in `app.py`).

---

## Part B: Recommended New Figures for IEEE Conference Paper (Not Yet Generated as Standalone Files)

| Priority | Proposed Figure Title | Source Data Already Available in Repo | Purpose in IEEE Paper |
| :---: | :--- | :--- | :--- |
| **High** | **Fig. 1: End-to-End Weed ViT Architecture & Optimization Pipeline** | Mermaid spec in `WEED_VIT_RESEARCH_DOSSIER.md` Sec. 4 & 5 | Visualizes Patch Embedding ($16 \times 16 \to 196$), DeiT-Tiny Transformer blocks, Progressive Unfreezing, EMA ($\alpha=0.999$), and TorchScript/Grad-CAM deployment. |
| **High** | **Fig. 2: MH-Weed16 Per-Class Sample Distribution & 11.48:1 Imbalance Chart** | `reports/stage9_optimization/data_audit_results.json` (`WEED_VIT_DATASET_SUMMARY.csv`) | Shows Train/Val/Test counts across 16 species and motivates $\sqrt{N_{\max}/N_c}$ class weighting. |
| **High** | **Fig. 3: Progressive Weed Accuracy & Macro F1 Trajectory (74.18% $\to$ 94.54%)** | `WEED_VIT_EXPERIMENT_COMPARISON.csv` & epoch JSON logs | Multi-stage progression bar/line plot comparing CNN Baseline, Stage 3 ViT, Stage 9 ViT, Exp 1 EMA, Exp 2 Selective, and Exp 3 DeiT-Small. |
| **High** | **Fig. 4: Training/Validation Loss & Macro F1 Curves for Stage 9, Exp 1 EMA, Exp 2, and Exp 3** | `weed_stage9_results.json`, `exp1_ema_history.json`, `exp2_selective_history.json`, `exp3_deit_small/training_history.json` | Directly illustrates online vs EMA validation stability, early stopping epochs, and Exp 3 cold-start trajectory. **Gap:** Only Stage 3 currently has a saved PNG training curve. |
| **Medium** | **Fig. 5: Per-Class F1 Progression Heatmap Across Stages (CNN $\to$ Stage 3 $\to$ Stage 9 $\to$ Exp 1 EMA)** | 4 verified test CSVs in `reports/` | Highlights difficult classes (`11.Graceful_Sandmart`: 57.14% $\to$ 93.67%, `2.Lamber_Quarter_plant`: 38.00% $\to$ 79.84%). |
| **Medium** | **Fig. 6: ViT Grad-CAM ($14 \times 14$ Token Reshaping) vs. CNN Grad-CAM ($7 \times 7$) Qualitative Grid** | `src/vit_explainability.py` & `app.py` | Visual proof of foliage attention focus on representative weed classes + Streamlit GUI screenshot (must be captured live). |
| **Medium** | **Fig. 7: Hard Confusion Cluster Breakdown (*Kena $\leftrightarrow$ Chenopodium*, *Digitaria $\leftrightarrow$ Lavhala $\leftrightarrow$ Harali*)** | `reports/weed_optimization/exp1_ema/final_test/confusion_matrix.json` & `exp3/final_test/confusion_matrix.json` | Explains the structural 157-error ceiling short of 95%. |
