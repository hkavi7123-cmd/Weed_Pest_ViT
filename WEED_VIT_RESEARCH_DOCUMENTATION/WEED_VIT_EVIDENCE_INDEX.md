# Weed ViT Evidence Traceability Index

**Project:** `C:\Users\ASUS\Desktop\Weed_Pest_ViT` | **Generated:** 2026-12-08

This index maps every empirical claim, hyperparameter, architectural detail, evaluation metric, and discrepancy in `WEED_VIT_RESEARCH_DOSSIER.md` directly to verified project artifacts and exact line numbers/keys.

---

## 1. Dataset & Leakage Audit Evidence

| Claim / Fact | Exact Value / Detail | Source File & Line / Key | Verification Status |
| :--- | :--- | :--- | :--- |
| MH-Weed16 Total Processed Images | `19,141` `.png` files across `16` classes (`Train=13,392`, `Val=2,871`, `Test=2,878`) | `reports/stage9_optimization/data_audit_results.json:5-11` & Direct PIL/SHA-256 scan of `data/processed/weed/` | `VERIFIED` |
| Split Ratio & Random Seed | `70%` train (`test_size=0.30, random_state=42`), then `50/50` val/test (`test_size=0.50, random_state=42`) per class | `split_weed_dataset.py:4, 15, 29-31` | `VERIFIED` |
| Exact Resolutions & Color Modes | `18,189` at `224×224`, `952` at `512×512` (`936` in class 10 + `16` in class 4); `19,089` RGB, `52` RGBA | Direct PIL scan (`audit_remaining_out.json:2-195`) | `VERIFIED` |
| Class Imbalance Ratio | Min `183` train (`11.Graceful_Sandmart`), Max `2,101` train (`4.Moti_dudhi`), ratio `11.48:1`, mean `837.0` | `reports/stage9_optimization/data_audit_results.json:12-17` | `VERIFIED` |
| Cross-Split Exact Hash Duplicates | `126` pairs total: `58` train$\leftrightarrow$test (`2.02%`), `57` train$\leftrightarrow$val (`1.99%`), `11` val$\leftrightarrow$test; `0` cross-class duplicates; `328` `* - Copy` files in raw folder | `reports/accuracy_improvement_plan.md:57-62`, `reports/stage9_optimization/data_audit_results.json:20-21`, & direct SHA-256 scan | `VERIFIED` (`CONFLICTING` with `vit_implementation_plan.md:60`) |
| Near-Duplicate dHash Matches | `59` cross-split perceptual dHash matches | `stage9_data_audit.py` & `reports/stage9_optimization/data_audit_results.json:21` | `VERIFIED` |
| Raw Archives Structure | `UAV.zip` (`283` entries), `Canon Camera_Clicks.zip` (`346`), `intel Real Sense Depth_Annotations.zip` (`19,972`), `intel Real Sense Depth_Clicks.zip` (`6,657`), `iPhone_Clicks.zip` (`577`), `16 Classes of Weed_Species.zip` (`19,158`) | `audit_remaining_out.json:267-405` (`zipfile` scan) | `VERIFIED` |

---

## 2. Model Architectures & Parameter Counts

| Claim / Fact | Exact Value / Detail | Source File & Line / Key | Verification Status |
| :--- | :--- | :--- | :--- |
| Baseline Weed CNN | `torchvision.models.mobilenet_v3_small(weights=None)`, head replaced to `out_features=16`, `1,534,256` params reported | `train_weed.py:11, 56-59`, `reports/edge_ai/benchmark_results.csv:2` | `CONFLICTING` (`stage9_weed_integration_report.md:29` cites `1,529,824`) |
| DeiT-Tiny Patch16-224 Spec | `deit_tiny_patch16_224.fb_in1k`: $16\times 16$ patch, $14\times 14 = 196$ spatial patches + 1 `[CLS]` = 197 tokens, $D=192$, depth $L=12$, heads $H=3$, MLP $\times 4$ ($768$) | `.venv/Lib/site-packages/timm/models/deit.py`, `src/train_weed_vit.py:124`, `vit_implementation_plan.md:112-123` | `VERIFIED` |
| DeiT-Tiny Exact 16-Class Params | Exact formula = **`5,527,504`** (`1000`-class = `5,717,416`; `83`-class = `5,540,435`) | Analytic calculation via `check_params_and_ckpts.py` | `CONFLICTING` (`app.py:1035` says `5,532,496`; `stage9_report.md:29` says `5,538,064`) |
| DeiT-Small Patch16-224 Spec & Params | `deit_small_patch16_224.fb_in1k`: $D=384$, depth $L=12$, heads $H=6$, head dim `64`, exact 16-class params = **`21,671,824`** (`1000`-class = `22,050,664`) | `.venv/Lib/site-packages/timm/models/deit.py`, `src/train_weed_opt_exp3_deit_small.py:42`, `exp3/final_test/test_results.json:4` | `CONFLICTING` (`validation_results.json:5` prints `22,050,664`) |

---

## 3. Experimental Hyperparameters, Val Metrics, and Held-Out Test Metrics

| Experiment | Key Hyperparameters Source | Validation Metrics Source | Held-Out Test ($N=2,878$) Source | Checkpoint File & Size |
| :--- | :--- | :--- | :--- | :--- |
| **Baseline Weed CNN** | `train_weed.py:1-121` | `NOT FOUND` (hardcoded `~74.40%` fallback in `app.py:420`) | `reports/weed/weed_evaluation_summary_test.json`, `reports/evaluation_summary.json:2-13`, `evaluate_models.py` | `checkpoints/weed/best_model.pth` (`5.98 MB` / `6,272,517 B`) |
| **Stage 3 Weed ViT** | `src/train_weed_vit.py:1-469` | `reports/vit_migration/weed_vit_results.json:68-132` (Ep 5: Val Acc `91.92%`, Macro F1 `90.17%`) | `reports/vit_migration/weed_vit_results.json:18-26`, `weed_vit_classification_report.csv:1-20` (Acc `90.51%`, F1 `88.46%`) | `checkpoints/weed_vit/best_model.pth` (`21.13 MB` / `22,157,225 B`) |
| **Stage 9 Weed ViT** | `src/train_stage9_weed_vit.py:1-447` | `reports/stage9_optimization/weed_stage9_results.json:10, 148-152` (Ep 18: Val Acc `94.29%`, F1 `93.11%`); Val TTA null result in `weed_validation_analysis.json:1-7` | `reports/stage9_optimization/weed_stage9_results.json:11-21`, `weed_stage9_classification_report.csv:1-17` (Acc `94.13%`, F1 `92.88%`) | `checkpoints/stage9_weed/best_model.pth` (`63.44 MB` / `66,519,601 B`) + `weed_vit_s9_traced.pt` (`21.45 MB`) |
| **Exp 1: EMA Fine-Tuning** | `src/train_weed_opt_exp1_ema.py:1-565` | `reports/weed_optimization/exp1_ema/exp1_ema_results.json:6-30`, `exp1_ema_history.json:63-73` (Ep 6 EMA: Val Acc `94.46%`, F1 `93.42%`) | `reports/weed_optimization/exp1_ema/final_test/test_results.json:1-16`, `classification_report.csv:1-17`, `confusion_matrix.json:1-452` (Acc **`94.54%`**, F1 **`93.97%`**) | `checkpoints/weed_optimization/exp1_ema/best_model.pth` (`21.14 MB` / `22,170,601 B`) |
| **Exp 2: Selective + MixUp** | `src/train_weed_opt_exp2_selective.py:1-580` | `reports/weed_optimization/exp2_selective/exp2_selective_results.json:6-36`, `exp2_selective_history.json:1-13` (Ep 1 EMA: Val Acc **`94.64%`**, F1 **`93.61%`**) | `reports/weed_optimization/exp2_selective/final_test/test_results.json:1-16`, `classification_report.csv:1-17`, `confusion_matrix.json:1-452` (Acc `94.23%`, F1 `93.53%`) | `checkpoints/weed_optimization/exp2_selective/best_model.pth` (`21.14 MB` / `22,170,601 B`) |
| **Exp 3: DeiT-Small** | `src/train_weed_opt_exp3_deit_small.py:1-847` | `reports/weed_optimization/exp3_deit_small/validation_results.json:1-17`, `training_history.json:115-129` (Ep 8 Online: Val Acc `93.90%`, F1 `92.84%`) | `reports/weed_optimization/exp3_deit_small/final_test/test_results.json:1-18`, `classification_report.csv:1-17`, `confusion_matrix.json:1-452` (Acc `93.85%`, F1 `93.01%`) | `checkpoints/weed_optimization/exp3_deit_small/best_model.pth` (`82.73 MB` / `86,749,737 B`) + `weed_deit_small_traced.pt` (`83.05 MB`) |

---

## 4. Application, Explainability, Edge AI & Test Suite Evidence

| Component | Key Claim / Mechanism | Source File & Line |
| :--- | :--- | :--- |
| **Streamlit App Overview** | 3,174-line, 3-tab app (`Real-Time Diagnostic Tool`, `Model Performance Dashboard`, `Prediction History & Reports`); defaults to Stage 9 Weed ViT (`94.13%`) TorchScript | `app.py:1-3174` (badges/views at `1013-1510`, offline dash `2176-2215`) |
| **ViT Grad-CAM ($14\times 14$)** | Hooks `blocks[-1].norm1`, extracts token activations `[B, 197, 192]`, removes `[CLS]` token (`[:, 1:, :]`), reshapes `196 -> 14×14`, GAP gradient channel weighting, ReLU, bilinear upsample | `src/vit_explainability.py:1-150` |
| **TorchScript Parity & Offline Benchmarks** | `0.00000000` MAE parity, BS=1 Weed ViT TS latency `10.72 ms` (`93.3 FPS`, `29.23 MB` peak GPU VRAM, `1108.22 MB` RAM); 10 legacy/Stage-7 artifacts = `122.96 MB` | `benchmark_offline_edge.py`, `reports/edge_ai/offline_benchmark_summary.csv:1-11`, `offline_validation_report.md:1-100`, `test_offline_edge_validation.py:1-289` |
| **Automated Test Suites** | 8 unit/integration suites (`47/47` reported passing in `stage9_weed_integration_report.md:84-94`); *not re-executed in current sandbox due to Windows WDAC `shm.dll` WinError 4551* | `test_stage9_weed_integration.py`, `test_vit_integration.py`, `test_p1_integration.py`, `test_gradcam_feature.py`, `test_dashboard_feature.py`, `test_history_and_reports.py`, `test_offline_edge_validation.py`, `test_inference_comparison.py` |
