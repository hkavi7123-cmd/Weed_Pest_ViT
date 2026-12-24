# Weed ViT IEEE Conference Figure Catalog & Traceability Metadata

**Directory:** `WEED_VIT_RESEARCH_DOCUMENTATION/IEEE_FIGURES/`  
**Vector + Raster Formats:** `300 DPI` PNG (white background, `Times New Roman` serif) + vector `.pdf` and `.svg`  
**Scripts Directory:** `WEED_VIT_RESEARCH_DOCUMENTATION/IEEE_FIGURES/scripts/`

---

## Quick Status Overview

- **Total Generated Figure Sets:** **10 image files** covering **9 requested figures + 1 companion sub-figure** (`fig1`, `fig2`, `fig3`, `fig4`, `fig4b`, `fig5`, `fig6`, `fig7`, `fig8`, `fig10`), each exported in `.png` (300 DPI), `.pdf` (TrueType Type 42 fonts), and `.svg`.
- **Not Generated (`1` Figure):** `fig9_gradcam_explainability.png` — zero pre-saved Grad-CAM outputs exist in the repository, and running `src/vit_explainability.py` via `.venv` PyTorch inside the current Windows sandbox fails with `OSError: [WinError 4551] An Application Control policy has blocked this file (torch\lib\torch.dll)`. A reproducible script (`scripts/generate_fig9_gradcam.py`) has been provided for local execution outside the sandbox; no synthetic heatmaps were fabricated.

---

## Detailed Figure Specifications

### Figure 1: Complete Weed ViT System Architecture
- **Figure Number:** Fig. 1
- **Title:** End-to-End Weed ViT Training, Optimization, and Air-Gapped Edge Deployment Architecture
- **Output Filenames:** `fig1_system_architecture.png`, `fig1_system_architecture.pdf`, `fig1_system_architecture.svg`
- **Generation Script:** `scripts/generate_fig1_architecture.py`
- **Source Files:** `split_weed_dataset.py`, `stage9_data_audit.py`, `train_weed.py`, `src/train_weed_vit.py`, `src/train_stage9_weed_vit.py`, `src/train_weed_opt_exp1_ema.py`, `src/train_weed_opt_exp2_selective.py`, `src/train_weed_opt_exp3_deit_small.py`, `src/vit_explainability.py`, `app.py`
- **Experiments Represented:** Baseline MobileNetV3-Small (`74.18%`), Stage 3 DeiT-Tiny (`90.51%`), Stage 9 DeiT-Tiny (`94.13%`), Experiment 1 EMA (`94.54%`), Experiment 2 Selective + MixUp (`94.23%`), and Experiment 3 DeiT-Small (`93.85%`).
- **Key Interpretation:** Explicitly separates dataset acquisition/auditing, GPU training branches under validation-only Macro F1 selection, and the deployed offline TorchScript/Streamlit inference path (`app.py` serves Stage 9 `weed_vit_s9_traced.pt` by default; Experiment 1 EMA remains `.pth`-only and is NOT yet integrated into `app.py`).
- **Verification Status:** `VERIFIED`
- **Caveats / Limitations:** MH-Weed16 raw scene annotations (`Crop with Weeds/`, `UAV.zip`) are outside the active single-plant classification pipeline and are omitted by design.
- **Recommended IEEE Caption:** *"End-to-end architecture of the Weed ViT system across dataset splitting/auditing (MH-Weed16), progressive Vision Transformer optimization experiments on a 4 GB RTX 3050 GPU, and strictly offline TorchScript/Streamlit deployment with $14\times 14$ ViT Grad-CAM explainability. Note that Stage 9 DeiT-Tiny (`94.13%` test) serves as the deployed default in `app.py`, while Experiment 1 EMA (`94.54%` test) is the highest-performing experimental checkpoint."*
- **Suggested LaTeX Width:** `\includegraphics[width=\textwidth]{fig1_system_architecture.pdf}` (`7.16 in` double-column)

---

### Figure 2: Dataset Class Distribution & Split Summary
- **Figure Number:** Fig. 2
- **Title:** MH-Weed16 Class Distribution (`N = 13,392` Training) and Train/Validation/Test Partition Sizes (`N = 19,141`)
- **Output Filenames:** `fig2_dataset_distribution.png`, `fig2_dataset_distribution.pdf`, `fig2_dataset_distribution.svg`
- **Generation Script:** `scripts/generate_fig2_dataset.py`
- **Source Files:** `WEED_VIT_DATASET_SUMMARY.csv`, cross-verified programmatically against `reports/stage9_optimization/data_audit_results.json`
- **Key Interpretation:** Displays all `16` exact class names sorted by training sample count, highlighting the `11.48:1` imbalance ratio between majority `4.Moti_dudhi(Euphorbia_geneculata_L)` (`2,101` train) and minority `11.Graceful_Sandmart_(Euphorbia hypericifolia)` (`183` train), alongside the `69.96%` / `15.00%` / `15.04%` (`13,392` / `2,871` / `2,878`) corpus split.
- **Verification Status:** `VERIFIED`
- **Caveats / Limitations:** Retains original folder naming spelling variants (`Commplina_benghalensio`, `Lamber_Quarter_plant`, `1..Lavhala`, `Sandmart`) for 1:1 reproducibility with filesystem paths and reports.
- **Recommended IEEE Caption:** *"Sample distribution of the MH-Weed16 dataset across 16 weed species (`19,141` total PNG images). (a) Training split class counts (`N = 13,392`) exhibiting an `11.48:1` imbalance ratio between `Euphorbia geniculata` (`2,101`) and `Euphorbia hypericifolia` (`183`). (b) Overall train (`13,392`), validation (`2,871`), and held-out test (`2,878`) split sizes."*
- **Suggested LaTeX Width:** `\includegraphics[width=\textwidth]{fig2_dataset_distribution.pdf}` (`7.16 in` double-column)

---

### Figure 3: Experimental Accuracy Comparison (Validation vs. Held-Out Test)
- **Figure Number:** Fig. 3
- **Title:** Validation vs. Independent Held-Out Test Top-1 Accuracy Across Six Weed Classification Models
- **Output Filenames:** `fig3_experiment_accuracy_comparison.png`, `fig3_experiment_accuracy_comparison.pdf`, `fig3_experiment_accuracy_comparison.svg`
- **Generation Script:** `scripts/generate_fig3_accuracy.py`
- **Source Files:** `WEED_VIT_EXPERIMENT_COMPARISON.csv`, cross-verified against `reports/weed/weed_evaluation_summary_test.json`, `reports/vit_migration/weed_vit_results.json`, `reports/stage9_optimization/weed_stage9_results.json`, and `reports/weed_optimization/exp*/final_test/test_results.json`
- **Experiments Represented:** All 6 Weed models (Baseline MobileNetV3-Small, Stage 3 DeiT-Tiny, Stage 9 DeiT-Tiny, Exp 1 EMA, Exp 2 Selective+MixUp, Exp 3 DeiT-Small).
- **Key Interpretation:** Shows monotonic held-out test progression from Baseline CNN (`74.18%`) to Stage 3 (`90.51%`), Stage 9 (`94.13%`), and peak **Experiment 1 EMA (`94.54%`)**, alongside Experiment 2's validation peak (`94.64%` val vs. `94.23%` test divergence) and Experiment 3's cold-start DeiT-Small generalization (`93.90%` val vs. `93.85%` test). Missing Baseline CNN validation accuracy is marked `NOT FOUND` rather than plotted as zero.
- **Verification Status:** `VERIFIED` (with documented `CONFLICTING` notes)
- **Caveats / Limitations:** Y-axis begins at `60%` for visual legibility (explicitly labeled inside the plot). Stage 9 primary JSON validation accuracy is `94.29%` (`94.04%` appears in Exp 2/3 reference constants). No model reached the `95.00%` target line.
- **Recommended IEEE Caption:** *"Comparison of best-epoch validation accuracy (`N = 2,871`) and single-run held-out test accuracy (`N = 2,878`) across six experimental stages. Baseline CNN validation history was unavailable in logs (`NOT FOUND`). Experiment 1 EMA achieves the highest verified held-out test accuracy (`94.54%`, hatched), while Stage 9 (`94.13%`) remains the deployed application default. Note: y-axis starts at `60%`."*
- **Suggested LaTeX Width:** `\includegraphics[width=\textwidth]{fig3_experiment_accuracy_comparison.pdf}` (`7.16 in` double-column)

---

### Figure 4 & Figure 4b: Training and Validation Optimization Curves
- **Figure Numbers:** Fig. 4 & Fig. 4b
- **Titles:**
  - Fig. 4: Multi-Experiment Epoch Trajectories for Loss, Accuracy, and Validation Macro F1
  - Fig. 4b: Experiment 1 Online vs. Exponential Moving Average (`EMA = 0.999`) Validation Dynamics
- **Output Filenames:**
  - `fig4_training_validation_curves.{png,pdf,svg}`
  - `fig4b_exp1_ema_dynamics.{png,pdf,svg}`
- **Generation Script:** `scripts/generate_fig4_curves.py`
- **Source Files:** `reports/vit_migration/weed_vit_results.json`, `reports/stage9_optimization/weed_stage9_results.json`, `reports/weed_optimization/exp1_ema/exp1_ema_history.json`, `reports/weed_optimization/exp2_selective/exp2_selective_history.json`, `reports/weed_optimization/exp3_deit_small/training_history.json`
- **Key Interpretation:** Accurately reflects heterogeneous JSON schemas (e.g., `val_loss` recorded only in Stage 3 & Stage 9; `train_acc` recorded only in Stage 3; EMA vs. Online validation recorded in Exp 1–3). Fig. 4b proves EMA (`decay = 0.999`) consistently smooths per-epoch oscillations in Experiment 1, peaking at Epoch 6 (`94.46%` val acc / `93.42%` val Macro F1 vs. Online `93.83%` / `92.73%`).
- **Verification Status:** `VERIFIED`
- **Caveats / Limitations:** Differing training horizons (`11`, `20`, `11`, `5`, and `10` epochs) reflect early stopping and distinct experimental schedules; absent series (`train_acc` in Stage 9/Exp 1–3, `val_loss` in Exp 1–3) are intentionally omitted.
- **Recommended IEEE Captions:**
  - Fig. 4: *"Training and validation dynamics across five DeiT Weed ViT runs: (a) cross-entropy loss (`val_loss` available only for Stage 3 and Stage 9), (b) accuracy trajectories, and (c) Validation Macro F1 used for checkpoint selection (stars indicate best-selected epochs)."*
  - Fig. 4b: *"Comparison of Online vs. EMA (`decay = 0.999`) shadow weights across 11 epochs of Experiment 1 fine-tuning on (a) validation accuracy and (b) validation Macro F1, illustrating smoother convergence and selection of Epoch 6 EMA."*
- **Suggested LaTeX Width:** `\includegraphics[width=\textwidth]{fig4_training_validation_curves.pdf}` (`7.16 in`)

---

### Figure 5: Experiment 1 Held-Out Test Confusion Matrix
- **Figure Number:** Fig. 5
- **Title:** Experiment 1 (EMA) Held-Out Test Confusion Matrix (`N = 2,878`)
- **Output Filenames:** `fig5_exp1_confusion_matrix.png`, `fig5_exp1_confusion_matrix.pdf`, `fig5_exp1_confusion_matrix.svg`
- **Generation Script:** `scripts/generate_fig5_confusion.py`
- **Source Files:** `reports/weed_optimization/exp1_ema/final_test/confusion_matrix.json`
- **Experiment Represented:** Weed Optimization Experiment 1 (EMA Best Epoch 6 checkpoint).
- **Key Interpretation:** `2,721` diagonal correct predictions (`94.54%`) across `2,878` test images. Visually highlights the `157` off-diagonal errors dominated by three twin pairs: `Chenopodium ↔ Kena` (`13 + 10 = 23`), `Digitaria ↔ Lavhala` (`10 + 9 = 19`), and `Harali ↔ Digitaria` (`8 + 8 = 16`), which represent `36.9%` (`58 / 157`) of all errors.
- **Verification Status:** `VERIFIED`
- **Caveats / Limitations:** `58` exact duplicate pairs exist between training and test splits (`Fig. 10`).
- **Recommended IEEE Caption:** *"Confusion matrix for the champion Experiment 1 EMA (`DeiT-Tiny`) model evaluated once on the `2,878`-image held-out MH-Weed16 test split (`2,721` correct predictions, `94.54%` accuracy). Residual misclassifications cluster among morphologically similar monocot grasses (`Lavhala`, `Harali`, `Digitaria`) and broadleaf twins (`Kena`, `Chenopodium`)."*
- **Suggested LaTeX Width:** `\includegraphics[width=\textwidth]{fig5_exp1_confusion_matrix.pdf}` (`7.16 in` double-column for crisp 16×16 integer readability)

---

### Figure 6: Per-Class Test F1-Score Progression
- **Figure Number:** Fig. 6
- **Title:** Per-Class Held-Out Test F1-Score Progression Across Baseline CNN, Stage 3, Stage 9, and Experiment 1 EMA
- **Output Filenames:** `fig6_per_class_f1_comparison.png`, `fig6_per_class_f1_comparison.pdf`, `fig6_per_class_f1_comparison.svg`
- **Generation Script:** `scripts/generate_fig6_per_class_f1.py`
- **Source Files:** `reports/weed/weed_classification_report_test.csv`, `reports/vit_migration/weed_vit_classification_report.csv`, `reports/stage9_optimization/weed_stage9_classification_report.csv`, `reports/weed_optimization/exp1_ema/final_test/classification_report.csv`
- **Key Interpretation:** Sorted top-to-bottom by absolute F1 gain (`Exp 1 - CNN`). Largest F1 improvements occur in `2.Lamber_Quarter_plant(Chenopodium )` (`38.00% → 79.84%`, `+41.84%`), `12.Sicklepod` (`54.55% → 92.86%`, `+38.31%`), `11.Graceful_Sandmart` (`57.14% → 93.67%`, `+36.53%`), `15.Punarnava` (`62.25% → 97.01%`, `+34.76%`), and `0.Kena` (`60.87% → 91.24%`, `+30.37%`), while still highlighting `2.Lamber_Quarter_plant` (`79.84%`) as the hardest remaining class.
- **Verification Status:** `VERIFIED`
- **Caveats / Limitations:** Exp 2 and Exp 3 are omitted from this 4-stage progression bar chart to preserve legibility across 16 classes (see text/CSV for Exp 2/3 per-class metrics).
- **Recommended IEEE Caption:** *"Per-class held-out test F1-scores (`N = 2,878`) across four progressive model stages, sorted descending by net F1 gain over the scratch MobileNetV3-Small baseline. Bold labels mark the five species with the largest improvements (`+30.4%` to `+41.8%`), while `Chenopodium` (`79.8%` F1) remains the lowest-scoring class."*
- **Suggested LaTeX Width:** `\includegraphics[width=\textwidth]{fig6_per_class_f1_comparison.pdf}` (`7.16 in` double-column)

---

### Figure 7: Offline Edge Inference Latency & Batched Throughput
- **Figure Number:** Fig. 7
- **Title:** Stage 7 Offline Edge AI Inference Comparison: Single-Image Latency (`BS = 1`) vs. Batched Throughput (`BS = 16`)
- **Output Filenames:** `fig7_edge_inference_performance.png`, `fig7_edge_inference_performance.pdf`, `fig7_edge_inference_performance.svg`
- **Generation Script:** `scripts/generate_fig7_edge_inference.py`
- **Source Files:** `reports/edge_ai/offline_benchmark_summary.csv`, `reports/edge_ai/offline_validation_report.md`
- **Experiments Represented:** Stage 7 `Weed ViT (DeiT-Tiny, checkpoints/weed_vit)` vs. `Weed Baseline CNN (MobileNetV3-Small, checkpoints/weed)` under PyTorch eager and TorchScript on RTX 3050 GPU and host CPU.
- **Key Interpretation:** Strictly isolates single-image camera mode (`BS = 1`: Weed ViT TorchScript achieves **`10.72 ms`** / `93.3 FPS` on GPU and `20.06 ms` / `49.8 FPS` on CPU, using **`29.23 MB`** peak GPU VRAM) from parallel batched throughput (`BS = 16`: `791.4 FPS` GPU, `63.5 FPS` CPU). Explicitly does NOT attribute Stage 7 timings to Experiment 1.
- **Verification Status:** `VERIFIED`
- **Caveats / Limitations:** Exact host CPU SKU and physical system RAM were blocked/unavailable in sandbox (`x86_64 Host CPU` only). Exp 1 (`6.91 ms`), Exp 2 (`7.27 ms`), and Exp 3 (`2.32 ms`) timings recorded in test evaluation scripts are amortized batched loop timings (`BS=16/32`) and are excluded from this Stage 7 `BS=1` vs `BS=16` controlled comparison.
- **Recommended IEEE Caption:** *"Controlled Stage 7 air-gapped inference benchmarks for Weed Baseline CNN (`MobileNetV3-Small`) and Stage 7 Weed ViT (`DeiT-Tiny`) on an RTX 3050 4 GB GPU and host CPU (`0 kbps` network). (a) Single-image edge latency (`BS = 1`, where TorchScript ViT reaches `10.72 ms` / `93.3 FPS` with `29.23 MB` active VRAM). (b) Batched throughput (`BS = 16`). Measured on `weed_vit`, not Experiment 1."*
- **Suggested LaTeX Width:** `\includegraphics[width=\textwidth]{fig7_edge_inference_performance.pdf}` (`7.16 in` double-column)

---

### Figure 8: Model Complexity Comparison (Parameters vs. Checkpoint Size)
- **Figure Number:** Fig. 8
- **Title:** 16-Class Model Parameter Counts vs. Measured Checkpoint File Sizes
- **Output Filenames:** `fig8_model_complexity_comparison.png`, `fig8_model_complexity_comparison.pdf`, `fig8_model_complexity_comparison.svg`
- **Generation Script:** `scripts/generate_fig8_complexity.py`
- **Source Files:** `reports/edge_ai/benchmark_results.csv`, `reports/weed_optimization/exp3_deit_small/final_test/test_results.json`, direct analytic `timm` layer formula, and `os.path.getsize` on `checkpoints/`
- **Key Interpretation:** Compares `MobileNetV3-Small` (`1,534,256` params, `5.98 MB` `.pth` / `6.23 MB` `.pt`), `DeiT-Tiny` (`5,527,504` exact 16-class params, `21.14 MB` Exp 1 `.pth` / `21.45 MB` Stage 9 `.pt` / `63.44 MB` Stage 9 `.pth` containing optimizer state), and `DeiT-Small` (`21,671,824` exact 16-class params, `82.73 MB` `.pth` / `83.05 MB` `.pt`). Transparently documents repo reporting discrepancies in the footnote.
- **Verification Status:** `VERIFIED` (with conflicting report numbers footnoted)
- **Caveats / Limitations:** Baseline CNN parameter counts differ slightly between `benchmark_results.csv` (`1,534,256`) and `stage9_weed_integration_report.md` (`1,529,824`); `DeiT-Tiny` differs between analytic `5,527,504`, `app.py` (`5,532,496`), and Stage 9 report (`5,538,064`).
- **Recommended IEEE Caption:** *"Comparison of model complexity for 16-class weed recognition: (a) trainable parameter counts for MobileNetV3-Small (`1.53M`), DeiT-Tiny (`5.53M`), and DeiT-Small (`21.67M`), and (b) measured disk sizes separating weights-only `.pth` files, Stage 9 `.pth` checkpoints bundling optimizer state (`63.44 MB`), and TorchScript `.pt` artifacts."*
- **Suggested LaTeX Width:** `\includegraphics[width=\textwidth]{fig8_model_complexity_comparison.pdf}` (`7.16 in` double-column)

---

### Figure 9: ViT Grad-CAM Explainability — NOT GENERATED (Blocked in Sandbox)
- **Figure Number:** Fig. 9
- **Target Filename:** `fig9_gradcam_explainability.png`
- **Provided Reproducible Script:** `scripts/generate_fig9_gradcam.py`
- **Status:** **NOT GENERATED** (`Missing Pre-Saved Outputs` + `WinError 4551` WDAC Policy on `torch\lib\torch.dll` in sandbox)
- **Required Outputs to Generate Locally:** Run `.venv\Scripts\python.exe WEED_VIT_RESEARCH_DOCUMENTATION\IEEE_FIGURES\scripts\generate_fig9_gradcam.py` outside the restricted sandbox to pass real `data/processed/weed/test/*.png` images through `src/vit_explainability.py:generate_vit_gradcam` (hooking `blocks[-1].norm1`, stripping `[CLS]`, reshaping `196 -> 14x14`) on `checkpoints/weed_optimization/exp1_ema/best_model.pth` and export Original | Raw `14×14` CAM | Blended Overlay panels.

---

### Figure 10: Dataset Integrity & Cross-Split Duplicate Audit
- **Figure Number:** Fig. 10
- **Title:** Forensic SHA-256 and Perceptual dHash Cross-Split Duplicate Audit on MH-Weed16
- **Output Filenames:** `fig10_dataset_integrity_audit.png`, `fig10_dataset_integrity_audit.pdf`, `fig10_dataset_integrity_audit.svg`
- **Generation Script:** `scripts/generate_fig10_integrity_audit.py`
- **Source Files:** Direct SHA-256 scan over `data/processed/weed/{train,val,test}` + raw filename scan over `data/raw/weed/Individual Weed_Species/` + `reports/stage9_optimization/data_audit_results.json`
- **Key Interpretation:** Programmatically verifies **`126` exact SHA-256 cross-split duplicate groups** (`58` Train–Test [`2.02%` of test], `57` Train–Val [`1.99%` of val], `11` Val–Test) plus **`59` perceptual dHash Train–Test near-duplicates**, originating from **`328` `* - Copy*` files** in the raw `Individual Weed_Species` directory prior to file-level splitting (`split_weed_dataset.py`).
- **Verification Status:** `VERIFIED`
- **Caveats / Limitations:** Intra-split duplicates (`148` train, `9` val, `12` test) are excluded from the cross-split chart for clarity; clean-room deduplicated re-scoring (~`2,820` test images) remains pending future validation.
- **Recommended IEEE Caption:** *"Forensic dataset integrity audit of MH-Weed16 (`19,141` processed images): (a) cross-split exact SHA-256 duplicate pairs (`126` total; `58` Train–Test representing `2.02%` of the test set) versus `59` perceptual dHash near-duplicate matches, and (b) raw `*Copy*` source files (`328` total) demonstrating that random file-level splitting leaves the original benchmark non-leakage-free."*
- **Suggested LaTeX Width:** `\includegraphics[width=\textwidth]{fig10_dataset_integrity_audit.pdf}` (`7.16 in` double-column)
