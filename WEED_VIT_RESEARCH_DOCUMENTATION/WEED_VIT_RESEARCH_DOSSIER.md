# Technical & Research Documentation Dossier: Weed ViT (Final-Year Academic Project)

**Project Workspace:** `C:\Users\ASUS\Desktop\Weed_Pest_ViT`  
**Document Purpose:** Authoritative, strictly evidence-verified technical reference dossier for preparing an IEEE-format international conference research paper.  
**Verification Standard:** Every technical statement, metric, hyperparameter, path, and discrepancy below is backed by direct file/script/checkpoint/dataset inspection (`VERIFIED`, `PARTIALLY VERIFIED`, `CONFLICTING`, `INFERRED`, or `NOT FOUND`). Nothing has been fabricated or estimated.

---

## Verification Legend

- `VERIFIED`: Confirmed directly in source code, raw logs/JSON/CSV outputs, checkpoint headers, or programmatic dataset/library inspection.
- `PARTIALLY VERIFIED`: Core fact observed in reports/UI, while granular per-epoch or telemetry metadata is incomplete.
- `CONFLICTING`: Two or more files within the workspace disagree; both values and exact file:line citations are reported transparently.
- `INFERRED`: Logically derived from inspected files/formulas (explicitly labeled where used).
- `NOT FOUND`: Absent or blocked in the workspace and test environment.

---

## 1. Project Overview

### 1.1 Identity & Research Objective
- **Project Name:** **Weed ViT** (part of the dual-task **`Weed_Pest_ViT`** agricultural Edge AI diagnostic suite) [`README.md:1-6`, `app.py:1-50`]. `[VERIFIED]`
- **Core Objective (Weed Module):** Automated multi-class visual identification of **16 Indian agricultural weed species** (MH-Weed16 individual weed species benchmark) capable of **sub-15 ms real-time edge inference** on consumer 4 GB VRAM hardware (`NVIDIA GeForce RTX 3050 Laptop GPU`) under **100% offline / air-gapped field conditions** [`reports/edge_ai/offline_validation_report.md:5-29`, `reports/stage9_optimization/stage9_weed_integration_report.md:10-20`]. `[VERIFIED]`
- **Secondary Workspace Module (Context Only):** The workspace also houses an **83-class Insect Pest classification pipeline** (IP102 object crops: Baseline CNN `49.98%` $\rightarrow$ P-1 CNN `74.00%` $\rightarrow$ Stage 4 DeiT-Tiny ViT `73.59%`, plus an incomplete Stage 9 Pest optimization paused at Epoch 10 with `71.91%` val acc / `59.27%` val Macro F1) sharing `app.py` and edge benchmarking harnesses [`reports/vit_migration/vit_vs_cnn_comparison.md:48-63`, `reports/pest_optimization/training_history.json:147-161`]. The IEEE paper focus documented in this dossier is the **complete 6-stage Weed ViT experimental progression**. `[VERIFIED]`

### 1.2 Verified Performance Progression Summary (MH-Weed16)
Across six controlled Weed experiments evaluated on the identical **`2,878`-image held-out test split** (`data/processed/weed/test/`):
1. **Baseline CNN (`MobileNetV3-Small`, scratch):** `74.18%` Test Accuracy, `70.71%` Macro F1 (`train_weed.py`, `reports/weed/weed_evaluation_summary_test.json`). `[VERIFIED]`
2. **Stage 3 Original ViT (`DeiT-Tiny Patch16-224`, ImageNet-1K pretrained):** `90.51%` Test Accuracy (`+16.33%`), `88.46%` Macro F1 (`src/train_weed_vit.py`, `reports/vit_migration/weed_vit_results.json`). `[VERIFIED]`
3. **Stage 9 Optimized ViT (`DeiT-Tiny`, warm-start + domain augmentations + smoothed class weights + LS=0.10):** `94.13%` Test Accuracy (`+3.62%`), `92.88%` Macro F1; deployed as the production default in `app.py` (`src/train_stage9_weed_vit.py`, `reports/stage9_optimization/weed_stage9_results.json`). `[VERIFIED]`
4. **Optimization Experiment 1 (`DeiT-Tiny`, EMA `0.999` + low-LR fine-tuning):** **`94.54%` Test Accuracy** (`2,721 / 2,878`, `157` errors) and **`93.97%` Macro F1** — **Reigning Weed Champion** (`src/train_weed_opt_exp1_ema.py`, `reports/weed_optimization/exp1_ema/final_test/test_results.json`). `[VERIFIED]`
5. **Optimization Experiment 2 (`DeiT-Tiny`, Selective Confusion Weighting + Mild MixUp):** Reached peak **validation** score (`94.64%` val acc, `93.61%` val Macro F1) at Epoch 1 EMA, but dipped to `94.23%` Test Accuracy / `93.53%` Macro F1 (`src/train_weed_opt_exp2_selective.py`, `reports/weed_optimization/exp2_selective/final_test/test_results.json`). `[VERIFIED]`
6. **Optimization Experiment 3 (`DeiT-Small Patch16-224`, $D=384$, `21.67M` params, cold-start 10 epochs):** `93.85%` Test Accuracy, `93.01%` Macro F1 (`src/train_weed_opt_exp3_deit_small.py`, `reports/weed_optimization/exp3_deit_small/final_test/test_results.json`). `[VERIFIED]`

> **Honest Target Finding:** The aspiration of `>= 95.00%` held-out test accuracy was **NOT reached** (`94.54%` champion in Exp 1; `14` images short of `2,735 / 2,878`). This negative finding and its morphological/capacity/data causes are documented transparently [`reports/weed_optimization/exp1_ema/final_test/final_test_report.md:28-29`, `exp3_deit_small/final_test/final_test_report.md:17-25`]. `[VERIFIED]`

---

## 2. Research Problem & Motivation

### 2.1 Domain & Engineering Motivation
1. **Limitations of Scratch Lightweight CNNs:** Initial training (`train_weed.py`) initialized `MobileNetV3-Small` from random weights (`weights=None`) for 10 constant-LR epochs without cosine annealing or domain geometric diversity, yielding only `74.18%` test accuracy (`70.71%` Macro F1) and catastrophic failure on minority/broadleaf classes such as *Lamb's Quarters (`Chenopodium`, `30.16%` recall, `38.00%` F1)* and *Sicklepod (`49.48%` recall, `54.55%` F1)* [`reports/accuracy_improvement_plan.md:20-25, 121-134`, `reports/weed/weed_classification_report_test.csv:1-17`]. `[VERIFIED]`
2. **Convolutional Locality Bias vs. Global Self-Attention:** Small convolutional kernels (`3×3`, `5×5`) struggle to capture long-range geometric dependencies across sprawling prostrate weed canopies, overlapping leaf venation, and fine grass blades against textured soil backgrounds [`reports/vit_migration/vit_implementation_plan.md:47-49`, `reports/vit_migration/vit_vs_cnn_comparison.md:43-44`]. `[VERIFIED]`
3. **Class Imbalance Across 16 Weed Species (`11.48:1`):** Training counts range from `183` (*Graceful Sandmat*) to `2,101` (*Wild Poinsettia / Moti Dudhi*), biasing unweighted Cross-Entropy losses against minority species [`reports/stage9_optimization/data_audit_results.json:12-17`]. `[VERIFIED]`
4. **Consumer Edge Hardware & Offline Connectivity Constraints:** Field smart-sprayers and rural handheld terminals run on tight VRAM budgets (`4 GB`, NVIDIA RTX 3050 Laptop GPU) and zero internet bandwidth (`0 kbps`), making heavy 86M+ ViT-Base models and cloud-hosted weights impractical without FP16 AMP, TorchScript tracing, and strictly local model loading [`reports/edge_ai/offline_validation_report.md:11-29`, `reports/vit_migration/vit_implementation_plan.md:94-105`]. `[VERIFIED]`

---

## 3. Dataset Analysis (`MH-Weed16`)

### 3.1 Provenance & Raw Archive Inventory
- **Raw Multi-Sensor Dataset Root:** `MH-Weed16An Indian Multiclass Annotated Weed Datas\MH-Weed16An Indian Multiclass Annotated Weed Datas\MH-Weed16\` contains: `[VERIFIED]` via `zipfile` inspection (`audit_remaining_out.json:267-405`):
  - `UAV.zip` (`402,346,739 B`, `283` zip entries, `DJI_*.jpg` drone frames)
  - `Crop with Weeds\Canon Camera_Clicks.zip` (`1,182,457,832 B`, `346` entries)
  - `Crop with Weeds\intel Real Sense Depth_Clicks.zip` (`2,968,172,152 B`, `6,657` entries)
  - `Crop with Weeds\intel Real Sense Depth_Annotations.zip` (`11,960,300 B`, `19,972` JSON annotation entries)
  - `Crop with Weeds\iPhone_Clicks.zip` (`3,508,447,331 B`, `577` entries)
  - `Individual Weed Species\16 Classes of Weed_Species.zip` (`2,138,700,047 B`, `19,158` entries — extracted to `data/raw/weed/Individual Weed_Species/`)
- **Provenance Gaps (`NOT FOUND`):** Original dataset author names, institutional affiliation, publication year, DOI, Indian regional coordinates, and software/data license terms are **NOT FOUND** inside any archive comment (`zip_comment=""`), README, or workspace script. `[NOT FOUND]`

### 3.2 Split Protocol & Processed Corpus Properties (`data/processed/weed/`)
- **Splitting Mechanism:** `split_weed_dataset.py:4, 15, 29-31` iterates independently over all `16` class subfolders of `data/raw/weed/Individual Weed_Species/` and applies two sequential `sklearn.model_selection.train_test_split` calls (`random_state=42`): first `test_size=0.30` (yielding 70% train / 30% temp), then `test_size=0.50` on the temp subset (yielding ~15% val / ~15% test). `[VERIFIED]`
- **Exact Global Verification (`19,141` Images):** Direct recursive PIL + SHA-256 inspection of `data/processed/weed/` confirms: `[VERIFIED]`
  - **Train Split:** `13,392` images (`69.96%`) across `16` classes
  - **Validation Split:** `2,871` images (`15.00%`) across `16` classes
  - **Held-Out Test Split:** `2,878` images (`15.04%`) across `16` classes
  - **Total Dataset:** `19,141` `.png` files (`100%` PNG format, `{'.png': 19141}`)
  - **Dimensions:** Exclusively two resolutions exist across all `19,141` images: **`224 × 224`** (`18,189` images, `95.03%`) and **`512 × 512`** (`952` images, `4.97%`: specifically `936` images in `10.Gajar_gavat_(Parthenium hysterophorus)` and `16` images in `4.Moti_dudhi(Euphorbia_geneculata_L)`). `[VERIFIED]`
  - **Color Modes:** **`19,089` RGB** and **`52` RGBA** (all `52` RGBA files reside inside `10.Gajar_gavat_(Parthenium hysterophorus)`). Every training/evaluation loader converts inputs to `.convert("RGB")` before tensor transform. `[VERIFIED]`

### 3.3 Complete 16-Class Distribution (`WEED_VIT_DATASET_SUMMARY.csv`)
| Idx | Class Folder Name | Common / Botanical Name | Train | Val | Test | Total | % Total | Ratio vs Min | Raw `*Copy*` Files |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | `0.Kena_(Commplina_benghalensio)` | Benghal Dayflower (*Commelina benghalensis*) | 1,192 | 256 | 256 | 1,704 | 8.90% | 6.51× | 1 |
| 1 | `1..Lavhala_(Cyperus_Rotundus)` | Purple Nutsedge (*Cyperus rotundus*) | 823 | 177 | 177 | 1,177 | 6.15% | 4.50× | 131 |
| 2 | `10.Gajar_gavat_(Parthenium hysterophorus)` | Congress Grass (*Parthenium hysterophorus*) | 1,080 | 231 | 232 | 1,543 | 8.06% | 5.90× | 160 |
| 3 | `11.Graceful_Sandmart_(Euphorbia hypericifolia)` | Graceful Sandmat (*Euphorbia hypericifolia*) | 183 | 39 | 40 | 262 | 1.37% | **1.00× (Min)** | 0 |
| 4 | `12.Sicklepod_(Senna obtusifolia)` | Sicklepod (*Senna obtusifolia*) | 450 | 96 | 97 | 643 | 3.36% | 2.46× | 0 |
| 5 | `13.Harali_(Cynodon_dactylon)` | Bermuda Grass (*Cynodon dactylon*) | 496 | 106 | 107 | 709 | 3.70% | 2.71× | 0 |
| 6 | `14.Dwarf_cassia_(Chamaecrista pumila)` | Dwarf Cassia (*Chamaecrista pumila*) | 914 | 196 | 196 | 1,306 | 6.82% | 4.99× | 0 |
| 7 | `15.Punarnava _(Boerhaavia diffusa)` | Spreading Hogweed (*Boerhaavia diffusa*) | 380 | 82 | 82 | 544 | 2.84% | 2.08× | 3 |
| 8 | `2.Lamber_Quarter_plant(Chenopodium )` | Lamb's Quarters (*Chenopodium album*) | 585 | 125 | 126 | 836 | 4.37% | 3.20× | 9 |
| 9 | `3.Little_Mallow(Malva parviflora)` | Little Mallow (*Malva parviflora*) | 1,470 | 315 | 315 | 2,100 | 10.97% | 8.03× | 0 |
| 10 | `4.Moti_dudhi(Euphorbia_geneculata_L)` | Wild Poinsettia (*Euphorbia geniculata*) | 2,101 | 450 | 451 | 3,002 | 15.68% | **11.48× (Max)** | 0 |
| 11 | `5.Obscure_morning _glory(Ipomoea obscura)` | Obscure Morning Glory (*Ipomoea obscura*) | 1,145 | 246 | 246 | 1,637 | 8.55% | 6.26× | 0 |
| 12 | `6.Asian_Pigeonwings_(Clitoria Ternatea)` | Asian Pigeonwings (*Clitoria ternatea*) | 474 | 102 | 102 | 678 | 3.54% | 2.59× | 0 |
| 13 | `7.Bilayat_(Mexicana_Argemone)` | Mexican Prickly Poppy (*Argemone mexicana*) | 601 | 129 | 129 | 859 | 4.49% | 3.28× | 8 |
| 14 | `8.Choti_dudhi_(Euphorbia_hirta)` | Asthma Plant (*Euphorbia hirta*) | 406 | 87 | 87 | 580 | 3.03% | 2.22× | 8 |
| 15 | `9.Digitaria_SP_(Digitaria Sanguinalis )` | Large Crabgrass (*Digitaria sanguinalis*) | 1,092 | 234 | 235 | 1,561 | 8.16% | 5.97× | 8 |
| — | **TOTAL** | **16 Classes** | **13,392** | **2,871** | **2,878** | **19,141** | **100%** | **11.48:1** | **328** |

> *(Sources: `audit_remaining_out.json:2-265`, `reports/stage9_optimization/data_audit_results.json:5-135`, `reports/weed/weed_classification_report_test.csv:1-17`. Note orthographic typos preserved verbatim in dataset folder names: `Commplina_benghalensio`, `1..Lavhala`, `Lamber_Quarter_plant`, `Euphorbia_geneculata_L`, `Sandmart`, trailing spaces.)* `[VERIFIED]`

### 3.4 Forensic Duplicate & Data Leakage Audit (`CONFLICTING`)
- **Conflict Identified:** `reports/vit_migration/vit_implementation_plan.md:60` states *"Split Integrity: Verified zero leakage"*, referring to identical class folder schemas across splits. Conversely, `stage9_data_audit.py` (`reports/stage9_optimization/data_audit_results.json:20-21`), `reports/accuracy_improvement_plan.md:57-62`, and our direct SHA-256 verification establish **non-zero image-level duplicate leakage**: `[CONFLICTING / VERIFIED]`
  - **Root Cause:** `data/raw/weed/Individual Weed_Species/` contains **`328` files with `"copy"` in their filename** (primarily `10.Gajar_gavat`: `160`, `1..Lavhala`: `131`, `2.Lamber_Quarter`: `9`, `7.Bilayat`: `8`, `8.Choti_dudhi`: `8`, `9.Digitaria_SP`: `8`, `15.Punarnava`: `3`, `0.Kena`: `1`). Because `split_weed_dataset.py` performed random file-level splitting without prior cryptographic deduplication, duplicate hashes landed across splits.
  - **Exact Cross-Split SHA-256 Overlap (`126` hash groups):**
    - `Train` $\leftrightarrow$ `Test`: **`58`** exact duplicate groups (`2.02%` of the `2,878` test images)
    - `Train` $\leftrightarrow$ `Val`: **`57`** exact duplicate groups (`1.99%` of the `2,871` val images)
    - `Val` $\leftrightarrow$ `Test`: **`11`** exact duplicate groups
    - **Cross-Class Label Duplicates:** **`0`** (zero label ambiguity across species)
  - **Intra-Split Duplicate Hash Groups:** `Train: 148`, `Val: 9`, `Test: 12`.
  - **Near-Duplicate Overlap (dHash):** `59` cross-split perceptual dHash matches (`reports/stage9_optimization/data_audit_results.json:21`).
  - **Important Constraint Honored:** Consistent with user rules across all optimization experiments, the benchmark split (`2,878` test images) was **never modified**, keeping all 6 models strictly comparable on identical test files, while `accuracy_improvement_plan.md:62` estimates that `58` train-test duplicates contribute roughly `+1.5%` optimism relative to strictly unseen data (`INFERRED` estimate from report). `[VERIFIED]`

---

## 4. Complete System Architecture

```mermaid
flowchart TB
    subgraph Data["1. Dataset & Offline Provenance Layer"]
        RAW["MH-Weed16 Individual Weed Species<br/>19,141 PNGs (328 '* - Copy' files)"]
        SPLIT["split_weed_dataset.py (seed=42)<br/>Train: 13,392 | Val: 2,871 | Test: 2,878"]
        AUDIT["stage9_data_audit.py<br/>SHA-256 & dHash Audit (126 cross-split dups)"]
        RAW --> SPLIT --> AUDIT
    end

    subgraph Training["2. Progressive Optimization Pipeline (RTX 3050 4GB, FP16 AMP)"]
        BASE["Stage 1: Baseline CNN<br/>MobileNetV3-Small Scratch<br/>Test: 74.18% | F1: 70.71%"]
        STG3["Stage 3: Original Weed ViT<br/>DeiT-Tiny ImageNet-1K<br/>Test: 90.51% | F1: 88.46%"]
        STG9["Stage 9: Optimized Weed ViT<br/>Weighted CE + LS=0.10 + Geom Aug<br/>Test: 94.13% | F1: 92.88%"]
        EXP1["Exp 1: EMA Fine-Tuning (decay=0.999)<br/>Low LR (1.8e-5/9e-5) + Crop(0.88,1.0)<br/>CHAMPION Test: 94.54% | F1: 93.97%"]
        EXP2["Exp 2: Selective Mults + Mild MixUp<br/>Val: 94.64% -> Test: 94.23%"]
        EXP3["Exp 3: Cold-Start DeiT-Small<br/>21.67M params, BS=8x2 -> Test: 93.85%"]
        BASE -. "Architecture Migration" .-> STG3
        STG3 -- "Warm-Start" --> STG9
        STG9 -- "Warm-Start" --> EXP1
        EXP1 -- "Warm-Start" --> EXP2
        AUDIT --> STG3
        AUDIT --> EXP3
    end

    subgraph EvalEdge["3. Evaluation, XAI & Edge Compilation"]
        VAL["Strict Val Macro F1 Selection<br/>(2,871 Val Images Only)"]
        TEST["One-Time Held-Out Test Scripts<br/>(2,878 Unmodified Test Images)"]
        JIT["torch.jit.trace Export (0.0 MAE)<br/>stage9_weed_vit_s9_traced.pt (21.45 MB)"]
        XAI["ViT Grad-CAM (src/vit_explainability.py)<br/>Hook blocks[-1].norm1 -> 14x14 Spatial Grid"]
        EXP1 --> VAL
        STG9 --> JIT
        STG9 --> XAI
        EXP1 --> TEST
        EXP2 --> TEST
        EXP3 --> TEST
    end

    subgraph App["4. Air-Gapped Streamlit Deployment (app.py - 3,174 lines)"]
        UI1["Tab 1: Real-Time Diagnostic Tool<br/>Default: Stage 9 ViT (94.13%) + Top-5 + Grad-CAM"]
        UI2["Tab 2: Model Performance Dashboard<br/>3-Way Weed/Pest Analytics + Stage 7 Offline Metrics"]
        UI3["Tab 3: Prediction History & Reports<br/>Session Logger + CSV/TXT Export"]
        JIT --> UI1
        XAI --> UI1
        UI1 --> UI3
    end
```
*(Sources: `split_weed_dataset.py`, `stage9_data_audit.py`, `src/train_*.py`, `src/evaluate_weed_*.py`, `src/vit_explainability.py`, `app.py`.)* `[VERIFIED]`

> **Production Gap Notice:** Currently, `app.py` serves `Stage 9 Optimized Weed ViT (94.13%)`, `Original Weed ViT (90.51%)`, and `Baseline Weed CNN (74.18%)`. **Experiment 1 (`94.54%`)** exists in `checkpoints/weed_optimization/exp1_ema/best_model.pth` and `reports/weed_optimization/exp1_ema/` as a validated standalone candidate not yet traced to TorchScript or wired into `app.py`. `[VERIFIED]`

---

## 5. Vision Transformer Architecture & Methodology

### 5.1 DeiT Architecture Mathematical Formulation (`timm`)
Both **`deit_tiny_patch16_224.fb_in1k`** (Stages 3, 9, Exp 1, Exp 2) and **`deit_small_patch16_224.fb_in1k`** (Exp 3) follow the Data-efficient Image Transformer (`VisionTransformer`) design in `.venv/Lib/site-packages/timm/models/deit.py` (`distilled=False`): `[VERIFIED]`

1. **Patch Embedding:** Input RGB image $\mathbf{X} \in \mathbb{R}^{3 \times H \times W}$ with $H=W=224$ is partitioned into $N = (H/P)(W/P) = (224/16)^2 = 196$ non-overlapping $16 \times 16 \times 3$ patches via `Conv2d(3, D, kernel_size=16, stride=16)` yielding $\mathbf{X}_p \in \mathbb{R}^{196 \times D}$.
2. **Sequence & Positional Encoding:** A learnable classification token $\mathbf{x}_{\text{cls}} \in \mathbb{R}^{1 \times D}$ is prepended and learnable positional embeddings $\mathbf{E}_{\text{pos}} \in \mathbb{R}^{197 \times D}$ are added:
   $$\mathbf{Z}_0 = [\mathbf{x}_{\text{cls}}; \mathbf{X}_p] + \mathbf{E}_{\text{pos}} \in \mathbb{R}^{197 \times D}$$
3. **Pre-LN Transformer Encoder ($L = 12$ Blocks):** For $\ell = 1, \dots, 12$:
   $$\mathbf{Z}'_\ell = \mathbf{Z}_{\ell-1} + \text{MHSA}(\text{LN}(\mathbf{Z}_{\ell-1})), \qquad \mathbf{Z}_\ell = \mathbf{Z}'_\ell + \text{MLP}(\text{LN}(\mathbf{Z}'_\ell))$$
   where $\text{MHSA}$ uses $h$ heads with per-head dimension $d_k = D/h = 64$, and $\text{MLP}$ uses expansion ratio $4.0$ ($\text{Linear}(D, 4D) \to \text{GELU} \to \text{Linear}(4D, D)$).
4. **Classification Head:** Final LayerNorm on token 0 feeds the 16-class linear classifier:
   $$\hat{\mathbf{y}} = \text{Softmax}(\mathbf{W}_{\text{head}} \cdot \text{LN}(\mathbf{Z}_L^{(0)}) + \mathbf{b}_{\text{head}}) \in \Delta^{16}$$

### 5.2 Model Structural & Exact Parameter Comparison (`CONFLICTING`)
Analytic layer summation against `timm`'s non-distilled `VisionTransformer` resolves file conflicts across the repository: `[VERIFIED]`

| Model Identifier | Embed Dim $D$ | Heads $h$ ($d_k$) | Depth $L$ | MLP Hidden ($4D$) | Exact 16-Class Params | Exact 1000-Class Params | Conflicting Values Reported in Repo Files |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`mobilenet_v3_small`** | — (CNN) | — | — | 1024 | *(See note)* | — | `1,534,256` (`benchmark_results.csv:2`, `app.py:1479`); `1,529,824` (`stage9_weed_integration_report.md:29`); `1.54 M` (`vit_implementation_plan.md:33`) |
| **`deit_tiny_patch16_224.fb_in1k`** | `192` | `3` (`64`) | `12` | `768` | **`5,527,504`** | `5,717,416` | `5,532,496` (`app.py:1035, 1176`); `5,538,064` (`stage9_weed_integration_report.md:29`); `~5,717,416` (`vit_implementation_plan.md:114`) |
| **`deit_small_patch16_224.fb_in1k`** | `384` | `6` (`64`) | `12` | `1536` | **`21,671,824`** | `22,050,664` | `21,671,824` (`exp3/.../test_results.json:4`); `22,050,664` (`exp3/validation_results.json:5` logged before 16-class head replacement) |

### 5.3 Regularization, Class-Imbalance Weighting, EMA & ViT Grad-CAM Formulations
1. **Square-Root Smoothed Normalized Class Weights** (`src/train_stage9_weed_vit.py:112-124`, `exp1_ema:159-168`, `exp3_deit_small`):
   $$\tilde{w}_c = \sqrt{\frac{N_{\text{total}}}{N_c \cdot K}}, \qquad w_c = \frac{\tilde{w}_c}{\frac{1}{K}\sum_{j=1}^K \tilde{w}_j}$$
   where $K=16$ and $N_{\text{total}} = 13,392$. Applied inside `nn.CrossEntropyLoss(weight=w, label_smoothing=eps)` (`eps=0.10` in Stage 9, `0.05` in Exp 1 & Exp 3).
2. **Selective Confusion Multipliers (Exp 2 only, `src/train_weed_opt_exp2_selective.py:168-182`):**
   Multipliers $m_c$ (`m[8]=1.40` Chenopodium, `m[3]=1.35` Graceful Sandmat, `m[15]=1.30` Digitaria, `m[5]=1.25` Harali, `m[0]=1.20` Kena, `m[1]=1.20` Lavhala, others `1.0`) scale $\tilde{w}_c$ before mean normalization: $w^{\text{sel}}_c = (\tilde{w}_c m_c) / \overline{\tilde{w} m}$.
3. **Mild MixUp (Exp 2 only, `p=0.35`, $\alpha=0.20$, `exp2:185-193`):**
   With probability $0.35$, draw $\lambda \sim \text{Beta}(0.20, 0.20)$ and blend $\tilde{\mathbf{X}} = \lambda \mathbf{X}_i + (1-\lambda)\mathbf{X}_{\pi(i)}$ with convex loss $\mathcal{L} = \lambda \mathcal{L}_{\text{CE}}(\hat{\mathbf{y}}, y_i) + (1-\lambda)\mathcal{L}_{\text{CE}}(\hat{\mathbf{y}}, y_{\pi(i)})$.
4. **Exponential Moving Average (`ModelEMA`, `exp1/2/3`, `decay = 0.999`):**
   At every optimizer step:
   $$\theta_{\text{EMA}} \leftarrow 0.999\,\theta_{\text{EMA}} + 0.001\,\theta_{\text{online}}$$
   Both online and EMA models are evaluated on the validation set each epoch (`exp1/2/3`), selecting whichever shadow or online checkpoint achieves the highest `Validation Macro F1`.
5. **ViT Grad-CAM Spatial Reconstruction (`src/vit_explainability.py:48-108`):**
   Hooks `model.blocks[-1].norm1`. Given activations $\mathbf{A} \in \mathbb{R}^{1 \times 197 \times D}$ and gradients $\mathbf{G} = \partial z_c / \partial \mathbf{A}$, the `[CLS]` token ($t=0$) is stripped ($\mathbf{A}_{1:196}, \mathbf{G}_{1:196} \in \mathbb{R}^{1 \times 196 \times D}$) and reshaped into a **$14 \times 14$** grid (2× spatial resolution vs. MobileNetV3's $7 \times 7$ final feature map):
   $$\alpha_k = \frac{1}{14^2}\sum_{u=1}^{14}\sum_{v=1}^{14} G^{\text{spatial}}_{k,u,v}, \qquad \mathbf{M}_{\text{CAM}} = \text{ReLU}\!\left(\sum_{k=1}^{D} \alpha_k A^{\text{spatial}}_k\right)$$
   followed by bilinear interpolation to $224 \times 224$ and min-max normalization to $[0, 1]$.

---

## 6. Experiment-by-Experiment Technical Documentation (All 6 Weed Experiments)

### 6.1 Stage 1: Baseline Weed CNN (`MobileNetV3-Small`)
1. **Experiment Name & ID:** `WEED-BASE-CNN` (Baseline Weed CNN) [`train_weed.py`]. `[VERIFIED]`
2. **Hypothesis & Motivation:** Establish a lightweight edge-friendly CNN baseline on MH-Weed16 without external pretraining [`README.md`, `train_weed.py:1-60`]. `[VERIFIED]`
3. **Initialization:** `torchvision.models.mobilenet_v3_small(weights=None)` (random scratch weights); `classifier[-1]` (`in_features=1024`) replaced with `nn.Linear(1024, 16)` [`train_weed.py:56-59`]. `[VERIFIED]`
4. **Input Resolution:** `224 × 224` (`Resize((224, 224))`) [`train_weed.py:29`]. `[VERIFIED]`
5. **Augmentations:** Train: `Resize(224,224)`, `RandomHorizontalFlip()`, `RandomRotation(10)`, ImageNet mean/std normalization. Val: `Resize(224,224)` + normalization [`train_weed.py:28-39`]. `[VERIFIED]`
6. **Class-Imbalance Handling:** None (unweighted `nn.CrossEntropyLoss()`) [`train_weed.py:61`]. `[VERIFIED]`
7. **Loss Function:** `nn.CrossEntropyLoss()` (label smoothing `0.0`) [`train_weed.py:61`]. `[VERIFIED]`
8. **Optimizer:** `AdamW(lr=1e-4)` [`train_weed.py:62`]. `[VERIFIED]`
9. **LR Schedule:** Constant LR (`1e-4`), no warmup, no decay [`train_weed.py:62-66`]. `[VERIFIED]`
10. **Batch Size & Accumulation:** `BATCH_SIZE = 8`, accumulation `1`, `num_workers = 0` [`train_weed.py:47`]. `[VERIFIED]`
11. **Precision / Hardware Adaptation:** CUDA FP16 `torch.amp.GradScaler("cuda")` with `autocast("cuda")` [`train_weed.py:63-79`]. `[VERIFIED]`
12. **EMA / MixUp / CutMix / Label Smoothing / Progressive Unfreezing:** None used [`train_weed.py:1-121`]. `[VERIFIED]`
13. **Epochs Planned / Executed / Stopping Criterion:** Planned `10` epochs [`train_weed.py:65`] (no early stopping). **`CONFLICTING`:** `reports/vit_migration/vit_vs_cnn_comparison.md:39-40` claims `Best Epoch: 18` and `24.5 min` despite `train_weed.py:65` setting `epochs = 10`. `[CONFLICTING]`
14. **Model Selection Metric & Protocol:** Validation Accuracy (`if val_acc > best_val_acc`) [`train_weed.py:107-115`]. `[VERIFIED]`
15. **Dataset Splits:** Train `13,392`, Val `2,871`, Test `2,878` (no test access during training) [`train_weed.py:42-48`]. `[VERIFIED]`
16. **Training vs. Validation Logs:** Exact per-epoch logs `NOT FOUND`. `README.md:30` & `app.py:420` carry hardcoded `~74.40%` fallback val accuracy. `[NOT FOUND]`
17. **Runtime & Hardware Utilization:** Training duration `24.5 min` reported in `vit_vs_cnn_comparison.md:40` (vs script-side timer `NOT FOUND`). Peak training VRAM `NOT FOUND` (benchmark inference GPU VRAM `14.08 MB` – `33.32 MB`) [`benchmark_results.csv`, `offline_benchmark_summary.csv`]. `[PARTIALLY VERIFIED]`
18. **Independent Held-Out Test Results (`2,878` images):**
    - Accuracy: **`74.18%`** (`0.741835`) | Macro F1: **`70.71%`** (`0.707082`) [`reports/weed/weed_evaluation_summary_test.json`, `reports/evaluation_summary.json:6-13`]. `[VERIFIED]`
    - Macro Precision: `71.88%` (`CONFLICTING`: `app.py:1476` displays `72.48%`) | Macro Recall: `71.13%` (`CONFLICTING`: `app.py:1477` displays `71.49%`) | Weighted F1: `73.95%` (`CONFLICTING`: `app.py:1478` displays `73.91%`). `[CONFLICTING]`
19. **Weakest / Best Test Classes:** Lowest F1: `2.Lamber_Quarter_plant` (`38.00%`, Recall `30.16%`), `12.Sicklepod` (`54.55%`), `11.Graceful_Sandmart` (`57.14%`); Highest: `7.Bilayat` (`94.03%`) [`reports/weed/weed_classification_report_test.csv`]. `[VERIFIED]`
20. **Saved Artifacts:** `checkpoints/weed/best_model.pth` (`5.98 MB`), `class_names.json`, `checkpoints/optimized/weed/{weed_traced, weed_traced_opt, weed_frozen, weed_quantized_int8, weed_traced_fp16}.pt`, `reports/weed/*`. `[VERIFIED]`

### 6.2 Stage 3: Original Weed ViT (`DeiT-Tiny Patch16-224`)
1. **Experiment Name & ID:** `WEED-STAGE3-VIT` (Stage 3 Original Weed ViT) [`src/train_weed_vit.py`]. `[VERIFIED]`
2. **Hypothesis & Motivation:** Replace scratch MobileNetV3-Small with pretrained DeiT-Tiny self-attention to eliminate CNN locality bias and recover leaf geometric cues [`vit_implementation_plan.md:11-50`]. `[VERIFIED]`
3. **Initialization:** `timm.create_model("deit_tiny_patch16_224", pretrained=True, num_classes=16)` (`fb_in1k` ImageNet-1K V1 weights) [`src/train_weed_vit.py:124`, `weed_vit_results.json:3-4`]. Exact params: `5,527,504` (`5,532,496` / `5,538,064` reported). `[CONFLICTING]`
4. **Input Resolution & Normalization:** `224 × 224` (`Resize((224,224))`), ImageNet mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]` [`src/train_weed_vit.py:72-85`]. `[VERIFIED]`
5. **Augmentations:** Train: `Resize`, `RandomHorizontalFlip(0.5)`, `RandomRotation(15)`, `ColorJitter(0.1)` [`src/train_weed_vit.py:73-77`]. `[VERIFIED]`
6. **Class-Imbalance / Loss:** `nn.CrossEntropyLoss(label_smoothing=0.05)` (unweighted) [`src/train_weed_vit.py:30, 148`]. `[VERIFIED]`
7. **Optimizer & LR:** `AdamW(weight_decay=0.01)` with differential LR: Backbone `1e-4` (`BASE_LR`), Classification head `5e-4` (`HEAD_LR`) [`src/train_weed_vit.py:25-28, 134-142`]. `[VERIFIED]`
8. **LR Schedule:** `CosineAnnealingLR(T_max=25, eta_min=1e-6)` [`src/train_weed_vit.py:145`]. `[VERIFIED]`
9. **Batch Size & Precision:** `BATCH_SIZE = 16`, FP16 AMP `GradScaler` [`src/train_weed_vit.py:23, 152`]. `[VERIFIED]`
10. **EMA / MixUp / Progressive Unfreezing:** None [`src/train_weed_vit.py:1-30`]. `[VERIFIED]`
11. **Epochs Planned / Executed:** Max `25` epochs, Early Stopping `patience = 6` on `Val Macro F1`; stopped after **11 epochs** with **Best Epoch = 5** (`Val Macro F1 = 90.17%`, `Val Acc = 91.92%`, `Val Loss = 0.5497`; note Ep 9 reached higher `Val Acc = 92.13%` but lower `Val Macro F1 = 89.88%`) [`weed_vit_results.json:10-11, 68-132`]. `[VERIFIED]`
12. **Runtime:** `36.32 minutes` (`36.3238 min`) [`weed_vit_results.json:12`]. `[VERIFIED]`
13. **Held-Out Test Results (`2,878` images):** Accuracy **`90.51%`** (`0.905142`, `2,605 / 2,878`, `+16.33%` vs CNN), Macro Precision `88.50%`, Macro Recall `88.88%`, Macro F1 **`88.46%`**, Weighted F1 `90.49%` [`weed_vit_results.json:18-25`]. `[VERIFIED]`
14. **Top Confusion Clusters:** *Kena $\to$ Chenopodium* (`21`), *Harali $\to$ Digitaria* (`18`), *Chenopodium $\to$ Kena* (`17`) [`phase1_error_analysis.json:14-31`]. `[VERIFIED]`
15. **Artifacts:** `checkpoints/weed_vit/best_model.pth` (`21.13 MB`), `checkpoints/optimized/weed_vit/weed_vit_traced.pt` (`21.45 MB`), `reports/vit_migration/weed_vit_*`. `[VERIFIED]`

### 6.3 Stage 9: Advanced Optimized Weed ViT (`DeiT-Tiny`) — Current `app.py` Default
1. **Experiment Name & ID:** `WEED-STAGE9-VIT` [`src/train_stage9_weed_vit.py`]. `[VERIFIED]`
2. **Hypothesis & Motivation:** Warm-start from Stage 3 `weed_vit` while addressing geometric invariance, occlusion (`RandomErasing`), and `11.48:1` class imbalance to bridge the 90.51% $\to$ 95% gap [`src/train_stage9_weed_vit.py:1-13`]. `[VERIFIED]`
3. **Initialization:** Warm-started from `checkpoints/weed_vit/best_model.pth` (`timm.create_model("deit_tiny_patch16_224", pretrained=False, num_classes=16)`) [`src/train_stage9_weed_vit.py:196-200`]. `[VERIFIED]`
4. **Augmentations (`src/train_stage9_weed_vit.py:91-109`):** `RandomResizedCrop(224, scale=(0.8, 1.0), BICUBIC)`, `RandomHorizontalFlip(0.5)`, `RandomVerticalFlip(0.5)`, `RandomRotation(20)`, `ColorJitter(0.15, 0.15, 0.15, 0.03)`, normalization, `RandomErasing(p=0.2, scale=(0.02, 0.2), value="random")`. `[VERIFIED]`
   - **`CONFLICTING` Note (C10):** `reports/stage9_optimization/stage9_weed_integration_report.md:12` inaccurately claims Stage 9 used *"progressive layer unfreezing"* and *"RandAugment"*, whereas `src/train_stage9_weed_vit.py` leaves all blocks trainable and uses geometric/erasing transforms rather than `RandAugment`. `[CONFLICTING]`
5. **Class-Imbalance & Loss:** Square-root inverse class weights normalized to mean `1.0`, `CrossEntropyLoss(weight=w, label_smoothing=0.10)` [`src/train_stage9_weed_vit.py:57, 112-124, 204-205`]. `[VERIFIED]`
6. **Optimizer, Schedule & Batching:** `AdamW(weight_decay=0.05)`, Backbone LR `8e-5`, Head LR `4e-4`, 2-epoch linear warmup + Cosine decay to `1e-6`, `BATCH_SIZE = 32`, gradient norm clip `max_norm = 1.0`, FP16 AMP [`src/train_stage9_weed_vit.py:49-56, 216-230, 260`]. `[VERIFIED]`
7. **Epochs & Validation Selection:** All `20` planned epochs completed (`89.43 min`, early stop `patience=6` not triggered). **Best Epoch = 18** [`weed_stage9_results.json:6-10, 148-152`]:
   - Val Loss `0.8675`, Val Accuracy **`94.29%`** (`0.942877`, `2,707 / 2,871`), Val Macro F1 **`93.11%`** (`0.931124`). `[VERIFIED]`
   - **`CONFLICTING` (C7):** `exp2/.../final_test_report.md:35-36` and `train_weed_opt_exp3_deit_small.py:80-81` list Stage 9 validation metrics as `94.04%` / `92.79%`. `[CONFLICTING]`
8. **Validation TTA Check:** Standard 1-crop `94.29%` (`93.11%` F1) vs 2-Fold HFlip `94.15%` vs 4-Fold H+V Flip `94.29%` (`93.10%` F1) — TTA rejected as zero-benefit [`reports/stage9_optimization/weed_validation_analysis.json:1-7`]. `[VERIFIED]`
9. **Held-Out Test Results (`2,878` images):** Accuracy **`94.13%`** (`0.941279`, `2,709 / 2,878`, `169` errors), Macro Prec `92.59%`, Macro Rec `93.26%`, Macro F1 **`92.88%`**, Weighted F1 `94.10%` [`weed_stage9_results.json:11-21`]. `[VERIFIED]`
10. **Artifacts:** `checkpoints/stage9_weed/best_model.pth` (`63.44 MB` incl. optimizer state), `checkpoints/optimized/stage9_weed/weed_vit_s9_traced.pt` (`21.45 MB`, TorchScript MAE `0.0`), `reports/stage9_optimization/weed_stage9_*`. `[VERIFIED]`

### 6.4 Experiment 1: EMA Fine-Tuning (`WEED-OPT-EXP1`) — **Reigning Champion**
1. **Experiment Name & ID:** `WEED-OPT-EXP1` (`src/train_weed_opt_exp1_ema.py`, `src/evaluate_weed_exp1_ema_test.py`). `[VERIFIED]`
2. **Hypothesis & Motivation:** Gentle low-LR polishing from Stage 9 paired with tightened crop scale `(0.88, 1.0)` (preserving delicate leaf margins/venation) and Polyak weight averaging (`EMA decay=0.999`) stabilizes sharp ViT optima and generalizes beyond `94.13%` without overfitting [`src/train_weed_opt_exp1_ema.py:1-25, 110-126`]. `[VERIFIED]`
3. **Initialization:** Warm-started from `checkpoints/stage9_weed/best_model.pth` (`deit_tiny_patch16_224`, 16 classes) [`src/train_weed_opt_exp1_ema.py:50`]. `[VERIFIED]`
4. **Hyperparameters:** `BATCH_SIZE = 16`, Max Epochs `15`, Warmup `1`, Patience `5`, Backbone LR `1.8e-5`, Head LR `9.0e-5`, Cosine min LR `1.0e-7`, Weight Decay `0.02`, Label Smoothing `0.05`, `ModelEMA(decay=0.999)` [`src/train_weed_opt_exp1_ema.py:61-72`]. `[VERIFIED]`
5. **Augmentations & Loss:** `RandomResizedCrop(224, scale=(0.88, 1.0), BICUBIC)`, HFlip(0.5), VFlip(0.5), Rotation(15), `ColorJitter(0.08, 0.08, 0.08, 0.02)`, `RandomErasing(p=0.10, scale=(0.02, 0.10))`; Square-root smoothed normalized class weights + `CrossEntropyLoss(weight=w, label_smoothing=0.05)` [`exp1:117-126, 159-168`]. `[VERIFIED]`
6. **Validation Trajectory & Selection (`2,871` val images, zero test leakage):** Trained `11` epochs (early stop triggered after 5 non-improving epochs post Ep 6; epoch sum ~`54.67 min` in `exp1_ema_history.json` vs `35.45 min` field reported in `exp1_ema_results.json:8` — slight logger/resume discrepancy noted). **Best Epoch = 6 (`EMA` shadow model):** Val Acc **`94.46%`** (`0.944619`, `2,712 / 2,871`, `+0.17%` vs Stage 9), Val Macro F1 **`93.42%`** (`0.934199`, `+0.31%` vs Stage 9; note Online Ep 6 had `93.83%` acc / `92.73%` F1, proving EMA delivered `+0.63%` acc / `+0.69%` F1) [`exp1_ema_results.json:6-16`, `exp1_ema_history.json:63-73`]. `[VERIFIED]`
7. **One-Time Independent Held-Out Test Evaluation (`2,878` images):**
   - Accuracy: **`94.54%`** (`0.945448`, `2,721 / 2,878`, `157` errors; `+0.42%` / `+12` images over Stage 9)
   - Macro Precision: **`93.98%`** (`0.939809`, `+1.39%` vs Stage 9)
   - Macro Recall: **`93.98%`** (`0.939830`, `+0.72%` vs Stage 9)
   - Macro F1: **`93.97%`** (`0.939679`, `+1.08%` vs Stage 9)
   - Weighted F1: **`94.53%`** (`0.945308`, `+0.43%` vs Stage 9)
   - Latency / Throughput: `6.91 ms/img` (`144.67 FPS`, batched FP16 BS=32) [`exp1_ema/final_test/test_results.json:4-15`, `final_test_report.md:8`]. `[VERIFIED]`
8. **Standout Class Breakthroughs & Errors:** Minority `11.Graceful_Sandmart` F1 surged `+11.32%` from Stage 9 (`82.35%` $\to$ **`93.67%`**, `94.87%` prec / `92.50%` rec); `8.Choti_dudhi` `+2.24%` (`90.70%` $\to$ `92.94%`); `2.Lamber_Quarter_plant` `+1.97%` (`77.87%` $\to$ `79.84%`). Yet `58` of `157` errors (`36.9%`) concentrate in 3 morphological twin clusters: *Chenopodium $\leftrightarrow$ Kena* (`13 + 10 = 23`), *Digitaria $\leftrightarrow$ Lavhala* (`10 + 9 = 19`), and *Harali $\leftrightarrow$ Digitaria* (`8 + 8 = 16`) [`exp1_ema/final_test/confusion_matrix.json:310-352`, `final_test_report.md:78-92`]. `[VERIFIED]`
9. **Artifacts:** `checkpoints/weed_optimization/exp1_ema/{best_model.pth (21.14 MB), latest_checkpoint.pth (84.59 MB)}`, `reports/weed_optimization/exp1_ema/*`. *(No TorchScript `.pt` export generated yet.)* `[VERIFIED]`

### 6.5 Experiment 2: Selective Confusion Weighting & Mild MixUp (`WEED-OPT-EXP2`)
1. **Experiment Name & ID:** `WEED-OPT-EXP2` (`src/train_weed_opt_exp2_selective.py`, `src/evaluate_weed_exp2_selective_test.py`). `[VERIFIED]`
2. **Hypothesis & Motivation:** Directly target the top-3 validation error clusters by upweighting their Cross-Entropy penalty (`1.20×`–`1.40×`) and adding convex manifold smoothing via mild MixUp ($\alpha=0.20, p=0.35$) [`exp2:11-21, 156-193`]. `[VERIFIED]`
3. **Initialization:** Warm-started from `checkpoints/weed_optimization/exp1_ema/best_model.pth` [`exp2:47`]. `[VERIFIED]`
4. **Hyperparameters:** `BATCH_SIZE = 16`, Max Epochs `12`, Warmup `1`, Patience `4`, Backbone LR `1.2e-5`, Head LR `6.0e-5`, Cosine min `1e-7`, Weight Decay `0.015`, Label Smoothing `0.03`, `EMA 0.999`, `RandomErasing(p=0.08, scale=(0.02, 0.08))`, `MixUp(alpha=0.20, prob=0.35)` [`exp2:58-71, 125`]. `[VERIFIED]`
5. **Validation Peak & Early Stop (`2,871` val images):** Ran `5` epochs (`24.99 min`; peak VRAM `~665 MB` reported in `exp2_validation_report.md:25`). Achieved the **highest validation score in the entire project at Epoch 1 EMA**: Val Acc **`94.64%`** (`0.94636`, `2,717 / 2,871`, `154` errors), Val Macro F1 **`93.61%`** (`0.936112`, `+0.19%` over Exp 1) [`exp2_selective_results.json:6-20`, `exp2_selective_history.json:1-62`]. `[VERIFIED]`
6. **Held-Out Test Evaluation (`2,878` images) — Val-to-Test Divergence Finding:**
   - Test Accuracy: **`94.23%`** (`0.942321`, `2,712 / 2,878`, `166` errors — `-0.31%` / `-9` images vs Exp 1)
   - Macro Prec `93.61%`, Macro Rec `93.48%`, Macro F1 **`93.53%`** (`-0.44%` vs Exp 1, `+0.64%` vs Stage 9), Weighted F1 `94.21%`
   - Batched latency: `7.27 ms/img` (`137.49 FPS`) [`exp2/final_test/test_results.json:4-15`, `final_test_report.md:33-44`]. `[VERIFIED]`
7. **Scientific Diagnosis:** The `1.40×` penalty on `2.Lamber_Quarter_plant` (`Chenopodium`) improved validation alignment (`80.8%` val F1) but over-tilted the test decision boundary (`Chenopodium` F1 dropped from `79.84%` in Exp 1 to **`77.55%`**, Recall `75.40%`), while convex MixUp slightly blurred subtle venation/monocot grass boundaries within DeiT-Tiny's narrow `192`-dim representation [`exp2/final_test/final_test_report.md:94-105`]. `[VERIFIED]`

### 6.6 Experiment 3: Architectural Scaling to `DeiT-Small Patch16-224` (`WEED-OPT-EXP3`)
1. **Experiment Name & ID:** `WEED-OPT-EXP3` (`src/train_weed_opt_exp3_deit_small.py`, `src/evaluate_weed_exp3_deit_small_test.py`). `[VERIFIED]`
2. **Hypothesis & Motivation:** Test whether doubling latent width ($D: 192 \to 384$), attention heads ($3 \to 6$), and capacity (`5.53M` $\to$ `21.67M`) overcomes DeiT-Tiny's `~94.5%` ceiling on narrow grass/broadleaf twins within RTX 3050 4 GB VRAM constraints [`exp3:1-25`, `exp2/final_test/final_test_report.md:101-114`]. `[VERIFIED]`
3. **Initialization:** Cold-start ImageNet-1K (`timm.create_model("deit_small_patch16_224.fb_in1k", pretrained=True, num_classes=16)` with freshly initialized `384 -> 16` linear head) [`exp3:7-8, 360`]. `[VERIFIED]`
4. **Hyperparameters:** `BASE_BATCH_SIZE = 8` with `ACCUM_STEPS = 2` (effective batch size `16`, dynamic CUDA OOM halving safeguard), Max Epochs `10`, Warmup `1`, Patience `4`, Backbone LR `2.0e-5`, Head LR `1.2e-4`, Cosine min `1e-7`, Weight Decay `0.02`, Label Smoothing `0.05`, `EMA 0.999`, normalized sqrt-inverse class weights, `RandomResizedCrop(0.88, 1.0)` + `RandomErasing(0.10)` [`exp3:65-77, 119-129`]. `[VERIFIED]`
5. **Validation Trajectory & Runtime (`2,871` val images):** Trained all `10` epochs (`78.62 min`; note Ep 3 took `21.09 min` while other epochs averaged `5.6–7.1 min`; VRAM `< 1.5 GB` reported in `exp3_validation_report.md:71`). **Selected Model: Epoch 8 (`Online`, Val Macro F1 = `92.84%`)**:
   - Ep 8 Online: Val Acc **`93.90%`** (`0.939046`, `2,696 / 2,871`), Val Macro Prec `92.95%`, Macro Rec `92.80%`, Macro F1 **`92.84%`** (`0.928375`).
   - Ep 10 note: Online & EMA both reached `94.08%` Val Acc, but Macro F1 (`92.74%`) stayed slightly below Ep 8 (`92.84%`) [`training_history.json:115-161`, `validation_results.json:5-16`]. `[VERIFIED]`
6. **Held-Out Test Results (`2,878` images):**
   - Accuracy: **`93.85%`** (`0.938499`, `2,701 / 2,878`, `177` errors) — `-0.05%` val-test gap (zero overfitting!)
   - Macro Prec `92.81%`, Macro Rec `93.32%`, Macro F1 **`93.01%`**, Weighted F1 `93.84%`
   - Amortized BS=16 batched latency: `2.32 ms/img` (`431.94 FPS`) [`exp3/final_test/test_results.json:3-17`]. `[VERIFIED]`
7. **Why Cold-Start DeiT-Small Trailed Adapted DeiT-Tiny:** Stage 3 + Stage 9 + Exp 1 accumulated `42` total adapted epochs (`11 + 20 + 11` executed; best at `5 + 18 + 6 = 29` cumulative epochs — note `exp3/.../final_test_report.md:102` loosely says *"45+ epochs"*), whereas DeiT-Small (`4×` parameters) trained only `10` epochs (`8` best) from cold ImageNet initialization with conservative LR `2.0e-5`, leaving it under-converged rather than overfit [`exp3/final_test/final_test_report.md:100-108`]. `[VERIFIED / CONFLICTING prose]`
8. **Artifacts:** `checkpoints/weed_optimization/exp3_deit_small/{best_model.pth (82.73 MB), latest_checkpoint.pth (330.93 MB), weed_deit_small_traced.pt (83.05 MB)}`, `reports/weed_optimization/exp3_deit_small/*`. `[VERIFIED]`

---

## 7. Final Independent Held-Out Test Evaluation (`2,878` Images)

### 7.1 Champion Model (`WEED-OPT-EXP1`) Per-Class Held-Out Test Breakdown (`16` Classes)
*(Source: `reports/weed_optimization/exp1_ema/final_test/classification_report.csv:1-17` compared against `reports/weed/weed_classification_report_test.csv` and `reports/stage9_optimization/weed_stage9_classification_report.csv`)* `[VERIFIED]`

| Idx | Class Folder Name | Test Support | Exp 1 TP | Exp 1 FP | Exp 1 FN | Exp 1 Prec | Exp 1 Rec | **Exp 1 F1** | Stage 9 F1 | Stage 3 ViT F1 | Base CNN F1 | $\Delta$ F1 (Exp 1 vs CNN) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | `0.Kena_(Commplina_benghalensio)` | 256 | 229 | 17 | 27 | 93.09% | 89.45% | **91.24%** | 91.28% | 84.38% | 60.87% | +30.37% |
| 1 | `1..Lavhala_(Cyperus_Rotundus)` | 177 | 165 | 18 | 12 | 90.16% | 93.22% | **91.67%** | 91.97% | 91.01% | 75.86% | +15.81% |
| 2 | `10.Gajar_gavat_(Parthenium hysterophorus)` | 232 | 228 | 2 | 4 | 99.13% | 98.28% | **98.70%** | 98.48% | 98.70% | 86.01% | +12.69% |
| 3 | `11.Graceful_Sandmart_(Euphorbia hypericifolia)` | 40 | 37 | 2 | 3 | 94.87% | 92.50% | **93.67%** | 82.35% | 74.47% | 57.14% | **+36.53%** |
| 4 | `12.Sicklepod_(Senna obtusifolia)` | 97 | 91 | 8 | 6 | 91.92% | 93.81% | **92.86%** | 92.86% | 84.62% | 54.55% | **+38.31%** |
| 5 | `13.Harali_(Cynodon_dactylon)` | 107 | 96 | 10 | 11 | 90.57% | 89.72% | **90.14%** | 89.20% | 84.76% | 70.54% | +19.60% |
| 6 | `14.Dwarf_cassia_(Chamaecrista pumila)` | 196 | 192 | 5 | 4 | 97.46% | 97.96% | **97.71%** | 97.71% | 96.98% | 87.66% | +10.05% |
| 7 | `15.Punarnava _(Boerhaavia diffusa)` | 82 | 81 | 4 | 1 | 95.29% | 98.78% | **97.01%** | 96.43% | 95.06% | 62.25% | +34.76% |
| 8 | `2.Lamber_Quarter_plant(Chenopodium )` | 126 | 99 | 23 | 27 | 81.15% | 78.57% | **79.84%** | 77.87% | 62.86% | 38.00% | **+41.84%** |
| 9 | `3.Little_Mallow(Malva parviflora)` | 315 | 306 | 10 | 9 | 96.84% | 97.14% | **96.99%** | 96.68% | 95.22% | 79.00% | +17.99% |
| 10 | `4.Moti_dudhi(Euphorbia_geneculata_L)` | 451 | 436 | 11 | 15 | 97.54% | 96.67% | **97.10%** | 96.46% | 93.90% | 83.66% | +13.44% |
| 11 | `5.Obscure_morning _glory(Ipomoea obscura)` | 246 | 239 | 13 | 7 | 94.84% | 97.15% | **95.98%** | 96.15% | 91.45% | 68.83% | +27.15% |
| 12 | `6.Asian_Pigeonwings_(Clitoria Ternatea)` | 102 | 101 | 2 | 1 | 98.06% | 99.02% | **98.54%** | 98.06% | 85.84% | 70.92% | +27.62% |
| 13 | `7.Bilayat_(Mexicana_Argemone)` | 129 | 129 | 2 | 0 | 98.47% | 100.00% | **99.23%** | 99.23% | 99.23% | 94.03% | +5.20% |
| 14 | `8.Choti_dudhi_(Euphorbia_hirta)` | 87 | 79 | 4 | 8 | 95.18% | 90.80% | **92.94%** | 90.70% | 88.76% | 71.83% | +21.11% |
| 15 | `9.Digitaria_SP_(Digitaria Sanguinalis )` | 235 | 213 | 26 | 22 | 89.12% | 90.64% | **89.87%** | 90.72% | 88.15% | 70.18% | +19.69% |
| **All** | **Total / Macro Avg** | **2,878** | **2,721** | **157** | **157** | **93.98%** | **93.98%** | **93.97%** | **92.88%** | **88.46%** | **70.71%** | **+23.26%** |

### 7.2 Cross-Experiment Confusion Cluster Persistence (`N = 2,878` Test Set)
Comparing `confusion_matrix.json` across Exp 1 (`157` errors), Exp 2 (`166` errors), and Exp 3 (`177` errors) shows that **three botanical confusion clusters dominate across both DeiT-Tiny and DeiT-Small**: `[VERIFIED]`
- **Cluster A (`Chenopodium` [8] $\leftrightarrow$ `Kena` [0]):** Exp 1 = `23` errors (`13+10`), Exp 2 = `25` (`15+10`), Exp 3 = `27` (`14+13`). Broadleaf herbaceous foliage similarity.
- **Cluster B (`Digitaria` [15] $\leftrightarrow$ `Lavhala` [1]):** Exp 1 = `19` (`10+9`), Exp 2 = `20` (`10+10`), Exp 3 = `22` (`14+8`). Narrow linear monocot leaves.
- **Cluster C (`Harali` [5] $\leftrightarrow$ `Digitaria` [15]):** Exp 1 = `16` (`8+8`), Exp 2 = `16` (`8+8`), Exp 3 = `17` (`10+7`). Fine creeping grass blades lacking inflorescence spikes.

---

## 8. Comparative Experimental Analysis

### 8.1 Unified 6-Stage Weed Experimental Comparison (`N = 2,878` Test, `2,871` Val)
*(Full CSV in `WEED_VIT_RESEARCH_DOCUMENTATION/WEED_VIT_EXPERIMENT_COMPARISON.csv`)* `[VERIFIED]`

| Model / Stage | Backbone & Params | Val Acc | Val Macro F1 | Test Acc | Test Macro Prec | Test Macro Rec | Test Macro F1 | Test Weighted F1 | Test Errors |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 1: Baseline CNN** | MobileNetV3-S (`1.53M`) | `NOT FOUND` | `NOT FOUND` | 74.18% | 71.88% *(or 72.48%)* | 71.13% *(or 71.49%)* | 70.71% | 73.95% *(or 73.91%)* | 743 |
| **Stage 3: Original ViT** | DeiT-Tiny (`5.53M`) | 91.92% *(Ep 5)* | 90.17% | 90.51% | 88.50% | 88.88% | 88.46% | 90.49% | 273 |
| **Stage 9: Optimized ViT** | DeiT-Tiny (`5.53M`) | 94.29% *(or 94.04%)* | 93.11% *(or 92.79%)* | 94.13% | 92.59% | 93.26% | 92.88% | 94.10% | 169 |
| **Opt Exp 1: EMA** | DeiT-Tiny (`5.53M`) | 94.46% | 93.42% | **94.54%** | **93.98%** | **93.98%** | **93.97%** | **94.53%** | **157** |
| **Opt Exp 2: Sel + MixUp** | DeiT-Tiny (`5.53M`) | **94.64%** | **93.61%** | 94.23% | 93.61% | 93.48% | 93.53% | 94.21% | 166 |
| **Opt Exp 3: DeiT-Small** | DeiT-Small (`21.67M`) | 93.90% *(Ep 8)* | 92.84% | 93.85% | 92.81% | 93.32% | 93.01% | 93.84% | 177 |

### 8.2 Key Analytical Insights & Latency Methodology Caveat (`CONFLICTING`)
1. **Why Validation ≠ Test Ranking (Exp 2 vs Exp 1):** Selecting models strictly on Validation Macro F1 correctly triggered a one-time test evaluation of Exp 2 (`94.64%` val vs `94.46%` Exp 1). When Exp 2 slightly underperformed Exp 1 on test (`94.23%` vs `94.54%`), strict discipline was upheld by NOT tuning further on test and preserving **Exp 1 (`94.54%`)** as final champion [`exp2/final_test/final_test_report.md:19, 110-111`].
2. **Latency Comparison Must Separate BS=1 vs Batched Inference (`CONFLICTING` C8):**
   - **BS=1 Edge Camera Latency (GPU, synchronized):** Stage 7 (`offline_benchmark_summary.csv:3,7`) measures MobileNetV3-Small PyTorch = `18.92 ms` (`52.9 FPS`), MobileNetV3-Small TorchScript = `10.38 ms` (`96.4 FPS`), DeiT-Tiny Weed ViT PyTorch = `17.62 ms` (`56.7 FPS`), DeiT-Tiny TorchScript = **`10.72 ms`** (`93.3 FPS`, CPU TorchScript `20.06 ms` / `49.8 FPS`). Stage 9 report (`stage9_weed_integration_report.md:39`) lists `10.23 ms` (`97.8 FPS`), and Stage 3 (`vit_vs_cnn_comparison.md:77`) lists `14.01 ms`.
   - **Batched Throughput (`evaluate_weed_*.py`):** Exp 1 (`6.91 ms`, `144.7 FPS` @ BS=32), Exp 2 (`7.27 ms`, `137.5 FPS` @ BS=16), and Exp 3 DeiT-Small (`2.32 ms`, `431.9 FPS` @ BS=16) divide batch loop time by `2,878` images, reflecting GPU parallel throughput rather than single-image BS=1 latency.

---

## 9. Evaluation Metrics Used Across the Project

1. **Top-1 Overall Accuracy:** $\text{Acc} = \frac{1}{N}\sum_{c=1}^{K} \text{TP}_c = \frac{\text{Correct}}{2878}$ (Test) / $\frac{\text{Correct}}{2871}$ (Val). `[VERIFIED]`
2. **Per-Class Precision, Recall, and F1-Score:**
   $$\text{Prec}_c = \frac{\text{TP}_c}{\text{TP}_c + \text{FP}_c}, \qquad \text{Rec}_c = \frac{\text{TP}_c}{\text{TP}_c + \text{FN}_c}, \qquad \text{F1}_c = \frac{2\,\text{Prec}_c\,\text{Rec}_c}{\text{Prec}_c + \text{Rec}_c}$$
3. **Macro Precision, Macro Recall, and Macro F1 (Primary Model-Selection Criterion):** Unweighted arithmetic average over all $K=16$ classes:
   $$\text{Macro-F1} = \frac{1}{K}\sum_{c=1}^{K}\text{F1}_c$$
   Chosen so minority classes (`11.Graceful_Sandmart`: `39` val / `40` test) carry equal optimization importance (`1/16`) as majority classes (`4.Moti_dudhi`: `450` val / `451` test) [`train_weed_vit.py`, `exp1_ema`, `exp2_selective`, `exp3_deit_small`]. `[VERIFIED]`
4. **Weighted F1-Score:** $\text{Weighted-F1} = \sum_{c=1}^{K}\frac{N_c}{N}\text{F1}_c$. `[VERIFIED]`
5. **TorchScript Numerical Parity (`test_offline_edge_validation.py`, `test_stage9_weed_integration.py`):**
   - **Probability MAE:** $\frac{1}{M}\sum_{i=1}^M \|\mathbf{p}_{\text{eager}}^{(i)} - \mathbf{p}_{\text{JIT}}^{(i)}\|_1$ (`0.00000000` verified across Stage 3, Stage 9, Exp 3).
   - **Top-1 Agreement:** Percentage of inputs where $\arg\max \mathbf{p}_{\text{eager}} = \arg\max \mathbf{p}_{\text{JIT}}$ (`100.0%`). `[VERIFIED]`

---

## 10. Software Stack & Technologies

Verified directly via `.venv\Scripts\python.exe` `importlib.metadata` and `requirements.txt` (complete table saved in `WEED_VIT_TECH_STACK.csv`): `[VERIFIED]`
- **Core Runtime:** `Python 3.12.10` (`vit_implementation_plan.md:87` notes `3.12.3` at early migration)
- **Deep Learning & Vision:** `torch==2.14.1+cu126`, `torchvision==0.29.1+cu126`, `timm==1.0.30`, `safetensors==0.8.0`, `transformers==5.21.0`
- **Numerics & Evaluation:** `numpy==2.5.4`, `scipy==1.18.1`, `scikit-learn==1.9.1`, `pandas==3.1.0`
- **Visualization & UI:** `streamlit==1.66.1`, `matplotlib==3.11.2`, `seaborn==0.13.2`, `altair==6.3.0`, `pillow==12.3.0`, `tqdm==4.70.1`
- **Execution Scripts:** PowerShell/Batch wrappers (`run_app.ps1`, `run_app.bat`), `.streamlit/config.toml` (`gatherUsageStats = false`, `headless = true`). `[VERIFIED]`


---

## 11. Hardware & Development Environment

| Hardware / OS Component | Verified Specification | Source / Evidence | Verification Status |
| :--- | :--- | :--- | :--- |
| **GPU Model** | `NVIDIA GeForce RTX 3050 Laptop GPU` | `nvidia-smi`, `reports/edge_ai/benchmark_results.csv:6`, `offline_validation_report.md:5` | `VERIFIED` |
| **GPU VRAM Capacity** | `4,096 MiB` (`4.0 GB` GDDR6 ceiling, `4,095.5 MB` usable reported) | `nvidia-smi`, `reports/vit_migration/vit_implementation_plan.md:84` | `VERIFIED` |
| **GPU Driver / CUDA Version** | Driver `566.07` (`WDDM`), Driver CUDA `12.7`, PyTorch CUDA `12.6`, `75 W` Power Cap | `nvidia-smi`, `.venv` `torch==2.14.1+cu126` | `VERIFIED` |
| **Operating System** | `Windows 11 (64-bit AMD64)` (with Windows Defender Application Control / WDAC policies affecting isolated sandboxes) | `reports/edge_ai/offline_validation_report.md:6`, `run_app.ps1:2-4` | `VERIFIED` |
| **Host CPU Model & Clock** | Exact processor SKU / core count / base clock blocked (`Get-CimInstance` Access Denied in sandbox); documented only as `x86_64 Host CPU` | `reports/edge_ai/offline_validation_report.md:5` | `NOT FOUND` |
| **Physical System RAM** | Exact total GB unknown (`~1.1 GB` Streamlit/TorchScript process RSS measured in `offline_benchmark_summary.csv`) | `reports/edge_ai/offline_validation_report.md:27` | `NOT FOUND` |

### Empirical GPU VRAM Profiling & Budget Compliance
- **DeiT-Tiny Training Footprint (`vit_implementation_plan.md:97-101`):** FP16 AMP peak VRAM measured at `192.4 MB` (`BS=8`), `343.9 MB` (`BS=16`, `8.4%` of 4 GB), and `608.0 MB` (`BS=32`, `14.8%`); Exp 2 (`BS=16` + EMA shadow model) peaked at `~665 MB` (`exp2_validation_report.md:25`). `[VERIFIED]`
- **DeiT-Small Training Footprint (`exp3_validation_report.md:71`, `exp2/final_test_report.md:113`):** Gradient accumulation (`BS=8 × 2`) + FP16 AMP kept peak VRAM well under `1.5 GB` (`exp3_validation_report.md:71`), whereas `~2.1 GB` at `BS=16` was estimated in `exp2/final_test_report.md:113`. Exact per-epoch MB telemetry was not logged in JSON. `[PARTIALLY VERIFIED]`
- **TorchScript Inference Footprint (`offline_benchmark_summary.csv:3`):** DeiT-Tiny Weed ViT JIT uses **`29.23 MB` peak GPU VRAM** (`< 0.75%` of 4 GB) and **`1,108.22 MB` process RAM** (`1,051.65 MB` eager PyTorch). `[VERIFIED]`

---

## 12. Streamlit Application & Edge UI (`app.py`)

### 12.1 Architecture & Tab Structure (`3,174` lines)
`app.py` implements an offline, air-gapped agricultural diagnostic workbench across three interactive tabs: `[VERIFIED]`

```mermaid
flowchart LR
    LAUNCH["run_app.ps1 / run_app.bat<br/>.venv Streamlit (gatherUsageStats=false)"] --> SIDEBAR["Sidebar Controls<br/>Task: Weed (16) / Pest (83)<br/>Weed Version: Stage 9 (94.13%) / Orig ViT / CNN<br/>Engine: TorchScript (Default) / PyTorch Eager<br/>Confidence Alert Threshold & Grad-CAM Toggle"]

    SIDEBAR --> T1["Tab 1: Real-Time Diagnostic Tool<br/>Upload Image or Pick Test Sample<br/>Top-1 Species (Common + Scientific) + Top-5 Chart<br/>14x14 ViT Grad-CAM Overlay (via Eager Hook)"]
    SIDEBAR --> T2["Tab 2: Model Performance Dashboard<br/>3-Way Weed Comparison + Stage 7 Offline Benchmarks<br/>Confusion Matrix PNGs & Per-Class CSV Tables"]
    SIDEBAR --> T3["Tab 3: Prediction History & Reports<br/>Session State Logger + Threshold Filter<br/>Download CSV & Structured TXT Reports"]

    T1 -- "Log Prediction Result" --> T3
```
*(Sources: `app.py:1-3174`, `run_app.ps1:1-23`, `.streamlit/config.toml:1-7`, `reports/stage9_optimization/stage9_weed_integration_report.md:44-76`.)* `[VERIFIED]`

### 12.2 Production Checkpoints, Offline Autonomy & Verification
- **Default Production Model:** Sidebar selects **`Stage 9 Optimized Weed ViT (94.13%) [Recommended]`** (`checkpoints/stage9_weed/best_model.pth` eager, `checkpoints/optimized/stage9_weed/weed_vit_s9_traced.pt` TorchScript), alongside switches for `Original Weed ViT (90.51%)` and `Baseline Weed CNN (74.18%)` [`app.py:1017-1027`, `stage9_weed_integration_report.md:52-56`]. `[VERIFIED]`
- **Air-Gapped Guarantees (Stage 7 Audit, `test_offline_edge_validation.py`):**
  1. All ViT & CNN loaders pass `pretrained=False` / `weights=None` and deserialize strictly from local disk checkpoints (`122.96 MB` across the 10 Stage-7 models, plus optimization artifacts).
  2. External CDN icon (`icons8.com`) was removed and replaced with local asset `src/assets/sprout.png`.
  3. `.streamlit/config.toml` sets `gatherUsageStats = false`.
  4. Socket/DNS/URL monkeypatch tests (`blocked_socket`, `blocked_getaddrinfo`, `blocked_urlopen`) recorded **`0` unintended network calls** [`reports/edge_ai/offline_validation_report.md:50-78`]. `[VERIFIED]`
- **Automated Regression Suite Inventory (8 Test Files):** `test_stage9_weed_integration.py` (9 tests), `test_vit_integration.py` (8), `test_p1_integration.py` (7), `test_gradcam_feature.py` (7), `test_dashboard_feature.py` (4), `test_history_and_reports.py` (4), `test_offline_edge_validation.py` (5), `test_inference_comparison.py` (3) — **47/47 historical passes reported in `stage9_weed_integration_report.md:84-94`**. *(Note: PyTorch tests were not re-run inside this sandbox session due to Windows Application Control `WinError 4551` on `shm.dll`.)* `[PARTIALLY VERIFIED]`

---

## 13. Complete Project Directory Structure

```text
Weed_Pest_ViT/
├── .streamlit/config.toml               # Headless / gatherUsageStats=false offline config
├── app.py (3,174 lines)                 # Main 3-tab Streamlit UI (+ .bak backups)
├── split_weed_dataset.py                # 70/15/15 random split (seed=42) on Individual Weed_Species
├── train_weed.py                        # Baseline MobileNetV3-Small scratch trainer
├── evaluate_models.py                   # Baseline CNN held-out test evaluator (sklearn)
├── benchmark_models.py                  # FP32/TS/INT8/FP16 baseline CNN benchmark script
├── benchmark_offline_edge.py            # Stage 7 BS=1/BS=16 GPU+CPU+VRAM offline profiler
├── stage9_data_audit.py                 # SHA-256 + dHash duplicate/leakage/imbalance auditor
├── stage9_error_analysis.py             # Baseline ViT confusion-pair diagnostics
├── run_app.bat / run_app.ps1            # .venv Windows Streamlit launchers
├── test_*.py (8 test suites)            # Integration, Grad-CAM, Dashboard, Offline & Parity tests
├── src/
│   ├── assets/sprout.png                # Local offline UI icon asset
│   ├── class_mappings.py                # Botanical common/scientific display mappings
│   ├── vit_explainability.py            # 14x14 ViT Grad-CAM & PIL heatmap blender
│   ├── train_weed_vit.py                # Stage 3 DeiT-Tiny migration trainer
│   ├── train_stage9_weed_vit.py         # Stage 9 warm-start Weed ViT optimizer + JIT export
│   ├── train_weed_opt_exp1_ema.py       # Opt Exp 1: EMA=0.999 + crop (0.88, 1.0)
│   ├── train_weed_opt_exp2_selective.py # Opt Exp 2: Selective confusion multipliers + MixUp
│   ├── train_weed_opt_exp3_deit_small.py# Opt Exp 3: Cold-start DeiT-Small + accum + JIT
│   ├── evaluate_weed_exp{1,2,3}_*_test.py # Independent one-time test evaluation scripts
│   ├── trace_weed_vit.py / trace_pest_vit.py
│   └── train_pest*.py / prepare_pest.py / analyze_pest*.py / audit_pest*.py # 83-class Pest context
├── scratch/                             # Developer diagnostic & memory test helper scripts (8 files)
├── data/
│   ├── raw/weed/Individual Weed_Species/# 19,141 raw PNGs (incl. 328 '* - Copy*' files)
│   ├── processed/weed/{train,val,test}/ # 13,392 + 2,871 + 2,878 PNGs (16 classes)
│   └── processed/pest/{train,val,test}/ # 15,201 + 2,639 + 4,444 crops (83 trained classes)
├── checkpoints/
│   ├── weed/best_model.pth              # 5.98 MB (Baseline Weed CNN)
│   ├── weed_vit/best_model.pth          # 21.13 MB (Stage 3 DeiT-Tiny)
│   ├── stage9_weed/best_model.pth       # 63.44 MB (Stage 9 DeiT-Tiny w/ optimizer state)
│   ├── optimized/stage9_weed/weed_vit_s9_traced.pt # 21.45 MB (App default JIT)
│   ├── weed_optimization/
│   │   ├── exp1_ema/best_model.pth      # 21.14 MB (+ 84.59 MB latest_checkpoint.pth) [CHAMPION]
│   │   ├── exp2_selective/best_model.pth# 21.14 MB (+ 84.58 MB latest_checkpoint.pth)
│   │   └── exp3_deit_small/{best_model.pth (82.73 MB), weed_deit_small_traced.pt (83.05 MB), latest (330.93 MB)}
│   └── pest/, pest_p1/, pest_vit/, pest_optimization/, optimized/pest*
├── reports/                             # All JSON/CSV/MD metrics & 15 PNG plots
└── WEED_VIT_RESEARCH_DOCUMENTATION/     # This newly generated 8-file research dossier bundle
```
*(Checkpoint file sizes verified directly via filesystem inspection in `check_params_and_ckpts.py`.)* `[VERIFIED]`

---

## 14. Genuine Research Contributions & Empirical Novelty

Strictly grounded in verified code and empirical measurements:
1. **Substantial Architectural Gain Under Edge Budget (`+20.36%` Test Accuracy over CNN):** Demonstrates a controlled progression from scratch MobileNetV3-Small (`74.18%` acc, `70.71%` Macro F1) to ImageNet-pretrained `DeiT-Tiny` (`90.51%`) and finally EMA-smoothed domain optimization (`94.54%` acc, `93.97%` Macro F1) while staying within consumer 4 GB VRAM limits (`<= 665 MB` training VRAM, `29.23 MB` inference VRAM). `[VERIFIED]`
2. **Validation-Selected EMA Polishing (`ModelEMA`, $\alpha=0.999$):** Shows experimentally in Exp 1 that combining low-LR fine-tuning (`1.8e-5`/`9.0e-5`), botanical crop tightening (`0.88–1.0`), and weight averaging improves held-out Macro F1 by `+1.08%` (`92.88%` $\to$ `93.97%`) and elevates the rarest minority species (`11.Graceful_Sandmart`, 40 test images) from `82.35%` to `93.67%` F1 (`+11.32%`). `[VERIFIED]`
3. **Rigorous Negative-Result Ablations Useful to Agricultural ViT Practitioners:**
   - *TTA Null Result:* 4-fold geometric TTA failed to improve Stage 9 validation accuracy (`94.29%` $\to$ `94.29%`).
   - *Confusion-Cluster Loss Tilting + MixUp Paradox (Exp 2):* Upweighting difficult pairs (`1.40×` on *Chenopodium*) with MixUp ($\alpha=0.20, p=0.35$) achieved the project's top validation score (`94.64%`) yet regressed on the held-out test set (`94.23%`), illustrating boundary-tilting and manifold-blurring failure modes in compact `192`-dim ViT spaces.
   - *Adaptation Depth vs. Parameter Count (Exp 3):* A 4× larger `DeiT-Small` (`21.67M`) trained cold-start for 10 epochs (`93.85%` test) underperformed a cumulatively domain-adapted `DeiT-Tiny` (`94.54%`), underscoring adaptation schedule length over raw backbone width under fixed time/VRAM budgets. `[VERIFIED]`
4. **Forensic Reproducibility Audit & Air-Gapped XAI Deployment:** Quantifies exact hash-level leakage (`58` train-test duplicate pairs = `2.02%`) missed by prior file-level splitting, alongside `2×` finer spatial Grad-CAM (`14×14` patch token reshaping vs `7×7` CNN conv maps) and `100%` socket-verified offline TorchScript inference (`10.72 ms`, `93.3 FPS`, `0.0` MAE). `[VERIFIED]`

---

## 15. Related Research & Literature Positioning

> **Citation Integrity Warning:** The local workspace does **NOT** contain a `.bib` file, PDF papers, or formal MH-Weed16 bibliographic metadata. The conceptual links below accurately situate the *actually used workspace components* relative to established published families; exact author lists, venues, DOIs, and years must be verified externally before IEEE camera-ready submission. `[NOT FOUND — External Bibliography Needed]`

1. **Compact Vision Backbones:** Contrast project's `torchvision` `MobileNetV3-Small` scratch baseline (`train_weed.py`) against `timm` `DeiT-Tiny Patch16-224` and `DeiT-Small Patch16-224` (`fb_in1k` ImageNet-1K pretraining), connecting convolutional inductive bias vs. patchwise global self-attention (Dosovitskiy et al. ViT; Touvron et al. DeiT).
2. **Imbalanced Fine-Grained Agricultural Recognition:** Contrast unweighted CE vs. square-root inverse-frequency normalized weights (`Stage 9`, `Exp 1`, `Exp 3`), label smoothing (`Szegedy et al.`), `RandomErasing` (`Zhong et al.`), MixUp (`Zhang et al.`), and `ModelEMA` (`Polyak-Ruppert averaging / Izmailov SWA` tradition).
3. **Transformer Explainability & Precision Agriculture Deployment:** Position `src/vit_explainability.py` ($14\times 14$ token gradient activation mapping at `blocks[-1].norm1`) against standard CNN Grad-CAM (`Selvaraju et al.`) and air-gapped TorchScript inference optimization (`Mobile/Edge AI` smart sprayer pipelines).
4. **Dataset Provenance Gap:** External lookup required to obtain the official MH-Weed16 citation and license (e.g., Mendeley Data Indian Multi-Class Annotated Weed Dataset). `[NOT FOUND]`

---

## 16. Figures & Tables Inventory

Complete verified dimensions (width × height px) and byte sizes of all `15` repository PNG figures are cataloged in `WEED_VIT_RESEARCH_DOCUMENTATION/WEED_VIT_FIGURE_INVENTORY.md`.
- **8 Existing Weed PNGs Ready for Paper Selection:** Including `reports/weed/weed_confusion_matrix_normalized_test.png` (`3923×3456`), `reports/vit_migration/weed_vit_training_curves.png` (`2800×1000`), and confusion matrices (`2228×1957`) for `exp1_ema`, `exp2_selective`, and `exp3_deit_small` (both val & test).
- **Recommended Missing Figures to Generate from Saved JSON/CSV Logs:** Unified Stage 9 + Exp 1 + Exp 2 + Exp 3 training/validation loss & Macro F1 curves (only Stage 3 has a training-curve PNG today), 6-stage accuracy/F1 progression plot, per-class F1 heatmap across stages, and live Streamlit + ViT Grad-CAM qualitative figure grid.

---

## 17. Reproducibility & Experimental Governance

1. **Strict Validation-Only Selection Guarantee (`exp1/2/3`):** `src/train_weed_opt_exp1_ema.py`, `exp2_selective.py`, and `exp3_deit_small.py` contain **zero references to `data/processed/weed/test`**; best weights are checkpointed exclusively on `Validation Macro F1` over the `2,871` validation images, followed by separate single-shot `evaluate_weed_exp*_test.py` scripts on all `2,878` test images [`src/evaluate_weed_exp1_ema_test.py`, `exp2`, `exp3`]. *(Historical Stage 3 & Stage 9 scripts included end-of-training test evaluation in the same script after checkpoint selection).* `[VERIFIED]`
2. **Checkpoint Preservation:** All 6 stage/experiment directories under `checkpoints/` remain intact with non-overlapping paths.
3. **Deterministic vs. Stochastic Gaps (`NOT FOUND`):** `split_weed_dataset.py` fixes `random.seed(42)` and `random_state=42`. However, none of `src/train_weed_vit.py`, `train_stage9_weed_vit.py`, `train_weed_opt_exp1_ema.py`, `exp2`, or `exp3` set `torch.manual_seed` or `torch.backends.cudnn.deterministic = True`, and DataLoader CPU workers / `np.random.beta` (Exp 2 MixUp) are unseeded, so multi-seed error bars (`mean ± std`) were not measured. `[NOT FOUND / PARTIALLY VERIFIED]`

---

## 18. Research Limitations & Future Work

### 18.1 Observed Limitations
1. **95.00% Accuracy Target Not Achieved:** Champion Exp 1 reached **`94.54%`** (`2,721 / 2,878`), short of `95.00%` (`2,735`) by `14` images. Morphological twins (*Chenopodium $\leftrightarrow$ Kena*, *Digitaria $\leftrightarrow$ Lavhala $\leftrightarrow$ Harali*) account for `58` of `157` (`36.9%`) test errors. `[VERIFIED]`
2. **Dataset Cross-Split Duplication (`2.02%`):** `58` identical SHA-256 test images exist in the training split (stemming from `328` `* - Copy*` raw files); true leakage-free generalization accuracy has not yet been re-measured on a deduplicated subset (`WEED_VIT_MISSING_INFORMATION.md`). `[VERIFIED]`
3. **Champion Deployment Lag:** `app.py` serves Stage 9 (`94.13%`) in TorchScript mode; champion Exp 1 (`94.54%`) does not yet have a `.pt` TorchScript file and is not integrated into `app.py`. `[VERIFIED]`
4. **Exp 3 Cold-Start Compute Horizon:** DeiT-Small was halted at `10` epochs (`78.62 min`) without a warmup/stage-2 schedule longer than 10 epochs, preventing it from catching up to 42 cumulative epochs of DeiT-Tiny adaptation. `[VERIFIED]`
5. **Single-Species Crop Scope:** Experiments classify isolated weed crops (`Individual Weed_Species`, mostly pre-sized `224×224`); multi-weed field scene localization (`Crop with Weeds/intel Real Sense Depth_Annotations` JSONs and `UAV.zip`) was not modeled. `[VERIFIED]`
6. **Secondary Pest Module Unfinished Optimization:** Stage 9 Pest optimization (`src/train_pest_opt_stage9.py`) logged 10 epochs (`71.91%` val acc / `59.27%` val Macro F1 at Ep 8 EMA) before interruption and remains un-evaluated on the Pest held-out test set. `[VERIFIED]`

### 18.2 Recommended Future Work
1. Evaluate Exp 1, Stage 9, Stage 3, and Baseline CNN on a strictly SHA-256/dHash deduplicated test subset (~`2,820` images) alongside paired **McNemar significance tests** and 3-seed variance runs.
2. Export **Exp 1 (`exp1_ema`)** to TorchScript, verify `0.0` MAE parity, and wire into `app.py` (optionally benchmark quantization/ONNX).
3. Extend **DeiT-Small** (or hierarchical `Swin-Tiny` / `ConvNeXt-Tiny`) to `25–30` epochs with progressive adaptation, higher-resolution inputs (`384×384`) for fine grass venation, and two-stage **YOLO + Weed ViT** localization on the unused `Crop with Weeds/` and `UAV.zip` scenes.

---

## 19. IEEE Conference Paper Preparation Summary & Draft Abstract

### 19.1 Draft IEEE Abstract (~185 Words, 100% Evidence-Verified)
> Real-time automated weed species identification on low-power agricultural edge hardware is critical for precision spot-spraying under rural offline constraints, yet compact convolutional networks suffer severe accuracy degradation across cluttered foliage and morphologically similar tropical species. This work presents an empirical CNN-to-Vision-Transformer optimization study on the 16-class Indian MH-Weed16 benchmark (19,141 images; 13,392 train, 2,871 validation, 2,878 held-out test) targeting consumer 4 GB VRAM hardware (`NVIDIA RTX 3050 Laptop GPU`). Replacing a scratch `MobileNetV3-Small` baseline (`74.18%` test accuracy, `70.71%` Macro F1) with ImageNet-1K pretrained `DeiT-Tiny Patch16-224` (`5.53M` exact parameters) yields an immediate jump to `90.51%` accuracy (`88.46%` Macro F1). Subsequent Stage 9 domain optimization—combining warm-start differential learning rates, square-root inverse-frequency class weighting, geometric/erasing augmentations, and label smoothing—raises held-out accuracy to `94.13%` (`92.88%` Macro F1). Further Exponential Moving Average (`EMA`, decay `0.999`) low-learning-rate fine-tuning (Experiment 1) establishes our best verified model at **`94.54%` top-1 test accuracy** and **`93.97%` Macro F1** (`+20.36%` accuracy over CNN), lifting the rarest minority species (*Euphorbia hypericifolia*) to `93.67%` F1. We transparently document negative-result ablations on selective loss weighting with MixUp (`94.23%` test despite `94.64%` validation peak) and cold-start `DeiT-Small` (`21.67M` parameters, `93.85%` test), alongside a forensic SHA-256 audit identifying `58` (`2.02%`) cross-split train-test duplicates. Finally, TorchScript compilation and $14\times 14$ ViT Grad-CAM integration achieve `10.72 ms` BS=1 GPU inference (`93.3 FPS`, `29.23 MB` active VRAM) with zero numerical divergence inside an air-gapped Streamlit diagnostic platform.

### 19.2 Companion IEEE Deliverables Generated
All companion files reside inside `C:\Users\ASUS\Desktop\Weed_Pest_ViT\WEED_VIT_RESEARCH_DOCUMENTATION\`:
1. `WEED_VIT_RESEARCH_DOSSIER.md` (this comprehensive 20-section dossier)
2. `WEED_VIT_EXPERIMENT_COMPARISON.csv`
3. `WEED_VIT_TECH_STACK.csv`
4. `WEED_VIT_DATASET_SUMMARY.csv`
5. `WEED_VIT_EVIDENCE_INDEX.md`
6. `WEED_VIT_IEEE_PAPER_OUTLINE.md`
7. `WEED_VIT_FIGURE_INVENTORY.md`
8. `WEED_VIT_MISSING_INFORMATION.md`

---

## 20. Missing Information & Pre-Submission Verification Summary

Full item-by-item details reside in `WEED_VIT_RESEARCH_DOCUMENTATION/WEED_VIT_MISSING_INFORMATION.md`. Summary of critical items requiring transparency or pre-submission resolution:
- **`NOT FOUND`:** Host CPU SKU & physical RAM GB (`Get-CimInstance` Access Denied in sandbox); Baseline CNN validation curve/epoch history; formal MH-Weed16 author/DOI/license citation; multi-seed variance & McNemar $p$-values; exact training VRAM peak logs for Stage 3/9/Exp 1; TorchScript export & `app.py` integration for champion Exp 1; live Streamlit UI screenshots.
- **`CONFLICTING` (C1–C10):** `vit_implementation_plan.md:60` zero-leakage claim vs `126` actual cross-split SHA-256 duplicate pairs (`58` train-test); DeiT-Tiny parameter counts (`5,527,504` exact vs `5,532,496` UI vs `5,538,064` Stage 9 report vs `5,717,416` 1000-cls); DeiT-Small `21,671,824` (16-cls) vs `22,050,664` (1000-cls); Stage 9 `train_stage9_weed_vit.py` (no progressive unfreezing / no RandAugment) vs `stage9_weed_integration_report.md:12`; Stage 9 val accuracy (`94.29%` in `weed_stage9_results.json` vs `94.04%` in Exp 2/3 code constants); Baseline CNN `10` epochs in code vs `18` best epoch in `vit_vs_cnn_comparison.md:39` and `app.py` vs JSON macro metrics; BS=1 latency (`10.72 ms`) vs Stage 9 (`10.23 ms`) vs Stage 3 (`14.01 ms`) vs amortized batched latencies (`2.32–7.27 ms`).
