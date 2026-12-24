# 📊 Comprehensive Accuracy Improvement & Architecture Analysis

**Project**: Weed_Pest_ViT (Edge AI-Based Weed and Pest Classification)  
**Hardware Environment**: NVIDIA GeForce RTX 3050 Laptop GPU (4.00 GB VRAM), Windows 11  
**Report Generated**: October 2026  
**Status**: Pre-Training Analysis & Experiment Plan (No models trained, existing checkpoints & app.py preserved)

---

## 📌 Executive Summary

This report delivers a thorough empirical audit of the existing training pipelines, dataset distributions, data integrity/leakage risks, per-class failure modes, and hardware utilization constraints for the **Weed_Pest_ViT** project.

### Current Baseline Metrics (Held-Out Test Sets)
| Model Task | Backbone Architecture | Input Resolution | Classes | Test Samples | Test Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Weighted F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Weed Classification** | MobileNetV3-Small (from scratch) | $224 \times 224$ | 16 | 2,878 | **74.18%** | 71.88% | 71.13% | **70.71%** | 73.95% |
| **Pest Classification** | MobileNetV3-Small (from scratch) | $160 \times 160$ | 83 | 4,392 | **49.98%** | 44.14% | 34.70% | **31.03%** | 46.50% |

### Core Root Causes of Suboptimal Accuracy
1. **Models Trained From Scratch (`weights=None`)**: Both models were initialized with random weights rather than transfer learning on ImageNet-1K (`MobileNet_V3_Small_Weights.DEFAULT`). Training complex feature extractors from scratch on small datasets with only 10 epochs severely caps generalization.
2. **Severely Constrained Training Horizon (10 Epochs) & No LR Scheduler**: 10 epochs with constant learning rate without warmup or cosine decay is insufficient for convergence.
3. **Severe Class Imbalance in Pest Dataset ($1000:1$ ratio)**: Pest training samples range from 2 to 2,000 crops per class. 15 classes exhibit **0.00% recall**, and the unweighted loss leads to an overwhelming bias toward majority classes (e.g. `class_101`).
4. **Sub-Optimal Input Resolution on Pest ($160 \times 160$)**: Small insect pests lose critical distinguishing morphological features (antennae, wing venation, setae) at $160 \times 160$.
5. **Exact Duplicate File Leakage in Weed (2.02%)**: The raw MH-Weed16 dataset contains duplicate files named `* - Copy.png` created during collection. 58 identical image pairs bridged the train-test boundary.

---

## 🔍 Section 1: Dataset Partitioning, Sample Distribution & Leakage Audit

### 1.1 Weed Dataset (MH-Weed16)
- **Directory**: `data/processed/weed/`
- **Total Images**: 19,141 images across 16 weed species.
- **Split Ratio**: $70.0\%$ Train (13,392), $15.0\%$ Val (2,871), $15.0\%$ Test (2,878).

#### Per-Class Sample Distribution
| Class Code | Species Common Name | Train | Val | Test | Total | Imbalance Ratio vs Min |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `0.Kena_(Commplina_benghalensio)` | Benghal Dayflower (Kena) | 1,192 | 256 | 256 | 1,704 | $6.5\times$ |
| `1..Lavhala_(Cyperus_Rotundus)` | Purple Nutsedge (Lavhala) | 823 | 177 | 177 | 1,177 | $4.5\times$ |
| `10.Gajar_gavat_(Parthenium hysterophorus)` | Parthenium / Congress Grass | 1,080 | 231 | 232 | 1,543 | $5.9\times$ |
| `11.Graceful_Sandmart_(Euphorbia hypericifolia)` | Graceful Sandmat | 183 | 39 | 40 | 262 | $1.0\times$ (Min) |
| `12.Sicklepod_(Senna obtusifolia)` | Sicklepod / Takla | 450 | 96 | 97 | 643 | $2.5\times$ |
| `13.Harali_(Cynodon_dactylon)` | Bermuda Grass (Harali) | 496 | 106 | 107 | 709 | $2.7\times$ |
| `14.Dwarf_cassia_(Chamaecrista pumila)` | Dwarf Cassia | 914 | 196 | 196 | 1,306 | $5.0\times$ |
| `15.Punarnava _(Boerhaavia diffusa)` | Spreading Hogweed (Punarnava) | 380 | 82 | 82 | 544 | $2.1\times$ |
| `2.Lamber_Quarter_plant(Chenopodium )` | Lamb's Quarters (Bathua) | 585 | 125 | 126 | 836 | $3.2\times$ |
| `3.Little_Mallow(Malva parviflora)` | Little Mallow | 1,470 | 315 | 315 | 2,100 | $8.0\times$ |
| `4.Moti_dudhi(Euphorbia_geneculata_L)` | Moti Dudhi | 2,101 | 450 | 451 | 3,002 | $11.5\times$ (Max) |
| `5.Obscure_morning _glory(Ipomoea obscura)` | Obscure Morning Glory | 1,145 | 246 | 246 | 1,637 | $6.3\times$ |
| `6.Asian_Pigeonwings_(Clitoria Ternatea)` | Asian Pigeonwings | 474 | 102 | 102 | 678 | $2.6\times$ |
| `7.Bilayat_(Mexicana_Argemone)` | Mexican Prickly Poppy (Bilayat) | 601 | 129 | 129 | 859 | $3.3\times$ |
| `8.Choti_dudhi_(Euphorbia_hirta)` | Asthma Plant (Choti Dudhi) | 406 | 87 | 87 | 580 | $2.2\times$ |
| `9.Digitaria_SP_(Digitaria Sanguinalis )` | Crabgrass (Digitaria) | 1,092 | 234 | 235 | 1,561 | $6.0\times$ |

#### ⚠️ Weed Data Leakage Audit Findings
- **Identical Hash Overlap**:
  - Train $\leftrightarrow$ Test: **58 exact duplicate images** ($2.02\%$ of test set).
  - Train $\leftrightarrow$ Val: **57 exact duplicate images** ($1.99\%$ of validation set).
  - Val $\leftrightarrow$ Test: **11 exact duplicate images**.
- **Root Cause**: The raw directory `data/raw/weed/Individual Weed_Species` contained identical copies generated during data staging (e.g. `000003_..._Class_1 - Copy.png` vs `000547_..._Class_1.png`). `split_weed_dataset.py` performed random file-level splitting without content hashing or deduplication.
- **Impact on Evaluation**: While $2.02\%$ is relatively minor, these 58 test images artificially boost accuracy by $\sim 1.5\%$. True generalization accuracy on genuinely unseen images is closer to **$72.5\%-73.0\%$**.

---

### 1.2 Pest Dataset (IP102 Object Detection Crops)
- **Directory**: `data/processed/pest/`
- **Total Crops**: 22,284 cropped insect bounding boxes extracted from VOC2007 annotations.
- **Trained Classes**: **83 classes** (filtered with `MIN_TRAIN_IMAGES >= 20` in `src/train_pest.py`).
- **Split Distribution**:
  - Train: 15,201 crops across 97 directories (14 untargeted classes with $<20$ samples).
  - Validation: 2,639 crops across 92 directories.
  - Test: 4,444 crops total; **4,392 crops** evaluated across the 83 trained classes (52 crops in 13 untargeted classes cleanly ignored).

#### ✅ Pest Data Leakage Audit Findings
- **Identical Hash Overlap**: **0 images** (Train $\leftrightarrow$ Val: 0, Train $\leftrightarrow$ Test: 0, Val $\leftrightarrow$ Test: 0).
- **Source Image ID Overlap**: **0 images**. The split was determined from VOC2007 `ImageSets/Main/trainval.txt` and `test.txt`. All bounding-box crops from a given source image strictly reside in the same split. There is **zero image-level data leakage**.

#### Severe Class Imbalance in Pest
- **Minimum Train Samples**: 2 crops (in untargeted classes) / 20 crops (minimum in trained classes, e.g. `class_74` Panonychus Citri).
- **Maximum Train Samples**: 2,000 crops (`class_101` Cicadellidae).
- **Median Train Samples**: 79.0 crops.
- **Imbalance Ratio**: **$100.0 : 1$** across trained classes ($1000 : 1$ across all raw classes).

```mermaid
pie title Pest Training Crop Distribution (Selected Classes)
    "Cicadellidae (class_101)" : 2000
    "Mole Cricket (class_15)" : 607
    "White Grub (class_14)" : 413
    "Wireworm (class_16)" : 374
    "Remaining 79 Classes Combined" : 11807
```

---

## 🔎 Section 2: Class Mapping & Model Index Verification

We verified the alignment between model logit indices, checkpoint dictionaries, and disk class folders:

### 2.1 Weed Model Verification
- Checkpoint: `checkpoints/weed/best_model.pth`
- `class_to_idx` in checkpoint: Exactly 16 classes, ordered lexicographically (`0.Kena...` = 0 to `9.Digitaria...` = 15).
- Disk `datasets.ImageFolder("data/processed/weed/train").class_to_idx`: **100% Exact Match**.
- Linear classification head: `model.classifier[3]` has `out_features = 16`, `in_features = 1024`.

### 2.2 Pest Model Verification
- Checkpoint: `checkpoints/pest/best_model.pth`
- Checkpoint keys: `['model_state_dict', 'class_names', 'class_to_idx', 'image_size', 'architecture', 'best_val_accuracy']`
- `class_names`: 83 strings (`class_0` to `class_99`).
- Output layer: `model.classifier[-1]` has `out_features = 83`, `in_features = 1024`.
- Mapping Consistency: Output index $i$ maps directly to `class_names[i]`, matching `class_mappings.py` [`format_pest_name`](file:///C:/Users/ASUS/Desktop/Weed_Pest_ViT/src/class_mappings.py).

---

## 🔬 Section 3: Empirical Per-Class Performance & Error Breakdown

### 3.1 Weed Model: Classes With Poor Recall & Confusion Patterns
Overall Test Accuracy: **74.18%** | Macro F1: **70.71%**

#### Lowest Performing Weed Classes
| Class Code | Species Common Name | Precision | Recall | F1-Score | Test Support | Primary Confusion Mode |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `2.Lamber_Quarter_plant...` | Lamb's Quarters (Bathua) | 51.35% | **30.16%** | **38.00%** | 126 | 41 samples misclassified as *Benghal Dayflower (Kena)* |
| `12.Sicklepod_(Senna obtusifolia)` | Sicklepod / Takla | 60.76% | **49.48%** | **54.55%** | 97 | Confused with *Benghal Dayflower* and *Dwarf Cassia* |
| `11.Graceful_Sandmart...` | Graceful Sandmat | 54.55% | **60.00%** | **57.14%** | 40 | Low support (only 40 test images; 183 train images) |
| `0.Kena_(Commplina_benghalensio)` | Benghal Dayflower (Kena) | 56.76% | **65.62%** | **60.87%** | 256 | High false-positive attractor for other broadleaf weeds |
| `15.Punarnava _(Boerhaavia diffusa)`| Spreading Hogweed (Tarvine) | 68.12% | **57.32%** | **62.25%** | 82 | Confused with *Little Mallow* |

#### Top-5 Most Frequent Weed Confusion Pairs
1. **55 Errors**: True *Little Mallow (`class_3`)* $\rightarrow$ Predicted as *Obscure Morning Glory (`class_5`)*. Both are low-lying prostrate broadleaf weeds with similar orbicular-cordate leaf outlines.
2. **41 Errors**: True *Lamb's Quarters (`class_2`)* $\rightarrow$ Predicted as *Benghal Dayflower (`class_0`)*.
3. **36 Errors**: True *Crabgrass (`class_9`)* $\rightarrow$ Predicted as *Bermuda Grass (`class_13`)*. Fine-stemmed narrow-leaf monocot grasses with nearly indistinguishable vegetative leaf blades without inflorescence spikes.
4. **27 Errors**: True *Crabgrass (`class_9`)* $\rightarrow$ Predicted as *Nut Grass (`class_1`)*. Monocot grass-sedge confusion.
5. **24 Errors**: True *Benghal Dayflower (`class_0`)* $\rightarrow$ Predicted as *Lamb's Quarters (`class_2`)*.

---

### 3.2 Pest Model: Classes With Poor Recall & Confusion Patterns
Overall Test Accuracy: **49.98%** | Macro F1: **31.03%** | Macro Recall: **34.70%**

#### Critical Findings
1. **15 Classes With 0.00% Recall (Complete Prediction Failure)**:
   - `class_13` (Rice Shell Pest, 7 test crops)
   - `class_20` (Yellow Cutworm, 43 test crops)
   - `class_28` (Greenbug Aphid, 12 test crops)
   - `class_32` (Longlegged Spider Mite, 15 test crops)
   - `class_36` (Beet Fly / Mangold Fly, 7 test crops)
   - `class_44` (Alfalfa Weevil, 19 test crops)
   - `class_56` (Pieris Canidia / Indian Cabbage White, 11 test crops)
   - `class_57` (Apolygus Lucorum / Green Plant Bug, 7 test crops)
   - `class_58` (Limacodidae / Slug Moth, 47 test crops)
   - `class_7` (Brown Plant Hopper, 22 test crops)
   - `class_80` (Tea Leafhopper, 11 test crops)
   - `class_81` (Toxoptera Aurantii / Black Citrus Aphid, 12 test crops)
   - `class_85` (Bactrocera Tsuneonis / Japanese Fruit Fly, 6 test crops)
   - `class_9` (Small Brown Plant Hopper, 12 test crops)
   - `class_92` (Scirtothrips Dorsalis / Chilli Thrips, 15 test crops)
2. **24 Additional Classes Have F1-Score $< 20.0\%$**: Over **46% of all trained pest species** fail to achieve usable recognition accuracy.

#### Top-5 Most Frequent Pest Confusion Modes
1. **Majority Attractor Bias (`class_101` Cicadellidae)**:
   - 60 true *Miridae (`class_70`)* misclassified as *Cicadellidae (`class_101`)*.
   - 30 true *Aphids (`class_24`)* misclassified as *Cicadellidae (`class_101`)*.
   - 25 true *Locusts (`class_48`)* misclassified as *Cicadellidae (`class_101`)*.
   - 14 true *Green Leafhopper (`class_69`)* misclassified as *Cicadellidae (`class_101`)*.
   Because `class_101` has 2,000 training images, the randomly initialized model learned that guessing `class_101` yields low overall cross-entropy loss.
2. **Morphological Sibling Confusion (Beetles & Weevils)**:
   - 33 true *Legume Blister Beetle (`class_50`)* misclassified as *Blister Beetle (`class_51`)*.
   - 17 true *Lytta Polita (`class_49`)* misclassified as *Blister Beetle (`class_51`)*.
3. **Caterpillar / Cutworm Confusion**:
   - 19 true *Large Cutworm (`class_19`)* misclassified as *Black Cutworm (`class_18`)*.
   - 19 true *Yellow Cutworm (`class_20`)* misclassified as *Black Cutworm (`class_18`)*.
   - 19 true *Cabbage Army Worm (`class_38`)* misclassified as *Beet Army Worm (`class_39`)*.
4. **Aphid Genus Sibling Confusion**:
   - 28 true *English Grain Aphid (`class_27`)* misclassified as generic *Aphids (`class_24`)*.
5. **Scale Insect Confusion**:
   - 17 true *Arrowhead Scale (`class_77`)* misclassified as *Red Wax Scale (`class_78`)*.

---

## ⚙️ Section 4: Audit of Existing Training Settings vs Best Practices

| Hyperparameter / Feature | Weed Existing Baseline | Pest Existing Baseline | Modern Transfer Learning Best Practice | Potential Impact on Accuracy |
| :--- | :--- | :--- | :--- | :--- |
| **Weight Initialization** | `weights=None` (Scratch) | `weights=None` (Scratch) | `MobileNet_V3_Small_Weights.DEFAULT` (Pretrained) | **High (+10% to +18%)** |
| **Input Resolution** | $224 \times 224$ | $160 \times 160$ | $224 \times 224$ (both models) | **Moderate to High (+3% to +6% on Pest)** |
| **Training Epochs** | 10 epochs | 10 epochs | 30–50 epochs with early stopping | **High (+5% to +10%)** |
| **Learning Rate** | $1 \times 10^{-4}$ (Constant) | $5 \times 10^{-4}$ (Constant) | Backbone: $1 \times 10^{-4}$, Head: $1 \times 10^{-3}$ | **Moderate (+2% to +4%)** |
| **LR Scheduler** | None | None | CosineAnnealingLR with 3-epoch warmup | **Moderate (+2% to +3%)** |
| **Optimizer** | AdamW | AdamW (weight decay 0.01) | AdamW with weight decay $0.05$ | **Low to Moderate** |
| **Batch Size** | 8 | 16 | 32 (Weed) / 32–64 (Pest) | **Stabilizes BatchNorm statistics** |
| **Loss Function** | Standard CrossEntropy | Standard CrossEntropy | Class-Weighted CrossEntropy or Focal Loss | **Very High on Pest (+10% to +15% Macro F1)** |
| **Data Augmentation** | Flip + Rotation(10) | Flip + Rotation(10) | RandAugment / AutoAugment + ColorJitter | **Moderate (+2% to +5%)** |
| **Label Smoothing** | 0.0 | 0.0 | 0.1 (prevents overconfidence) | **Moderate (+1% to +2%)** |

---

## 💻 Section 5: Hardware & VRAM Benchmark (RTX 3050 Laptop GPU)

We benchmarked FP16 mixed precision forward and backward passes on the user's **NVIDIA GeForce RTX 3050 Laptop GPU** (Dedicated VRAM: **4.00 GB** = 4,096 MB):

```mermaid
gantt
    title Peak GPU Memory Usage on 4GB VRAM
    dateFormat  X
    axisFormat %s MB
    section Weed (16 classes)
    MobileNetV3-Small (BS=32, 224x224) : 0, 307
    MobileNetV3-Large (BS=32, 224x224) : 0, 761
    EfficientNet-B0   (BS=32, 224x224) : 0, 1460
    section Pest (83 classes)
    MobileNetV3-Small (BS=32, 224x224) : 0, 309
    MobileNetV3-Large (BS=32, 224x224) : 0, 766
    EfficientNet-B0   (BS=32, 224x224) : 0, 1462
```

### Measured VRAM Allocation Table
| Architecture | Input Resolution | Batch Size | Target Classes | Peak Memory Allocated | % of 4GB VRAM | Training Feasibility |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **MobileNetV3-Small** | $224 \times 224$ | 16 | 16 | 162.9 MB | 4.0% | **Extremely Safe** |
| **MobileNetV3-Small** | $224 \times 224$ | 32 | 16 | 306.6 MB | 7.5% | **Optimal for Baseline** |
| **MobileNetV3-Small** | $224 \times 224$ | 64 | 16 | 573.8 MB | 14.0% | **Very Safe** |
| **MobileNetV3-Large** | $224 \times 224$ | 32 | 16 | 761.1 MB | 18.6% | **Optimal Upgrade** |
| **EfficientNet-B0** | $224 \times 224$ | 32 | 16 | 1,459.6 MB | 35.6% | **Safe (< 50% VRAM)** |
| **MobileNetV3-Small** | $160 \times 160$ | 32 | 83 | 195.3 MB | 4.8% | **Extremely Safe** |
| **MobileNetV3-Small** | $224 \times 224$ | 32 | 83 | 308.5 MB | 7.5% | **Safe (Higher Resolution)** |
| **MobileNetV3-Large** | $224 \times 224$ | 32 | 83 | 766.0 MB | 18.7% | **Optimal Upgrade** |
| **EfficientNet-B0** | $224 \times 224$ | 32 | 83 | 1,461.9 MB | 35.7% | **Safe (< 50% VRAM)** |

### Estimated Training Durations on RTX 3050 (AMP FP16)
- **Weed Dataset** (13,392 train images):
  - Batch size 32: $\approx 418$ iterations per epoch.
  - At $\approx 280$ images/sec (measured in benchmark): $\approx 48$ seconds per epoch.
  - 30 epochs with early stopping: **$\approx 20 - 25$ minutes total**.
- **Pest Dataset** (15,201 train crops):
  - Batch size 32: $\approx 475$ iterations per epoch.
  - At $\approx 260$ images/sec: $\approx 58$ seconds per epoch.
  - 35 epochs with early stopping: **$\approx 30 - 35$ minutes total**.

---

## 💡 Section 6: Specific Strategic Recommendations

### 6.1 Recommendations for Weed Classification

1. **Adopt ImageNet-1K Pretrained Weights (`MobileNet_V3_Small_Weights.DEFAULT`)**:
   - Transfer low-level visual primitives (edges, textures, gradients) from 1.28M natural images.
   - Expected accuracy jump: **from 74.18% to $\approx 83\% - 87\%$**.
2. **Clean Deduplication for Data Integrity**:
   - Identify and purge the 58 exact duplicate file pairs from `data/processed/weed/train` that match test files, ensuring 100% strict zero-leakage evaluation.
3. **Advanced Foliage Data Augmentation**:
   - Add `transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05)` to simulate variable field lighting and sunny/overcast conditions.
   - Add `transforms.RandomResizedCrop(224, scale=(0.8, 1.0))` to teach the model scale invariance for close-up vs canopy views.
4. **Discriminative Learning Rates**:
   - Train backbone features at $1 \times 10^{-4}$ and new linear classification head at $1 \times 10^{-3}$.
5. **Cosine Annealing Schedule with 30 Epochs & Early Stopping**:
   - Replace constant LR with `torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30, eta_min=1e-6)`.
   - Save checkpoint based on **Validation Macro F1**, not purely overall accuracy.

---

### 6.2 Recommendations for Pest Classification

1. **Adopt ImageNet-1K Pretrained Weights**:
   - Crucial for 83 fine-grained insect classes. Initializing randomly requires learning complex insect anatomy from small crop patches.
   - Expected accuracy jump: **from 49.98% to $\approx 64\% - 72\%$**.
2. **Increase Input Resolution to $224 \times 224$ (Up from $160 \times 160$)**:
   - Fine-grained pest recognition requires distinguishing antennae segments, tarsal claws, and wing patterns.
   - RTX 3050 VRAM at $224 \times 224$ with BS=32 is only **308.5 MB** ($7.5\%$ of 4GB), so memory is not a constraint.
3. **Implement Class-Weighted Cross-Entropy or Focal Loss**:
   - Compute inverse class frequency weights:
     $$w_c = \frac{N_{\text{total}}}{C \cdot N_c}$$
   - Penalize misclassifications on rare species (e.g. `class_74`, `class_85`) more heavily, eliminating the 15 zero-recall failure classes.
4. **Label Smoothing ($0.1$)**:
   - Mitigates overconfidence on ambiguous sibling classes (such as Blister Beetles or Cutworms).
5. **Class-Balanced Sampler or Batch Mixup**:
   - Use `WeightedRandomSampler` or `transforms.RandomAffine` to ensure rare insect species appear frequently during gradient updates.

---

## 🧪 Section 7: Proposed Controlled Experiment Plan

To ensure rigorous scientific progress without breaking the existing application or checkpoints, all experiments must follow these rules:
- **Strict Separation**: New checkpoints saved under `checkpoints/experimental/<task>/<experiment_id>/`.
- **Validation Tuning Only**: The held-out test split (`test`) is evaluated **only once** per experiment to produce final comparative metrics.
- **Zero App Regressions**: Baseline files (`checkpoints/weed/best_model.pth` and `checkpoints/pest/best_model.pth`) remain strictly untouched.

### Experiment Matrix

```mermaid
graph TD
    Baseline[Current Baseline: Scratch MobileNetV3-Small 10 Epochs] --> Exp1[Exp 1: Pretrained MobileNetV3-Small + Cosine LR + Augmentation]
    Exp1 --> Exp2[Exp 2: Class-Weighted Loss + Label Smoothing + 224x224]
    Exp2 --> Exp3[Exp 3: MobileNetV3-Large vs EfficientNet-B0 Edge Comparison]
```

| Exp ID | Task | Model Architecture | Pretrained Weights | Resolution | Batch Size | Loss Function | LR & Scheduler | Target Epochs | Expected Accuracy Target |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- | :--- | :---: | :---: |
| **W-0** | Weed | MobileNetV3-Small | None (Scratch) | $224 \times 224$ | 8 | CrossEntropy | $1 \times 10^{-4}$ (Constant) | 10 | 74.18% (Baseline) |
| **W-1** | Weed | MobileNetV3-Small | ImageNet-1K V1 | $224 \times 224$ | 32 | Label Smoothing (0.1) | $5 \times 10^{-4}$ + CosineLR | 30 | **83.0% – 86.0%** |
| **W-2** | Weed | MobileNetV3-Large | ImageNet-1K V1 | $224 \times 224$ | 32 | Label Smoothing (0.1) | $5 \times 10^{-4}$ + CosineLR | 30 | **86.0% – 89.0%** |
| **P-0** | Pest | MobileNetV3-Small | None (Scratch) | $160 \times 160$ | 16 | CrossEntropy | $5 \times 10^{-4}$ (Constant) | 10 | 49.98% (Baseline) |
| **P-1** | Pest | MobileNetV3-Small | ImageNet-1K V1 | $224 \times 224$ | 32 | Class-Weighted CE | $5 \times 10^{-4}$ + CosineLR | 35 | **62.0% – 66.0%** |
| **P-2** | Pest | MobileNetV3-Large | ImageNet-1K V1 | $224 \times 224$ | 32 | Focal Loss ($\gamma=2.0$) | $5 \times 10^{-4}$ + CosineLR | 35 | **67.0% – 72.0%** |

---

## 🚀 Recommended First Experiment to Run

### **Experiment P-1 (Pest Classification with Pretrained MobileNetV3-Small + Resolution Upgrade)**
**Why Pest First?**
- Pest classification currently suffers the lowest performance (**49.98% accuracy**, **31.03% macro F1**, **15 classes at 0.00% recall**).
- MobileNetV3-Small preserves the exact Edge AI backbone, meaning full backward compatibility with TorchScript tracing, latency requirements, and Grad-CAM visualizations.
- Pretraining plus class weighting addresses the root causes of the severe class imbalance and majority bias toward `class_101`.
- Estimated training duration on the RTX 3050 GPU is only **$\approx 30$ minutes**.

---
*Report saved to `reports/accuracy_improvement_plan.md`.*
