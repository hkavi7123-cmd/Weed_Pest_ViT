# Vision Transformer (ViT) Migration Implementation Plan
## Upgrade from MobileNetV3-Small to DeiT-Tiny Patch16-224

**Project:** `Weed_Pest_ViT` Edge AI System  
**Target Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (4.0 GB VRAM)  
**Date:** October 30, 2026  
**Status:** Audit Completed — Pending User Approval  

---

## 1. Executive Summary & Objective

The objective of this migration is to upgrade both the **Weed Classification** and **Pest Classification** pipelines from lightweight CNN backbones (`MobileNetV3-Small`) to genuine **Vision Transformer** architectures using **Data-efficient Image Transformers (`DeiT-Tiny Patch16-224`)** initialized with pretrained ImageNet-1K weights.

This plan details:
1. Complete codebase, dataset, and checkpoint audit.
2. Verified class counts, sample distributions, and label index mappings.
3. Hardware memory profiling on the 4GB RTX 3050 GPU.
4. Mathematical and architectural formulation of DeiT-Tiny.
5. GPU-friendly training configurations with FP16 AMP and class imbalance mitigations.
6. Transformer explainability (ViT Grad-CAM token reshaping) replacing CNN Grad-CAM.
7. TorchScript tracing verification for high-efficiency edge deployment.
8. Step-by-step training, evaluation, comparison, and Streamlit application integration plan.

---

## 2. Existing Architecture Analysis

### Current Model Implementations

| Task | Backbone | Pretrained Weights | Input Resolution | Parameter Count | Test Accuracy | Test Macro F1 | Checkpoint Path |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Weed Classification** | MobileNetV3-Small | None (Trained from Scratch) | $224 \times 224$ | 1.54 M | **74.18%** | **70.71%** | `checkpoints/weed/best_model.pth` |
| **Pest Baseline** | MobileNetV3-Small | None (Trained from Scratch) | $160 \times 160$ | 1.61 M | **49.98%** | **31.03%** | `checkpoints/pest/best_model.pth` |
| **Pest Experiment P-1** | MobileNetV3-Small | ImageNet-1K V1 | $224 \times 224$ | 1.61 M | **74.00%** | **63.24%** | `checkpoints/pest_p1/best_model.pth` |

### Existing Application Features (`app.py`)
* **Task Routing:** Independent classification pipelines for Weed and Pest.
* **Pest Model Selector:** Version toggle between Improved P-1 ($224\text{px}$, 74.00%) and Baseline ($160\text{px}$, 49.98%).
* **Inference Modes:** PyTorch Eager (`.pth`) vs Optimized TorchScript (`.pt`).
* **Live Inference Diagnostic:** Side-by-side latency benchmarking and top-5 probability distribution.
* **Explainable AI (Grad-CAM):** Visual salience heatmaps highlighting discriminative features.
* **Model Performance Dashboard:** Multi-metric breakdown (Accuracy, Precision, Recall, Macro/Weighted F1, confusion matrices, ROC curves, comparative delta analysis).
* **Prediction History & Export:** Real-time session logger with CSV and TXT report downloads.

### Identified Limitations of Existing CNN Architecture
1. **Locality Bias:** Standard CNN convolutions process fixed local receptive fields ($3 \times 3$, $5 \times 5$). In complex agricultural environments (e.g. dense foliage, partial occlusion, tiny insect morphology), MobileNetV3-Small struggles to capture long-range contextual relationships between distant weed leaves or pest appendages.
2. **Scratch Training Penalties on Weed Model:** The baseline weed model was trained from scratch without ImageNet transfer learning, plateauing at 74.18% accuracy.
3. **Severe Pest Class Imbalance:** 83 insect classes exhibit strong morphological overlap (e.g., Miridae vs Rice Bug nymphs) that require fine-grained global self-attention across image patches.

---

## 3. Dataset Audit & Verified Class Counts

> [!IMPORTANT]
> Class counts and label indices must **never be assumed** or re-indexed from directory listings. All ViT models must maintain strict 1:1 label alignment with baseline evaluation protocols.

### 3.1 Weed Dataset (`data/processed/weed`)
* **Target Classes:** Exactly **16 classes** (`0.Kena_(Commplina_benghalensio)` to `9.Digitaria_SP_(Digitaria Sanguinalis )`).
* **Split Integrity:** Verified zero leakage; identical class names across splits.
* **Split Counts:**
  * **Train Split:** 13,392 images (16 classes)
  * **Validation Split:** 2,871 images (16 classes)
  * **Test Split:** 2,878 images (16 classes)
  * **Total Weed Dataset:** 19,141 images
* **Label Mapping:** Inherited strictly from `checkpoints/weed/class_names.json` and `class_to_idx` in `checkpoints/weed/best_model.pth`.

### 3.2 Pest Dataset (`data/processed/pest`)
* **Benchmark Domain:** Exactly **83 classes** (`class_0` to `class_99`, non-contiguous original IDs mapped to numeric indices $0 \dots 82$).
* **Class Mapping Source:** Inherited directly from `checkpoints/pest/best_model.pth` / `checkpoints/pest_p1/best_model.pth`.
* **Split Counts for the 83 Classes:**
  * **Train Split:** 15,033 images across all 83 classes
  * **Validation Split:** 2,606 images across 80 classes (3 classes genuinely absent from validation split: `class_14`, `class_15`, `class_94`)
  * **Test Split:** 4,392 images across all 83 classes
  * **Total Pest Benchmark Images:** 22,031 images
* **Imbalance Analysis:** Highly skewed class distribution ranging from 11 samples (e.g. `class_15`) up to 450+ samples in common rice pests. Class-weighted CrossEntropyLoss is mandatory.

---

## 4. Hardware Limitations & Empirical Profiling

### Hardware Environment
* **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU
* **Total VRAM:** 4.0 GB (4,095.5 MB)
* **Compute Capabilities:** CUDA 12.6, Tensor Cores (FP16 AMP accelerated)
* **Host OS:** Windows
* **Virtual Environment:** Python 3.12.3 in `.venv`
* **Installed Libraries:**
  * `torch`: `2.14.1+cu126`
  * `torchvision`: `0.29.1+cu126`
  * `timm`: `1.0.30`
  * `transformers`: `5.21.0`

### Empirical VRAM Profiling (DeiT-Tiny Patch16-224)
Using mixed precision (`torch.amp.autocast('cuda')`) on the RTX 3050 GPU, memory consumption during a full forward-backward training step was measured:

| Batch Size | Peak VRAM Allocated | % of 4GB VRAM | Headroom Available | Status |
| :---: | :---: | :---: | :---: | :---: |
| **8** | **192.4 MB** | **4.7%** | 3,903.1 MB | Extremely Safe |
| **16** | **343.9 MB** | **8.4%** | 3,751.6 MB | Recommended Standard |
| **32** | **608.0 MB** | **14.8%** | 3,487.5 MB | High Throughput |

> [!NOTE]
> DeiT-Tiny has an embedding dimension of only 192 with 12 blocks ($5.7\text{M}$ parameters). Unlike large ViT models (e.g. ViT-Base with 86M params), DeiT-Tiny easily fits in 4GB VRAM with over 85% headroom.
> A batch size of **16** with FP16 AMP provides the ideal balance between gradient stability, stochastic regularization, and training throughput.

---

## 5. Proposed Vision Transformer Architecture

### DeiT-Tiny Patch16-224 Specification
* **Model Identifier:** `deit_tiny_patch16_224` (`timm.create_model('deit_tiny_patch16_224', pretrained=True, num_classes=num_classes)`)
* **Pretrained Source:** ImageNet-1K (`timm/deit_tiny_patch16_224.fb_in1k`)
* **Total Parameters:** ~5,717,416 (~5.72 M)
* **Input Resolution:** $224 \times 224 \times 3$
* **Patch Size:** $16 \times 16$ pixels $\implies$ Grid of $14 \times 14 = 196$ spatial patches
* **Sequence Length:** 1 `[CLS]` token + 196 patch tokens = 197 tokens
* **Hidden Dimension ($d_{\text{model}}$):** 192
* **Transformer Depth:** 12 Multi-Head Self-Attention (MHSA) blocks
* **Attention Heads:** 3 heads (Head dimension = 64)
* **MLP Expansion Ratio:** $4.0 \times$ (intermediate dimension = 768)
* **Normalization:** Pre-LayerNorm (`nn.LayerNorm(192)`)
* **Classification Head:** Linear layer: `head = nn.Linear(192, num_classes)`

```mermaid
flowchart LR
    img["Input Image (3, 224, 224)"] --> patch["Patch Partition & Linear Projection (16x16)"]
    patch --> tokens["196 Patch Tokens (196 x 192)"]
    cls["[CLS] Token (1 x 192)"] --> concat["Concatenate"]
    tokens --> concat
    pos["Learnable Positional Embeddings (197 x 192)"] --> add["Element-wise Add"]
    concat --> add
    add --> block0["Transformer Block 1 (MHSA + MLP)"]
    block0 --> blockN["... Transformer Block 12 (MHSA + MLP)"]
    blockN --> norm["LayerNorm (197 x 192)"]
    norm --> cls_out["Extract [CLS] Token (1 x 192)"]
    cls_out --> head["Linear Head (192 -> num_classes)"]
    head --> logits["Logits (num_classes)"]
```

---

## 6. GPU-Friendly Training Configurations

### 6.1 Weed ViT Configuration (`train_weed_vit.py`)
* **Dataset:** 16 classes, 13,392 train images, 2,871 val images, 2,878 test images.
* **Epochs:** Up to 30 epochs with Early Stopping (patience = 6 epochs on validation macro F1).
* **Batch Size:** 16 (train loader shuffle=True, pin_memory=True).
* **Mixed Precision:** PyTorch native `torch.amp.autocast('cuda')` with `GradScaler`.
* **Optimizer:** `AdamW` with decoupled weight decay:
  * Backbone layers: $\text{learning\_rate} = 1.0 \times 10^{-4}$
  * Classification head: $\text{learning\_rate} = 5.0 \times 10^{-4}$
  * Weight decay: $1.0 \times 10^{-2}$
* **LR Scheduler:** `CosineAnnealingLR` with 3-epoch linear warmup, decaying to $\eta_{\min} = 1.0 \times 10^{-6}$.
* **Data Augmentations:**
  * Train: `RandomResizedCrop(224, scale=(0.8, 1.0))`, `RandomHorizontalFlip(p=0.5)`, `RandomRotation(degrees=15)`, `ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1)`, `Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])`.
  * Val/Test: `Resize(256)`, `CenterCrop(224)`, `Normalize(...)`.
* **Loss Function:** `CrossEntropyLoss(label_smoothing=0.05)`.
* **Checkpoint Criterion:** Best validation Macro F1 score.

### 6.2 Pest ViT Configuration (`train_pest_vit.py`)
* **Dataset:** 83 classes, 15,033 train images, 2,606 val images, 4,392 test images.
* **Epochs:** Up to 35 epochs with Early Stopping (patience = 7 epochs on validation macro F1).
* **Batch Size:** 16.
* **Mixed Precision:** PyTorch native `torch.amp.autocast('cuda')` with `GradScaler`.
* **Class Imbalance Mitigation:**
  * Class weights computed strictly from the 15,033 training samples:
    $$w_c = \frac{N_{\text{total}}}{C \cdot N_c}$$
  * Square-root smoothing and clamping:
    $$\tilde{w}_c = \text{clamp}\left(\sqrt{w_c}, 0.5, 5.0\right)$$
  * Normalized to $\text{mean} = 1.0$.
* **Loss Function:** `nn.CrossEntropyLoss(weight=class_weights)`.
* **Optimizer:** `AdamW` ($\text{lr}_{\text{backbone}} = 1.0 \times 10^{-4}$, $\text{lr}_{\text{head}} = 5.0 \times 10^{-4}$, $\text{weight\_decay} = 1.0 \times 10^{-2}$).
* **LR Scheduler:** `CosineAnnealingLR` with 3-epoch warmup down to $\eta_{\min} = 1.0 \times 10^{-6}$.
* **Checkpoint Criterion:** Best validation Macro F1 score.

---

## 7. Transformer Explainability Strategy

> [!WARNING]
> Standard CNN Grad-CAM relies on 2D spatial feature activations $[B, C, H, W]$ from the final convolutional layer (`features[-1]`). In Vision Transformers, the representations are 1D token sequences $[B, N+1, D]$, where $N=196$ spatial patch tokens and 1 `[CLS]` token. Attempting to pass ViT feature tensors into CNN Grad-CAM triggers immediate shape and channel mismatch runtime errors.

### Solution: ViT Grad-CAM via Patch Token Spatial Reshaping
1. **Target Module:** Register forward and full-backward hooks on the normalization layer of the final transformer block:
   ```python
   target_layer = model.blocks[-1].norm1  # or model.norm
   ```
2. **Token Separation:** Extract activations $A \in \mathbb{R}^{B \times 197 \times 192}$ and gradients $G \in \mathbb{R}^{B \times 197 \times 192}$. Separate the `[CLS]` token from patch tokens:
   $$A_{\text{patch}} = A[:, 1:, :], \quad G_{\text{patch}} = G[:, 1:, :] \quad \in \mathbb{R}^{B \times 196 \times 192}$$
3. **Spatial Grid Reconstruction:** Since the 196 tokens correspond to a $14 \times 14$ grid of $16 \times 16$ image patches, permute and reshape to 2D feature maps:
   $$A_{\text{spatial}} = \text{reshape}(A_{\text{patch}}^{\top}, [B, 192, 14, 14])$$
   $$G_{\text{spatial}} = \text{reshape}(G_{\text{patch}}^{\top}, [B, 192, 14, 14])$$
4. **Channel Weighting & Activation:** Compute Global Average Pooling across spatial dimensions:
   $$\alpha_k = \frac{1}{14 \times 14} \sum_{i=1}^{14} \sum_{j=1}^{14} G_{\text{spatial}}[:, k, i, j]$$
   $$\text{CAM} = \text{ReLU}\left(\sum_{k=1}^{192} \alpha_k \cdot A_{\text{spatial}}[:, k, :, :]\right)$$
5. **Bilinear Upsampling:** Interpolate the $14 \times 14$ activation map to $(224, 224)$ matching the input image resolution.

*Empirically tested and verified in `scratch/test_vit_cam.py` with valid normalized output range $[0.0, 1.0]$.*

---

## 8. TorchScript Compatibility & Edge Deployment Strategy

### Verification Results (`scratch/test_deit_torchscript.py`)
DeiT-Tiny was tested with `torch.jit.trace(model, dummy_input)`:
* **Logit Agreement:** Exactly **$0.000000\text{e}+00$** maximum absolute logit error between Eager PyTorch and TorchScript.
* **Serialization:** Successfully saved to `.pt` and reloaded with zero degradation.
* **Latency Benefit:** Demonstrated CPU latency reduction from 31.60 ms (Eager) to 26.36 ms (TorchScript), with even greater speedups expected under CUDA FP16.
* **Target Optimized Checkpoints:**
  * Weed ViT: `checkpoints/optimized/weed_vit/weed_vit_traced.pt`
  * Pest ViT: `checkpoints/optimized/pest_vit/pest_vit_traced.pt`

---

## 9. Project Directory & File Modifications

### 9.1 Files to Create

```
Weed_Pest_ViT/
├── src/
│   ├── train_weed_vit.py                  # Training script for Weed DeiT-Tiny
│   ├── train_pest_vit.py                  # Training script for Pest DeiT-Tiny (with class weights)
│   └── vit_explainability.py              # Modular ViT Grad-CAM & Attention extraction engine
├── checkpoints/
│   ├── weed_vit/
│   │   └── best_model.pth                 # Trained Weed ViT checkpoint
│   ├── pest_vit/
│   │   └── best_model.pth                 # Trained Pest ViT checkpoint
│   └── optimized/
│       ├── weed_vit/
│       │   └── weed_vit_traced.pt         # Traced TorchScript Weed ViT
│       └── pest_vit/
│           └── pest_vit_traced.pt         # Traced TorchScript Pest ViT
├── reports/
│   └── vit_migration/
│       ├── vit_implementation_plan.md     # [THIS DOCUMENT]
│       ├── weed_vit_results.json          # Weed ViT full evaluation metrics
│       ├── weed_vit_classification_report.csv
│       ├── pest_vit_results.json          # Pest ViT full evaluation metrics
│       ├── pest_vit_classification_report.csv
│       └── vit_vs_cnn_comparison.md       # Final comprehensive ViT vs CNN report
├── evaluate_vit_models.py                 # Multi-metric evaluation script for ViT checkpoints
├── benchmark_vit_models.py                # Edge AI latency, memory, and speedup benchmark
└── test_vit_integration.py                # End-to-end integration test suite
```

### 9.2 Files to Preserve (Zero Overwrites)
* `checkpoints/weed/best_model.pth` (Baseline Weed MobileNetV3-Small)
* `checkpoints/pest/best_model.pth` (Baseline Pest MobileNetV3-Small)
* `checkpoints/pest_p1/best_model.pth` (Improved P-1 Pest MobileNetV3-Small)
* `checkpoints/optimized/weed/*` and `checkpoints/optimized/pest/*`
* `reports/weed/*`, `reports/pest/*`, `reports/accuracy_improvement/P-1/*`, `reports/edge_ai/*`
* `data/processed/weed/test/` and `data/processed/pest/test/`
* `app.py.bak`

### 9.3 Streamlit Application Modifications (`app.py`)
*(To be implemented only after training and verification complete)*
* Add architecture selector dropdowns:
  * Weed Task: `DeiT-Tiny Vision Transformer (Recommended)` vs `MobileNetV3-Small CNN (Baseline)`
  * Pest Task: `DeiT-Tiny Vision Transformer (Recommended)` vs `Improved P-1 MobileNetV3 CNN` vs `Baseline MobileNetV3 CNN`
* Dynamic loader supporting both CNN and ViT architecture instantiation.
* Explainability dispatcher routing to CNN Grad-CAM or ViT Grad-CAM based on active architecture.
* Performance Dashboard updated with ViT tabs and comparative delta analysis.
* History & Report generation embedding architecture metadata (`DeiT-Tiny` vs `MobileNetV3-Small`).

---

## 10. Estimated Training & Implementation Stages

```mermaid
flowchart TD
    stage1["Stage 1: Audit & Implementation Plan (Completed)"] --> stage2["Stage 2: User Approval Gate"]
    stage2 --> stage3["Stage 3: Weed ViT Training (DeiT-Tiny, 16 Classes)"]
    stage3 --> stage4["Stage 4: Pest ViT Training (DeiT-Tiny, 83 Classes + Class Weights)"]
    stage4 --> stage5["Stage 5: TorchScript Tracing & Edge Optimization"]
    stage5 --> stage6["Stage 6: Comprehensive Held-Out Test Evaluation & CNN Benchmarking"]
    stage6 --> stage7["Stage 7: Streamlit App Integration & ViT Grad-CAM Deployment"]
    stage7 --> stage8["Stage 8: Regression Testing & Final Verification"]
```

| Stage | Description | Estimated Wall Time | GPU Memory Required |
| :---: | :--- | :---: | :---: |
| **Stage 1** | Audit, VRAM profiling, architecture plan | Done | N/A |
| **Stage 2** | User review and approval gate | Current Step | N/A |
| **Stage 3** | Train Weed ViT (`train_weed_vit.py`, 30 epochs) | ~35 - 45 min | ~350 MB |
| **Stage 4** | Train Pest ViT (`train_pest_vit.py`, 35 epochs) | ~50 - 65 min | ~350 MB |
| **Stage 5** | Trace & optimize TorchScript ViT models | ~2 min | ~300 MB |
| **Stage 6** | Held-out test set evaluation & report generation | ~8 min | ~300 MB |
| **Stage 7** | Integrate ViT & ViT Grad-CAM into `app.py` | ~15 min | N/A |
| **Stage 8** | Run complete 6-suite test pipeline | ~5 min | ~500 MB |

---

## 11. Evaluation & Benchmarking Strategy

### 11.1 Held-Out Test Set Metrics
Evaluated on the exact held-out test splits (2,878 weed images, 4,392 pest images):
* Overall Accuracy
* Macro-Averaged Precision, Recall, and F1-Score
* Weighted Precision, Recall, and F1-Score
* Number of Zero-Recall Classes
* Normalized & Raw Confusion Matrices
* Per-Class Precision, Recall, and F1 CSV Reports

### 11.2 Comparative Targets Against CNN Baselines

| Model Pipeline | Current CNN Baseline | Target ViT Benchmark | Target Gain |
| :--- | :--- | :--- | :--- |
| **Weed Classification** | 74.18% Acc / 70.71% Macro F1 | **$\ge 82.0\%$ Acc / $\ge 80.0\%$ Macro F1** | Global attention + ImageNet pretraining |
| **Pest Classification** | 74.00% Acc / 63.24% Macro F1 (P-1) | **$\ge 78.0\%$ Acc / $\ge 68.0\%$ Macro F1** | Fine-grained patch attention on subtle insect features |

---

## 12. Next Immediate Action

Awaiting user approval of this implementation plan before initiating **Stage 3 (Weed ViT Training)** and **Stage 4 (Pest ViT Training)**.
