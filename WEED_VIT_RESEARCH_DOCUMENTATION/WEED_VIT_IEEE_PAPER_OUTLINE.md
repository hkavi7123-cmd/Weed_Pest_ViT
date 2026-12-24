# IEEE Conference Paper Outline: Weed ViT

**Target Venue:** IEEE International Conference (e.g., IEEE ICIP / IEEE INDICON / IEEE Agro-Geoinformatics / IEEE CVPR Workshop — precision agriculture & edge AI track)
**Working Title:** *Edge-Deployable Progressive Vision Transformers for Indian Multi-Species Weed Identification: An Empirical Study from MobileNetV3 to EMA-Regularized DeiT on Consumer 4 GB GPUs*
*(Note: Keep title strictly within verified scope — 94.54% verified held-out accuracy; do NOT claim >= 95%.)*

---

## Paper Structure & Page Budget (Recommended 6-Page IEEE Double-Column Format)

### Title, Authors, & Abstract (~180 words)
- **Hook:** Precision herbicide spraying requires sub-15 ms on-device weed classification across morphologically similar tropical species under rural zero-connectivity constraints.
- **Problem:** Lightweight CNNs trained from scratch fail on cluttered backgrounds and fine leaf venation (MobileNetV3-Small: `74.18%` test accuracy), while standard heavyweight ViTs exceed 4 GB edge GPU VRAM limits.
- **Method:** Progressive transfer learning from `MobileNetV3-Small` to `DeiT-Tiny Patch16-224` (`5.53M` parameters), followed by Stage 9 warm-start domain fine-tuning (`8e-5`/`4e-4` differential LR, $\sqrt{N_{\text{total}}/(N_c K)}$ class weighting, geometric/color augmentations + `RandomErasing`, FP16 AMP) and Experiment 1 Exponential Moving Average fine-tuning (`decay=0.999`).
- **Results:** On MH-Weed16 (`19,141` images, `16` classes; `2,878` held-out test images), accuracy progresses from `74.18%` (CNN) $\to$ `90.51%` (Stage 3 DeiT-Tiny) $\to$ `94.13%` (Stage 9) $\to$ **`94.54%`** (Exp 1 EMA; **`93.97%` Macro F1**), while TorchScript deployment achieves `10.72 ms` BS=1 GPU latency (`93.3 FPS`, `<30 MB` active VRAM) in an air-gapped Streamlit diagnostic application (`122.96 MB` total multi-model local footprint / `21.45 MB` traced Weed ViT).
- **Ablations & Integrity:** Negative results from Selective Loss + Mild MixUp (`94.23%` test) and cold-start DeiT-Small (`93.85%` test) are analyzed alongside a transparent SHA-256 audit revealing `58` (`2.02%`) cross-split exact duplicate train-test images.

---

### I. Introduction (~0.8 pages)
1. **Agronomic Context:** Economic crop yield loss from invasive Indian agricultural weeds (*Parthenium hysterophorus*, *Commelina benghalensis*, *Cyperus rotundus*, *Euphorbia geniculata*, *Digitaria sanguinalis*) and environmental hazards of broadcast herbicide spraying.
2. **Research Gap:** CNN locality bias vs. global self-attention; lack of resource-constrained ViT optimization studies targeting 4 GB consumer GPUs (NVIDIA RTX 3050 Laptop GPU) and zero-bandwidth field execution.
3. **Contributions (Strictly Verified):**
   - Controlled CNN-to-ViT empirical migration (`74.18%` $\to$ `90.51%`, `+16.33%` accuracy, `+17.75%` Macro F1).
   - Progressive optimization & EMA weight-averaging pipeline reaching **`94.54%`** test accuracy and **`93.97%`** Macro F1 under FP16 AMP (`< 670 MB` peak VRAM).
   - Negative-result architectural & regularization ablations: Selective Confusion Weighting + MixUp (`exp2_selective`, val peak `94.64%` vs test `94.23%`) and DeiT-Small capacity vs optimization-horizon trade-off (`exp3_deit_small`, `93.85%` test).
   - Forensic SHA-256/dHash leakage audit uncovering `126` cross-split duplicate pairs (`58` train-test) in MH-Weed16 file splits, alongside zero-divergence (`0.0` MAE) TorchScript deployment, $14\times 14$ ViT Grad-CAM explainability, and an air-gapped Streamlit diagnostic platform (`0 kbps` verified via socket interception).

---

### II. Related Work (~0.6 pages)
- Lightweight CNNs in weed detection (MobileNetV3 [Howard et al.], EfficientNet) — verify exact external citations before submission.
- Vision Transformers & Data-Efficient Image Transformers (ViT [Dosovitskiy et al., ICLR 2021], DeiT [Touvron et al., ICML 2021]).
- Class-imbalance & regularization techniques (MixUp [Zhang et al.], RandAugment [Cubuk et al.], EMA / Polyak averaging, Label Smoothing [Szegedy et al.]).
- Explainable AI for Transformers ($14\times 14$ patch Grad-CAM vs $7\times 7$ CNN CAM) & edge TorchScript deployment.

---

### III. Dataset & Forensic Integrity Audit (~0.7 pages)
- **MH-Weed16 Benchmark (`19,141` images, `16` classes):** Detail Train (`13,392`, `69.96%`), Val (`2,871`, `15.00%`), Test (`2,878`, `15.04%`), resolutions (`18,189` at `224×224`, `952` at `512×512`), `11.48:1` class imbalance (`183` min in `11.Graceful_Sandmart` to `2,101` max in `4.Moti_dudhi`).
- **Include Table I:** Complete 16-class distribution (compact two-column table from `WEED_VIT_DATASET_SUMMARY.csv`).
- **Include Fig. 2:** Class distribution & imbalance chart.
- **Forensic Audit Finding:** `328` `* - Copy.png` files in `Individual Weed_Species` produced `126` exact SHA-256 cross-split pairs (`58` train$\leftrightarrow$test = `2.02%`, `57` train$\leftrightarrow$val = `1.99%`, `11` val$\leftrightarrow$test) and `59` dHash near-duplicates during file-level `train_test_split(..., random_state=42)`. State impact honestly (`~1.5%` estimated upward bias per `reports/accuracy_improvement_plan.md:62`).

---

### IV. Methodology: Progressive ViT Optimization & Edge Pipeline (~1.3 pages)
- **Include Fig. 1:** System architecture & training/deployment diagram.
- **Architecture Formulation:** Patchify ($224 \times 224 \to 196$ patches of $16\times 16$), linear projection + `[CLS]` token + learnable positional embeddings ($197 \times D$), 12 Pre-LN Transformer blocks (MHSA + FFN MLP $\times 4$), DeiT-Tiny ($D=192, H=3$, **`5,527,504`** exact 16-class params) vs DeiT-Small ($D=384, H=6$, **`21,671,824`** params).
- **Stage-by-Stage Optimization Progression:**
  1. *Stage 3:* Direct ImageNet-1K transfer (`1e-4`/`5e-4`, BS=16, Resize+Flip+Rot15+ColorJitter, LS=0.05).
  2. *Stage 9:* Warm-start domain fine-tuning from Stage 3 (all blocks trainable with `8e-5`/`4e-4` differential LR), normalized inverse-sqrt class weights, `RandomResizedCrop(0.8, 1.0)`, Flips, Rot(20), ColorJitter, `RandomErasing(0.2)`, LS=0.10, BS=32 AMP.
  3. *Exp 1 (EMA):* Warm-start low-LR polish (`1.8e-5`/`9e-5`), tightened `RandomResizedCrop(0.88, 1.0)`, shadow `ModelEMA(decay=0.999)` selected on Validation Macro F1 (Ep 6).
  4. *Exp 2 (Ablation):* Exp 1 + Selective Confusion Weighting (`1.20x`–`1.40x` multipliers on 6 difficult classes) + Mild MixUp ($\alpha=0.20, p=0.35$).
  5. *Exp 3 (Scaling Ablation):* Cold-start DeiT-Small (`2.0e-5`/`1.2e-4`), BS=8 with 2x gradient accumulation, 10 epochs.
- **Edge Deployment & Explainability:** `torch.jit.trace` compilation (`0.0` MAE) & ViT Grad-CAM hooking `blocks[-1].norm1` (excluding `[CLS]`, reshaping $196 \to 14\times 14$).

---

### V. Experimental Setup & Results (~1.6 pages)
- **Hardware & Environment:** RTX 3050 Laptop GPU (4,096 MiB VRAM, Driver 566.07, CUDA 12.6), Python 3.12.10, PyTorch 2.14.1+cu126, `timm` 1.0.30. Strict validation-only selection protocol.
- **Include Table II:** 6-Way Weed Experimental Comparison (`WEED_VIT_EXPERIMENT_COMPARISON.csv`, separating Validation vs One-Time Held-Out Test=2,878).
- **Include Fig. 3 & Fig. 4:** Accuracy progression + training curves.
- **Include Table III & Fig. 5:** Exp 1 Per-Class Held-Out Test Metrics + `exp1_ema/final_test/confusion_matrix.png`. Highlight breakthroughs (`11.Graceful_Sandmart`: CNN 57.14% $\to$ Stage 9 82.35% $\to$ Exp 1 93.67% F1; `2.Lamber_Quarter_plant`: 38.00% $\to$ 79.84% F1) and residual confusion clusters (*Kena $\leftrightarrow$ Chenopodium* = 23 errors, *Digitaria $\leftrightarrow$ Lavhala* = 19, *Harali $\leftrightarrow$ Digitaria* = 16; `58/157 = 36.9%`).
- **Ablation Insights:**
  - *Val TTA Null Result:* Stage 9 4-Fold TTA (`94.29%` acc, `93.10%` F1) offered zero gain over 1-crop (`94.29%` acc, `93.11%` F1).
  - *Exp 2 Val-Test Divergence:* Best validation (`94.64%`), dipped on test (`94.23%`, 166 errors vs 157 in Exp 1) due to 1.40x penalty over-tilting *Chenopodium* vs *Kena* and MixUp blurring in 192-dim space.
  - *Exp 3 Cold-Start Under-Training:* 10 cold-start epochs on 21.67M DeiT-Small (`93.85%`) trailed 47+ total adapted epochs of DeiT-Tiny (`94.54%`), though showing `-0.05%` val-test gap (zero overfitting).
- **Edge Deployment & Offline Audit Benchmark:** Include **Table IV** (BS=1 vs BS=16 GPU/CPU latencies, `29.23 MB` active VRAM, `0` unintended network calls across 5/5 air-gap tests). Also briefly contrast multi-task workspace scale (Stage 4 Pest ViT: `73.59%` on 83-class IP102).

---

### VI. Limitations, Reproducibility & Future Work (~0.6 pages)
- **Honest Target Reporting:** 95.00% target NOT reached (`94.54%` = 14 images short).
- **Scope Limitations:** MH-Weed16 file-level duplicates (`58` test pairs); unseeded ViT training randomness (single-seed runs); Exp 1 not yet exported to TorchScript or wired into `app.py`; isolated single-plant crops rather than dense multi-weed UAV detection (`Crop with Weeds/` left for future detection work); Exp 3 DeiT-Small truncated at 10 epochs.
- **Future Directions:** Deduplicated re-splitting via SHA-256/perceptual hashes; 20–30 epoch warmup schedule + EMA for DeiT-Small or hierarchical Swin/ConvNeXt; YOLO+ViT two-stage localization on `Crop with Weeds` UAV imagery; McNemar statistical tests across multi-seed runs.

---

### VII. Conclusion (~0.4 pages)
- Concise synthesis proving that disciplined ImageNet-to-agricultural progressive optimization + EMA regularization on compact DeiT-Tiny achieves **`94.54%` accuracy / `93.97%` Macro F1** (+20.36% over baseline CNN) while executing at **93.3 FPS** in strict offline mode on consumer 4 GB hardware.
