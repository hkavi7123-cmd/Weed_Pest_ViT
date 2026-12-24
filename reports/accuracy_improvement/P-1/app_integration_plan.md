# Integration Plan: Incorporating Experiment P-1 Pest Model into Weed_Pest_ViT

**Document Version**: 1.0  
**Date**: 2026-10-29  
**Status**: Architecture & Integration Specification (Pre-Implementation)  
**Target Checkpoint**: `checkpoints/pest_p1/best_model.pth` (MobileNetV3-Small, ImageNet Pretrained, 224×224 px)  
**Baseline Checkpoint**: `checkpoints/pest/best_model.pth` (MobileNetV3-Small, Scratch, 160×160 px)  

---

## 1. Executive Summary & Integration Objectives

Experiment P-1 elevated Pest Classification test accuracy from **49.98% to 74.00% (+24.02%)**, improved Macro F1 from **31.03% to 63.24% (+32.21%)**, and eliminated all 15 zero-recall classes across the 83-class IP102 dataset.

The objective of this integration plan is to deploy the P-1 pest model into the production Streamlit application (`app.py`) while adhering to strict architectural safety principles:
1. **Preserve Baseline Models & Data**: Do not overwrite or modify `checkpoints/pest/best_model.pth`, `checkpoints/weed/best_model.pth`, or existing baseline reports (`reports/pest/*`, `reports/weed/*`).
2. **Preserve Weed Classification**: Maintain the existing 16-class Weed classification pipeline, transforms ($224 \times 224$), and performance metrics ($74.18\%$ test accuracy) completely intact.
3. **Dual Model Selection (Backward Compatibility)**: Allow users to switch seamlessly between the **Improved Model (Experiment P-1: 74.00% Acc)** and the **Baseline Model (49.98% Acc)** in the sidebar.
4. **Maintain Full Feature Parity**: Guarantee that Original PyTorch, TorchScript, Grad-CAM Explainable AI, Model Performance Dashboard, and Prediction History/Reporting function seamlessly with both pest models.
5. **Zero Breaking Changes to Existing Test Suites**: Ensure all existing tests (`test_dashboard_feature.py`, `test_gradcam_feature.py`, `test_history_and_reports.py`, `test_inference_comparison.py`) remain valid and passing.

---

## 2. Comprehensive Codebase Audit & Dependency Analysis

### 2.1 Model Loader and Checkpoint Architecture
- **Weed Model**: `checkpoints/weed/best_model.pth` ($5.98\text{ MB}$, 16 classes, $224 \times 224$). Classifier head: `model.classifier[3] = nn.Linear(in_features, 16)`.
- **Baseline Pest Model**: `checkpoints/pest/best_model.pth` ($6.25\text{ MB}$, 83 classes, $160 \times 160$). Classifier head: `model.classifier[-1] = nn.Linear(in_features, 83)`.
- **Improved P-1 Pest Model**: `checkpoints/pest_p1/best_model.pth` ($6.25\text{ MB}$, 83 classes, $224 \times 224$). Pretrained ImageNet-1K backbone, identical classifier head structure `model.classifier[-1] = nn.Linear(in_features, 83)`.
- **Class Mappings**: Both baseline and P-1 pest checkpoints contain identical 83 class names and index mappings ($0$ to $82$). No class-index remapping is required.

### 2.2 Identification of All 160×160 Resolution Assumptions
A comprehensive code audit across the repository reveals every instance where $160 \times 160$ resolution is assumed:

| File | Line(s) | Code Construct | Description & Impact |
| :--- | :--- | :--- | :--- |
| `app.py` | Line 337 | `"input_size": 160` | Hardcoded in `load_pest_model` for `Optimized TorchScript Model`. |
| `app.py` | Line 364 | `ckpt.get("image_size", 160)` | Default fallback in `load_pest_model` for eager PyTorch model. Returns 224 for P-1, but defaults to 160 if missing. |
| `app.py` | Line 387 | `def get_pest_transform(image_size: int = 160):` | Default parameter value is 160. |
| `app.py` | Line 805 | `<span class="spec-badge">📐 Input Resolution: 160 × 160 px</span>` | Hardcoded in the Pest Dashboard specifications header. |
| `app.py` | Line 1464 | `- **Input Resolution:** {meta['input_size']} × {meta['input_size']}` | Sidebar dynamic string (works correctly if `meta['input_size']` is dynamic). |
| `app.py` | Line 1466 | `- **Held-Out Test Acc:** 49.98%` | Hardcoded in sidebar pest model specifications. Needs to display 74.00% when P-1 is active. |
| `app.py` | Line 1872 | `cam_transform = ... get_pest_transform(meta["input_size"])` | Grad-CAM transform uses `meta["input_size"]` (already dynamic, but depends on `meta`). |
| `benchmark_models.py` | Line 120, 203 | `image_size = checkpoint.get("image_size", 160)` | Used when benchmarking baseline pest models. |
| `evaluate_models.py` | Line 40, 105 | Default `image_size = 160` | Evaluation runner for baseline pest model. |
| `test_inference_comparison.py` | Line 135, 175 | `transforms.Resize((160, 160))` | Hardcoded for testing baseline pest model. |
| `test_gradcam_feature.py` | Line 154 | `get_pest_transform(160)` | Hardcoded for testing baseline pest model Grad-CAM. |

### 2.3 Verification of Preprocessing Expected by P-1 Checkpoint
The P-1 training protocol (`src/train_pest_p1.py`) and verification results confirm the exact evaluation transform:
```python
transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])
```
- **Interpolation**: Bilinear (default in PIL `Resize((224, 224))`).
- **Color Space**: RGB, 3 channels.
- **Normalization**: Standard ImageNet mean and standard deviation.
- **Pixel Values**: Converted from $[0, 255]$ uint8 to $[0.0, 1.0]$ float32.

### 2.4 Grad-CAM Compatibility Verification
Empirical testing via `scratch/test_gradcam_p1.py` confirmed:
1. **Target Layer**: `model.features[-1]` (`Conv2dNormActivation` block) exists identically in P-1.
2. **Feature Maps & Gradients**: Produces $(1, 576, 7, 7)$ feature maps at $224 \times 224$ input resolution (higher spatial resolution than baseline's $5 \times 5$ maps).
3. **Autograd Backward Pass**: Fully supported through MobileNetV3-Small with pretrained weights.
4. **Heatmap & Blending**: Interpolation to arbitrary image dimensions $(W, H)$ functions identically with zero artifacts.
5. **Conclusion**: Grad-CAM is 100% compatible with P-1 without modifying the core `generate_gradcam` algorithm.

---

## 3. Backward-Compatible Architecture & UI Design

### 3.1 Model Selection Control in Streamlit Sidebar
When the user selects **"Pest Classification"**, the sidebar will display an additional selector for the model version:

```
[Radio] Select Diagnostic Task:
  ( ) Weed/Crop Classification
  (o) Pest Classification

[Radio] Select Pest Model Version:
  (o) Improved Model (Experiment P-1 - 74.00% Acc) [Recommended]
  ( ) Baseline Model (Scratch - 49.98% Acc)

[Radio] Select Model Format:
  (o) Original PyTorch Model
  ( ) Optimized TorchScript Model
```

- If **Weed/Crop Classification** is active, the model version radio is automatically hidden or displays `"Standard (74.18% Acc)"`.
- The default pest model is set to **Experiment P-1**, providing immediate access to the superior $74.00\%$ accuracy, while allowing researchers to toggle back to the baseline model instantly for comparative evaluation.

### 3.2 Dynamic Model Loader Architecture
Refactor `load_pest_model` to accept `model_version: str = "p1"`:

```python
P1_PEST_PATH = (PROJECT_ROOT / "checkpoints" / "pest_p1" / "best_model.pth").resolve()
P1_OPT_PEST_PATH = (PROJECT_ROOT / "checkpoints" / "optimized" / "pest_p1" / "pest_p1_traced.pt").resolve()

@st.cache_resource(show_spinner=False)
def load_pest_model(mode: str, model_version: str = "p1") -> Tuple[Any, List[str], Dict[str, Any]]:
    is_p1 = (model_version.lower() in ["p1", "improved", "improved model (experiment p-1 - 74.00% acc)"])
    ckpt_path = P1_PEST_PATH if is_p1 else ORIG_PEST_PATH
    opt_path = P1_OPT_PEST_PATH if is_p1 else OPT_PEST_PATH
    
    # 1. TorchScript mode with automatic fallback
    if mode == "Optimized TorchScript Model":
        if opt_path.is_file():
            model = torch.jit.load(opt_path, map_location=DEVICE)
            ...
        else:
            # Graceful fallback to PyTorch
            fallback_used = True
            
    # 2. PyTorch eager mode
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    input_size = ckpt.get("image_size", 224 if is_p1 else 160)
    ...
```

### 3.3 Dynamic Preprocessing Pipeline
`get_pest_transform` dynamically receives `active_model_meta["input_size"]`:
- If P-1 is loaded: `input_size = 224` $\rightarrow$ transform resizes to $(224, 224)$.
- If Baseline is loaded: `input_size = 160` $\rightarrow$ transform resizes to $(160, 160)$.

### 3.4 Grad-CAM Pipeline Integration
In `tab_diagnostics`:
```python
# Select PyTorch model matching the active task and model version
if is_weed:
    pytorch_cam_model, _, _ = load_weed_model("Original PyTorch Model")
    cam_transform = get_weed_transform()
else:
    pytorch_cam_model, _, _ = load_pest_model("Original PyTorch Model", model_version=pest_model_version)
    cam_transform = get_pest_transform(active_model_meta["input_size"])

raw_cam, heatmap_img, overlay_img = generate_gradcam(
    model=pytorch_cam_model,
    image=pil_image,
    transform=cam_transform,
    target_class_idx=target_class_idx,
    device=DEVICE
)
```

### 3.5 Model Performance Dashboard Integration
Within the **Model Performance Dashboard** $\rightarrow$ **Pest Model Performance** tab, provide sub-tabs or toggles:
1. **🌟 Improved Model (P-1, 74.00% Acc)**:
   - Displays verified metrics: 74.00% Test Accuracy, 63.24% Macro F1, 63.10% Macro Recall, 64.74% Macro Precision, 0 Zero-Recall Classes.
   - Loads confusion matrix from `reports/accuracy_improvement/P-1/pest_p1_confusion_matrix_normalized.png`.
   - Displays 83-class report from `reports/accuracy_improvement/P-1/pest_p1_classification_report.csv`.
   - Displays training curves from `reports/accuracy_improvement/P-1/p1_training_curves.png`.
2. **📦 Baseline Model (49.98% Acc)**:
   - Preserves existing display loaded from `reports/evaluation_summary.json` and `reports/pest/pest_classification_report_test.csv`.
3. **⚖️ Comparative Analysis (Baseline vs P-1)**:
   - Direct side-by-side delta table (+24.02% accuracy, +32.21% macro F1, -15 zero-recall classes).

### 3.6 Prediction History & Report Export
Enrich session state history records to store `model_version`:
- Field `model_version`: e.g. `"P-1 (Pretrained 224px)"` or `"Baseline (Scratch 160px)"`.
- Displayed as a column in the Diagnostic Records Table.
- Exported in the CSV spreadsheet (`generate_csv_report`) and formatted TXT report (`generate_text_report`).

---

## 4. TorchScript Edge AI Optimization Strategy for P-1

To maintain Edge AI performance parity in TorchScript mode:
1. **Generate Traced TorchScript Checkpoint**:
   - Trace P-1 using an input tensor of shape `(1, 3, 224, 224)` on CPU/CUDA.
   - Save to `checkpoints/optimized/pest_p1/pest_p1_traced.pt`.
2. **Benchmark P-1 Inference**:
   - Execute benchmark suite measuring latency (ms), throughput (FPS), and peak VRAM.
   - Verify $100.0\%$ prediction agreement between P-1 PyTorch eager and P-1 TorchScript.
3. **Graceful Fallback Mechanism**:
   - If `pest_p1_traced.pt` is not present, `app.py` falls back to the PyTorch eager model with a sidebar warning, ensuring the app never crashes.

---

## 5. Comprehensive Verification & Test Specification

Prior to releasing the integration, the following 8 verification test suites must be implemented and verified:

```mermaid
flowchart TD
    A["Integration Test Runner"] --> B["1. Checkpoint & Model Loading"]
    A --> C["2. Preprocessing & Input Resolution"]
    A --> D["3. Class Mapping & Label Alignment"]
    A --> E["4. Real-Time Inference & Latency"]
    A --> F["5. Grad-CAM Spatial Heatmap Verification"]
    A --> G["6. Prediction History & RFC-4180 CSV Export"]
    A --> H["7. Error Handling & Fallback Resilience"]
    A --> I["8. Existing Regression Test Suite Execution"]
```

### Test Suite Details:
1. **Model Loading & Metadata**:
   - Verify `load_pest_model("Original PyTorch Model", "p1")` returns $224$ input size, $83$ classes, and valid weights.
   - Verify `load_pest_model("Original PyTorch Model", "baseline")` returns $160$ input size and untouched baseline checkpoint.
2. **Preprocessing Dimensions**:
   - Feed synthetic and real images to `get_pest_transform(224)` and verify tensor shape is `(1, 3, 224, 224)`.
   - Feed images to `get_pest_transform(160)` and verify tensor shape is `(1, 3, 160, 160)`.
3. **Class Mapping Consistency**:
   - Verify that output logits $0$ to $82$ map to identical species names across both models and `src.class_mappings.format_pest_name`.
4. **Inference Execution & Latency**:
   - Execute forward passes with both models on held-out test images.
   - Assert Top-1 prediction probabilities $\in (0.0, 1.0]$ and latency $< 100\text{ ms}$.
5. **Grad-CAM Salience**:
   - Generate Grad-CAM for P-1 across square ($224 \times 224$) and non-square ($320 \times 240$) test images.
   - Verify CAM shape matches input image dimensions exactly with float values in $[0.0, 1.0]$.
6. **Prediction History & Report Generation**:
   - Verify history session records include `model_version`.
   - Verify `generate_csv_report` produces valid CSV with headers.
   - Verify `generate_text_report` correctly includes model name and threshold warnings.
7. **Error Handling & Fallback**:
   - Simulate missing TorchScript file $\rightarrow$ verify graceful fallback to PyTorch with warning.
   - Test out-of-range class indices in Grad-CAM $\rightarrow$ verify clean exception handling.
8. **Regression Suite**:
   - Execute existing tests:
     - `test_dashboard_feature.py`
     - `test_gradcam_feature.py`
     - `test_history_and_reports.py`
     - `test_inference_comparison.py`
   - Ensure all 4 existing suites pass with zero regressions.

---

## 6. Files Requiring Modification / Creation

| File Path | Action | Scope of Modifications |
| :--- | :---: | :--- |
| `app.py` | **Modify** | • Add sidebar Pest Model Version selector (P-1 vs Baseline).<br>• Update `load_pest_model` to load P-1 or Baseline with dynamic resolution ($224$ vs $160$).<br>• Update `active_model_meta` to display P-1 test accuracy ($74.00\%$) and input size ($224 \times 224$).<br>• Update Pest Performance Dashboard to showcase P-1 metrics, confusion matrices, and comparison.<br>• Enrich prediction history records and CSV/TXT exports with `model_version`. |
| `checkpoints/optimized/pest_p1/pest_p1_traced.pt` | **Create** | • JIT-traced TorchScript serialization of the P-1 model at $224 \times 224$ resolution. |
| `reports/accuracy_improvement/P-1/app_integration_plan.md` | **Create** | • This formal integration architecture and testing specification. |
| `test_p1_integration.py` | **Create** | • Dedicated automated test suite covering all 8 verification items for P-1 integration. |
| `checkpoints/pest/best_model.pth` | **PRESERVE** | • **Strictly untouched** (Original baseline model). |
| `checkpoints/weed/best_model.pth` | **PRESERVE** | • **Strictly untouched** (Original weed model). |
| `reports/pest/*` & `reports/weed/*` | **PRESERVE** | • **Strictly untouched** (Baseline evaluation artifacts). |
| `test_*_feature.py` | **PRESERVE** | • **Strictly untouched** (Existing regression test suite). |

---

## 7. Implementation Execution Roadmap (Upon Approval)

1. **Phase 1: TorchScript Model Generation**
   - Trace `checkpoints/pest_p1/best_model.pth` at $(224, 224)$ and save to `checkpoints/optimized/pest_p1/pest_p1_traced.pt`.
2. **Phase 2: Application Updates in `app.py`**
   - Implement `model_version` parameter in `load_pest_model`.
   - Add sidebar version selector.
   - Update Pest Performance Dashboard section with P-1 artifacts.
   - Update prediction history logging and export formats.
3. **Phase 3: Automated Testing & Regression Verification**
   - Run new `test_p1_integration.py`.
   - Run all 4 existing regression test scripts.
   - Validate live Streamlit interface and diagnostic workflows.
