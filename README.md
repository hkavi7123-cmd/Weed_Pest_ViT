# 🌿 Weed_Pest_ViT: Edge AI-Based Weed and Pest Classification

An end-to-end intelligent agricultural diagnostic web application built using PyTorch and Streamlit. The system leverages lightweight **Edge AI** neural network architectures to perform rapid, on-device image classification of invasive weed species and crop insect pests.

---

## 📌 Project Overview

In precision agriculture, early and accurate identification of weeds and insect pests is essential for targeted pesticide application, reducing chemical runoff, and preventing crop loss.

This system provides a unified, responsive web interface that allows farmers, agronomists, and researchers to upload an image and immediately receive:
1. **Predicted Class**: Common name, scientific name, and exact dataset class code.
2. **Confidence Score**: Calibrated Softmax probability with confidence rating.
3. **Top-K Candidates**: Visual probability distribution chart across candidate classes.
4. **Agronomic Details**: Ecological impact and weed/pest characteristics.

---

## 🧠 Model Specifications & Checkpoint Details

Both models were trained using lightweight edge-optimized architectures and saved in the `checkpoints/` directory:

| Specification | 🌿 Weed Classification | 🐛 Pest Classification |
| :--- | :--- | :--- |
| **Model Checkpoint** | `checkpoints/weed/best_model.pth` | `checkpoints/pest/best_model.pth` |
| **Model Architecture** | `MobileNetV3-Small` (Edge AI Backbone) | `MobileNetV3-Small` (Edge AI Backbone) |
| **Input Resolution** | 224 × 224 pixels | 160 × 160 pixels |
| **Normalization** | ImageNet Mean `[0.485, 0.456, 0.406]`, Std `[0.229, 0.224, 0.225]` | ImageNet Mean `[0.485, 0.456, 0.406]`, Std `[0.229, 0.224, 0.225]` |
| **Trained Classes** | 16 Species (MH-Weed16 Dataset) | 83 Pest Classes (IP102 Object Dataset) |
| **Validation Accuracy** | **~74.40%** | **~49.42%** |
| **Held-Out Test Accuracy** | **74.18%** (2,878 test images) | **49.98%** (4,392 test images) |
| **Model Parameter Count** | 1,534,256 parameters (~1.53M) | 1,602,931 parameters (~1.60M) |
| **Original File Size** | 5.98 MB | 6.25 MB |
| **Optimized Size** | **2.32 MB** (TorchScript Opt, -61.2%) | **2.59 MB** (TorchScript Opt, -58.6%) |

---

## 📁 Project Directory Structure

```text
Weed_Pest_ViT/
├── .venv/                              # Python virtual environment (pre-configured)
├── app.py                              # Main Streamlit web application entry point
├── evaluate_models.py                  # Comprehensive model evaluation suite (accuracy, F1, CM)
├── benchmark_models.py                 # Edge AI benchmarking & optimization suite (latency, FPS, size)
├── test_inference_comparison.py        # Automated verification of PyTorch vs TorchScript models
├── test_dashboard_feature.py           # Automated verification of Streamlit Performance Dashboard
├── test_history_and_reports.py         # Automated verification of Prediction History & Reports
├── test_gradcam_feature.py             # Automated verification of Explainable AI (Grad-CAM)
├── requirements.txt                    # Project dependencies list
├── README.md                           # Project documentation & execution instructions
├── train_weed.py                       # Weed training script (MobileNetV3-Small)
├── split_weed_dataset.py               # Dataset preparation script for weed images
├── checkpoints/
│   ├── weed/
│   │   ├── best_model.pth              # Original PyTorch checkpoint for Weed model (5.98 MB)
│   │   └── class_names.json            # Weed class list
│   ├── pest/
│   │   └── best_model.pth              # Original PyTorch checkpoint for Pest model (6.25 MB)
│   └── optimized/                      # Edge-optimized copies (never overwrites original)
│       ├── weed/
│       │   ├── weed_traced.pt          # TorchScript traced model (6.24 MB)
│       │   ├── weed_traced_opt.pt      # Inference-optimized frozen model (2.32 MB, -61.2%)
│       │   ├── weed_quantized_int8.pt  # Dynamic INT8 quantized weights (4.25 MB, -28.9%)
│       │   └── weed_traced_fp16.pt     # CUDA FP16 half-precision model (3.30 MB, -44.8%)
│       └── pest/
│           ├── pest_traced.pt          # TorchScript traced model (6.51 MB)
│           ├── pest_traced_opt.pt      # Inference-optimized frozen model (2.59 MB, -58.6%)
│           ├── pest_quantized_int8.pt  # Dynamic INT8 quantized weights (4.31 MB, -31.0%)
│           └── pest_traced_fp16.pt     # CUDA FP16 half-precision model (3.43 MB, -45.1%)
├── data/
│   ├── processed/                      # Processed train/val/test image datasets
│   │   ├── weed/                       # train (70%), val (15%), test (15% - 2,878 images)
│   │   └── pest/                       # train, val, test (4,392 images across 83 classes)
│   └── raw/                            # Raw source datasets
├── reports/
│   ├── evaluation_summary.md           # Model accuracy & classification summary
│   ├── evaluation_summary.json         # Evaluation metrics JSON
│   ├── weed/                           # Confusion matrices & per-class reports for Weed
│   ├── pest/                           # Confusion matrices & per-class reports for Pest
│   └── edge_ai/                        # Edge AI benchmarking reports
│       ├── benchmark_results.csv       # Benchmarking results table (CSV)
│       ├── benchmark_results.json      # Structured benchmark data (JSON)
│       └── edge_ai_benchmark_report.md # Rich benchmark & optimization report
└── src/
    ├── class_mappings.py               # Human-readable common/scientific name mappings
    ├── prepare_pest.py                 # Pest object crop extraction script
    └── train_pest.py                   # Pest training script
```

---

## ⚡ Edge AI Benchmarking & Optimization Results

Benchmarked on **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)** and **Intel Multi-Core CPU** using 30 warm-up runs and 100 timed iterations.

### Verified Benchmark Table

| Task | Optimization Variant | Device | File Size (MB) | Size Reduction | Single Latency (BS=1) | Real-time FPS (BS=1) | Batched FPS (BS=16) | Speedup vs Baseline | Peak GPU VRAM | Prediction Agreement |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Weed** | PyTorch Baseline (FP32) | `CPU` | 5.98 MB | 0.0% | 14.42 ms | 69.3 FPS | 283.5 FPS | 1.00x | — | **100.0%** |
| **Weed** | TorchScript Traced | `CPU` | 6.24 MB | -4.3% | 10.96 ms | 91.2 FPS | 305.1 FPS | 1.32x | — | **100.0%** |
| **Weed** | **TorchScript Opt (Inference)** | `CPU` | **2.32 MB** | **-61.2%** | **10.48 ms** | **95.4 FPS** | **522.7 FPS** | **1.38x** | — | **100.0%** |
| **Weed** | Dynamic Quantization (INT8) | `CPU` | 4.25 MB | -28.9% | 14.24 ms | 70.2 FPS | 278.3 FPS | 1.01x | — | **100.0%** |
| **Weed** | PyTorch Baseline (FP32) | `CUDA` | 5.98 MB | 0.0% | 13.54 ms | 73.8 FPS | 1,228.2 FPS | 1.00x | 27.6 MB | **100.0%** |
| **Weed** | TorchScript Traced | `CUDA` | 6.24 MB | -4.3% | 8.63 ms | 115.8 FPS | 1,771.9 FPS | 1.57x | 33.3 MB | **100.0%** |
| **Weed** | **TorchScript Opt (Inference)** | `CUDA` | **2.32 MB** | **-61.2%** | **5.53 ms** | **180.8 FPS** | **2,140.3 FPS** | **2.45x** | 32.7 MB | **100.0%** |
| **Weed** | TorchScript FP16 Optimized | `CUDA` | 3.30 MB | -44.8% | 10.20 ms | 98.0 FPS | 1,217.0 FPS | 1.33x | 32.2 MB | **100.0%** |
| **Pest** | PyTorch Baseline (FP32) | `CPU` | 6.25 MB | 0.0% | 13.81 ms | 72.4 FPS | 401.3 FPS | 1.00x | — | **100.0%** |
| **Pest** | TorchScript Traced | `CPU` | 6.51 MB | -4.2% | 10.30 ms | 97.1 FPS | 451.6 FPS | 1.34x | — | **100.0%** |
| **Pest** | **TorchScript Opt (Inference)** | `CPU` | **2.59 MB** | **-58.6%** | **12.06 ms** | **82.9 FPS** | **704.3 FPS** | **1.15x** | — | **100.0%** |
| **Pest** | Dynamic Quantization (INT8) | `CPU` | 4.31 MB | -31.0% | 14.67 ms | 68.2 FPS | 392.0 FPS | 0.94x | — | **100.0%** |
| **Pest** | PyTorch Baseline (FP32) | `CUDA` | 6.25 MB | 0.0% | 16.68 ms | 60.0 FPS | 863.3 FPS | 1.00x | 36.8 MB | **100.0%** |
| **Pest** | TorchScript Traced | `CUDA` | 6.51 MB | -4.2% | 10.38 ms | 96.4 FPS | 1,350.9 FPS | 1.61x | 43.0 MB | **100.0%** |
| **Pest** | **TorchScript Opt (Inference)** | `CUDA` | **2.59 MB** | **-58.6%** | **6.98 ms** | **143.3 FPS** | **1,992.8 FPS** | **2.39x** | 41.3 MB | **100.0%** |
| **Pest** | TorchScript FP16 Optimized | `CUDA` | 3.43 MB | -45.1% | 12.27 ms | 81.5 FPS | 1,134.3 FPS | 1.36x | 41.0 MB | **99.5%** |

### Key Benchmark Takeaways

1. **Storage Compression**: TorchScript inference optimization (`torch.jit.optimize_for_inference`) reduces checkpoint size by **61.2% for Weed (2.32 MB)** and **58.6% for Pest (2.59 MB)** by fusing batch normalization layers into convolutional kernels and pruning redundant metadata.
2. **GPU Throughput**: On RTX 3050, inference-optimized TorchScript cuts latency down to **5.53 ms (180.8 FPS)** for Weed and **6.98 ms (143.3 FPS)** for Pest (a **2.4x speedup**), handling batched camera inputs at over **2,000 FPS**.
3. **CPU Edge Feasibility**: On CPU alone, single-image latency is **10 to 12 ms (80 to 95 FPS)**, which comfortably exceeds standard 30 FPS camera feeds for handheld terminals and Raspberry Pi class processors.
4. **Zero Prediction Degradation**: TorchScript optimization preserves **100.0% Top-1 prediction agreement** against the original floating-point model (MAE $< 10^{-5}$). Dynamic INT8 quantization preserves **100.0% class agreement** on test samples with an average probability difference of less than 0.0004.
5. **Runtime Memory**: Peak GPU memory during inference remains under **45 MB**, meaning these models can run concurrently on lightweight edge accelerators with minimal memory contention.

---

## 🔬 How to Run Evaluation, Benchmarks, and Verification

### 1. Run Model Evaluation (Accuracy, Precision, Recall, F1, Confusion Matrix)

Run comprehensive held-out test evaluation using PowerShell:
```powershell
cd C:\Users\ASUS\Desktop\Weed_Pest_ViT
.venv\Scripts\python.exe evaluate_models.py
```
*Optional flags:*
* Evaluate only the weed model: `.venv\Scripts\python.exe evaluate_models.py --model weed`
* Evaluate only the pest model: `.venv\Scripts\python.exe evaluate_models.py --model pest`
* Evaluate both validation and test sets: `.venv\Scripts\python.exe evaluate_models.py --split both`

Reports are automatically generated and saved inside [`reports/weed/`](file:///C:/Users/ASUS/Desktop/Weed_Pest_ViT/reports/weed) and [`reports/pest/`](file:///C:/Users/ASUS/Desktop/Weed_Pest_ViT/reports/pest).

### 2. Run Edge AI Benchmarking & Optimization Suite

Run the full benchmark suite across CPU, GPU, and optimized copies:
```powershell
cd C:\Users\ASUS\Desktop\Weed_Pest_ViT
.venv\Scripts\python.exe benchmark_models.py
```
*Optional flags:*
* Custom warm-up and iteration counts: `.venv\Scripts\python.exe benchmark_models.py --warmup 50 --iters 200`
* Custom output directory: `.venv\Scripts\python.exe benchmark_models.py --reports-dir reports/edge_ai`

Reports and metrics are saved to [`reports/edge_ai/`](file:///C:/Users/ASUS/Desktop/Weed_Pest_ViT/reports/edge_ai) and optimized checkpoints are stored in [`checkpoints/optimized/`](file:///C:/Users/ASUS/Desktop/Weed_Pest_ViT/checkpoints/optimized).

### 3. Run Inference Mode Comparison Verification Test

Verify numerical equivalence and benchmark PyTorch vs TorchScript inference on held-out images:
```powershell
cd C:\Users\ASUS\Desktop\Weed_Pest_ViT
.venv\Scripts\python.exe test_inference_comparison.py
```
This script tests:
* Prediction class and probability agreement across weed and pest test images (100.0% agreement).
* Latency comparison and file size measurement.
* Graceful fallback error handling for missing or corrupted checkpoint files.

### 4. Run Model Performance Dashboard Integration Test

Verify all dashboard data loaders, verified evaluation metrics, confusion matrix plots, and benchmark speedup metrics:
```powershell
cd C:\Users\ASUS\Desktop\Weed_Pest_ViT
.venv\Scripts\python.exe test_dashboard_feature.py
```
This suite verifies:
* Verified test metrics for Weed (74.18% acc, 70.71% macro F1) and Pest (49.98% acc, 31.03% macro F1).
* Confusion matrix PNG existence and resolution for both models (normalized and raw counts).
* Edge AI benchmark comparisons (up to 61.2% size compression and 2.45x CUDA speedup).
* Real-time classification pipeline regression check.

### 5. Run Prediction History, Downloadable Reports & Confidence Warning Test

Verify history recording, CSV export, downloadable text reports, and low-confidence warning thresholding:
```powershell
cd C:\Users\ASUS\Desktop\Weed_Pest_ViT
.venv\Scripts\python.exe test_history_and_reports.py
```
This suite verifies:
* Structured prediction record schema without personal information.
* CSV report generation and round-trip pandas DataFrame parsing.
* Downloadable text report generation with candidate probabilities and agricultural disclaimer.
* Dynamic low-confidence uncertainty warning thresholding (identifying uncertain predictions below the threshold).
* End-to-end model inference, history logging, and report export.

### 6. Run Explainable AI (Grad-CAM) Verification Test

Verify convolutional feature extraction, gradient backpropagation, spatial activation heatmaps, and overlay generation:
```powershell
cd C:\Users\ASUS\Desktop\Weed_Pest_ViT
.venv\Scripts\python.exe test_gradcam_feature.py
```
This suite verifies:
* Target layer confirmation: `model.features[-1]` in MobileNetV3-Small (`Conv2dNormActivation`).
* Grad-CAM output dimensions and $[0, 1]$ normalization across square (224×224) and non-square (320×240, 180×260) inputs.
* Successful heatmap and overlay generation on real held-out Weed and Pest test images.
* Multi-class saliency comparison (Top-1 vs Top-2 predicted classes).
* Bounds error handling on invalid class indices.
* Clean separation between eager autograd execution and TorchScript runtime.

---

## 🚀 How to Run the Web Application

Open **PowerShell** or **Command Prompt** in the project directory:
```powershell
cd C:\Users\ASUS\Desktop\Weed_Pest_ViT
.venv\Scripts\python.exe -m streamlit run app.py
```

*The application will automatically start and open in your default browser at `http://localhost:8501`.*

---

## 💻 Features of the Web Interface

1. **Three-Tab Application Architecture**:
   - **🔍 Real-Time Diagnostic Tool**: Interactive image upload and sample classification pipeline.
   - **📊 Model Performance Dashboard**: Empirical evaluation metrics, confusion matrices, and Edge AI benchmarks.
   - **📜 Prediction History & Reports**: Comprehensive session history table, CSV export, and text reports.
2. **Prediction History & Downloadable Reports**:
   - Automatically records every diagnosis in session state with timestamp, task, image file, predicted common & scientific names, raw label, confidence score, inference mode, and latency.
   - **📥 CSV Export**: One-click download of the complete session history as a spreadsheet.
   - **📄 TXT Reports**: Instant download of comprehensive diagnostic summaries for the current prediction or any past prediction.
   - **🗑️ Clear History**: One-click button to reset stored session records.
3. **Explainable AI (Grad-CAM) Visual Explanations**:
   - **Target Layer**: Hooks into the final convolutional layer of MobileNetV3-Small (`model.features[-1]`), capturing high-level feature activations and backpropagated class gradients.
   - **3-Column Side-by-Side View**: Renders (1) original input image, (2) Grad-CAM heatmap with Jet colormap, and (3) blended diagnostic overlay (60% image + 40% heatmap).
   - **Candidate Class Selector**: Allows exploring saliency maps for the Top-1 predicted class or any alternative candidate class to see why the model prioritized one species over another.
   - **Agronomic Disclaimer**: Clearly communicates that Grad-CAM visualizes *where the model focused* (salient foliage margins, venation patterns, insect morphology), but does **not constitute proof that the biological diagnosis is correct**.
   - **Engine Independence**: Grad-CAM uses PyTorch autograd graph tracking on the eager model, ensuring TorchScript edge inference continues to run independently at maximum speed.
4. **Configurable Low-Confidence Uncertainty Warnings**:
   - Sidebar slider to configure the uncertainty warning threshold (default: 60%).
   - Flags low-confidence predictions with an amber uncertainty badge and detailed callout alert.
   - Explains that Softmax confidence scores reflect model probability distributions and do **not** constitute an agronomic guarantee.
   - Recommends on-site inspection or extension specialist consultation before applying chemical treatments.
5. **Model Performance Dashboard Sections**:
   - **🌿 Weed Model Performance**:
     - Verified test accuracy (74.18%), macro F1 (70.71%), weighted F1 (73.95%), precision, recall, and 2,878 test samples.
     - Architecture specs: `MobileNetV3-Small`, 16 classes, 224x224 input, 1.53M parameters.
     - High-resolution confusion matrices with toggle between normalized percentages and raw sample counts.
     - Species-level F1-score bar chart and full interactive classification report table.
   - **🐛 Pest Model Performance**:
     - Verified test accuracy (49.98%), macro F1 (31.03%), weighted F1 (46.50%), precision, recall, and 4,392 test samples.
     - Architecture specs: `MobileNetV3-Small`, 83 classes, 160x160 input, 1.60M parameters.
     - 83-class confusion matrices (normalized and raw counts).
     - Top-10 highest performing and top-10 most challenging pest class bar charts with full 83-class report table.
   - **⚡ Edge AI Benchmarks (PyTorch vs TorchScript)**:
     - Side-by-side comparison cards: PyTorch baseline vs TorchScript Traced vs TorchScript Opt.
     - File size reduction (-61.2% for weed, -58.6% for pest).
     - Single-image latency on CUDA (5.53 ms weed, 6.98 ms pest - up to 2.45x speedup) and CPU (10.48 ms weed, 12.06 ms pest).
     - Real-time camera throughput (FPS) charts and filterable 18-run benchmark data table.
6. **Interactive Task Switcher (Sidebar)**:
   - Toggle instantly between **Weed/Crop Classification** and **Pest Classification**.
   - Model specifications, input resolutions, and validation accuracies update dynamically.
7. **Inference Engine Selector (Sidebar)**:
   - Switch seamlessly between:
     - 🚀 **Optimized TorchScript Model**: Fast, JIT-traced execution optimized for Edge AI deployment.
     - 📦 **Original PyTorch Model**: Baseline eager-mode model from `best_model.pth`.
   - Automatic graceful fallback: If TorchScript files are missing or incompatible, the app falls back to the original PyTorch model with a clear explanatory warning.
8. **Flexible Image Input**:
   - **Upload Image**: Supports JPG, JPEG, and PNG formats.
   - **Sample Image Picker**: Built-in dropdown with test images from `data/processed/` for instant one-click demonstration.
9. **Telemetry & Latency Monitoring**:
   - Real-time **single-image inference latency** reported in milliseconds (ms).
   - Loaded **model file size** reported in megabytes (MB).
10. **Live Comparison Panel**:
    - Expandable side-by-side comparison ("🔬 Live Comparison: Original PyTorch vs Optimized TorchScript") displaying latency speedup, file size difference, and class match confirmation on the uploaded image.
11. **Comprehensive Prediction Dashboard**:
    - High / Moderate / Low confidence indicator badges.
    - Clean common and scientific names with local references.
    - Interactive probability distribution bar chart showing Top-5 candidate predictions.
    - Expandable raw probability scores table.
12. **Safety, Missing Metric Notices & Error Handling**:
    - Displays clear informative messages (`st.info`) for any unavailable metric rather than failing.
    - Validates checkpoint existence before attempting inference.
    - Handles corrupted or non-image files gracefully with informative error alerts.
    - Utilizes Streamlit's `@st.cache_resource` and `@st.cache_data` for zero-overhead performance.

---

## 🛠️ Technology Stack

- **Framework**: Streamlit
- **Deep Learning**: PyTorch (`torch`, `torchvision`)
- **Edge AI Optimization**: TorchScript (`torch.jit.trace`, `torch.jit.optimize_for_inference`), Dynamic INT8 Quantization (`torch.ao.quantization`)
- **Evaluation & Benchmarking**: Scikit-Learn, Seaborn, Matplotlib, Pandas, NumPy
- **Image Processing**: Pillow (PIL)
- **Target Platform**: Agricultural Edge AI Terminals / NVIDIA Jetson / Micro-controllers / Field Handhelds
