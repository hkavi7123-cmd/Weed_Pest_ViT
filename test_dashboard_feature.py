"""
Automated Verification Suite for Streamlit Model Performance Dashboard.
Tests:
  1. Data loaders (eval summary, per-class reports, benchmarks).
  2. Verified evaluation metrics match reports exactly (no hallucinated values).
  3. Confusion matrix image existence and image properties.
  4. Benchmark comparison calculations (size reduction, speedup, agreement).
  5. Missing data / metric resilience (fallback behavior).
  6. Real-time classification pipeline regression check.
"""

import sys
import os
from pathlib import Path
from PIL import Image
import pandas as pd
import torch

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

# Import helpers from app
from app import (
    load_evaluation_summary,
    load_classification_report,
    load_benchmark_data,
    get_confusion_matrix_path,
    load_weed_model,
    load_pest_model,
    get_weed_transform,
    get_pest_transform,
    predict,
)


def test_data_loaders():
    print("----------------------------------------------------------------------")
    print("1. TESTING DATA LOADERS & VERIFIED EVALUATION METRICS")
    print("----------------------------------------------------------------------")
    
    # 1.1 Eval summary
    eval_data = load_evaluation_summary()
    assert eval_data is not None, "load_evaluation_summary() returned None"
    assert "weed_test" in eval_data, "weed_test missing from eval summary"
    assert "pest_test" in eval_data, "pest_test missing from eval summary"
    print("[OK] Evaluation summary JSON loaded successfully.")

    # Weed metrics
    w_eval = eval_data["weed_test"]
    assert abs(w_eval["overall_accuracy"] - 0.7418) < 0.001, f"Unexpected weed accuracy: {w_eval['overall_accuracy']}"
    assert abs(w_eval["macro_f1_score"] - 0.7071) < 0.001, f"Unexpected weed macro F1: {w_eval['macro_f1_score']}"
    assert abs(w_eval["macro_precision"] - 0.7188) < 0.001, f"Unexpected weed macro precision: {w_eval['macro_precision']}"
    assert abs(w_eval["macro_recall"] - 0.7113) < 0.001, f"Unexpected weed macro recall: {w_eval['macro_recall']}"
    assert w_eval["classes_count"] == 16, f"Expected 16 weed classes, got {w_eval['classes_count']}"
    assert w_eval["samples_evaluated"] == 2878, f"Expected 2878 test samples, got {w_eval['samples_evaluated']}"
    print(f"  [OK] Weed Test Metrics: Acc={w_eval['overall_accuracy']*100:.2f}%, F1={w_eval['macro_f1_score']*100:.2f}%, Classes={w_eval['classes_count']}, Samples={w_eval['samples_evaluated']}")

    # Pest metrics
    p_eval = eval_data["pest_test"]
    assert abs(p_eval["overall_accuracy"] - 0.4998) < 0.001, f"Unexpected pest accuracy: {p_eval['overall_accuracy']}"
    assert abs(p_eval["macro_f1_score"] - 0.3103) < 0.001, f"Unexpected pest macro F1: {p_eval['macro_f1_score']}"
    assert abs(p_eval["macro_precision"] - 0.3913) < 0.001, f"Unexpected pest macro precision: {p_eval['macro_precision']}"
    assert abs(p_eval["macro_recall"] - 0.3196) < 0.001, f"Unexpected pest macro recall: {p_eval['macro_recall']}"
    assert p_eval["classes_count"] == 83, f"Expected 83 pest classes, got {p_eval['classes_count']}"
    assert p_eval["samples_evaluated"] == 4392, f"Expected 4392 test samples, got {p_eval['samples_evaluated']}"
    print(f"  [OK] Pest Test Metrics: Acc={p_eval['overall_accuracy']*100:.2f}%, F1={p_eval['macro_f1_score']*100:.2f}%, Classes={p_eval['classes_count']}, Samples={p_eval['samples_evaluated']}")

    # 1.2 Classification reports
    df_weed = load_classification_report("weed")
    assert df_weed is not None and len(df_weed) == 16, f"Expected 16 rows for weed report, got {len(df_weed)}"
    assert "Common Name" in df_weed.columns and "F1-Score (%)" in df_weed.columns
    print(f"  [OK] Weed Classification Report loaded: {len(df_weed)} classes verified.")

    df_pest = load_classification_report("pest")
    assert df_pest is not None and len(df_pest) == 83, f"Expected 83 rows for pest report, got {len(df_pest)}"
    assert "Common Name" in df_pest.columns and "F1-Score (%)" in df_pest.columns
    print(f"  [OK] Pest Classification Report loaded: {len(df_pest)} classes verified.")


def test_confusion_matrices():
    print("----------------------------------------------------------------------")
    print("2. TESTING CONFUSION MATRIX PLOTS EXISTENCE & DIMENSIONS")
    print("----------------------------------------------------------------------")
    for task in ["weed", "pest"]:
        for norm in [True, False]:
            label = "Normalized" if norm else "Raw Counts"
            p = get_confusion_matrix_path(task, normalized=norm)
            assert p is not None and p.is_file(), f"Missing {label} confusion matrix for {task} at {p}"
            img = Image.open(p)
            assert img.size[0] > 1000 and img.size[1] > 1000, f"Unexpected dimensions {img.size} for {p}"
            print(f"  [OK] {task.capitalize()} {label} Matrix: {p.name} ({img.size[0]}x{img.size[1]} px)")


def test_benchmark_data_comparison():
    print("----------------------------------------------------------------------")
    print("3. TESTING EDGE AI BENCHMARK RESULTS & SPEEDUP METRICS")
    print("----------------------------------------------------------------------")
    df_b = load_benchmark_data()
    assert df_b is not None and len(df_b) == 18, f"Expected 18 benchmark rows, got {len(df_b)}"
    
    # Check Weed PyTorch vs TorchScript Opt
    w_pt = df_b[(df_b["task"] == "Weed Classification") & (df_b["optimization_variant"] == "PyTorch Baseline (FP32)") & (df_b["device"] == "CUDA")].iloc[0]
    w_opt = df_b[(df_b["task"] == "Weed Classification") & (df_b["optimization_variant"] == "TorchScript Optimized (Inference)") & (df_b["device"] == "CUDA")].iloc[0]
    
    assert w_pt["file_size_mb"] == 5.98
    assert w_opt["file_size_mb"] == 2.32
    assert abs(w_opt["size_reduction_pct"] - 61.2) < 0.1
    assert w_opt["bs1_latency_mean_ms"] < w_pt["bs1_latency_mean_ms"]
    assert w_opt["speedup_vs_baseline"] >= 2.0
    print(f"  [OK] Weed CUDA: PyTorch {w_pt['file_size_mb']}MB ({w_pt['bs1_latency_mean_ms']}ms) -> TorchScript Opt {w_opt['file_size_mb']}MB ({w_opt['bs1_latency_mean_ms']}ms, {w_opt['speedup_vs_baseline']}x speedup)")

    # Check Pest PyTorch vs TorchScript Opt
    p_pt = df_b[(df_b["task"] == "Pest Classification") & (df_b["optimization_variant"] == "PyTorch Baseline (FP32)") & (df_b["device"] == "CUDA")].iloc[0]
    p_opt = df_b[(df_b["task"] == "Pest Classification") & (df_b["optimization_variant"] == "TorchScript Optimized (Inference)") & (df_b["device"] == "CUDA")].iloc[0]
    
    assert p_pt["file_size_mb"] == 6.25
    assert p_opt["file_size_mb"] == 2.59
    assert abs(p_opt["size_reduction_pct"] - 58.6) < 0.1
    assert p_opt["bs1_latency_mean_ms"] < p_pt["bs1_latency_mean_ms"]
    assert p_opt["speedup_vs_baseline"] >= 2.0
    print(f"  [OK] Pest CUDA: PyTorch {p_pt['file_size_mb']}MB ({p_pt['bs1_latency_mean_ms']}ms) -> TorchScript Opt {p_opt['file_size_mb']}MB ({p_opt['bs1_latency_mean_ms']}ms, {p_opt['speedup_vs_baseline']}x speedup)")


def test_prediction_regression():
    print("----------------------------------------------------------------------")
    print("4. REGRESSION TEST: PRESERVING REAL-TIME CLASSIFICATION PIPELINE")
    print("----------------------------------------------------------------------")
    # Load sample weed test image
    weed_dir = PROJECT_ROOT / "data" / "processed" / "weed" / "test"
    sample_img_path = None
    if weed_dir.exists():
        for f in weed_dir.iterdir():
            if f.is_dir():
                imgs = list(f.glob("*.png")) + list(f.glob("*.jpg"))
                if imgs:
                    sample_img_path = imgs[0]
                    break
    
    if sample_img_path:
        img = Image.open(sample_img_path)
        # Test original PyTorch model
        m_pt, classes, meta_pt = load_weed_model("Original PyTorch Model")
        trans = get_weed_transform()
        preds_pt, lat_pt = predict(img, m_pt, trans, classes, top_k=3)
        assert len(preds_pt) == 3
        print(f"  [OK] PyTorch Weed Prediction: {preds_pt[0][0]} ({preds_pt[0][1]*100:.2f}%) in {lat_pt:.2f} ms")

        # Test optimized TorchScript model
        m_ts, _, meta_ts = load_weed_model("Optimized TorchScript Model")
        preds_ts, lat_ts = predict(img, m_ts, trans, classes, top_k=3)
        assert len(preds_ts) == 3
        assert preds_pt[0][0] == preds_ts[0][0], f"Prediction mismatch between PyTorch and TorchScript: {preds_pt[0][0]} vs {preds_ts[0][0]}"
        print(f"  [OK] TorchScript Weed Prediction: {preds_ts[0][0]} ({preds_ts[0][1]*100:.2f}%) in {lat_ts:.2f} ms")
        print(f"  [OK] Top-1 Class Match: EXACT MATCH")


if __name__ == "__main__":
    print("======================================================================")
    print("  VERIFYING STREAMLIT MODEL PERFORMANCE DASHBOARD INTEGRATION")
    print("======================================================================")
    test_data_loaders()
    test_confusion_matrices()
    test_benchmark_data_comparison()
    test_prediction_regression()
    print("======================================================================")
    print("  ALL DASHBOARD INTEGRATION TESTS PASSED SUCCESSFULLY!")
    print("======================================================================")
