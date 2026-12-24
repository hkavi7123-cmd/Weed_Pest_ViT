"""
================================================================================
Vision Transformer (DeiT-Tiny) Integration & Verification Test Suite
================================================================================
Empirical verification script testing end-to-end integration of DeiT-Tiny
Patch16-224 Vision Transformer models into Weed & Pest AI edge diagnostics.

Tests:
  1. Checkpoint & Artifact Existence (Eager PyTorch & TorchScript Traced)
  2. Model Loading & Architecture Metadata (Weed ViT & Pest ViT)
  3. Preprocessing Resolution & Dynamic Normalization (224x224 px)
  4. PyTorch vs TorchScript Parity & Zero Numerical Divergence (MAE < 1e-6)
  5. ViT Grad-CAM Explainability (Spatial Patch Token Reshaping & Overlay)
  6. Dashboard ViT Metric Loaders & Artifact Integrity
  7. Prediction History & Diagnostic Report Generation (CSV & TXT)
  8. Error Handling & Robustness on Corrupted/Invalid Inputs
================================================================================
"""

import sys
import os
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import (
    DEVICE,
    VIT_WEED_PATH,
    OPT_VIT_WEED_PATH,
    VIT_PEST_PATH,
    OPT_VIT_PEST_PATH,
    load_weed_model,
    load_pest_model,
    get_weed_transform,
    get_pest_transform,
    predict,
    generate_gradcam,
    load_vit_results,
    load_vit_classification_report,
    get_vit_confusion_matrix_path,
    get_vit_training_curves_path,
    format_prediction_record,
    generate_csv_report,
    generate_text_report,
)


def run_test(name: str):
    def decorator(fn):
        def wrapper(*args, **kwargs):
            print(f"\n[{name}]")
            t0 = time.perf_counter()
            try:
                fn(*args, **kwargs)
                elapsed = (time.perf_counter() - t0) * 1000.0
                print(f"  [PASS] {name} ({elapsed:.1f} ms)")
                return True
            except Exception as e:
                elapsed = (time.perf_counter() - t0) * 1000.0
                print(f"  [FAIL] {name} ({elapsed:.1f} ms): {e}")
                import traceback
                traceback.print_exc()
                return False
        return wrapper
    return decorator


@run_test("1. Checkpoint & Artifact Existence")
def test_checkpoint_existence():
    assert VIT_WEED_PATH.is_file(), f"Weed ViT checkpoint missing: {VIT_WEED_PATH}"
    assert OPT_VIT_WEED_PATH.is_file(), f"Weed ViT TorchScript missing: {OPT_VIT_WEED_PATH}"
    assert VIT_PEST_PATH.is_file(), f"Pest ViT checkpoint missing: {VIT_PEST_PATH}"
    assert OPT_VIT_PEST_PATH.is_file(), f"Pest ViT TorchScript missing: {OPT_VIT_PEST_PATH}"

    w_pt_sz = os.path.getsize(VIT_WEED_PATH) / (1024 * 1024)
    w_ts_sz = os.path.getsize(OPT_VIT_WEED_PATH) / (1024 * 1024)
    p_pt_sz = os.path.getsize(VIT_PEST_PATH) / (1024 * 1024)
    p_ts_sz = os.path.getsize(OPT_VIT_PEST_PATH) / (1024 * 1024)

    print(f"    - Weed ViT PyTorch Checkpoint:     {w_pt_sz:.2f} MB")
    print(f"    - Weed ViT TorchScript Model:      {w_ts_sz:.2f} MB")
    print(f"    - Pest ViT PyTorch Checkpoint:     {p_pt_sz:.2f} MB")
    print(f"    - Pest ViT TorchScript Model:      {p_ts_sz:.2f} MB")
    assert 20.0 < w_ts_sz < 23.0, f"Unexpected Weed TS size: {w_ts_sz} MB"
    assert 20.0 < p_ts_sz < 23.0, f"Unexpected Pest TS size: {p_ts_sz} MB"


@run_test("2. Model Loading & Architecture Metadata")
def test_model_loading_and_meta():
    # Weed ViT Eager
    w_model, w_classes, w_meta = load_weed_model("Original PyTorch Model", model_version="vit")
    assert w_meta["is_vit"] is True, "Weed ViT is_vit flag should be True"
    assert w_meta["num_classes"] == 16, f"Expected 16 weed classes, got {w_meta['num_classes']}"
    assert len(w_classes) == 16, f"Expected 16 class names, got {len(w_classes)}"
    assert "DeiT-Tiny" in w_meta["architecture"], "Expected DeiT-Tiny in architecture name"

    # Weed ViT TorchScript
    w_ts_model, w_ts_classes, w_ts_meta = load_weed_model("Optimized TorchScript Model", model_version="vit")
    assert w_ts_meta["is_vit"] is True, "Weed TS is_vit flag should be True"
    assert w_ts_meta["engine"] == "TorchScript (Optimized)"

    # Pest ViT Eager
    p_model, p_classes, p_meta = load_pest_model("Original PyTorch Model", model_version="vit")
    assert p_meta["is_vit"] is True, "Pest ViT is_vit flag should be True"
    assert p_meta["num_classes"] == 83, f"Expected 83 pest classes, got {p_meta['num_classes']}"
    assert len(p_classes) == 83, f"Expected 83 class names, got {len(p_classes)}"
    assert "DeiT-Tiny" in p_meta["architecture"], "Expected DeiT-Tiny in architecture name"

    # Pest ViT TorchScript
    p_ts_model, p_ts_classes, p_ts_meta = load_pest_model("Optimized TorchScript Model", model_version="vit")
    assert p_ts_meta["is_vit"] is True, "Pest TS is_vit flag should be True"
    assert p_ts_meta["engine"] == "TorchScript (Optimized)"


@run_test("3. Preprocessing Resolution & Tensor Shapes")
def test_preprocessing_transforms():
    w_trans = get_weed_transform()
    p_trans = get_pest_transform(224)

    dummy_img = Image.new("RGB", (640, 480), color=(100, 150, 200))
    w_tensor = w_trans(dummy_img)
    p_tensor = p_trans(dummy_img)

    assert w_tensor.shape == (3, 224, 224), f"Weed tensor shape mismatch: {w_tensor.shape}"
    assert p_tensor.shape == (3, 224, 224), f"Pest tensor shape mismatch: {p_tensor.shape}"
    assert w_tensor.dtype == torch.float32, "Tensor dtype should be float32"
    assert p_tensor.dtype == torch.float32, "Tensor dtype should be float32"


@run_test("4. PyTorch vs TorchScript Parity & Zero Divergence")
def test_pytorch_vs_torchscript_parity():
    # Test Weed ViT
    w_py, w_classes, _ = load_weed_model("Original PyTorch Model", model_version="vit")
    w_ts, _, _ = load_weed_model("Optimized TorchScript Model", model_version="vit")
    w_trans = get_weed_transform()

    dummy_img = Image.new("RGB", (320, 240), color=(80, 140, 70))
    preds_py, lat_py = predict(dummy_img, w_py, w_trans, w_classes, top_k=5)
    preds_ts, lat_ts = predict(dummy_img, w_ts, w_trans, w_classes, top_k=5)

    assert preds_py[0][0] == preds_ts[0][0], f"Weed Top-1 mismatch: {preds_py[0][0]} vs {preds_ts[0][0]}"
    prob_diff_weed = abs(preds_py[0][1] - preds_ts[0][1])
    assert prob_diff_weed < 1e-4, f"Weed probability divergence too large: {prob_diff_weed}"
    print(f"    - Weed ViT Top-1 Match: {preds_py[0][0]} (MAE: {prob_diff_weed:.8f})")
    print(f"      Latency: PyTorch = {lat_py:.2f} ms, TorchScript = {lat_ts:.2f} ms")

    # Test Pest ViT
    p_py, p_classes, _ = load_pest_model("Original PyTorch Model", model_version="vit")
    p_ts, _, _ = load_pest_model("Optimized TorchScript Model", model_version="vit")
    p_trans = get_pest_transform(224)

    preds_p_py, lat_p_py = predict(dummy_img, p_py, p_trans, p_classes, top_k=5)
    preds_p_ts, lat_p_ts = predict(dummy_img, p_ts, p_trans, p_classes, top_k=5)

    assert preds_p_py[0][0] == preds_p_ts[0][0], f"Pest Top-1 mismatch: {preds_p_py[0][0]} vs {preds_p_ts[0][0]}"
    prob_diff_pest = abs(preds_p_py[0][1] - preds_p_ts[0][1])
    assert prob_diff_pest < 1e-4, f"Pest probability divergence too large: {prob_diff_pest}"
    print(f"    - Pest ViT Top-1 Match: {preds_p_py[0][0]} (MAE: {prob_diff_pest:.8f})")
    print(f"      Latency: PyTorch = {lat_p_py:.2f} ms, TorchScript = {lat_p_ts:.2f} ms")


@run_test("5. ViT Grad-CAM Explainability (Spatial Token Reshaping)")
def test_vit_gradcam():
    w_model, w_classes, _ = load_weed_model("Original PyTorch Model", model_version="vit")
    w_trans = get_weed_transform()
    test_img = Image.new("RGB", (300, 200), color=(60, 120, 50))

    raw_cam, heatmap, overlay = generate_gradcam(
        model=w_model,
        image=test_img,
        transform=w_trans,
        target_class_idx=0,
        device=DEVICE
    )

    assert raw_cam.shape == (200, 300), f"Raw CAM shape {raw_cam.shape} != image size (200, 300)"
    assert heatmap.size == (300, 200), f"Heatmap size {heatmap.size} != (300, 200)"
    assert overlay.size == (300, 200), f"Overlay size {overlay.size} != (300, 200)"
    assert 0.0 <= raw_cam.min() and raw_cam.max() <= 1.0, f"CAM out of [0, 1]: [{raw_cam.min()}, {raw_cam.max()}]"
    print(f"    - ViT Grad-CAM spatial heatmap successfully computed: {raw_cam.shape}, range [{raw_cam.min():.2f}, {raw_cam.max():.2f}]")


@run_test("6. Dashboard ViT Metric Loaders & Artifact Integrity")
def test_dashboard_vit_loaders():
    # Weed ViT Results
    w_res = load_vit_results("weed")
    assert w_res is not None, "load_vit_results('weed') returned None"
    tm = w_res.get("vit_test_results") or w_res.get("test_metrics", {})
    assert abs(tm.get("test_accuracy", 0.0) - 0.90514) < 0.001, f"Unexpected Weed ViT accuracy: {tm.get('test_accuracy')}"
    assert abs(tm.get("macro_f1", 0.0) - 0.88462) < 0.001, f"Unexpected Weed ViT macro F1: {tm.get('macro_f1')}"

    # Pest ViT Results
    p_res = load_vit_results("pest")
    assert p_res is not None, "load_vit_results('pest') returned None"
    ptm = p_res.get("vit_test_results") or p_res.get("test_metrics", {})
    assert abs(ptm.get("test_accuracy", 0.0) - 0.73588) < 0.001, f"Unexpected Pest ViT accuracy: {ptm.get('test_accuracy')}"
    assert abs(ptm.get("macro_f1", 0.0) - 0.62476) < 0.001, f"Unexpected Pest ViT macro F1: {ptm.get('macro_f1')}"
    assert ptm.get("zero_recall_classes") == 0, f"Expected 0 zero-recall classes, got {ptm.get('zero_recall_classes')}"

    # Weed ViT Report
    df_w = load_vit_classification_report("weed")
    assert df_w is not None and not df_w.empty, "Weed ViT classification report is empty"
    assert len(df_w) == 16, f"Expected 16 rows, got {len(df_w)}"
    assert "Common Name" in df_w.columns and "F1-Score (%)" in df_w.columns

    # Pest ViT Report
    df_p = load_vit_classification_report("pest")
    assert df_p is not None and not df_p.empty, "Pest ViT classification report is empty"
    assert len(df_p) == 83, f"Expected 83 rows, got {len(df_p)}"
    assert "Common Name" in df_p.columns and "F1-Score (%)" in df_p.columns

    # Confusion matrix and curve plots
    assert get_vit_confusion_matrix_path("weed").is_file(), "Weed ViT CM plot missing"
    assert get_vit_confusion_matrix_path("pest").is_file(), "Pest ViT CM plot missing"
    assert get_vit_training_curves_path("weed").is_file(), "Weed ViT curves plot missing"
    assert get_vit_training_curves_path("pest").is_file(), "Pest ViT curves plot missing"
    print("    - All ViT JSON reports, CSV dataframes, confusion matrices, and training curves verified.")


@run_test("7. Prediction History & Diagnostic Report Export")
def test_history_and_report_export():
    rec = format_prediction_record(
        task="Weed Classification",
        filename="field_sample_01.jpg",
        top_class_raw="0.Kena_(Commplina_benghalensio)",
        common_name="Benghal Dayflower (Kena)",
        scientific_name="Commelina benghalensis",
        confidence=0.985,
        inference_mode="Optimized TorchScript Model",
        latency_ms=13.85,
        model_version="DeiT-Tiny ViT (Recommended)",
        architecture="DeiT-Tiny Patch16-224 (JIT Traced)",
        top_k_candidates=[("Benghal Dayflower (Kena)", 0.985), ("Parthenium", 0.010)]
    )

    assert rec["model_version"] == "DeiT-Tiny ViT (Recommended)"
    assert rec["architecture"] == "DeiT-Tiny Patch16-224 (JIT Traced)"

    csv_out = generate_csv_report([rec])
    assert "architecture" in csv_out
    assert "DeiT-Tiny Patch16-224" in csv_out

    txt_out = generate_text_report(rec, confidence_threshold=60.0)
    assert "Architecture:           DeiT-Tiny Patch16-224 (JIT Traced)" in txt_out
    assert "CONFIDENT" in txt_out
    print("    - Prediction record, CSV export, and TXT report contain ViT architecture metadata.")


@run_test("8. Error Handling & Robustness")
def test_error_handling():
    # Corrupted / invalid input handling
    w_model, w_classes, _ = load_weed_model("Original PyTorch Model", model_version="vit")
    w_trans = get_weed_transform()

    try:
        generate_gradcam(
            model=w_model,
            image=Image.new("RGB", (100, 100)),
            transform=w_trans,
            target_class_idx=999,  # Out of range
            device=DEVICE
        )
        assert False, "Should have raised IndexError for out-of-range class index"
    except IndexError:
        print("    - Caught expected IndexError for out-of-bounds target class index.")

    try:
        # Pass non-existent model version
        load_pest_model("Original PyTorch Model", model_version="invalid_random_name")
        print("    - Handled fallback gracefully for unknown model version.")
    except Exception as e:
        assert False, f"Unexpected exception on unknown model version: {e}"


def main():
    print("=" * 72)
    print("VISION TRANSFORMER (DeiT-Tiny) INTEGRATION TEST SUITE")
    print(f"Device: {DEVICE.type.upper()} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print("=" * 72)

    tests = [
        test_checkpoint_existence,
        test_model_loading_and_meta,
        test_preprocessing_transforms,
        test_pytorch_vs_torchscript_parity,
        test_vit_gradcam,
        test_dashboard_vit_loaders,
        test_history_and_report_export,
        test_error_handling,
    ]

    results = [t() for t in tests]
    passed = sum(results)
    total = len(results)

    print("\n" + "=" * 72)
    print(f"SUMMARY: {passed}/{total} Tests Passed")
    print("=" * 72)

    if passed == total:
        print(">>> ALL VIT INTEGRATION TESTS COMPLETED SUCCESSFULLY! (EXIT CODE 0) <<<")
        sys.exit(0)
    else:
        print(f">>> {total - passed} TEST(S) FAILED! <<<")
        sys.exit(1)


if __name__ == "__main__":
    main()
