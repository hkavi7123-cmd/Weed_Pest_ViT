"""
================================================================================
Stage 9 Weed ViT Integration & End-to-End Verification Test Suite
================================================================================
Empirical test suite verifying integration of Stage 9 Optimized Weed ViT
(DeiT-Tiny Patch16-224, 94.13% test accuracy, 92.88% macro F1) into the
Weed & Pest AI Streamlit application (app.py).

Tests:
  1. Checkpoint & TorchScript Model Integrity (66.5 MB ckpt & 21.5 MB TorchScript)
  2. Model Loading & Architecture Metadata (Stage 9 JIT Traced & Eager)
  3. 3-Way Weed Model Selection & Switching (Stage 9 vs Original ViT vs Baseline CNN)
  4. Numerical Parity: PyTorch Eager vs TorchScript Traced (MAE < 1e-5)
  5. Single-Image Prediction & Top-5 Probabilities Pipeline
  6. Explainable AI: Grad-CAM on Stage 9 ViT (blocks[-1].norm1 Spatial Reshaping)
  7. Offline Air-Gapped Inference (Zero Network Calls via Socket Interception)
  8. Pest Classification Non-Regression (Pest ViT & P-1 Functionality Preserved)
  9. Stage 9 Reports & Metrics Loader Integrity
================================================================================
"""

import sys
import os
import json
import time
import socket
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
    ORIG_WEED_PATH,
    ORIG_PEST_PATH,
    P1_PEST_PATH,
    VIT_WEED_PATH,
    OPT_VIT_WEED_PATH,
    VIT_PEST_PATH,
    OPT_VIT_PEST_PATH,
    S9_WEED_PATH,
    S9_OPT_WEED_PATH,
    load_weed_model,
    load_pest_model,
    get_weed_class_names,
    get_pest_class_names,
    get_weed_transform,
    get_pest_transform,
    predict,
    generate_gradcam,
    load_stage9_results,
    load_stage9_classification_report,
    load_vit_results,
    load_p1_results,
    verify_checkpoints_exist,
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


@run_test("1. Checkpoint & TorchScript Model Integrity")
def test_checkpoint_integrity():
    assert S9_WEED_PATH.is_file(), f"Stage 9 Weed checkpoint missing: {S9_WEED_PATH}"
    assert S9_OPT_WEED_PATH.is_file(), f"Stage 9 Weed TorchScript missing: {S9_OPT_WEED_PATH}"

    s9_ckpt_sz = os.path.getsize(S9_WEED_PATH) / (1024 * 1024)
    s9_ts_sz = os.path.getsize(S9_OPT_WEED_PATH) / (1024 * 1024)

    print(f"    - Stage 9 PyTorch Checkpoint Size:  {s9_ckpt_sz:.2f} MB")
    print(f"    - Stage 9 TorchScript Model Size:   {s9_ts_sz:.2f} MB")

    assert 60.0 < s9_ckpt_sz < 72.0, f"Unexpected Stage 9 ckpt size: {s9_ckpt_sz:.2f} MB"
    assert 20.0 < s9_ts_sz < 23.0, f"Unexpected Stage 9 TS size: {s9_ts_sz:.2f} MB"

    classes = get_weed_class_names(S9_WEED_PATH)
    assert len(classes) == 16, f"Expected 16 weed classes, got {len(classes)}"
    print(f"    - Verified 16 Weed Classes preserved: {classes[:3]} ... {classes[-2:]}")


@run_test("2. Model Loading & Architecture Metadata")
def test_model_loading_and_metadata():
    # 1. Default TorchScript Load (Default mode in production)
    ts_model, ts_classes, ts_meta = load_weed_model(
        mode="Optimized TorchScript Model",
        model_version="stage9"
    )
    assert len(ts_classes) == 16
    assert ts_meta["engine"] == "TorchScript (Optimized)"
    assert "Stage 9" in ts_meta["model_version"]
    assert ts_meta["is_vit"] is True
    assert ts_meta["is_s9"] is True
    assert ts_meta["input_size"] == 224
    assert abs(ts_meta["test_accuracy"] - 0.941279) < 1e-4
    assert abs(ts_meta["test_macro_f1"] - 0.928836) < 1e-4
    assert ts_meta["fallback_used"] is False
    print(f"    - Stage 9 TorchScript Engine: {ts_meta['engine']}, Architecture: {ts_meta['architecture']}")

    # 2. PyTorch Eager Load
    pt_model, pt_classes, pt_meta = load_weed_model(
        mode="Original PyTorch Model",
        model_version="stage9"
    )
    assert len(pt_classes) == 16
    assert pt_meta["engine"] == "PyTorch (Original)"
    assert pt_meta["is_vit"] is True
    assert pt_meta["is_s9"] is True
    print(f"    - Stage 9 PyTorch Engine: {pt_meta['engine']}, Architecture: {pt_meta['architecture']}")


@run_test("3. 3-Way Weed Model Selection & Switching")
def test_three_way_model_selection():
    versions = [
        ("stage9", "Stage 9 Optimized Weed ViT", 0.941279, True),
        ("vit", "Original Weed ViT", 0.905142, True),
        ("baseline", "MobileNetV3-Small CNN", 0.7418, False),
    ]

    for ver_key, expected_label_sub, expected_acc, expected_vit in versions:
        model, classes, meta = load_weed_model("Original PyTorch Model", model_version=ver_key)
        assert expected_label_sub in meta["model_version"], f"Mismatch for {ver_key}: {meta['model_version']}"
        assert abs(meta["test_accuracy"] - expected_acc) < 1e-4, f"Acc mismatch for {ver_key}"
        assert meta["is_vit"] == expected_vit, f"is_vit mismatch for {ver_key}"
        print(f"    - Switch -> [{meta['model_version']}]: Acc={meta['test_accuracy']*100:.2f}%, F1={meta['test_macro_f1']*100:.2f}%, ViT={meta['is_vit']}")


@run_test("4. Numerical Parity: PyTorch Eager vs TorchScript Traced")
def test_numerical_parity():
    pt_model, _, _ = load_weed_model("Original PyTorch Model", model_version="stage9")
    ts_model, _, _ = load_weed_model("Optimized TorchScript Model", model_version="stage9")

    torch.manual_seed(42)
    dummy_input = torch.randn(1, 3, 224, 224, device=DEVICE)

    with torch.no_grad():
        pt_out = pt_model(dummy_input)
        if isinstance(pt_out, tuple):
            pt_out = pt_out[0]
        ts_out = ts_model(dummy_input)
        if isinstance(ts_out, tuple):
            ts_out = ts_out[0]

    pt_probs = torch.softmax(pt_out, dim=1).cpu().numpy()
    ts_probs = torch.softmax(ts_out, dim=1).cpu().numpy()

    mae = float(np.mean(np.abs(pt_probs - ts_probs)))
    max_diff = float(np.max(np.abs(pt_probs - ts_probs)))
    print(f"    - Probability MAE:      {mae:.10f}")
    print(f"    - Max Absolute Delta:   {max_diff:.10f}")
    assert mae < 1e-5, f"Numerical parity violation! MAE: {mae}"
    assert max_diff < 1e-4, f"Max diff violation! Max diff: {max_diff}"


@run_test("5. Single-Image Prediction & Top-5 Probabilities Pipeline")
def test_single_image_prediction():
    # Find a sample test image
    test_dir = PROJECT_ROOT / "data" / "processed" / "weed" / "test"
    sample_imgs = list(test_dir.glob("*/*.jpg")) + list(test_dir.glob("*/*.png")) + list(test_dir.glob("*/*.jpeg"))
    assert len(sample_imgs) > 0, f"No test images found in {test_dir}"
    sample_path = sample_imgs[0]
    expected_class = sample_path.parent.name
    print(f"    - Test Image: {sample_path.name} (True class: {expected_class})")

    pil_img = Image.open(sample_path).convert("RGB")
    transform = get_weed_transform()
    model, classes, meta = load_weed_model("Optimized TorchScript Model", model_version="stage9")

    predictions, latency_ms = predict(pil_img, model, transform, classes, top_k=5)

    assert len(predictions) == 5, f"Expected 5 predictions, got {len(predictions)}"
    prob_sum = sum(p[1] for p in predictions)
    assert 0.0 < prob_sum <= 1.0001, f"Invalid prob sum: {prob_sum}"
    top_pred_class, top_pred_prob = predictions[0]

    print(f"    - Top-1 Prediction: {top_pred_class} ({top_pred_prob*100.0:.2f}%)")
    print(f"    - Inference Latency: {latency_ms:.2f} ms")
    for i, (cls_name, prob) in enumerate(predictions, 1):
        print(f"      {i}. {cls_name}: {prob*100.0:.2f}%")


@run_test("6. Explainable AI: Grad-CAM on Stage 9 ViT")
def test_gradcam_on_stage9():
    test_dir = PROJECT_ROOT / "data" / "processed" / "weed" / "test"
    sample_imgs = list(test_dir.glob("*/*.jpg")) + list(test_dir.glob("*/*.png"))
    sample_path = sample_imgs[0]
    pil_img = Image.open(sample_path).convert("RGB")

    pt_model, classes, meta = load_weed_model("Original PyTorch Model", model_version="stage9")
    transform = get_weed_transform()

    # Target class 0
    raw_cam, heatmap_img, overlay_img = generate_gradcam(
        model=pt_model,
        image=pil_img,
        transform=transform,
        target_class_idx=0,
        device=DEVICE
    )

    assert raw_cam.shape == (pil_img.height, pil_img.width), f"Shape mismatch: {raw_cam.shape} vs {(pil_img.height, pil_img.width)}"
    assert 0.0 <= raw_cam.min() <= raw_cam.max() <= 1.0001, "CAM values out of [0, 1] bounds"
    assert isinstance(heatmap_img, Image.Image), "Heatmap must be PIL Image"
    assert isinstance(overlay_img, Image.Image), "Overlay must be PIL Image"
    assert heatmap_img.size == pil_img.size
    assert overlay_img.size == pil_img.size
    print(f"    - Grad-CAM Successfully generated for Stage 9 ViT: {heatmap_img.size} px")


@run_test("7. Offline Air-Gapped Inference")
def test_offline_airgapped_inference():
    # Block network requests at socket level
    orig_socket = socket.socket

    def guarded_socket(*args, **kwargs):
        raise RuntimeError("AIR-GAP VIOLATION: Network socket access attempted during offline inference!")

    socket.socket = guarded_socket

    try:
        # Load TorchScript model and execute prediction without internet
        ts_model, classes, meta = load_weed_model("Optimized TorchScript Model", model_version="stage9")
        transform = get_weed_transform()

        test_dir = PROJECT_ROOT / "data" / "processed" / "weed" / "test"
        sample_imgs = list(test_dir.glob("*/*.jpg")) + list(test_dir.glob("*/*.png"))
        pil_img = Image.open(sample_imgs[0]).convert("RGB")

        preds, latency = predict(pil_img, ts_model, transform, classes, top_k=5)
        assert len(preds) == 5
        print(f"    - Air-Gapped Inference Verified! Latency: {latency:.2f} ms (Socket blocked)")
    finally:
        socket.socket = orig_socket


@run_test("8. Pest Classification Non-Regression")
def test_pest_models_non_regression():
    # Verify Pest ViT
    p_vit, p_classes, p_meta = load_pest_model("Optimized TorchScript Model", model_version="vit")
    assert len(p_classes) == 83
    assert p_meta["is_vit"] is True
    print(f"    - Pest ViT intact: {p_meta['architecture']}, {len(p_classes)} classes")

    # Verify Pest P-1
    p_p1, p1_classes, p1_meta = load_pest_model("Optimized TorchScript Model", model_version="p1")
    assert len(p1_classes) == 83
    assert p1_meta["is_p1"] is True
    print(f"    - Pest P-1 intact: {p1_meta['architecture']}, {len(p1_classes)} classes")


@run_test("9. Stage 9 Reports & Metrics Loader Integrity")
def test_stage9_reports_integrity():
    res = load_stage9_results("weed")
    assert res is not None, "Failed to load reports/stage9_optimization/weed_stage9_results.json"
    tm = res.get("test_results", {})
    acc = tm.get("test_accuracy", 0.0)
    macro_f1 = tm.get("macro_f1", 0.0)

    print(f"    - Loaded Stage 9 Results: Test Acc = {acc*100:.2f}%, Macro F1 = {macro_f1*100:.2f}%")
    assert abs(acc - 0.941279) < 1e-4, f"Acc mismatch: {acc}"
    assert abs(macro_f1 - 0.928836) < 1e-4, f"F1 mismatch: {macro_f1}"

    df_report = load_stage9_classification_report("weed")
    assert df_report is not None and not df_report.empty, "Failed to load Stage 9 classification report CSV"
    print(f"    - Loaded Stage 9 Classification Report: {len(df_report)} rows")
    assert len(df_report) >= 16


if __name__ == "__main__":
    print("=" * 70)
    print("STAGE 9 WEED VIT INTEGRATION & VERIFICATION TEST SUITE")
    print(f"Execution Device: {DEVICE}")
    print("=" * 70)

    tests = [
        test_checkpoint_integrity,
        test_model_loading_and_metadata,
        test_three_way_model_selection,
        test_numerical_parity,
        test_single_image_prediction,
        test_gradcam_on_stage9,
        test_offline_airgapped_inference,
        test_pest_models_non_regression,
        test_stage9_reports_integrity,
    ]

    passed = 0
    for t in tests:
        if t():
            passed += 1

    print("\n" + "=" * 70)
    print(f"RESULTS: {passed}/{len(tests)} TESTS PASSED")
    print("=" * 70)
    if passed == len(tests):
        print("ALL STAGE 9 INTEGRATION VERIFICATION TESTS PASSED SUCCESSFULLY!")
        sys.exit(0)
    else:
        print("SOME INTEGRATION TESTS FAILED.")
        sys.exit(1)
