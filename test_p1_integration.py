"""
Automated Verification & Integration Test Suite for Experiment P-1 Pest Model.
Tests:
  1. Checkpoint loading for both P-1 (224px, ImageNet pretrained) and Baseline (160px, scratch).
  2. Preprocessing & resolution verification (224x224 for P-1, 160x160 for Baseline).
  3. Dynamic class mapping loading from respective checkpoints (never hardcoded).
  4. End-to-end inference & Top-K prediction validity across PyTorch and TorchScript.
  5. Grad-CAM visual explanation generation for both P-1 and Baseline models.
  6. Prediction history & CSV/TXT diagnostic reporting with model_version metadata (including backward compatibility).
  7. Error handling & fallback resilience (missing checkpoints, invalid class indices).
"""

import io
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from app import (
    DEVICE,
    ORIG_WEED_PATH,
    ORIG_PEST_PATH,
    P1_PEST_PATH,
    OPT_WEED_PATH,
    OPT_PEST_PATH,
    P1_OPT_PEST_PATH,
    get_pest_class_names,
    get_weed_class_names,
    get_pest_transform,
    get_weed_transform,
    load_weed_model,
    load_pest_model,
    predict,
    generate_gradcam,
    format_prediction_record,
    generate_csv_report,
    generate_text_report,
    verify_checkpoints_exist,
)


def test_checkpoints_loading():
    print("----------------------------------------------------------------------")
    print("1. TESTING CHECKPOINT LOADING (P-1, BASELINE, WEED)")
    print("----------------------------------------------------------------------")
    # 1.1 Verify all checkpoints exist
    ckpts_ok, errors = verify_checkpoints_exist()
    assert ckpts_ok, f"Checkpoints missing: {errors}"
    print("  [OK] All required checkpoints exist on disk.")

    # 1.2 P-1 PyTorch Model Loading
    p1_model, p1_classes, p1_meta = load_pest_model("Original PyTorch Model", model_version="p1")
    assert p1_meta["input_size"] == 224, f"Expected 224 input size for P-1, got {p1_meta['input_size']}"
    assert p1_meta["num_classes"] == 83, f"Expected 83 classes for P-1, got {p1_meta['num_classes']}"
    assert p1_meta["is_p1"] is True, "Expected is_p1 to be True"
    assert abs(p1_meta["test_accuracy"] - 0.739982) < 1e-4, f"Unexpected P-1 test accuracy: {p1_meta['test_accuracy']}"
    assert abs(p1_meta["test_macro_f1"] - 0.632389) < 1e-4, f"Unexpected P-1 macro F1: {p1_meta['test_macro_f1']}"
    print(f"  [OK] P-1 PyTorch Model: {p1_meta['architecture']}, {p1_meta['input_size']}px, Acc={p1_meta['test_accuracy']*100:.2f}%")

    # 1.3 P-1 TorchScript Model Loading
    p1_ts_model, p1_ts_classes, p1_ts_meta = load_pest_model("Optimized TorchScript Model", model_version="p1")
    assert p1_ts_meta["input_size"] == 224, f"Expected 224 for P-1 TS, got {p1_ts_meta['input_size']}"
    assert p1_ts_meta["engine"] == "TorchScript (Optimized)", f"Expected TorchScript engine, got {p1_ts_meta['engine']}"
    assert p1_ts_meta["fallback_used"] is False, "Expected native TorchScript load without fallback"
    print(f"  [OK] P-1 TorchScript Model: {p1_ts_meta['architecture']}, {p1_ts_meta['input_size']}px, Size={p1_ts_meta['file_size_mb']}MB")

    # 1.4 Baseline Pest PyTorch Model Loading
    base_model, base_classes, base_meta = load_pest_model("Original PyTorch Model", model_version="baseline")
    assert base_meta["input_size"] == 160, f"Expected 160 input size for Baseline, got {base_meta['input_size']}"
    assert base_meta["num_classes"] == 83, f"Expected 83 classes for Baseline, got {base_meta['num_classes']}"
    assert base_meta["is_p1"] is False, "Expected is_p1 to be False for baseline"
    assert abs(base_meta["test_accuracy"] - 0.4998) < 1e-3, f"Unexpected baseline accuracy: {base_meta['test_accuracy']}"
    print(f"  [OK] Baseline Pest Model: {base_meta['architecture']}, {base_meta['input_size']}px, Acc={base_meta['test_accuracy']*100:.2f}%")

    # 1.5 Baseline Pest TorchScript Loading
    base_ts_model, base_ts_classes, base_ts_meta = load_pest_model("Optimized TorchScript Model", model_version="baseline")
    assert base_ts_meta["input_size"] == 160, f"Expected 160 for Baseline TS, got {base_ts_meta['input_size']}"
    assert base_ts_meta["fallback_used"] is False, "Expected native Baseline TorchScript load without fallback"
    print(f"  [OK] Baseline Pest TorchScript: {base_ts_meta['input_size']}px, Size={base_ts_meta['file_size_mb']}MB")

    # 1.6 Weed Model Preservation
    weed_model, weed_classes, weed_meta = load_weed_model("Original PyTorch Model")
    assert weed_meta["input_size"] == 224, f"Expected 224 for Weed, got {weed_meta['input_size']}"
    assert weed_meta["num_classes"] == 16, f"Expected 16 classes for Weed, got {weed_meta['num_classes']}"
    assert abs(weed_meta["test_accuracy"] - 0.7418) < 1e-3, "Weed accuracy modified"
    print(f"  [OK] Weed Model Preserved: 16 classes, 224px, Acc={weed_meta['test_accuracy']*100:.2f}%")


def test_input_sizes_and_preprocessing():
    print("----------------------------------------------------------------------")
    print("2. TESTING DYNAMIC PREPROCESSING RESOLUTIONS (224x224 vs 160x160)")
    print("----------------------------------------------------------------------")
    dummy_img = Image.new("RGB", (500, 300), color=(100, 150, 200))

    # P-1 Transform (224px)
    tf_p1 = get_pest_transform(224)
    tensor_p1 = tf_p1(dummy_img)
    assert tensor_p1.shape == (3, 224, 224), f"Expected (3, 224, 224), got {tensor_p1.shape}"
    print("  [OK] P-1 Transform generates exact (3, 224, 224) tensor.")

    # Baseline Transform (160px)
    tf_base = get_pest_transform(160)
    tensor_base = tf_base(dummy_img)
    assert tensor_base.shape == (3, 160, 160), f"Expected (3, 160, 160), got {tensor_base.shape}"
    print("  [OK] Baseline Transform generates exact (3, 160, 160) tensor.")

    # Weed Transform (224px)
    tf_weed = get_weed_transform()
    tensor_weed = tf_weed(dummy_img)
    assert tensor_weed.shape == (3, 224, 224), f"Expected (3, 224, 224), got {tensor_weed.shape}"
    print("  [OK] Weed Transform generates exact (3, 224, 224) tensor.")


def test_class_mappings_from_checkpoints():
    print("----------------------------------------------------------------------")
    print("3. TESTING DYNAMIC CLASS MAPPING EXTRACTION (NEVER HARDCODED)")
    print("----------------------------------------------------------------------")
    # Verify extraction from P-1 checkpoint
    p1_classes = get_pest_class_names(P1_PEST_PATH)
    assert len(p1_classes) == 83, f"Expected 83 classes from P-1, got {len(p1_classes)}"
    assert p1_classes[0] == "class_0"
    assert p1_classes[-1] == "class_99"

    # Verify extraction from Baseline checkpoint
    base_classes = get_pest_class_names(ORIG_PEST_PATH)
    assert len(base_classes) == 83, f"Expected 83 classes from Baseline, got {len(base_classes)}"
    assert base_classes[0] == "class_0"
    assert base_classes[-1] == "class_99"

    # Verify default call routes correctly
    default_classes = get_pest_class_names()
    assert len(default_classes) == 83

    print(f"  [OK] Class names loaded dynamically from checkpoints ({len(p1_classes)} classes verified).")


def test_predictions_validity():
    print("----------------------------------------------------------------------")
    print("4. TESTING END-TO-END INFERENCE & PREDICTION VALIDITY")
    print("----------------------------------------------------------------------")
    test_dir = PROJECT_ROOT / "data/processed/pest/test"
    sample_files = list(test_dir.glob("*/*.jpg"))
    assert len(sample_files) > 0, "No sample pest images found"
    sample_img = Image.open(sample_files[0]).convert("RGB")

    # 4.1 P-1 PyTorch Prediction
    p1_model, p1_classes, p1_meta = load_pest_model("Original PyTorch Model", "p1")
    p1_tf = get_pest_transform(p1_meta["input_size"])
    preds_p1_py, lat_p1_py = predict(sample_img, p1_model, p1_tf, p1_classes, top_k=5)
    assert len(preds_p1_py) == 5
    top_c, top_p = preds_p1_py[0]
    assert top_c in p1_classes
    assert 0.0 < top_p <= 1.0
    assert lat_p1_py > 0.0
    print(f"  [OK] P-1 PyTorch Prediction: '{top_c}' ({top_p*100.2:.2f}%) in {lat_p1_py:.2f}ms")

    # 4.2 P-1 TorchScript Prediction
    p1_ts_model, p1_ts_classes, p1_ts_meta = load_pest_model("Optimized TorchScript Model", "p1")
    preds_p1_ts, lat_p1_ts = predict(sample_img, p1_ts_model, p1_tf, p1_ts_classes, top_k=5)
    assert preds_p1_ts[0][0] == top_c, f"P-1 TorchScript Top-1 diverged from PyTorch: {preds_p1_ts[0][0]} vs {top_c}"
    assert abs(preds_p1_ts[0][1] - top_p) < 1e-4, "Softmax probabilities diverged between PyTorch and TorchScript"
    print(f"  [OK] P-1 TorchScript matches PyTorch 100%: '{preds_p1_ts[0][0]}' ({preds_p1_ts[0][1]*100.2:.2f}%) in {lat_p1_ts:.2f}ms")

    # 4.3 Baseline PyTorch Prediction
    base_model, base_classes, base_meta = load_pest_model("Original PyTorch Model", "baseline")
    base_tf = get_pest_transform(base_meta["input_size"])
    preds_base, lat_base = predict(sample_img, base_model, base_tf, base_classes, top_k=5)
    assert preds_base[0][0] in base_classes
    print(f"  [OK] Baseline Prediction: '{preds_base[0][0]}' ({preds_base[0][1]*100.2:.2f}%) in {lat_base:.2f}ms")


def test_gradcam_both_models():
    print("----------------------------------------------------------------------")
    print("5. TESTING GRAD-CAM EXPLANATION FOR BOTH P-1 AND BASELINE MODELS")
    print("----------------------------------------------------------------------")
    # Test on a non-square test image (300 x 200)
    test_img = Image.new("RGB", (300, 200), color=(80, 140, 60))

    # 5.1 P-1 Grad-CAM (224px input)
    p1_model, p1_classes, p1_meta = load_pest_model("Original PyTorch Model", "p1")
    p1_tf = get_pest_transform(p1_meta["input_size"])
    raw_cam_p1, heat_p1, over_p1 = generate_gradcam(p1_model, test_img, p1_tf, target_class_idx=0, device=DEVICE)
    assert raw_cam_p1.shape == (200, 300), f"Expected (200, 300), got {raw_cam_p1.shape}"
    assert heat_p1.size == (300, 200)
    assert over_p1.size == (300, 200)
    assert 0.0 <= raw_cam_p1.min() <= raw_cam_p1.max() <= 1.0
    print("  [OK] P-1 Grad-CAM successfully generated with exact spatial dimensions (300x200).")

    # 5.2 Baseline Grad-CAM (160px input)
    base_model, base_classes, base_meta = load_pest_model("Original PyTorch Model", "baseline")
    base_tf = get_pest_transform(base_meta["input_size"])
    raw_cam_b, heat_b, over_b = generate_gradcam(base_model, test_img, base_tf, target_class_idx=0, device=DEVICE)
    assert raw_cam_b.shape == (200, 300), f"Expected (200, 300), got {raw_cam_b.shape}"
    assert heat_b.size == (300, 200)
    assert over_b.size == (300, 200)
    assert 0.0 <= raw_cam_b.min() <= raw_cam_b.max() <= 1.0
    print("  [OK] Baseline Grad-CAM successfully generated with exact spatial dimensions (300x200).")


def test_history_and_reports_with_model_version():
    print("----------------------------------------------------------------------")
    print("6. TESTING PREDICTION HISTORY & EXPORT WITH MODEL VERSION METADATA")
    print("----------------------------------------------------------------------")
    # 6.1 Record with model_version
    r1 = format_prediction_record(
        task="Pest Classification",
        filename="sample_pest_p1.jpg",
        top_class_raw="class_6",
        common_name="Rice Stemfly",
        scientific_name="Chlorops oryzae",
        confidence=0.8845,
        inference_mode="Optimized TorchScript Model",
        latency_ms=6.42,
        model_version="Improved P-1 Model (Recommended)",
        top_k_candidates=[("Rice Stemfly", 0.8845), ("Paddy Stem Borer", 0.0620)]
    )
    assert r1["model_version"] == "Improved P-1 Model (Recommended)"

    # 6.2 Backward compatibility: Record without model_version
    r2 = format_prediction_record(
        task="Weed Classification",
        filename="sample_weed.jpg",
        top_class_raw="0.Kena",
        common_name="Benghal Dayflower (Kena)",
        scientific_name="Commelina benghalensis",
        confidence=0.9520,
        inference_mode="Original PyTorch Model",
        latency_ms=12.10
    )
    assert r2["model_version"] == "N/A", f"Expected 'N/A' fallback, got {r2['model_version']}"

    # 6.3 CSV Report Generation and Round-Trip
    history = [r1, r2]
    csv_str = generate_csv_report(history)
    df = pd.read_csv(io.StringIO(csv_str))
    assert len(df) == 2
    assert "model_version" in df.columns, "model_version column missing from CSV"
    assert df.loc[0, "model_version"] == "Improved P-1 Model (Recommended)"
    # Note: pandas parses "N/A" as NaN by default in read_csv
    assert pd.isna(df.loc[1, "model_version"]) or str(df.loc[1, "model_version"]) in ["N/A", "nan"]
    print(f"  [OK] CSV report successfully exports and preserves model_version ({len(df)} records).")

    # 6.4 Text Report Generation
    txt_report = generate_text_report(r1, confidence_threshold=60.0)
    assert "Model Version:          Improved P-1 Model (Recommended)" in txt_report
    assert "Rice Stemfly" in txt_report
    print("  [OK] Formatted text report correctly embeds Model Version line.")


def test_error_handling_and_fallback():
    print("----------------------------------------------------------------------")
    print("7. TESTING ERROR HANDLING & GRACEFUL FALLBACK")
    print("----------------------------------------------------------------------")
    # 7.1 Missing checkpoint path error
    try:
        get_pest_class_names(Path("non_existent_checkpoint_file.pth"))
        assert False, "Should have raised FileNotFoundError"
    except FileNotFoundError:
        print("  [OK] Missing checkpoint correctly raises FileNotFoundError.")

    # 7.2 Out of bounds class index in Grad-CAM
    p1_model, _, p1_meta = load_pest_model("Original PyTorch Model", "p1")
    p1_tf = get_pest_transform(p1_meta["input_size"])
    dummy_img = Image.new("RGB", (100, 100))
    try:
        generate_gradcam(p1_model, dummy_img, p1_tf, target_class_idx=999, device=DEVICE)
        assert False, "Should have raised IndexError for target_class_idx=999"
    except IndexError:
        print("  [OK] Out-of-range target class index correctly raises IndexError.")


if __name__ == "__main__":
    print("\n======================================================================")
    print("RUNNING P-1 INTEGRATION VERIFICATION TEST SUITE")
    print("======================================================================\n")
    test_checkpoints_loading()
    test_input_sizes_and_preprocessing()
    test_class_mappings_from_checkpoints()
    test_predictions_validity()
    test_gradcam_both_models()
    test_history_and_reports_with_model_version()
    test_error_handling_and_fallback()
    print("\n======================================================================")
    print("ALL P-1 INTEGRATION TESTS PASSED SUCCESSFULLY! (7/7)")
    print("======================================================================\n")
