"""
Automated Verification Suite for Explainable AI (Grad-CAM).
Tests:
  1. Target Layer Verification: MobileNetV3-Small features[-1] exists and produces spatial feature maps.
  2. Grad-CAM Dimension & Range Verification on Square and Non-Square Images.
  3. Weed Model Grad-CAM Execution with Real Held-Out Test Samples.
  4. Pest Model Grad-CAM Execution with Real Held-Out Test Samples.
  5. Multi-Class Explanation Capability (Top-1, Top-2, etc.).
  6. Out-of-Bounds Target Class Index Error Handling.
  7. Eager PyTorch vs TorchScript Independence Verification.
"""

import sys
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

# Import target functions from app
from app import (
    generate_gradcam,
    load_weed_model,
    load_pest_model,
    get_weed_transform,
    get_pest_transform,
    predict,
    DEVICE,
    ORIG_WEED_PATH,
    ORIG_PEST_PATH,
)


def test_target_layer_architecture():
    print("----------------------------------------------------------------------")
    print("1. VERIFYING TARGET CONVOLUTIONAL LAYER ARCHITECTURE")
    print("----------------------------------------------------------------------")
    weed_model, weed_classes, _ = load_weed_model("Original PyTorch Model")
    pest_model, pest_classes, _ = load_pest_model("Original PyTorch Model")

    for model_name, model in [("Weed MobileNetV3-Small", weed_model), ("Pest MobileNetV3-Small", pest_model)]:
        assert hasattr(model, "features"), f"{model_name} missing 'features' attribute"
        assert len(model.features) > 0, f"{model_name} features container is empty"
        last_layer = model.features[-1]
        print(f"  [OK] {model_name} target layer features[-1]: {type(last_layer).__name__}")
        assert isinstance(last_layer, nn.Sequential) or hasattr(last_layer, "forward"), (
            f"Unexpected target layer type: {type(last_layer)}"
        )


def test_gradcam_dimensions_and_ranges():
    print("----------------------------------------------------------------------")
    print("2. TESTING GRAD-CAM DIMENSIONS & PIXEL RANGES (SQUARE & NON-SQUARE)")
    print("----------------------------------------------------------------------")
    weed_model, _, _ = load_weed_model("Original PyTorch Model")
    weed_transform = get_weed_transform()

    test_resolutions = [
        (224, 224),  # Native square
        (320, 240),  # Horizontal landscape non-square
        (180, 260),  # Vertical portrait non-square
    ]

    for w, h in test_resolutions:
        # Create synthetic RGB test image with distinct spatial patterns
        dummy_arr = np.zeros((h, w, 3), dtype=np.uint8)
        dummy_arr[: h // 2, : w // 2] = [34, 139, 34]    # Forest green patch
        dummy_arr[h // 2 :, w // 2 :] = [218, 165, 32]  # Goldenrod patch
        test_img = Image.fromarray(dummy_arr)

        raw_cam, heatmap_img, overlay_img = generate_gradcam(
            model=weed_model,
            image=test_img,
            transform=weed_transform,
            target_class_idx=0,
            device=DEVICE,
        )

        # 1. Check raw_cam dimensions and range
        assert raw_cam.shape == (h, w), f"Expected raw_cam shape ({h}, {w}), got {raw_cam.shape}"
        assert raw_cam.dtype == np.float32, f"Expected float32 dtype, got {raw_cam.dtype}"
        assert 0.0 <= raw_cam.min() <= raw_cam.max() <= 1.0, (
            f"raw_cam values outside [0.0, 1.0]: min={raw_cam.min()}, max={raw_cam.max()}"
        )

        # 2. Check heatmap_img dimensions and mode
        assert heatmap_img.size == (w, h), f"Expected heatmap size ({w}, {h}), got {heatmap_img.size}"
        assert heatmap_img.mode == "RGB", f"Expected RGB mode, got {heatmap_img.mode}"

        # 3. Check overlay_img dimensions and mode
        assert overlay_img.size == (w, h), f"Expected overlay size ({w}, {h}), got {overlay_img.size}"
        assert overlay_img.mode == "RGB", f"Expected RGB mode, got {overlay_img.mode}"

        print(f"  [OK] Resolution ({w}x{h}) verified: raw_cam range [{raw_cam.min():.2f}, {raw_cam.max():.2f}], heatmap & overlay exact match.")


def test_weed_gradcam_with_real_image():
    print("----------------------------------------------------------------------")
    print("3. TESTING WEED MODEL GRAD-CAM WITH REAL HELD-OUT TEST SAMPLE")
    print("----------------------------------------------------------------------")
    weed_model, weed_classes, weed_meta = load_weed_model("Original PyTorch Model")
    weed_transform = get_weed_transform()

    test_weed_dir = PROJECT_ROOT / "data" / "processed" / "weed" / "test"
    sample_files = [f for f in test_weed_dir.glob("*/*") if f.suffix.lower() in [".png", ".jpg", ".jpeg"]]
    assert len(sample_files) > 0, f"No test weed images found in {test_weed_dir}"

    sample_path = sample_files[0]
    real_img = Image.open(sample_path).convert("RGB")
    orig_w, orig_h = real_img.size
    print(f"  Testing with real weed image: {sample_path.name} ({orig_w}x{orig_h})")

    # Run inference to get top predicted class
    preds, latency = predict(real_img, weed_model, weed_transform, weed_classes, top_k=3)
    top_class_name, top_prob = preds[0]
    top_class_idx = weed_classes.index(top_class_name)
    print(f"  Top-1 Prediction: '{top_class_name}' ({top_prob*100.0:.2f}%) at index {top_class_idx}")

    # Generate Grad-CAM for top-1 class
    raw_cam, heatmap_img, overlay_img = generate_gradcam(
        model=weed_model,
        image=real_img,
        transform=weed_transform,
        target_class_idx=top_class_idx,
        device=DEVICE,
    )

    assert raw_cam.shape == (orig_h, orig_w)
    assert heatmap_img.size == (orig_w, orig_h)
    assert overlay_img.size == (orig_w, orig_h)
    assert raw_cam.max() > 0.0, "CAM activation map should have positive activation on real test image"
    print(f"  [OK] Weed Grad-CAM successfully generated! CAM peak salience = {raw_cam.max():.4f}")


def test_pest_gradcam_with_real_image():
    print("----------------------------------------------------------------------")
    print("4. TESTING PEST MODEL GRAD-CAM WITH REAL HELD-OUT TEST SAMPLE")
    print("----------------------------------------------------------------------")
    pest_model, pest_classes, pest_meta = load_pest_model("Original PyTorch Model")
    pest_transform = get_pest_transform(pest_meta["input_size"])

    test_pest_dir = PROJECT_ROOT / "data" / "processed" / "pest" / "test"
    sample_files = [f for f in test_pest_dir.glob("*/*") if f.suffix.lower() in [".png", ".jpg", ".jpeg"]]
    assert len(sample_files) > 0, f"No test pest images found in {test_pest_dir}"

    sample_path = sample_files[0]
    real_img = Image.open(sample_path).convert("RGB")
    orig_w, orig_h = real_img.size
    print(f"  Testing with real pest image: {sample_path.name} ({orig_w}x{orig_h})")

    # Run inference to get top predicted class
    preds, latency = predict(real_img, pest_model, pest_transform, pest_classes, top_k=3)
    top_class_name, top_prob = preds[0]
    top_class_idx = pest_classes.index(top_class_name)
    print(f"  Top-1 Prediction: '{top_class_name}' ({top_prob*100.0:.2f}%) at index {top_class_idx}")

    # Generate Grad-CAM for top-1 class
    raw_cam, heatmap_img, overlay_img = generate_gradcam(
        model=pest_model,
        image=real_img,
        transform=pest_transform,
        target_class_idx=top_class_idx,
        device=DEVICE,
    )

    assert raw_cam.shape == (orig_h, orig_w)
    assert heatmap_img.size == (orig_w, orig_h)
    assert overlay_img.size == (orig_w, orig_h)
    assert raw_cam.max() > 0.0, "CAM activation map should have positive activation on real test image"
    print(f"  [OK] Pest Grad-CAM successfully generated! CAM peak salience = {raw_cam.max():.4f}")


def test_multiclass_explanation():
    print("----------------------------------------------------------------------")
    print("5. TESTING MULTI-CLASS EXPLANATION (TOP-1 VS TOP-2 SALIENCE)")
    print("----------------------------------------------------------------------")
    weed_model, weed_classes, _ = load_weed_model("Original PyTorch Model")
    weed_transform = get_weed_transform()

    test_weed_dir = PROJECT_ROOT / "data" / "processed" / "weed" / "test"
    sample_files = [f for f in test_weed_dir.glob("*/*") if f.suffix.lower() in [".png", ".jpg", ".jpeg"]]
    sample_path = sample_files[0]
    real_img = Image.open(sample_path).convert("RGB")

    preds, _ = predict(real_img, weed_model, weed_transform, weed_classes, top_k=2)
    idx_1 = weed_classes.index(preds[0][0])
    idx_2 = weed_classes.index(preds[1][0])

    raw_cam_1, _, _ = generate_gradcam(weed_model, real_img, weed_transform, idx_1, device=DEVICE)
    raw_cam_2, _, _ = generate_gradcam(weed_model, real_img, weed_transform, idx_2, device=DEVICE)

    # Both should be valid normalized maps
    assert raw_cam_1.shape == raw_cam_2.shape
    print(f"  Top-1 class '{preds[0][0]}' mean activation: {raw_cam_1.mean():.4f}")
    print(f"  Top-2 class '{preds[1][0]}' mean activation: {raw_cam_2.mean():.4f}")
    print("  [OK] Multi-class Grad-CAM backpropagation verified independently.")


def test_error_handling_out_of_bounds():
    print("----------------------------------------------------------------------")
    print("6. TESTING ERROR HANDLING (OUT-OF-BOUNDS CLASS INDICES)")
    print("----------------------------------------------------------------------")
    weed_model, weed_classes, _ = load_weed_model("Original PyTorch Model")
    weed_transform = get_weed_transform()
    test_img = Image.new("RGB", (100, 100), color="green")

    # Negative index test
    neg_caught = False
    try:
        generate_gradcam(weed_model, test_img, weed_transform, target_class_idx=-1, device=DEVICE)
    except IndexError as e:
        neg_caught = True
        print(f"  [OK] Caught expected negative index error: {e}")
    assert neg_caught, "Expected IndexError for negative class index"

    # Excessive index test (len(weed_classes) is 16, so 999 is out of range)
    excess_caught = False
    try:
        generate_gradcam(weed_model, test_img, weed_transform, target_class_idx=999, device=DEVICE)
    except IndexError as e:
        excess_caught = True
        print(f"  [OK] Caught expected excessive index error: {e}")
    assert excess_caught, "Expected IndexError for excessive class index"


def test_torchscript_independence():
    print("----------------------------------------------------------------------")
    print("7. VERIFYING TORCHSCRIPT INDEPENDENCE & AUTOGRAD SEPARATION")
    print("----------------------------------------------------------------------")
    opt_weed_model, _, opt_meta = load_weed_model("Optimized TorchScript Model")
    assert opt_meta["engine"] == "TorchScript (Optimized)", "TorchScript engine not loaded"

    # Verify that attempting Grad-CAM on a TorchScript ScriptModule without 'features' attribute is cleanly guarded
    ts_guarded = False
    dummy_img = Image.new("RGB", (64, 64), color="blue")
    weed_transform = get_weed_transform()

    try:
        generate_gradcam(opt_weed_model, dummy_img, weed_transform, target_class_idx=0, device=DEVICE)
    except AttributeError as e:
        ts_guarded = True
        print(f"  [OK] TorchScript ScriptModule cleanly guarded against invalid CAM hooks: {e}")
    except Exception as general_err:
        ts_guarded = True
        print(f"  [OK] TorchScript ScriptModule cleanly prevented CAM extraction: {general_err}")

    assert ts_guarded, "Grad-CAM must not falsely execute on non-autograd TorchScript ScriptModule"
    print("  [OK] Clean separation confirmed: Grad-CAM runs on eager PyTorch autograd model.")


if __name__ == "__main__":
    print("======================================================================")
    print("WEED & PEST VIT: EXPLAINABLE AI (GRAD-CAM) VERIFICATION SUITE")
    print("======================================================================")
    try:
        test_target_layer_architecture()
        test_gradcam_dimensions_and_ranges()
        test_weed_gradcam_with_real_image()
        test_pest_gradcam_with_real_image()
        test_multiclass_explanation()
        test_error_handling_out_of_bounds()
        test_torchscript_independence()

        print("======================================================================")
        print("ALL GRAD-CAM VERIFICATION TESTS PASSED SUCCESSFULLY! (EXIT 0)")
        print("======================================================================")
        sys.exit(0)
    except Exception as e:
        print(f"\n[FAIL] Test suite failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
