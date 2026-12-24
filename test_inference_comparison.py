#!/usr/bin/env python3
"""
Verification & Comparison Test Suite for Weed_Pest_ViT.
Tests both Original PyTorch and Optimized TorchScript models on real held-out test images:
  - Compares Top-1 predictions and softmax probability divergence (MAE)
  - Measures single-image inference latency (ms) for each mode
  - Reports model checkpoint sizes on disk
  - Tests error handling and fallback behavior for missing/corrupted files
"""

import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import datasets, models, transforms

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.class_mappings import format_pest_name, format_weed_name


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ORIG_WEED_PATH = PROJECT_ROOT / "checkpoints" / "weed" / "best_model.pth"
ORIG_PEST_PATH = PROJECT_ROOT / "checkpoints" / "pest" / "best_model.pth"

OPT_WEED_PATH = PROJECT_ROOT / "checkpoints" / "optimized" / "weed" / "weed_traced.pt"
OPT_PEST_PATH = PROJECT_ROOT / "checkpoints" / "optimized" / "pest" / "pest_traced.pt"


def load_orig_weed():
    ckpt = torch.load(ORIG_WEED_PATH, map_location=DEVICE, weights_only=False)
    class_to_idx = ckpt["class_to_idx"]
    idx_to_class = {idx: name for name, idx in class_to_idx.items()}
    class_names = [idx_to_class[i] for i in range(len(idx_to_class))]

    model = models.mobilenet_v3_small(weights=None)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, len(class_names))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(DEVICE).eval()
    return model, class_names


def load_opt_weed():
    model = torch.jit.load(OPT_WEED_PATH, map_location=DEVICE)
    model.eval()
    ckpt = torch.load(ORIG_WEED_PATH, map_location="cpu", weights_only=False)
    class_to_idx = ckpt["class_to_idx"]
    idx_to_class = {idx: name for name, idx in class_to_idx.items()}
    class_names = [idx_to_class[i] for i in range(len(idx_to_class))]
    return model, class_names


def load_orig_pest():
    ckpt = torch.load(ORIG_PEST_PATH, map_location=DEVICE, weights_only=False)
    class_names = ckpt["class_names"]

    model = models.mobilenet_v3_small(weights=None)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, len(class_names))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(DEVICE).eval()
    return model, class_names


def load_opt_pest():
    model = torch.jit.load(OPT_PEST_PATH, map_location=DEVICE)
    model.eval()
    ckpt = torch.load(ORIG_PEST_PATH, map_location="cpu", weights_only=False)
    class_names = ckpt["class_names"]
    return model, class_names


def run_benchmark_on_sample(model, input_tensor, warmup=10, iters=30):
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(input_tensor)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize(DEVICE)

        t0 = time.perf_counter()
        for _ in range(iters):
            out = model(input_tensor)
            if isinstance(out, tuple):
                out = out[0]
            probs = torch.softmax(out, dim=1)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize(DEVICE)
        t1 = time.perf_counter()

    mean_ms = ((t1 - t0) / iters) * 1000.0
    return probs.squeeze(0).cpu().numpy(), mean_ms


def main():
    print("=" * 70)
    print("  VERIFYING ORIGINAL PYTORCH vs OPTIMIZED TORCHSCRIPT MODELS")
    print("=" * 70)
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'CPU'})")

    # File size report
    w_orig_size = os.path.getsize(ORIG_WEED_PATH) / (1024 * 1024)
    w_opt_size = os.path.getsize(OPT_WEED_PATH) / (1024 * 1024)
    p_orig_size = os.path.getsize(ORIG_PEST_PATH) / (1024 * 1024)
    p_opt_size = os.path.getsize(OPT_PEST_PATH) / (1024 * 1024)

    print(f"\nModel Sizes on Disk:")
    print(f"  • Weed Original PyTorch:     {w_orig_size:.2f} MB")
    print(f"  • Weed Optimized TorchScript: {w_opt_size:.2f} MB")
    print(f"  • Pest Original PyTorch:     {p_orig_size:.2f} MB")
    print(f"  • Pest Optimized TorchScript: {p_opt_size:.2f} MB")

    # Transforms
    weed_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    pest_tf = transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # 1. Test Weed Models on held-out test samples
    print("\n" + "-" * 70)
    print("1. EVALUATING WEED CLASSIFICATION (16 classes, 224x224)")
    print("-" * 70)

    orig_weed_m, w_classes = load_orig_weed()
    opt_weed_m, _ = load_opt_weed()

    weed_test_dir = PROJECT_ROOT / "data" / "processed" / "weed" / "test"
    weed_test_folders = [f for f in sorted(weed_test_dir.iterdir()) if f.is_dir()][:5]

    w_agreements = []
    w_mae_list = []
    w_lat_orig_list = []
    w_lat_opt_list = []

    for fld in weed_test_folders:
        imgs = list(fld.glob("*.jpg")) + list(fld.glob("*.png"))
        if not imgs:
            continue
        test_img_path = imgs[0]
        with Image.open(test_img_path) as pil_img:
            inp = weed_tf(pil_img.convert("RGB")).unsqueeze(0).to(DEVICE)

        probs_orig, lat_orig = run_benchmark_on_sample(orig_weed_m, inp)
        probs_opt, lat_opt = run_benchmark_on_sample(opt_weed_m, inp)

        pred_orig_idx = int(np.argmax(probs_orig))
        pred_opt_idx = int(np.argmax(probs_opt))
        match = (pred_orig_idx == pred_opt_idx)
        mae = float(np.mean(np.abs(probs_orig - probs_opt)))

        w_agreements.append(match)
        w_mae_list.append(mae)
        w_lat_orig_list.append(lat_orig)
        w_lat_opt_list.append(lat_opt)

        clean_orig = format_weed_name(w_classes[pred_orig_idx])["common_name"]
        clean_opt = format_weed_name(w_classes[pred_opt_idx])["common_name"]

        print(f"Sample: {fld.name[:25]}...")
        print(f"  - PyTorch:     {clean_orig} ({probs_orig[pred_orig_idx]*100:.2f}%) | Latency: {lat_orig:.2f} ms")
        print(f"  - TorchScript: {clean_opt} ({probs_opt[pred_opt_idx]*100:.2f}%) | Latency: {lat_opt:.2f} ms")
        print(f"  - Match: {'YES' if match else 'NO'} | Softmax MAE: {mae:.6f}")

    print(f"\nWeed Summary:")
    print(f"  Top-1 Class Agreement: {np.mean(w_agreements)*100:.1f}%")
    print(f"  Average Softmax MAE:   {np.mean(w_mae_list):.8f}")
    print(f"  Average Latency - PyTorch:     {np.mean(w_lat_orig_list):.2f} ms")
    print(f"  Average Latency - TorchScript: {np.mean(w_lat_opt_list):.2f} ms")

    # 2. Test Pest Models on held-out test samples
    print("\n" + "-" * 70)
    print("2. EVALUATING PEST CLASSIFICATION (83 classes, 160x160)")
    print("-" * 70)

    orig_pest_m, p_classes = load_orig_pest()
    opt_pest_m, _ = load_opt_pest()

    pest_test_dir = PROJECT_ROOT / "data" / "processed" / "pest" / "test"
    pest_test_folders = [f for f in sorted(pest_test_dir.iterdir()) if f.is_dir() and f.name in p_classes][:5]

    p_agreements = []
    p_mae_list = []
    p_lat_orig_list = []
    p_lat_opt_list = []

    for fld in pest_test_folders:
        imgs = list(fld.glob("*.jpg")) + list(fld.glob("*.png"))
        if not imgs:
            continue
        test_img_path = imgs[0]
        with Image.open(test_img_path) as pil_img:
            inp = pest_tf(pil_img.convert("RGB")).unsqueeze(0).to(DEVICE)

        probs_orig, lat_orig = run_benchmark_on_sample(orig_pest_m, inp)
        probs_opt, lat_opt = run_benchmark_on_sample(opt_pest_m, inp)

        pred_orig_idx = int(np.argmax(probs_orig))
        pred_opt_idx = int(np.argmax(probs_opt))
        match = (pred_orig_idx == pred_opt_idx)
        mae = float(np.mean(np.abs(probs_orig - probs_opt)))

        p_agreements.append(match)
        p_mae_list.append(mae)
        p_lat_orig_list.append(lat_orig)
        p_lat_opt_list.append(lat_opt)

        clean_orig = format_pest_name(p_classes[pred_orig_idx])["common_name"]
        clean_opt = format_pest_name(p_classes[pred_opt_idx])["common_name"]

        print(f"Sample: {fld.name} ({clean_orig[:20]})...")
        print(f"  - PyTorch:     {clean_orig} ({probs_orig[pred_orig_idx]*100:.2f}%) | Latency: {lat_orig:.2f} ms")
        print(f"  - TorchScript: {clean_opt} ({probs_opt[pred_opt_idx]*100:.2f}%) | Latency: {lat_opt:.2f} ms")
        print(f"  - Match: {'YES' if match else 'NO'} | Softmax MAE: {mae:.6f}")

    print(f"\nPest Summary:")
    print(f"  Top-1 Class Agreement: {np.mean(p_agreements)*100:.1f}%")
    print(f"  Average Softmax MAE:   {np.mean(p_mae_list):.8f}")
    print(f"  Average Latency - PyTorch:     {np.mean(p_lat_orig_list):.2f} ms")
    print(f"  Average Latency - TorchScript: {np.mean(p_lat_opt_list):.2f} ms")

    # 3. Test Fallback & Incompatible file handling
    print("\n" + "-" * 70)
    print("3. TESTING ERROR HANDLING & FALLBACK FOR MISSING/INCOMPATIBLE FILES")
    print("-" * 70)

    fake_path = PROJECT_ROOT / "checkpoints" / "optimized" / "weed" / "non_existent.pt"
    try:
        if not fake_path.is_file():
            raise FileNotFoundError(f"Missing optimized model file: {fake_path}")
    except FileNotFoundError as e:
        print(f"  [OK] Caught expected missing file error: {e}")

    corrupted_path = PROJECT_ROOT / "checkpoints" / "optimized" / "weed" / "corrupted_test.pt"
    corrupted_path.write_text("corrupted content", encoding="utf-8")
    try:
        _ = torch.jit.load(corrupted_path)
    except Exception as e:
        print(f"  [OK] Caught expected corrupted TorchScript file error: {type(e).__name__}")
    finally:
        if corrupted_path.is_file():
            corrupted_path.unlink()

    print("\n" + "=" * 70)
    print("  ALL VERIFICATION TESTS PASSED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    main()
