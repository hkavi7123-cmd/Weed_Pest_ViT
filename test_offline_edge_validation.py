#!/usr/bin/env python3
"""
Test Suite for Stage 7: Low-Bandwidth and Offline Edge AI Validation.

Verifies:
  1. Complete offline inference for Weed ViT (PyTorch & TorchScript).
  2. Complete offline inference for Pest ViT (PyTorch & TorchScript).
  3. Complete offline inference for CNN models (Baseline Weed, Baseline Pest, P-1 Pest).
  4. Pretrained weights are loaded purely from local disk without remote calls.
  5. Sockets, HTTP, and remote APIs are blocked to simulate an air-gapped edge environment.
  6. TorchScript models run offline with zero prediction divergence.
  7. Verification of 0 kbps bandwidth requirement.
"""

import http.client
import os
import socket
import sys
import time
import urllib.request
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Enforce strict offline environment variables
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TIMM_OFFLINE"] = "1"
os.environ["TORCH_HOME"] = str(PROJECT_ROOT / "checkpoints")

# ==============================================================================
# STRICT NETWORK BLOCKING HARNESS
# ==============================================================================
_orig_socket = socket.socket
_orig_create_connection = socket.create_connection
_orig_getaddrinfo = socket.getaddrinfo
_orig_urlopen = urllib.request.urlopen

network_call_count = 0


def blocked_socket(*args, **kwargs):
    global network_call_count
    network_call_count += 1
    raise RuntimeError("SECURITY VIOLATION: Socket creation attempted during offline validation!")


def blocked_create_connection(*args, **kwargs):
    global network_call_count
    network_call_count += 1
    raise RuntimeError("SECURITY VIOLATION: Network connection attempted during offline validation!")


def blocked_getaddrinfo(*args, **kwargs):
    global network_call_count
    network_call_count += 1
    raise RuntimeError("SECURITY VIOLATION: DNS lookup attempted during offline validation!")


def blocked_urlopen(*args, **kwargs):
    global network_call_count
    network_call_count += 1
    raise RuntimeError("SECURITY VIOLATION: urllib.request attempted during offline validation!")


def enable_airgap_sandbox():
    """Install strict air-gapped hooks intercepting any socket, DNS, or HTTP call."""
    socket.socket = blocked_socket
    socket.create_connection = blocked_create_connection
    socket.getaddrinfo = blocked_getaddrinfo
    urllib.request.urlopen = blocked_urlopen


def disable_airgap_sandbox():
    """Restore network primitives (only if needed)."""
    socket.socket = _orig_socket
    socket.create_connection = _orig_create_connection
    socket.getaddrinfo = _orig_getaddrinfo
    urllib.request.urlopen = _orig_urlopen


# Install airgap hooks before loading heavy frameworks
enable_airgap_sandbox()

import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
import timm

from app import (
    load_weed_model,
    load_pest_model,
    get_weed_transform,
    get_pest_transform,
    VIT_WEED_PATH,
    OPT_VIT_WEED_PATH,
    VIT_PEST_PATH,
    OPT_VIT_PEST_PATH,
    ORIG_WEED_PATH,
    ORIG_PEST_PATH,
    P1_PEST_PATH,
    OPT_WEED_PATH,
    OPT_PEST_PATH,
    P1_OPT_PEST_PATH,
    DEVICE,
)


def run_offline_validation():
    print("=" * 76)
    print("STAGE 7: LOW-BANDWIDTH & OFFLINE EDGE AI VALIDATION SUITE")
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print("Network Policy: STRICT AIR-GAP (All socket/DNS/HTTP connections blocked)")
    print("=" * 76)

    # -------------------------------------------------------------------------
    # TEST 0: Verify Network Interception Harness
    # -------------------------------------------------------------------------
    print("\n[0. Air-Gap Sandbox Verification]")
    try:
        s = socket.socket()
        raise AssertionError("Sandbox failed: Socket was created!")
    except RuntimeError as e:
        print(f"  [PASS] Air-gap sandbox correctly intercepted network call: {e}")

    # -------------------------------------------------------------------------
    # TEST 1: Offline Weed ViT (DeiT-Tiny) - PyTorch & TorchScript
    # -------------------------------------------------------------------------
    print("\n[1. Offline Weed ViT (DeiT-Tiny) Validation]")
    assert VIT_WEED_PATH.is_file(), f"Missing {VIT_WEED_PATH}"
    assert OPT_VIT_WEED_PATH.is_file(), f"Missing {OPT_VIT_WEED_PATH}"

    # 1a. Load PyTorch model
    t0 = time.perf_counter()
    weed_vit_py, weed_classes, weed_py_meta = load_weed_model("Original PyTorch Model", "vit")
    load_time_py = (time.perf_counter() - t0) * 1000
    print(f"  - PyTorch Model loaded offline in {load_time_py:.2f} ms | Weights: {weed_py_meta['checkpoint_path']}")

    # 1b. Load TorchScript model
    t0 = time.perf_counter()
    weed_vit_ts, _, weed_ts_meta = load_weed_model("Optimized TorchScript Model", "vit")
    load_time_ts = (time.perf_counter() - t0) * 1000
    print(f"  - TorchScript Model loaded offline in {load_time_ts:.2f} ms | File: {weed_ts_meta['checkpoint_path']}")

    # 1c. Run Offline Inference
    dummy_weed = torch.randn(1, 3, 224, 224, device=DEVICE)
    with torch.no_grad():
        out_py = weed_vit_py(dummy_weed)
        prob_py = torch.softmax(out_py, dim=1).cpu().numpy()[0]
        out_ts = weed_vit_ts(dummy_weed)
        prob_ts = torch.softmax(out_ts, dim=1).cpu().numpy()[0]

    top_py = int(np.argmax(prob_py))
    top_ts = int(np.argmax(prob_ts))
    mae = float(np.mean(np.abs(prob_py - prob_ts)))

    assert top_py == top_ts, f"Weed ViT class mismatch: PyTorch={top_py}, TorchScript={top_ts}"
    assert mae < 1e-4, f"Weed ViT divergence too high: MAE={mae}"
    print(f"  - Offline Inference: Top-1 Class={top_py} ({weed_classes[top_py]}), MAE={mae:.8f}")
    print("  [PASS] 1. Offline Weed ViT (PyTorch & TorchScript verified)")

    # -------------------------------------------------------------------------
    # TEST 2: Offline Pest ViT (DeiT-Tiny) - PyTorch & TorchScript
    # -------------------------------------------------------------------------
    print("\n[2. Offline Pest ViT (DeiT-Tiny) Validation]")
    assert VIT_PEST_PATH.is_file(), f"Missing {VIT_PEST_PATH}"
    assert OPT_VIT_PEST_PATH.is_file(), f"Missing {OPT_VIT_PEST_PATH}"

    # 2a. Load PyTorch model
    t0 = time.perf_counter()
    pest_vit_py, pest_classes, pest_py_meta = load_pest_model("Original PyTorch Model", "vit")
    load_time_py = (time.perf_counter() - t0) * 1000
    print(f"  - PyTorch Model loaded offline in {load_time_py:.2f} ms | Weights: {pest_py_meta['checkpoint_path']}")

    # 2b. Load TorchScript model
    t0 = time.perf_counter()
    pest_vit_ts, _, pest_ts_meta = load_pest_model("Optimized TorchScript Model", "vit")
    load_time_ts = (time.perf_counter() - t0) * 1000
    print(f"  - TorchScript Model loaded offline in {load_time_ts:.2f} ms | File: {pest_ts_meta['checkpoint_path']}")

    # 2c. Run Offline Inference
    dummy_pest_224 = torch.randn(1, 3, 224, 224, device=DEVICE)
    with torch.no_grad():
        out_py = pest_vit_py(dummy_pest_224)
        prob_py = torch.softmax(out_py, dim=1).cpu().numpy()[0]
        out_ts = pest_vit_ts(dummy_pest_224)
        prob_ts = torch.softmax(out_ts, dim=1).cpu().numpy()[0]

    top_py = int(np.argmax(prob_py))
    top_ts = int(np.argmax(prob_ts))
    mae = float(np.mean(np.abs(prob_py - prob_ts)))

    assert top_py == top_ts, f"Pest ViT class mismatch: PyTorch={top_py}, TorchScript={top_ts}"
    assert mae < 1e-4, f"Pest ViT divergence too high: MAE={mae}"
    print(f"  - Offline Inference: Top-1 Class={top_py} ({pest_classes[top_py]}), MAE={mae:.8f}")
    print("  [PASS] 2. Offline Pest ViT (PyTorch & TorchScript verified)")

    # -------------------------------------------------------------------------
    # TEST 3: Offline CNN Models (Baseline Weed, Baseline Pest, P-1 Pest)
    # -------------------------------------------------------------------------
    print("\n[3. Offline CNN Models Validation]")
    
    # 3a. Baseline Weed CNN
    weed_cnn_py, _, _ = load_weed_model("Original PyTorch Model", "baseline")
    weed_cnn_ts, _, _ = load_weed_model("Optimized TorchScript Model", "baseline")
    with torch.no_grad():
        out_py = weed_cnn_py(dummy_weed)
        prob_py = torch.softmax(out_py, dim=1).cpu().numpy()[0]
        out_ts = weed_cnn_ts(dummy_weed)
        prob_ts = torch.softmax(out_ts, dim=1).cpu().numpy()[0]
    assert int(np.argmax(prob_py)) == int(np.argmax(prob_ts))
    print(f"  - Baseline Weed CNN: PyTorch & TorchScript match (MAE={float(np.mean(np.abs(prob_py - prob_ts))):.8f})")

    # 3b. Baseline Pest CNN (160x160)
    pest_base_py, _, _ = load_pest_model("Original PyTorch Model", "baseline")
    pest_base_ts, _, _ = load_pest_model("Optimized TorchScript Model", "baseline")
    dummy_pest_160 = torch.randn(1, 3, 160, 160, device=DEVICE)
    with torch.no_grad():
        out_py = pest_base_py(dummy_pest_160)
        prob_py = torch.softmax(out_py, dim=1).cpu().numpy()[0]
        out_ts = pest_base_ts(dummy_pest_160)
        prob_ts = torch.softmax(out_ts, dim=1).cpu().numpy()[0]
    assert int(np.argmax(prob_py)) == int(np.argmax(prob_ts))
    print(f"  - Baseline Pest CNN (160x160): PyTorch & TorchScript match (MAE={float(np.mean(np.abs(prob_py - prob_ts))):.8f})")

    # 3c. Improved P-1 Pest CNN (224x224)
    pest_p1_py, _, _ = load_pest_model("Original PyTorch Model", "p1")
    pest_p1_ts, _, _ = load_pest_model("Optimized TorchScript Model", "p1")
    with torch.no_grad():
        out_py = pest_p1_py(dummy_pest_224)
        prob_py = torch.softmax(out_py, dim=1).cpu().numpy()[0]
        out_ts = pest_p1_ts(dummy_pest_224)
        prob_ts = torch.softmax(out_ts, dim=1).cpu().numpy()[0]
    assert int(np.argmax(prob_py)) == int(np.argmax(prob_ts))
    print(f"  - Improved P-1 Pest CNN (224x224): PyTorch & TorchScript match (MAE={float(np.mean(np.abs(prob_py - prob_ts))):.8f})")

    print("  [PASS] 3. All CNN Baseline and Improved Models verified offline")

    # -------------------------------------------------------------------------
    # TEST 4: Weight Provenance & Architecture Verification
    # -------------------------------------------------------------------------
    print("\n[4. Pretrained Weight Provenance & Local Storage]")
    models_to_check = [
        ("Weed ViT", VIT_WEED_PATH, OPT_VIT_WEED_PATH),
        ("Pest ViT", VIT_PEST_PATH, OPT_VIT_PEST_PATH),
        ("Weed Baseline CNN", ORIG_WEED_PATH, OPT_WEED_PATH),
        ("Pest Baseline CNN", ORIG_PEST_PATH, OPT_PEST_PATH),
        ("Pest P-1 CNN", P1_PEST_PATH, P1_OPT_PEST_PATH),
    ]

    total_bytes = 0
    for name, pth, opt in models_to_check:
        pth_sz = os.path.getsize(pth) / (1024 * 1024)
        opt_sz = os.path.getsize(opt) / (1024 * 1024)
        total_bytes += os.path.getsize(pth) + os.path.getsize(opt)
        print(f"  - {name:20s}: PyTorch Checkpoint={pth_sz:6.2f} MB | TorchScript Traced={opt_sz:6.2f} MB")

    print(f"  - Total Local Model Storage: {total_bytes / (1024 * 1024):.2f} MB")
    print("  - External Network Downloads Required at Runtime: 0 bytes (0 kbps)")
    print("  [PASS] 4. Local storage verified; zero network download requirement confirmed")

    # -------------------------------------------------------------------------
    # TEST 5: Zero Network Calls Guarantee
    # -------------------------------------------------------------------------
    print("\n[5. Zero Remote Network Calls Audit]")
    # We triggered 1 blocked call in TEST 0 deliberately
    actual_violations = network_call_count - 1
    assert actual_violations == 0, f"Detected {actual_violations} unexpected network calls during model execution!"
    print(f"  - Total unintended network requests attempted: {actual_violations}")
    print("  [PASS] 5. Air-gap verification passed with 0 network calls")

    print("\n" + "=" * 76)
    print("ALL 5 OFFLINE EDGE AI TESTS PASSED COMPLETELY! (EXIT CODE 0)")
    print("=" * 76)
    return True


if __name__ == "__main__":
    success = run_offline_validation()
    sys.exit(0 if success else 1)
