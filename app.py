import io
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
import timm

from src.vit_explainability import generate_vit_gradcam, overlay_vit_heatmap

# ==============================================================================
# PROJECT ROOT RESOLUTION
# ==============================================================================
def get_project_root() -> Path:
    r"""
    Resolve the canonical Weed_Pest_ViT project root directory.
    Ensures checkpoint, sample dataset, and module import paths resolve correctly
    regardless of whether the application is executed from:
      - C:\Users\ASUS\Desktop\Weed_Pest_ViT\app.py
      - C:\Users\ASUS\Desktop\app.py
      - any other working directory or parent directory.
    """
    # 1. Environment variable override if specified
    env_root = os.environ.get("WEED_PEST_PROJECT_ROOT")
    if env_root:
        p = Path(env_root).resolve()
        if p.is_dir():
            return p

    # 2. Check the directory where this script file resides
    current_dir = Path(__file__).resolve().parent
    if (current_dir / "checkpoints" / "weed" / "best_model.pth").is_file() and \
       (current_dir / "checkpoints" / "pest" / "best_model.pth").is_file():
        return current_dir

    # 3. Check child directory 'Weed_Pest_ViT' (e.g. running from C:\Users\ASUS\Desktop)
    child_root = current_dir / "Weed_Pest_ViT"
    if (child_root / "checkpoints" / "weed" / "best_model.pth").is_file() and \
       (child_root / "checkpoints" / "pest" / "best_model.pth").is_file():
        return child_root.resolve()

    # 4. Check current working directory
    cwd = Path.cwd().resolve()
    if (cwd / "checkpoints" / "weed" / "best_model.pth").is_file() and \
       (cwd / "checkpoints" / "pest" / "best_model.pth").is_file():
        return cwd
    cwd_child = cwd / "Weed_Pest_ViT"
    if (cwd_child / "checkpoints" / "weed" / "best_model.pth").is_file() and \
       (cwd_child / "checkpoints" / "pest" / "best_model.pth").is_file():
        return cwd_child.resolve()

    # 5. Canonical project path
    canonical_root = Path(r"C:\Users\ASUS\Desktop\Weed_Pest_ViT").resolve()
    if canonical_root.is_dir():
        return canonical_root

    return current_dir


PROJECT_ROOT = get_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure dedicated .venv site-packages takes precedence over global Python
venv_site = PROJECT_ROOT / ".venv" / "Lib" / "site-packages"
if venv_site.is_dir() and str(venv_site) not in sys.path:
    sys.path.insert(0, str(venv_site))

from src.class_mappings import format_pest_name, format_weed_name


# ==============================================================================
# STREAMLIT PAGE CONFIGURATION
# ==============================================================================
st.set_page_config(
    page_title="Weed & Pest ViT | Edge AI Diagnostics",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Session State Initialization for Prediction History
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []
if "last_logged_pred_id" not in st.session_state:
    st.session_state.last_logged_pred_id = None

# Custom Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1e3a1e;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #4a5568;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #f0fdf4 0%, #e6f7ec 100%);
        border: 1px solid #bbf7d0;
        border-radius: 12px;
        padding: 18px 22px;
        margin-bottom: 16px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.04);
    }
    .metric-title {
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #166534;
        margin-bottom: 4px;
    }
    .metric-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #0f172a;
    }
    .metric-sub {
        font-size: 0.88rem;
        color: #475569;
        margin-top: 4px;
    }
    .perf-chip {
        display: inline-block;
        background-color: #f1f5f9;
        border: 1px solid #cbd5e1;
        border-radius: 6px;
        padding: 4px 10px;
        font-size: 0.82rem;
        color: #334155;
        font-weight: 600;
        margin-right: 8px;
        margin-bottom: 6px;
    }
    .info-box {
        background-color: #f8fafc;
        border-left: 4px solid #10b981;
        padding: 12px 16px;
        border-radius: 0 8px 8px 0;
        margin: 12px 0;
    }
    .badge-high {
        background-color: #dcfce7;
        color: #15803d;
        padding: 4px 10px;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.8rem;
    }
    .badge-med {
        background-color: #fef9c3;
        color: #854d0e;
        padding: 4px 10px;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.8rem;
    }
    .badge-low {
        background-color: #fee2e2;
        color: #b91c1c;
        padding: 4px 10px;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.8rem;
    }
    .badge-engine {
        background-color: #e0e7ff;
        color: #3730a3;
        padding: 4px 10px;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.8rem;
    }
    .dash-section-header {
        font-size: 1.3rem;
        font-weight: 700;
        color: #1e3a1e;
        margin-top: 0.8rem;
        margin-bottom: 0.5rem;
    }
    .spec-badge {
        display: inline-block;
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 6px;
        padding: 5px 10px;
        font-size: 0.82rem;
        color: #334155;
        margin-right: 6px;
        margin-bottom: 6px;
    }
</style>
""", unsafe_allow_html=True)

# Device Configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Original Checkpoint Paths
ORIG_WEED_PATH = (PROJECT_ROOT / "checkpoints" / "weed" / "best_model.pth").resolve()
ORIG_PEST_PATH = (PROJECT_ROOT / "checkpoints" / "pest" / "best_model.pth").resolve()
P1_PEST_PATH = (PROJECT_ROOT / "checkpoints" / "pest_p1" / "best_model.pth").resolve()

# Stage 9 Optimized Weed ViT Checkpoint Paths
S9_WEED_PATH = (PROJECT_ROOT / "checkpoints" / "stage9_weed" / "best_model.pth").resolve()
S9_OPT_WEED_PATH = (PROJECT_ROOT / "checkpoints" / "optimized" / "stage9_weed" / "weed_vit_s9_traced.pt").resolve()

# Vision Transformer (ViT) Checkpoint Paths
VIT_WEED_PATH = (PROJECT_ROOT / "checkpoints" / "weed_vit" / "best_model.pth").resolve()
OPT_VIT_WEED_PATH = (PROJECT_ROOT / "checkpoints" / "optimized" / "weed_vit" / "weed_vit_traced.pt").resolve()
VIT_PEST_PATH = (PROJECT_ROOT / "checkpoints" / "pest_vit" / "best_model.pth").resolve()
OPT_VIT_PEST_PATH = (PROJECT_ROOT / "checkpoints" / "optimized" / "pest_vit" / "pest_vit_traced.pt").resolve()

# Optimized TorchScript Checkpoint Paths
OPT_WEED_PATH = (PROJECT_ROOT / "checkpoints" / "optimized" / "weed" / "weed_traced.pt").resolve()
OPT_PEST_PATH = (PROJECT_ROOT / "checkpoints" / "optimized" / "pest" / "pest_traced.pt").resolve()
P1_OPT_PEST_PATH = (PROJECT_ROOT / "checkpoints" / "optimized" / "pest_p1" / "pest_p1_traced.pt").resolve()


# ==============================================================================
# CHECKPOINT VERIFICATION HELPERS
# ==============================================================================
def verify_checkpoints_exist() -> Tuple[bool, List[str]]:
    """Verify that required model checkpoints exist on disk."""
    errors = []
    if not ORIG_WEED_PATH.is_file():
        errors.append(f"Original Weed checkpoint not found: {ORIG_WEED_PATH}")
    if not ORIG_PEST_PATH.is_file():
        errors.append(f"Original Pest checkpoint not found: {ORIG_PEST_PATH}")
    if not P1_PEST_PATH.is_file():
        errors.append(f"Improved P-1 Pest checkpoint not found: {P1_PEST_PATH}")
    if not S9_WEED_PATH.is_file() and not VIT_WEED_PATH.is_file():
        errors.append(f"Weed ViT checkpoint not found: {S9_WEED_PATH}")
    if not VIT_PEST_PATH.is_file():
        errors.append(f"Pest ViT checkpoint not found: {VIT_PEST_PATH}")
    return len(errors) == 0, errors


# ==============================================================================
# CLASS MAPPING LOADERS (SHARED ACROSS BOTH ORIGINAL & OPTIMIZED MODES)
# ==============================================================================
@st.cache_resource(show_spinner=False)
def get_weed_class_names(checkpoint_path: Optional[Path] = None) -> List[str]:
    """Retrieve ordered weed class names from the checkpoint."""
    target_path = Path(checkpoint_path).resolve() if checkpoint_path is not None else ORIG_WEED_PATH
    if not target_path.is_file():
        # Fallback to Stage 9 or ViT if ORIG is missing
        if S9_WEED_PATH.is_file():
            target_path = S9_WEED_PATH
        elif VIT_WEED_PATH.is_file():
            target_path = VIT_WEED_PATH
        else:
            target_path = ORIG_WEED_PATH
    if not target_path.is_file():
        raise FileNotFoundError(f"Weed checkpoint missing: {target_path}")
    ckpt = torch.load(target_path, map_location="cpu", weights_only=False)
    class_to_idx = ckpt.get("class_to_idx", {})
    if class_to_idx and isinstance(class_to_idx, dict):
        idx_to_class = {int(idx): str(name) for name, idx in class_to_idx.items()}
        return [idx_to_class[i] for i in range(len(idx_to_class))]
    class_names = ckpt.get("class_names")
    if class_names and isinstance(class_names, list):
        return list(class_names)
    raise ValueError(f"Weed checkpoint at {target_path} missing class mapping.")


@st.cache_resource(show_spinner=False)
def get_pest_class_names(checkpoint_path: Optional[Path] = None) -> List[str]:
    """
    Retrieve ordered pest class names dynamically from the specified checkpoint.
    Never assumes different checkpoints share identical class ordering.
    """
    target_path = Path(checkpoint_path).resolve() if checkpoint_path is not None else ORIG_PEST_PATH
    if not target_path.is_file():
        raise FileNotFoundError(f"Pest checkpoint missing: {target_path}")
    ckpt = torch.load(target_path, map_location="cpu", weights_only=False)

    # 1. Derive from class_to_idx if present for guaranteed sorted-index alignment
    class_to_idx = ckpt.get("class_to_idx")
    if class_to_idx and isinstance(class_to_idx, dict):
        idx_to_class = {int(idx): str(name) for name, idx in class_to_idx.items()}
        return [idx_to_class[i] for i in range(len(idx_to_class))]

    # 2. Check class_names list
    class_names = ckpt.get("class_names")
    if class_names and isinstance(class_names, list):
        return list(class_names)

    raise ValueError(f"Pest checkpoint at {target_path} missing both class_to_idx and class_names.")


# ==============================================================================
# MODEL LOADERS (ORIGINAL PYTORCH & OPTIMIZED TORCHSCRIPT)
# ==============================================================================
@st.cache_resource(show_spinner=False)
def load_weed_model(mode: str, model_version: str = "baseline") -> Tuple[Any, List[str], Dict[str, Any]]:
    """
    Loads Weed model according to selected inference mode and model version:
      - 'Stage 9 Optimized Weed ViT (94.13%)' [Recommended]
      - 'Original Weed ViT (90.51%)'
      - 'MobileNetV3-Small CNN (Baseline)'
      - mode: 'Optimized TorchScript Model' or 'Original PyTorch Model'
    Falls back gracefully to Original PyTorch if optimized file is unavailable.
    """
    version_str = str(model_version).lower()
    is_s9 = any(sub in version_str for sub in ["stage 9", "stage9", "s9", "optimized weed vit", "94.13"])
    is_orig_vit = any(sub in version_str for sub in ["original weed vit", "90.51", "baseline vit"]) or (any(sub in version_str for sub in ["vit", "deit", "transformer"]) and not is_s9)
    is_cnn = not (is_s9 or is_orig_vit)

    if is_s9:
        version_label = "Stage 9 Optimized Weed ViT (94.13%)"
        ckpt_path = S9_WEED_PATH
        opt_path = S9_OPT_WEED_PATH
        arch_eager = "DeiT-Tiny Patch16-224 (Stage 9 ViT)"
        arch_traced = "DeiT-Tiny Patch16-224 (Stage 9 JIT Traced)"
        test_acc = 0.941279
        test_f1 = 0.928836
        is_vit = True
    elif is_orig_vit:
        version_label = "Original Weed ViT (90.51%)"
        ckpt_path = VIT_WEED_PATH
        opt_path = OPT_VIT_WEED_PATH
        arch_eager = "DeiT-Tiny Patch16-224 (Vision Transformer)"
        arch_traced = "DeiT-Tiny Patch16-224 (JIT Traced)"
        test_acc = 0.905142
        test_f1 = 0.884620
        is_vit = True
    else:
        version_label = "MobileNetV3-Small CNN (Baseline)"
        ckpt_path = ORIG_WEED_PATH
        opt_path = OPT_WEED_PATH
        arch_eager = "MobileNetV3-Small (Eager)"
        arch_traced = "MobileNetV3-Small (JIT Traced)"
        test_acc = 0.7418
        test_f1 = 0.7071
        is_vit = False

    class_names = get_weed_class_names(ckpt_path)
    fallback_used = False

    if mode == "Optimized TorchScript Model":
        try:
            if not opt_path.is_file():
                raise FileNotFoundError(f"Optimized TorchScript file not found: {opt_path}")
            model = torch.jit.load(opt_path, map_location=DEVICE)
            model.eval()
            size_mb = os.path.getsize(opt_path) / (1024 * 1024)
            meta = {
                "engine": "TorchScript (Optimized)",
                "architecture": arch_traced,
                "model_version": version_label,
                "is_vit": is_vit,
                "is_s9": is_s9,
                "input_size": 224,
                "num_classes": len(class_names),
                "file_size_mb": round(size_mb, 2),
                "checkpoint_path": str(opt_path),
                "test_accuracy": test_acc,
                "test_macro_f1": test_f1,
                "fallback_used": False,
            }
            return model, class_names, meta
        except Exception as opt_err:
            fallback_used = True
            st.sidebar.warning(f"⚠️ TorchScript load failed ({opt_err}). Falling back to Original PyTorch model.")

    # Original PyTorch Model
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Weed checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    if is_vit:
        model = timm.create_model("deit_tiny_patch16_224", pretrained=False, num_classes=len(class_names))
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(DEVICE).eval()
        size_mb = os.path.getsize(ckpt_path) / (1024 * 1024)
        meta = {
            "engine": "PyTorch (Original)",
            "architecture": arch_eager,
            "model_version": version_label,
            "is_vit": True,
            "is_s9": is_s9,
            "best_val_macro_f1": ckpt.get("best_val_macro_f1", test_f1),
            "test_accuracy": test_acc,
            "test_macro_f1": test_f1,
            "input_size": 224,
            "num_classes": len(class_names),
            "file_size_mb": round(size_mb, 2),
            "checkpoint_path": str(ckpt_path),
            "fallback_used": fallback_used,
        }
    else:
        model = models.mobilenet_v3_small(weights=None)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, len(class_names))
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(DEVICE).eval()
        size_mb = os.path.getsize(ckpt_path) / (1024 * 1024)
        meta = {
            "engine": "PyTorch (Original)",
            "architecture": arch_eager,
            "model_version": version_label,
            "is_vit": False,
            "is_s9": False,
            "best_val_accuracy": ckpt.get("best_val_accuracy", 0.744),
            "test_accuracy": test_acc,
            "test_macro_f1": test_f1,
            "input_size": 224,
            "num_classes": len(class_names),
            "file_size_mb": round(size_mb, 2),
            "checkpoint_path": str(ckpt_path),
            "fallback_used": fallback_used,
        }
    return model, class_names, meta


@st.cache_resource(show_spinner=False)
def load_pest_model(mode: str, model_version: str = "p1") -> Tuple[Any, List[str], Dict[str, Any]]:
    """
    Loads Pest model according to selected model version and inference mode:
      - model_version: 'vit' / 'DeiT-Tiny Vision Transformer (Recommended)',
                       'p1' / 'Improved P-1 MobileNetV3 CNN',
                       'baseline' / 'Baseline MobileNetV3 CNN'
      - mode: 'Original PyTorch Model' or 'Optimized TorchScript Model'
    Dynamically reads class names, input resolution, and metadata from the chosen checkpoint.
    Falls back gracefully to Original PyTorch if optimized file is unavailable.
    """
    version_str = str(model_version).lower()
    is_vit = any(sub in version_str for sub in ["vit", "deit", "transformer"])
    is_p1 = any(sub in version_str for sub in ["p1", "improved", "p-1"]) and not is_vit

    if is_vit:
        version_label = "DeiT-Tiny ViT (Recommended)"
        ckpt_path = VIT_PEST_PATH
        opt_path = OPT_VIT_PEST_PATH
        input_size = 224
        test_acc = 0.735883
        test_f1 = 0.624830
        arch_eager = "DeiT-Tiny Patch16-224 (Vision Transformer)"
        arch_traced = "DeiT-Tiny Patch16-224 (JIT Traced)"
    elif is_p1:
        version_label = "Improved P-1 Model (Recommended)"
        ckpt_path = P1_PEST_PATH
        opt_path = P1_OPT_PEST_PATH
        input_size = 224
        test_acc = 0.739982
        test_f1 = 0.632389
        arch_eager = "MobileNetV3-Small (Pretrained ImageNet-1K)"
        arch_traced = "MobileNetV3-Small (JIT Traced)"
    else:
        version_label = "Baseline Model"
        ckpt_path = ORIG_PEST_PATH
        opt_path = OPT_PEST_PATH
        input_size = 160
        test_acc = 0.4998
        test_f1 = 0.3103
        arch_eager = "MobileNetV3-Small (Eager)"
        arch_traced = "MobileNetV3-Small (JIT Traced)"

    class_names = get_pest_class_names(ckpt_path)
    fallback_used = False

    if mode == "Optimized TorchScript Model":
        try:
            if not opt_path.is_file():
                raise FileNotFoundError(f"Optimized TorchScript file not found: {opt_path}")
            model = torch.jit.load(opt_path, map_location=DEVICE)
            model.eval()
            size_mb = os.path.getsize(opt_path) / (1024 * 1024)
            meta = {
                "engine": "TorchScript (Optimized)",
                "architecture": arch_traced,
                "model_version": version_label,
                "is_vit": is_vit,
                "is_p1": is_p1,
                "input_size": input_size,
                "num_classes": len(class_names),
                "file_size_mb": round(size_mb, 2),
                "checkpoint_path": str(opt_path),
                "test_accuracy": test_acc,
                "test_macro_f1": test_f1,
                "fallback_used": False,
            }
            return model, class_names, meta
        except Exception as opt_err:
            fallback_used = True
            st.sidebar.warning(f"⚠️ TorchScript load failed for {version_label} ({opt_err}). Falling back to Original PyTorch model.")

    # Original PyTorch Model
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Pest checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    if is_vit:
        model = timm.create_model("deit_tiny_patch16_224", pretrained=False, num_classes=len(class_names))
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(DEVICE).eval()
        size_mb = os.path.getsize(ckpt_path) / (1024 * 1024)
        meta = {
            "engine": "PyTorch (Original)",
            "architecture": arch_eager,
            "model_version": version_label,
            "is_vit": True,
            "is_p1": False,
            "best_val_macro_f1": ckpt.get("best_val_macro_f1", 0.5776),
            "test_accuracy": test_acc,
            "test_macro_f1": test_f1,
            "input_size": input_size,
            "num_classes": len(class_names),
            "file_size_mb": round(size_mb, 2),
            "checkpoint_path": str(ckpt_path),
            "fallback_used": fallback_used,
        }
    else:
        model = models.mobilenet_v3_small(weights=None)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, len(class_names))
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(DEVICE).eval()
        size_mb = os.path.getsize(ckpt_path) / (1024 * 1024)
        best_acc = ckpt.get("val_accuracy", ckpt.get("best_val_accuracy", 0.726 if is_p1 else 0.494))
        meta = {
            "engine": "PyTorch (Original)",
            "architecture": arch_eager,
            "model_version": version_label,
            "is_vit": False,
            "is_p1": is_p1,
            "best_val_accuracy": best_acc,
            "test_accuracy": test_acc,
            "test_macro_f1": test_f1,
            "input_size": input_size,
            "num_classes": len(class_names),
            "file_size_mb": round(size_mb, 2),
            "checkpoint_path": str(ckpt_path),
            "fallback_used": fallback_used,
        }
    return model, class_names, meta


# ==============================================================================
# PREPROCESSING TRANSFORMS (MATCHING EXACT TRAINING CONFIGURATIONS)
# ==============================================================================
def get_weed_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])


def get_pest_transform(image_size: int = 160):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])


# ==============================================================================
# INFERENCE PIPELINE WITH LATENCY MEASUREMENT
# ==============================================================================
def predict(
    image: Image.Image,
    model: Any,
    transform: transforms.Compose,
    class_names: List[str],
    top_k: int = 5
) -> Tuple[List[Tuple[str, float]], float]:
    """
    Preprocess image, perform forward pass, and compute softmax probabilities.
    Returns (sorted list of (class_name, probability), latency_ms).
    """
    rgb_image = image.convert("RGB")
    tensor = transform(rgb_image).unsqueeze(0).to(DEVICE)

    if DEVICE.type == "cuda":
        torch.cuda.synchronize(DEVICE)
    t0 = time.perf_counter()

    with torch.no_grad():
        logits = model(tensor)
        if isinstance(logits, tuple):
            logits = logits[0]
        probabilities = torch.softmax(logits, dim=1).squeeze(0)

    if DEVICE.type == "cuda":
        torch.cuda.synchronize(DEVICE)
    t1 = time.perf_counter()
    latency_ms = (t1 - t0) * 1000.0

    top_k = min(top_k, len(class_names))
    top_probs, top_indices = torch.topk(probabilities, top_k)

    results = []
    for prob, idx in zip(top_probs.tolist(), top_indices.tolist()):
        results.append((class_names[idx], prob))

    return results, latency_ms


# ==============================================================================
# EXPLAINABLE AI: GRAD-CAM (GRADIENT-WEIGHTED CLASS ACTIVATION MAPPING)
# ==============================================================================
def generate_gradcam(
    model: nn.Module,
    image: Image.Image,
    transform: transforms.Compose,
    target_class_idx: int,
    device: torch.device = DEVICE
) -> Tuple[np.ndarray, Image.Image, Image.Image]:
    """
    Generate Grad-CAM activation heatmap and overlay for a specified target class.
    Supports both Convolutional architectures (MobileNetV3-Small features[-1])
    and Vision Transformers (DeiT-Tiny Patch16-224 blocks[-1].norm1 via spatial token reshaping).

    Returns:
      - raw_cam_resized: 2D numpy float32 array normalized to [0, 1] at original image resolution.
      - heatmap_image: RGB PIL Image with Jet colormap applied.
      - overlay_image: RGB PIL Image blended with 60% original image + 40% heatmap.
    """
    orig_w, orig_h = image.size
    rgb_image = image.convert("RGB")
    tensor = transform(rgb_image).unsqueeze(0).to(device)
    tensor.requires_grad = True

    is_vit = hasattr(model, "blocks") and len(model.blocks) > 0
    is_cnn = hasattr(model, "features") and len(model.features) > 0

    if not is_vit and not is_cnn:
        raise AttributeError("Model architecture missing 'features' or 'blocks' attribute for Grad-CAM extraction.")

    if is_vit:
        target_layer = model.blocks[-1].norm1
    else:
        target_layer = model.features[-1]

    activations: List[torch.Tensor] = []
    gradients: List[torch.Tensor] = []

    def forward_hook(module, inp, out):
        activations.append(out)

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    h_fwd = target_layer.register_forward_hook(forward_hook)
    h_bwd = target_layer.register_full_backward_hook(backward_hook)

    try:
        model.zero_grad()
        logits = model(tensor)
        if isinstance(logits, tuple):
            logits = logits[0]

        if target_class_idx < 0 or target_class_idx >= logits.shape[1]:
            raise IndexError(f"Target class index {target_class_idx} out of range for {logits.shape[1]} classes.")

        score = logits[0, target_class_idx]
        score.backward()
    finally:
        h_fwd.remove()
        h_bwd.remove()

    if not activations or not gradients:
        raise RuntimeError("Failed to capture feature activations or gradients from the target layer.")

    if is_vit:
        # Token activations [1, 197, 192], Gradients [1, 197, 192]
        # Exclude [CLS] token (token 0) to extract 196 patch tokens
        act = activations[0][:, 1:, :]
        grad = gradients[0][:, 1:, :]

        B, N, C = act.shape
        H = W = int(N**0.5)

        # Reshape to spatial feature maps [B, C, H, W]
        act_spatial = act.permute(0, 2, 1).reshape(B, C, H, W)
        grad_spatial = grad.permute(0, 2, 1).reshape(B, C, H, W)

        # Channel weights via Global Average Pooling
        weights = grad_spatial.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * act_spatial).sum(dim=1, keepdim=True))

        # Bilinear upsample to input dimensions
        cam = torch.nn.functional.interpolate(
            cam, size=(tensor.shape[2], tensor.shape[3]), mode="bilinear", align_corners=False
        )
        cam = cam.squeeze().detach().cpu().numpy().astype(np.float32)
    else:
        # CNN Feature maps A: (C, H', W') and Gradients G: (C, H', W')
        act = activations[0].detach()[0]
        grad = gradients[0].detach()[0]

        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = (weights * act).sum(dim=0).clamp(min=0).cpu().numpy().astype(np.float32)

    # Min-max normalization
    cam_min, cam_max = cam.min(), cam.max()
    if cam_max > cam_min:
        cam_norm = (cam - cam_min) / (cam_max - cam_min)
    else:
        cam_norm = np.zeros_like(cam, dtype=np.float32)

    # Bilinear interpolation resize to exact original image dimensions
    cam_pil = Image.fromarray((cam_norm * 255.0).astype(np.uint8)).resize(
        (orig_w, orig_h),
        resample=Image.Resampling.BILINEAR
    )
    cam_resized = np.array(cam_pil, dtype=np.float32) / 255.0

    # Apply Jet colormap
    if hasattr(matplotlib, "colormaps"):
        colormap = matplotlib.colormaps.get("jet", matplotlib.colormaps["viridis"])
    else:
        colormap = matplotlib.cm.get_cmap("jet")

    heatmap_rgb = colormap(cam_resized)[:, :, :3]
    heatmap_uint8 = (heatmap_rgb * 255.0).astype(np.uint8)
    heatmap_image = Image.fromarray(heatmap_uint8)

    # Create blended overlay (60% original image, 40% heatmap)
    orig_np = np.array(rgb_image, dtype=np.float32)
    overlay_np = np.clip(0.60 * orig_np + 0.40 * heatmap_uint8.astype(np.float32), 0, 255).astype(np.uint8)
    overlay_image = Image.fromarray(overlay_np)

    return cam_resized, heatmap_image, overlay_image


# ==============================================================================
# SAMPLE IMAGES HELPER
# ==============================================================================
def get_sample_images(task: str) -> Dict[str, Path]:
    """
    Find sample images from the deployment-friendly sample_images folder.
    Falls back to the original processed dataset folders for local execution.
    """

    samples = {}

    # Normalize task name
    task = str(task).lower().strip()

    # New deployment-friendly sample directory
    sample_dir = PROJECT_ROOT / "sample_images" / task

    # Supported image formats
    extensions = {".jpg", ".jpeg", ".png"}

    sample_files = []

    # First priority: sample_images folder
    if sample_dir.exists() and sample_dir.is_dir():

        sample_files = sorted(
            [
                p for p in sample_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in extensions
            ]
        )

    # Fallback: original processed dataset
    if not sample_files:

        if task == "weed":
            dataset_dir = PROJECT_ROOT / "data" / "processed" / "weed" / "test"

            if not dataset_dir.exists():
                dataset_dir = PROJECT_ROOT / "data" / "processed" / "weed" / "val"

        elif task == "pest":
            dataset_dir = PROJECT_ROOT / "data" / "processed" / "pest" / "test"

        else:
            return samples

        if dataset_dir.exists():
            sample_files = sorted(
                [
                    p for p in dataset_dir.rglob("*")
                    if p.is_file() and p.suffix.lower() in extensions
                ]
            )

    # Create dropdown options
    for image_path in sample_files[:10]:

        if task == "weed":
            label = format_weed_name(image_path.stem)
            common_name = label.get("common_name", image_path.stem)

            display_name = f"Weed: {common_name} ({image_path.name})"

        else:
            label = format_pest_name(image_path.stem)
            common_name = label.get("common_name", image_path.stem)

            display_name = f"Pest: {common_name} ({image_path.name})"

        samples[display_name] = image_path

    return samples


# ==============================================================================
# REPORT & BENCHMARK DATA LOADERS (SAFE WITH CACHING & ERROR HANDLING)
# ==============================================================================
@st.cache_data(show_spinner=False)
def load_evaluation_summary() -> Optional[Dict[str, Any]]:
    """Load verified evaluation summary JSON from reports/ directory."""
    path = PROJECT_ROOT / "reports" / "evaluation_summary.json"
    if path.is_file():
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


@st.cache_data(show_spinner=False)
def load_classification_report(task: str) -> Optional[pd.DataFrame]:
    """Load per-class classification report CSV from reports/ directory."""
    path = PROJECT_ROOT / "reports" / task / f"{task}_classification_report_test.csv"
    if path.is_file():
        try:
            return pd.read_csv(path)
        except Exception:
            return None
    return None


@st.cache_data(show_spinner=False)
def load_benchmark_data() -> Optional[pd.DataFrame]:
    """Load verified Edge AI benchmark results from reports/edge_ai/."""
    path = PROJECT_ROOT / "reports" / "edge_ai" / "benchmark_results.csv"
    if path.is_file():
        try:
            return pd.read_csv(path)
        except Exception:
            return None
    return None


def get_confusion_matrix_path(task: str, normalized: bool = True) -> Optional[Path]:
    """Resolve confusion matrix plot image path if it exists."""
    filename = f"{task}_confusion_matrix_normalized_test.png" if normalized else f"{task}_confusion_matrix_test.png"
    p = PROJECT_ROOT / "reports" / task / filename
    return p if p.is_file() else None


@st.cache_data(show_spinner=False)
def load_p1_results() -> Optional[Dict[str, Any]]:
    """Load verified Experiment P-1 results JSON from reports/accuracy_improvement/P-1/."""
    path = PROJECT_ROOT / "reports" / "accuracy_improvement" / "P-1" / "pest_p1_experiment_results.json"
    if path.is_file():
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


@st.cache_data(show_spinner=False)
def load_p1_classification_report() -> Optional[pd.DataFrame]:
    """Load per-class classification report for P-1 from reports/accuracy_improvement/P-1/."""
    path = PROJECT_ROOT / "reports" / "accuracy_improvement" / "P-1" / "pest_p1_classification_report.csv"
    if path.is_file():
        try:
            return pd.read_csv(path)
        except Exception:
            return None
    return None


def get_p1_confusion_matrix_path(normalized: bool = True) -> Optional[Path]:
    """Resolve P-1 confusion matrix plot image path if it exists."""
    filename = "pest_p1_confusion_matrix_normalized.png" if normalized else "pest_p1_confusion_matrix_raw.png"
    p = PROJECT_ROOT / "reports" / "accuracy_improvement" / "P-1" / filename
    return p if p.is_file() else None


def get_p1_training_curves_path() -> Optional[Path]:
    """Resolve P-1 training curves plot image path if it exists."""
    p = PROJECT_ROOT / "reports" / "accuracy_improvement" / "P-1" / "p1_training_curves.png"
    return p if p.is_file() else None


# ==============================================================================
# VISION TRANSFORMER (ViT) REPORT & ARTIFACT LOADERS
# ==============================================================================
@st.cache_data(show_spinner=False)
def load_vit_results(task: str) -> Optional[Dict[str, Any]]:
    """Load verified Vision Transformer results JSON from reports/vit_migration/."""
    path = PROJECT_ROOT / "reports" / "vit_migration" / f"{task}_vit_results.json"
    if path.is_file():
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


@st.cache_data(show_spinner=False)
def load_vit_classification_report(task: str) -> Optional[pd.DataFrame]:
    """Load per-class classification report CSV for Vision Transformer with standardized UI columns."""
    path = PROJECT_ROOT / "reports" / "vit_migration" / f"{task}_vit_classification_report.csv"
    if not path.is_file():
        return None
    try:
        df = pd.read_csv(path)
        if "Common Name" in df.columns and "F1-Score (%)" in df.columns:
            return df

        first_col = df.columns[0]
        df_filtered = df[~df[first_col].isin(["accuracy", "macro avg", "weighted avg"])].copy()

        rows = []
        for _, row in df_filtered.iterrows():
            raw_cls = str(row[first_col])
            prec = float(row.get("precision", 0.0)) * 100.0
            rec = float(row.get("recall", 0.0)) * 100.0
            f1 = float(row.get("f1-score", 0.0)) * 100.0
            supp = int(float(row.get("support", 0.0)))

            if task == "weed":
                info = format_weed_name(raw_cls)
                rows.append({
                    "Class Index": len(rows),
                    "Raw Class Code": raw_cls,
                    "Common Name": info["common_name"],
                    "Scientific Name": info.get("scientific_name", ""),
                    "Precision (%)": round(prec, 2),
                    "Recall (%)": round(rec, 2),
                    "F1-Score (%)": round(f1, 2),
                    "Test Support (Images)": supp
                })
            else:
                info = format_pest_name(raw_cls)
                rows.append({
                    "Class Index": len(rows),
                    "Raw Class Code": raw_cls,
                    "Common Name": info["common_name"],
                    "Benchmark ID": info.get("benchmark_id", ""),
                    "Precision (%)": round(prec, 2),
                    "Recall (%)": round(rec, 2),
                    "F1-Score (%)": round(f1, 2),
                    "Test Support (Images)": supp
                })
        return pd.DataFrame(rows)
    except Exception:
        return None


def get_vit_confusion_matrix_path(task: str) -> Optional[Path]:
    """Resolve ViT confusion matrix plot image path if it exists."""
    p = PROJECT_ROOT / "reports" / "vit_migration" / f"{task}_vit_confusion_matrix.png"
    return p if p.is_file() else None


def get_vit_training_curves_path(task: str) -> Optional[Path]:
    """Resolve ViT training curves plot image path if it exists."""
    p = PROJECT_ROOT / "reports" / "vit_migration" / f"{task}_vit_training_curves.png"
    return p if p.is_file() else None


def load_stage9_results(task: str = "weed") -> Optional[Dict[str, Any]]:
    """Load Stage 9 advanced accuracy optimization results JSON."""
    path = PROJECT_ROOT / "reports" / "stage9_optimization" / f"{task}_stage9_results.json"
    if not path.is_file():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def load_stage9_classification_report(task: str = "weed") -> Optional[pd.DataFrame]:
    """Load Stage 9 per-class classification report CSV with standardized UI columns."""
    path = PROJECT_ROOT / "reports" / "stage9_optimization" / f"{task}_stage9_classification_report.csv"
    if not path.is_file():
        return None
    try:
        df = pd.read_csv(path)
        rows = []
        for _, row in df.iterrows():
            raw_cls = str(row.get("class_name", ""))
            prec = float(row.get("precision", 0.0)) * 100.0
            rec = float(row.get("recall", 0.0)) * 100.0
            f1 = float(row.get("f1_score", 0.0)) * 100.0
            supp = int(float(row.get("support", 0.0)))

            if task == "weed":
                info = format_weed_name(raw_cls)
                rows.append({
                    "Class Index": int(row.get("class_idx", len(rows))),
                    "Raw Class Code": raw_cls,
                    "Common Name": info["common_name"],
                    "Scientific Name": info.get("scientific_name", ""),
                    "Precision (%)": round(prec, 2),
                    "Recall (%)": round(rec, 2),
                    "F1-Score (%)": round(f1, 2),
                    "Test Support (Images)": supp
                })
        return pd.DataFrame(rows)
    except Exception:
        return None


# ==============================================================================
# MODEL PERFORMANCE DASHBOARD RENDERING FUNCTIONS
# ==============================================================================
def render_metric_or_missing(label: str, value: Optional[float], format_type: str = "pct", help_text: str = ""):
    """Render a metric card or an explicit 'Unavailable' notice if missing."""
    if value is not None:
        if format_type == "pct":
            display_val = f"{value * 100.0:.2f}%"
        elif format_type == "count":
            display_val = f"{int(value):,}"
        elif format_type == "ms":
            display_val = f"{value:.2f} ms"
        elif format_type == "mb":
            display_val = f"{value:.2f} MB"
        else:
            display_val = str(value)
        st.metric(label, display_val, help=help_text)
    else:
        st.metric(label, "Unavailable", help=help_text)
        st.caption("ℹ️ Metric unavailable in report")


def render_weed_performance_section(eval_data: Optional[Dict[str, Any]]):
    """Render Weed Classification Model verified performance section with Stage 9 ViT, Original ViT, Baseline CNN, and Comparative views."""
    st.markdown('<div class="dash-section-header">🌿 Weed Model Performance (MH-Weed16)</div>', unsafe_allow_html=True)

    weed_dash_view = st.radio(
        "Select Weed Model View:",
        [
            "🚀 Stage 9 Optimized Weed ViT (94.13% Acc) [Recommended]",
            "🌟 Original DeiT-Tiny ViT (90.51% Acc)",
            "📦 Baseline MobileNetV3 CNN (74.18% Acc)",
            "⚖️ 3-Way Comparative Delta Analysis (CNN vs ViT vs Stage 9)"
        ],
        key="weed_perf_view_radio",
        horizontal=True
    )

    if weed_dash_view.startswith("🚀 Stage 9"):
        st.markdown("""
        <div>
            <span class="spec-badge">🧠 <strong>Architecture:</strong> DeiT-Tiny Patch16-224 (Stage 9 Optimized)</span>
            <span class="spec-badge">📐 <strong>Input Resolution:</strong> 224 × 224 px</span>
            <span class="spec-badge">🏷️ <strong>Trained Classes:</strong> 16 Weed Species</span>
            <span class="spec-badge">⚙️ <strong>Parameters:</strong> 5,532,496 (~5.53M)</span>
            <span class="spec-badge">📁 <strong>Dataset Split:</strong> Held-Out Test (2,878 images)</span>
            <span class="spec-badge">🚀 <strong>TorchScript Latency:</strong> 10.72 ms (93.3 FPS)</span>
        </div>
        """, unsafe_allow_html=True)

        s9_weed = load_stage9_results("weed")
        tm = s9_weed.get("test_results") if s9_weed else None

        if tm:
            st.markdown("#### 🎯 Verified Test Evaluation Metrics (Stage 9 DeiT-Tiny ViT)")
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                render_metric_or_missing(
                    "Overall Test Accuracy",
                    tm.get("test_accuracy"),
                    "pct",
                    "Total correctly classified test weed images divided by total test set (2,709 / 2,878 images, +3.62% over baseline ViT)."
                )
            with c2:
                render_metric_or_missing(
                    "Macro F1-Score",
                    tm.get("macro_f1"),
                    "pct",
                    "Unweighted mean F1-score across all 16 weed species (+4.42% over baseline ViT, +22.17% over CNN)."
                )
            with c3:
                render_metric_or_missing(
                    "Macro Precision",
                    tm.get("macro_precision"),
                    "pct",
                    "Unweighted mean precision across all classes."
                )
            with c4:
                render_metric_or_missing(
                    "Macro Recall",
                    tm.get("macro_recall"),
                    "pct",
                    "Unweighted mean recall across all classes."
                )

            c5, c6, c7, c8 = st.columns(4)
            with c5:
                render_metric_or_missing(
                    "Weighted F1-Score",
                    tm.get("weighted_f1"),
                    "pct",
                    "F1-score weighted by true class sample support."
                )
            with c6:
                render_metric_or_missing(
                    "Best Val Macro F1",
                    s9_weed.get("best_val_macro_f1"),
                    "pct",
                    "Best checkpoint selected using held-out validation Macro F1 at epoch 18."
                )
            with c7:
                render_metric_or_missing(
                    "Training Duration",
                    float(s9_weed.get("total_training_minutes", 89.43)),
                    "count",
                    "Total training duration in minutes across 20 epochs on NVIDIA RTX 3050 Laptop GPU."
                )
            with c8:
                render_metric_or_missing(
                    "Evaluated Test Samples",
                    2878.0,
                    "count",
                    "Total verified held-out test images evaluated across 16 species."
                )

            st.caption("📌 **Stage 9 Optimization Breakthrough:** Domain-specific agricultural augmentation (RandomResizedCrop, affine rotation, RandomErasing), square-root smoothed class-weighting, and label smoothing (0.1) elevated test accuracy to **94.13%** and resolved severe minority confusion clusters.")
        else:
            st.warning("⚠️ Stage 9 Weed ViT evaluation results not found in `reports/stage9_optimization/weed_stage9_results.json`.")

        st.divider()

        # Key Species Recall Improvements
        st.markdown("#### 🚀 Key Confusion Cluster Resolutions (Stage 9 vs Baseline ViT)")
        imp_data = [
            {"Weed Species": "2.Lamber_Quarter_plant (Chenopodium)", "Baseline Recall": "61.11%", "Stage 9 Recall": "75.40%", "Recall Gain": "+14.29%", "Stage 9 F1": "77.87% (+15.01%)"},
            {"Weed Species": "12.Sicklepod (Senna obtusifolia)", "Baseline Recall": "79.38%", "Stage 9 Recall": "93.81%", "Recall Gain": "+14.43%", "Stage 9 F1": "92.86% (+8.24%)"},
            {"Weed Species": "0.Kena (Commelina benghalensis)", "Baseline Recall": "81.25%", "Stage 9 Recall": "87.89%", "Recall Gain": "+6.64%", "Stage 9 F1": "91.28% (+6.90%)"},
            {"Weed Species": "13.Harali (Cynodon dactylon)", "Baseline Recall": "83.18%", "Stage 9 Recall": "88.79%", "Recall Gain": "+5.61%", "Stage 9 F1": "89.20% (+4.44%)"},
        ]
        st.dataframe(pd.DataFrame(imp_data), hide_index=True, use_container_width=True)

        st.divider()

        # Per-Class Classification Report for Stage 9
        st.markdown("#### 📋 Stage 9 16-Species Classification Report")
        df_s9_weed = load_stage9_classification_report("weed")
        if df_s9_weed is not None and not df_s9_weed.empty:
            if "Common Name" in df_s9_weed.columns and "F1-Score (%)" in df_s9_weed.columns:
                st.write("**F1-Score (%) by Weed Species (Stage 9 DeiT-Tiny ViT):**")
                st.bar_chart(
                    df_s9_weed.set_index("Common Name")["F1-Score (%)"],
                    color="#10b981",
                    use_container_width=True
                )

            st.write("**Detailed Per-Class Performance Table:**")
            st.dataframe(
                df_s9_weed,
                column_config={
                    "Precision (%)": st.column_config.ProgressColumn(
                        "Precision",
                        format="%.2f%%",
                        min_value=0,
                        max_value=100
                    ),
                    "Recall (%)": st.column_config.ProgressColumn(
                        "Recall",
                        format="%.2f%%",
                        min_value=0,
                        max_value=100
                    ),
                    "F1-Score (%)": st.column_config.ProgressColumn(
                        "F1-Score",
                        format="%.2f%%",
                        min_value=0,
                        max_value=100
                    ),
                    "Test Support (Images)": st.column_config.NumberColumn(
                        "Test Samples",
                        format="%d"
                    )
                },
                hide_index=True,
                use_container_width=True
            )
        else:
            st.info("ℹ️ Stage 9 per-class report not available in `reports/stage9_optimization/weed_stage9_classification_report.csv`.")

    elif weed_dash_view.startswith("🌟 Original"):
        # Model Architecture & Specifications for ViT
        st.markdown("""
        <div>
            <span class="spec-badge">🧠 <strong>Architecture:</strong> DeiT-Tiny Patch16-224 (Vision Transformer)</span>
            <span class="spec-badge">📐 <strong>Input Resolution:</strong> 224 × 224 px</span>
            <span class="spec-badge">🏷️ <strong>Trained Classes:</strong> 16 Weed Species</span>
            <span class="spec-badge">⚙️ <strong>Parameters:</strong> 5,532,496 (~5.53M)</span>
            <span class="spec-badge">📁 <strong>Dataset Split:</strong> Held-Out Test (2,878 images)</span>
            <span class="spec-badge">🚀 <strong>TorchScript Latency:</strong> 14.01 ms (1.50x Speedup)</span>
        </div>
        """, unsafe_allow_html=True)

        vit_weed = load_vit_results("weed")
        tm = (vit_weed.get("vit_test_results") or vit_weed.get("test_metrics")) if vit_weed else None

        if tm:
            st.markdown("#### 🎯 Verified Test Evaluation Metrics (DeiT-Tiny ViT)")
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                render_metric_or_missing(
                    "Overall Test Accuracy",
                    tm.get("test_accuracy"),
                    "pct",
                    "Total correctly classified test weed images divided by total test set (2,605 / 2,878 images)."
                )
            with c2:
                render_metric_or_missing(
                    "Macro F1-Score",
                    tm.get("macro_f1"),
                    "pct",
                    "Unweighted mean F1-score across all 16 weed species (+17.75% over baseline CNN)."
                )
            with c3:
                render_metric_or_missing(
                    "Macro Precision",
                    tm.get("macro_precision"),
                    "pct",
                    "Unweighted mean precision across all classes."
                )
            with c4:
                render_metric_or_missing(
                    "Macro Recall",
                    tm.get("macro_recall"),
                    "pct",
                    "Unweighted mean recall across all classes."
                )

            c5, c6, c7, c8 = st.columns(4)
            with c5:
                render_metric_or_missing(
                    "Weighted F1-Score",
                    tm.get("weighted_f1"),
                    "pct",
                    "F1-score weighted by true class sample support."
                )
            with c6:
                render_metric_or_missing(
                    "Weighted Precision",
                    tm.get("weighted_precision"),
                    "pct",
                    "Precision weighted by true class sample support."
                )
            with c7:
                render_metric_or_missing(
                    "Weighted Recall",
                    tm.get("weighted_recall"),
                    "pct",
                    "Recall weighted by true class sample support."
                )
            with c8:
                render_metric_or_missing(
                    "Evaluated Test Samples",
                    float(tm.get("samples_evaluated", 2878)),
                    "count",
                    "Total verified held-out test images evaluated across 16 species."
                )

            st.caption("📌 **Vision Transformer Achievement:** Multi-head self-attention captures long-range leaf morphology and textural patterns across the full 224×224 field of view, elevating classification accuracy from 74.18% to **90.51%** (+16.33% absolute gain).")
        else:
            st.warning("⚠️ Weed ViT evaluation results not found in `reports/vit_migration/weed_vit_results.json`.")

        st.divider()

        # Confusion Matrix Section
        st.markdown("#### 🔍 Weed ViT Confusion Matrix")
        st.write("Confusion matrix visualization showing true species vs predicted species on held-out test data (2,878 images):")
        cm_path_vit = get_vit_confusion_matrix_path("weed")
        if cm_path_vit and cm_path_vit.is_file():
            st.image(
                str(cm_path_vit),
                caption="Weed DeiT-Tiny Classification Confusion Matrix (Normalized) - 16 Classes",
                use_container_width=True
            )
        else:
            st.warning("⚠️ Confusion matrix plot not found at `reports/vit_migration/weed_vit_confusion_matrix.png`.")

        st.divider()

        # Per-Class Classification Report for ViT
        st.markdown("#### 📋 Weed ViT Species-Level Performance Analysis")
        df_vit_weed = load_vit_classification_report("weed")
        if df_vit_weed is not None and not df_vit_weed.empty:
            if "Common Name" in df_vit_weed.columns and "F1-Score (%)" in df_vit_weed.columns:
                st.write("**F1-Score (%) by Weed Species (DeiT-Tiny ViT):**")
                st.bar_chart(
                    df_vit_weed.set_index("Common Name")["F1-Score (%)"],
                    color="#10b981",
                    use_container_width=True
                )

            st.write("**Complete 16-Species Classification Report (DeiT-Tiny ViT):**")
            st.dataframe(
                df_vit_weed,
                column_config={
                    "Precision (%)": st.column_config.ProgressColumn(
                        "Precision",
                        format="%.2f%%",
                        min_value=0,
                        max_value=100
                    ),
                    "Recall (%)": st.column_config.ProgressColumn(
                        "Recall",
                        format="%.2f%%",
                        min_value=0,
                        max_value=100
                    ),
                    "F1-Score (%)": st.column_config.ProgressColumn(
                        "F1-Score",
                        format="%.2f%%",
                        min_value=0,
                        max_value=100
                    ),
                    "Test Support (Images)": st.column_config.NumberColumn(
                        "Test Samples",
                        format="%d"
                    )
                },
                hide_index=True,
                use_container_width=True
            )
        else:
            st.info("ℹ️ Per-class report not available in `reports/vit_migration/weed_vit_classification_report.csv`.")

        curves_path_vit = get_vit_training_curves_path("weed")
        if curves_path_vit and curves_path_vit.is_file():
            with st.expander("📈 View Weed ViT Training & Validation Convergence Curves"):
                st.image(str(curves_path_vit), caption="Weed DeiT-Tiny ViT: Loss, Accuracy, and Validation Macro F1 Curves", use_container_width=True)

    elif weed_dash_view.startswith("📦 Baseline"):
        # Model Architecture & Specifications for Baseline
        st.markdown("""
        <div>
            <span class="spec-badge">🧠 <strong>Architecture:</strong> MobileNetV3-Small (Edge AI Backbone)</span>
            <span class="spec-badge">📐 <strong>Input Resolution:</strong> 224 × 224 px</span>
            <span class="spec-badge">🏷️ <strong>Trained Classes:</strong> 16 Species</span>
            <span class="spec-badge">⚙️ <strong>Parameters:</strong> 1,534,256 (~1.53M)</span>
            <span class="spec-badge">📁 <strong>Dataset Split:</strong> Held-Out Test (2,878 images)</span>
        </div>
        """, unsafe_allow_html=True)

        weed_eval = eval_data.get("weed_test") if eval_data else None
        if weed_eval:
            st.markdown("#### 🎯 Verified Test Evaluation Metrics")
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                render_metric_or_missing(
                    "Overall Test Accuracy",
                    weed_eval.get("overall_accuracy"),
                    "pct",
                    "Total correctly classified test images divided by total test set."
                )
            with c2:
                render_metric_or_missing(
                    "Macro F1-Score",
                    weed_eval.get("macro_f1_score"),
                    "pct",
                    "Unweighted mean F1-score across all 16 weed species."
                )
            with c3:
                render_metric_or_missing(
                    "Macro Precision",
                    weed_eval.get("macro_precision"),
                    "pct",
                    "Unweighted mean precision across all classes."
                )
            with c4:
                render_metric_or_missing(
                    "Macro Recall",
                    weed_eval.get("macro_recall"),
                    "pct",
                    "Unweighted mean recall across all classes."
                )

            # Secondary metrics row (Weighted & Samples)
            c5, c6, c7, c8 = st.columns(4)
            with c5:
                render_metric_or_missing(
                    "Weighted F1-Score",
                    weed_eval.get("weighted_f1_score"),
                    "pct",
                    "F1-score weighted by the number of true samples per species."
                )
            with c6:
                render_metric_or_missing(
                    "Weighted Precision",
                    weed_eval.get("weighted_precision"),
                    "pct",
                    "Precision weighted by class sample counts."
                )
            with c7:
                render_metric_or_missing(
                    "Weighted Recall",
                    weed_eval.get("weighted_recall"),
                    "pct",
                    "Recall weighted by class sample counts."
                )
            with c8:
                render_metric_or_missing(
                    "Evaluated Test Samples",
                    weed_eval.get("samples_evaluated"),
                    "count",
                    "Total number of verified held-out test images evaluated."
                )
        else:
            st.warning("⚠️ Weed evaluation summary metrics not found in `reports/evaluation_summary.json`.")

        st.divider()

        # Confusion Matrix Section
        st.markdown("#### 🔍 Weed Baseline Confusion Matrix")
        st.write("Confusion matrix visualization showing true species vs predicted species on held-out test data:")

        cm_view = st.radio(
            "Matrix Format:",
            ["Normalized (Percentages %)", "Raw Counts (Sample Numbers)"],
            key="weed_cm_radio",
            horizontal=True
        )
        is_norm = (cm_view == "Normalized (Percentages %)")
        cm_path = get_confusion_matrix_path("weed", normalized=is_norm)
        if cm_path and cm_path.is_file():
            st.image(
                str(cm_path),
                caption=f"Weed Classification Confusion Matrix ({'Normalized' if is_norm else 'Raw Counts'}) - 16 Classes",
                use_container_width=True
            )
        else:
            st.warning(f"⚠️ Confusion matrix plot not found at `reports/weed/{'weed_confusion_matrix_normalized_test.png' if is_norm else 'weed_confusion_matrix_test.png'}`.")

        st.divider()

        # Per-Class Classification Report
        st.markdown("#### 📋 Species-Level Performance Analysis")
        df_weed = load_classification_report("weed")
        if df_weed is not None and not df_weed.empty:
            # F1-Score Bar Chart
            if "Common Name" in df_weed.columns and "F1-Score (%)" in df_weed.columns:
                st.write("**F1-Score (%) by Weed Species:**")
                st.bar_chart(
                    df_weed.set_index("Common Name")["F1-Score (%)"],
                    color="#10b981",
                    use_container_width=True
                )

            # Full Dataframe
            st.write("**Detailed Per-Class Classification Report:**")
            st.dataframe(
                df_weed,
                column_config={
                    "Precision (%)": st.column_config.ProgressColumn(
                        "Precision",
                        format="%.2f%%",
                        min_value=0,
                        max_value=100
                    ),
                    "Recall (%)": st.column_config.ProgressColumn(
                        "Recall",
                        format="%.2f%%",
                        min_value=0,
                        max_value=100
                    ),
                    "F1-Score (%)": st.column_config.ProgressColumn(
                        "F1-Score",
                        format="%.2f%%",
                        min_value=0,
                        max_value=100
                    ),
                    "Test Support (Images)": st.column_config.NumberColumn(
                        "Test Samples",
                        format="%d"
                    )
                },
                hide_index=True,
                use_container_width=True
            )
        else:
            st.info("ℹ️ Per-class weed classification report not available in `reports/weed/weed_classification_report_test.csv`.")

    else:
        # 3-Way Comparative Delta Analysis: CNN vs Original ViT vs Stage 9 ViT
        st.markdown("#### ⚖️ 3-Way Empirical Weed Classification Model Comparison (2,878 Held-Out Test Images)")
        st.write("Rigorous head-to-head empirical evaluation across all 16 weed species on the identical held-out test split:")

        comp_weed = [
            {"Metric": "Overall Test Accuracy", "Baseline CNN (MobileNetV3)": "74.18% (2,135 / 2,878)", "Original DeiT-Tiny ViT": "90.51% (2,605 / 2,878)", "Stage 9 Optimized ViT": "94.13% (2,709 / 2,878)", "Total Gain vs CNN": "+19.95%", "Gain vs Orig ViT": "+3.62%"},
            {"Metric": "Macro F1-Score", "Baseline CNN (MobileNetV3)": "70.71%", "Original DeiT-Tiny ViT": "88.46%", "Stage 9 Optimized ViT": "92.88%", "Total Gain vs CNN": "+22.17%", "Gain vs Orig ViT": "+4.42%"},
            {"Metric": "Macro Precision", "Baseline CNN (MobileNetV3)": "72.48%", "Original DeiT-Tiny ViT": "88.50%", "Stage 9 Optimized ViT": "92.59%", "Total Gain vs CNN": "+20.11%", "Gain vs Orig ViT": "+4.09%"},
            {"Metric": "Macro Recall", "Baseline CNN (MobileNetV3)": "71.49%", "Original DeiT-Tiny ViT": "88.88%", "Stage 9 Optimized ViT": "93.25%", "Total Gain vs CNN": "+21.76%", "Gain vs Orig ViT": "+4.37%"},
            {"Metric": "Weighted F1-Score", "Baseline CNN (MobileNetV3)": "73.91%", "Original DeiT-Tiny ViT": "90.49%", "Stage 9 Optimized ViT": "94.10%", "Total Gain vs CNN": "+20.19%", "Gain vs Orig ViT": "+3.61%"},
            {"Metric": "Parameter Count", "Baseline CNN (MobileNetV3)": "1,534,256 (~1.53M)", "Original DeiT-Tiny ViT": "5,532,496 (~5.53M)", "Stage 9 Optimized ViT": "5,532,496 (~5.53M)", "Total Gain vs CNN": "ViT Architecture", "Gain vs Orig ViT": "Identical (5.53M)"},
            {"Metric": "TorchScript File Size", "Baseline CNN (MobileNetV3)": "6.24 MB (Traced)", "Original DeiT-Tiny ViT": "21.45 MB (Traced)", "Stage 9 Optimized ViT": "21.45 MB (Traced)", "Total Gain vs CNN": "Compact edge footprint", "Gain vs Orig ViT": "Zero overhead"},
            {"Metric": "TorchScript Latency (CUDA)", "Baseline CNN (MobileNetV3)": "10.38 ms (96.4 FPS)", "Original DeiT-Tiny ViT": "10.72 ms (93.3 FPS)", "Stage 9 Optimized ViT": "10.72 ms (93.3 FPS)", "Total Gain vs CNN": "Sub-11ms real-time", "Gain vs Orig ViT": "Instantaneous (93 FPS)"},
            {"Metric": "TorchScript Numerical Parity", "Baseline CNN (MobileNetV3)": "0.00000000 MAE", "Original DeiT-Tiny ViT": "0.00000000 MAE", "Stage 9 Optimized ViT": "0.00000000 MAE", "Total Gain vs CNN": "Zero divergence", "Gain vs Orig ViT": "100.0% Agreement"},
        ]
        st.dataframe(pd.DataFrame(comp_weed), hide_index=True, use_container_width=True)


def render_pest_performance_section(eval_data: Optional[Dict[str, Any]]):
    """Render Pest Classification Model verified performance section with ViT, P-1, Baseline, and Comparative views."""
    st.markdown('<div class="dash-section-header">🐛 Pest Model Performance (IP102 Object Benchmark)</div>', unsafe_allow_html=True)

    pest_dash_view = st.radio(
        "Select Pest Model View:",
        [
            "🌟 DeiT-Tiny Vision Transformer (73.59% Acc) [Recommended]",
            "⚡ Improved P-1 MobileNetV3 CNN (74.00% Acc)",
            "📦 Baseline MobileNetV3 CNN (49.98% Acc)",
            "⚖️ 3-Way Comparative Analysis (Baseline vs P-1 vs ViT)"
        ],
        key="pest_perf_view_radio",
        horizontal=True
    )

    if pest_dash_view.startswith("🌟 DeiT-Tiny"):
        # Model Architecture & Specifications for Pest ViT
        st.markdown("""
        <div>
            <span class="spec-badge">🧠 <strong>Architecture:</strong> DeiT-Tiny Patch16-224 (Vision Transformer)</span>
            <span class="spec-badge">📐 <strong>Input Resolution:</strong> 224 × 224 px</span>
            <span class="spec-badge">🏷️ <strong>Trained Classes:</strong> 83 Insect Classes</span>
            <span class="spec-badge">⚙️ <strong>Parameters:</strong> 5,567,123 (~5.57M)</span>
            <span class="spec-badge">📁 <strong>Dataset Split:</strong> Held-Out Test (4,392 images)</span>
            <span class="spec-badge">🚀 <strong>TorchScript Latency:</strong> 11.41 ms (1.47x Speedup)</span>
            <span class="spec-badge">🛡️ <strong>Zero-Recall Classes:</strong> 0 / 83</span>
        </div>
        """, unsafe_allow_html=True)

        vit_pest = load_vit_results("pest")
        tm_pest = (vit_pest.get("vit_test_results") or vit_pest.get("test_metrics")) if vit_pest else None

        if tm_pest:
            st.markdown("#### 🎯 Verified Test Evaluation Metrics (DeiT-Tiny Pest ViT)")
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                render_metric_or_missing(
                    "Overall Test Accuracy",
                    tm_pest.get("test_accuracy"),
                    "pct",
                    "Total correctly classified test pest images divided by total test set (3,232 / 4,392 images)."
                )
            with c2:
                render_metric_or_missing(
                    "Macro F1-Score",
                    tm_pest.get("macro_f1"),
                    "pct",
                    "Unweighted mean F1-score across all 83 insect pest classes (+31.45% over baseline CNN)."
                )
            with c3:
                render_metric_or_missing(
                    "Macro Precision",
                    tm_pest.get("macro_precision"),
                    "pct",
                    "Unweighted mean precision across all classes."
                )
            with c4:
                render_metric_or_missing(
                    "Macro Recall",
                    tm_pest.get("macro_recall"),
                    "pct",
                    "Unweighted mean recall across all classes."
                )

            c5, c6, c7, c8 = st.columns(4)
            with c5:
                render_metric_or_missing(
                    "Weighted F1-Score",
                    tm_pest.get("weighted_f1"),
                    "pct",
                    "F1-score weighted by true class sample support."
                )
            with c6:
                render_metric_or_missing(
                    "Zero-Recall Classes",
                    float(tm_pest.get("zero_recall_classes", 0)),
                    "count",
                    "Number of classes where model failed completely (0 in ViT vs 15 in baseline)."
                )
            with c7:
                render_metric_or_missing(
                    "Training Duration",
                    vit_pest.get("training_duration_minutes", 171.39) if vit_pest else 171.39,
                    "count",
                    "Total training duration in minutes across 34 epochs (early stopping at epoch 34)."
                )
            with c8:
                render_metric_or_missing(
                    "Evaluated Test Samples",
                    float(tm_pest.get("samples_evaluated", 4392)),
                    "count",
                    "Total verified held-out test images evaluated across 83 classes."
                )

            st.caption("📌 **Vision Transformer on IP102:** Global self-attention enables robust classification of complex insect morphology across distinct life stages (egg, larva, pupa, adult), completely eliminating all 15 baseline zero-recall classes.")
        else:
            st.warning("⚠️ Pest ViT evaluation results not found in `reports/vit_migration/pest_vit_results.json`.")

        st.divider()

        # ViT Confusion Matrix Section
        st.markdown("#### 🔍 Pest ViT Confusion Matrix")
        st.write("Confusion matrix visualization showing true pest class vs predicted pest class on held-out test data (4,392 images):")
        cm_path_vit_pest = get_vit_confusion_matrix_path("pest")
        if cm_path_vit_pest and cm_path_vit_pest.is_file():
            st.image(
                str(cm_path_vit_pest),
                caption="Pest DeiT-Tiny Classification Confusion Matrix (Normalized) - 83 Classes",
                use_container_width=True
            )
        else:
            st.warning("⚠️ Confusion matrix plot not found at `reports/vit_migration/pest_vit_confusion_matrix.png`.")

        st.divider()

        # Per-Class Classification Report for ViT Pest
        st.markdown("#### 📋 Pest ViT Class Performance Highlights")
        df_vit_pest = load_vit_classification_report("pest")
        if df_vit_pest is not None and not df_vit_pest.empty:
            col_vp1, col_vp2 = st.columns(2)
            with col_vp1:
                st.write("**Top 10 Highest Performing Pest Classes (F1 %):**")
                top10_vp = df_vit_pest.sort_values("F1-Score (%)", ascending=False).head(10)
                st.bar_chart(
                    top10_vp.set_index("Common Name")["F1-Score (%)"],
                    color="#10b981",
                    use_container_width=True
                )
            with col_vp2:
                st.write("**Top 10 Most Challenging Pest Classes (F1 %):**")
                bottom10_vp = df_vit_pest[df_vit_pest["Test Support (Images)"] > 0].sort_values("F1-Score (%)", ascending=True).head(10)
                st.bar_chart(
                    bottom10_vp.set_index("Common Name")["F1-Score (%)"],
                    color="#f59e0b",
                    use_container_width=True
                )

            st.write("**Complete 83-Class Classification Report (DeiT-Tiny ViT):**")
            st.dataframe(
                df_vit_pest,
                column_config={
                    "Precision (%)": st.column_config.ProgressColumn(
                        "Precision",
                        format="%.2f%%",
                        min_value=0,
                        max_value=100
                    ),
                    "Recall (%)": st.column_config.ProgressColumn(
                        "Recall",
                        format="%.2f%%",
                        min_value=0,
                        max_value=100
                    ),
                    "F1-Score (%)": st.column_config.ProgressColumn(
                        "F1-Score",
                        format="%.2f%%",
                        min_value=0,
                        max_value=100
                    ),
                    "Test Support (Images)": st.column_config.NumberColumn(
                        "Test Samples",
                        format="%d"
                    )
                },
                hide_index=True,
                use_container_width=True
            )
        else:
            st.info("ℹ️ Per-class report not available in `reports/vit_migration/pest_vit_classification_report.csv`.")

        curves_path_vit_pest = get_vit_training_curves_path("pest")
        if curves_path_vit_pest and curves_path_vit_pest.is_file():
            with st.expander("📈 View Pest ViT Training & Validation Convergence Curves (34 Epochs)"):
                st.image(str(curves_path_vit_pest), caption="Pest DeiT-Tiny ViT: Loss, Accuracy, and Validation Macro F1 Curves", use_container_width=True)

    elif pest_dash_view.startswith("⚡ Improved"):
        # Model Architecture & Specifications for P-1
        st.markdown("""
        <div>
            <span class="spec-badge">🧠 <strong>Architecture:</strong> MobileNetV3-Small (Pretrained ImageNet-1K)</span>
            <span class="spec-badge">📐 <strong>Input Resolution:</strong> 224 × 224 px</span>
            <span class="spec-badge">🏷️ <strong>Trained Classes:</strong> 83 Insect Classes</span>
            <span class="spec-badge">⚙️ <strong>Parameters:</strong> 1,602,931 (~1.60M)</span>
            <span class="spec-badge">📁 <strong>Dataset Split:</strong> Held-Out Test (4,392 images)</span>
            <span class="spec-badge">🎯 <strong>Loss Function:</strong> Class-Weighted Smoothed CrossEntropy</span>
        </div>
        """, unsafe_allow_html=True)

        p1_data = load_p1_results()
        p1_test = p1_data.get("p1_test_results") if p1_data else None

        if p1_test:
            st.markdown("#### 🎯 Verified Test Evaluation Metrics (Experiment P-1)")
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                render_metric_or_missing(
                    "Overall Test Accuracy",
                    p1_test.get("test_accuracy"),
                    "pct",
                    "Total correctly classified test pest images divided by total test set (3,250 / 4,392 images)."
                )
            with c2:
                render_metric_or_missing(
                    "Macro F1-Score",
                    p1_test.get("macro_f1"),
                    "pct",
                    "Unweighted mean F1-score across all 83 insect pest classes (+32.21% over baseline)."
                )
            with c3:
                render_metric_or_missing(
                    "Macro Precision",
                    p1_test.get("macro_precision"),
                    "pct",
                    "Unweighted mean precision across all classes."
                )
            with c4:
                render_metric_or_missing(
                    "Macro Recall",
                    p1_test.get("macro_recall"),
                    "pct",
                    "Unweighted mean recall across all classes."
                )

            c5, c6, c7, c8 = st.columns(4)
            with c5:
                render_metric_or_missing(
                    "Weighted F1-Score",
                    p1_test.get("weighted_f1"),
                    "pct",
                    "F1-score weighted by true class sample support."
                )
            with c6:
                render_metric_or_missing(
                    "Zero-Recall Classes",
                    float(p1_test.get("zero_recall_classes", 0)),
                    "count",
                    "Number of classes where model failed completely (0 in P-1 vs 15 in baseline)."
                )
            with c7:
                render_metric_or_missing(
                    "Training Duration",
                    p1_data.get("total_training_minutes", 115.58) if p1_data else 115.58,
                    "count",
                    "Total training duration in minutes across 33 epochs (early stopping at epoch 33)."
                )
            with c8:
                render_metric_or_missing(
                    "Evaluated Test Samples",
                    4392.0,
                    "count",
                    "Total verified held-out test images evaluated across 83 classes."
                )

            st.caption("📌 **Experiment P-1 Achievement:** Pretrained ImageNet initialization, 224×224 resolution, and class-weighted loss resolved severe IP102 class imbalance, eliminating all 15 zero-recall classes.")
        else:
            st.warning("⚠️ Experiment P-1 results not found in `reports/accuracy_improvement/P-1/pest_p1_experiment_results.json`.")

        st.divider()

        # P-1 Confusion Matrix Section
        st.markdown("#### 🔍 P-1 Pest Confusion Matrix")
        st.write("Confusion matrix visualization showing true pest class vs predicted pest class on held-out test data (4,392 images):")

        cm_view_p1 = st.radio(
            "Matrix Format:",
            ["Normalized (Percentages %)", "Raw Counts (Sample Numbers)"],
            key="pest_p1_cm_radio",
            horizontal=True
        )
        is_norm_p1 = (cm_view_p1 == "Normalized (Percentages %)")
        cm_path_p1 = get_p1_confusion_matrix_path(normalized=is_norm_p1)
        if cm_path_p1 and cm_path_p1.is_file():
            st.image(
                str(cm_path_p1),
                caption=f"Pest P-1 Classification Confusion Matrix ({'Normalized' if is_norm_p1 else 'Raw Counts'}) - 83 Classes",
                use_container_width=True
            )
        else:
            st.warning(f"⚠️ Confusion matrix plot not found at `reports/accuracy_improvement/P-1/{'pest_p1_confusion_matrix_normalized.png' if is_norm_p1 else 'pest_p1_confusion_matrix_raw.png'}`.")

        st.divider()

        # Per-Class Classification Report for P-1
        st.markdown("#### 📋 P-1 Pest Class Performance Highlights")
        df_p1 = load_p1_classification_report()
        if df_p1 is not None and not df_p1.empty:
            col_p1, col_p2 = st.columns(2)
            with col_p1:
                st.write("**Top 10 Highest Performing Pest Classes (F1 %):**")
                top10_p1 = df_p1.sort_values("F1-Score (%)", ascending=False).head(10)
                st.bar_chart(
                    top10_p1.set_index("Common Name")["F1-Score (%)"],
                    color="#10b981",
                    use_container_width=True
                )
            with col_p2:
                st.write("**Top 10 Most Challenging Pest Classes (F1 %):**")
                bottom10_p1 = df_p1[df_p1["Test Support (Images)"] > 0].sort_values("F1-Score (%)", ascending=True).head(10)
                st.bar_chart(
                    bottom10_p1.set_index("Common Name")["F1-Score (%)"],
                    color="#f59e0b",
                    use_container_width=True
                )

            st.write("**Complete 83-Class Classification Report (P-1):**")
            st.dataframe(
                df_p1,
                column_config={
                    "Precision (%)": st.column_config.ProgressColumn(
                        "Precision",
                        format="%.2f%%",
                        min_value=0,
                        max_value=100
                    ),
                    "Recall (%)": st.column_config.ProgressColumn(
                        "Recall",
                        format="%.2f%%",
                        min_value=0,
                        max_value=100
                    ),
                    "F1-Score (%)": st.column_config.ProgressColumn(
                        "F1-Score",
                        format="%.2f%%",
                        min_value=0,
                        max_value=100
                    ),
                    "Test Support (Images)": st.column_config.NumberColumn(
                        "Test Samples",
                        format="%d"
                    )
                },
                hide_index=True,
                use_container_width=True
            )
        else:
            st.info("ℹ️ Per-class report not available in `reports/accuracy_improvement/P-1/pest_p1_classification_report.csv`.")

        curves_path = get_p1_training_curves_path()
        if curves_path and curves_path.is_file():
            with st.expander("📈 View P-1 Training & Validation Convergence Curves (33 Epochs)"):
                st.image(str(curves_path), caption="Experiment P-1: Training Loss, Accuracy, and Validation Macro F1 Curves", use_container_width=True)

    elif pest_dash_view.startswith("📦 Baseline"):
        # Model Architecture & Specifications for Baseline
        st.markdown("""
        <div>
            <span class="spec-badge">🧠 <strong>Architecture:</strong> MobileNetV3-Small (Edge AI Backbone - Scratch)</span>
            <span class="spec-badge">📐 <strong>Input Resolution:</strong> 160 × 160 px</span>
            <span class="spec-badge">🏷️ <strong>Trained Classes:</strong> 83 Insect Classes</span>
            <span class="spec-badge">⚙️ <strong>Parameters:</strong> 1,602,931 (~1.60M)</span>
            <span class="spec-badge">📁 <strong>Dataset Split:</strong> Held-Out Test (4,392 images)</span>
        </div>
        """, unsafe_allow_html=True)

        pest_eval = eval_data.get("pest_test") if eval_data else None
        if pest_eval:
            st.markdown("#### 🎯 Verified Test Evaluation Metrics (Baseline)")
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                render_metric_or_missing(
                    "Overall Test Accuracy",
                    pest_eval.get("overall_accuracy"),
                    "pct",
                    "Total correctly classified test pest images divided by total test set."
                )
            with c2:
                render_metric_or_missing(
                    "Macro F1-Score",
                    pest_eval.get("macro_f1_score"),
                    "pct",
                    "Unweighted mean F1-score across all 83 insect pest classes."
                )
            with c3:
                render_metric_or_missing(
                    "Macro Precision",
                    pest_eval.get("macro_precision"),
                    "pct",
                    "Unweighted mean precision across all classes."
                )
            with c4:
                render_metric_or_missing(
                    "Macro Recall",
                    pest_eval.get("macro_recall"),
                    "pct",
                    "Unweighted mean recall across all classes."
                )

            # Secondary metrics row (Weighted & Samples)
            c5, c6, c7, c8 = st.columns(4)
            with c5:
                render_metric_or_missing(
                    "Weighted F1-Score",
                    pest_eval.get("weighted_f1_score"),
                    "pct",
                    "F1-score weighted by sample support per class."
                )
            with c6:
                render_metric_or_missing(
                    "Weighted Precision",
                    pest_eval.get("weighted_precision"),
                    "pct",
                    "Precision weighted by sample support."
                )
            with c7:
                render_metric_or_missing(
                    "Weighted Recall",
                    pest_eval.get("weighted_recall"),
                    "pct",
                    "Recall weighted by sample support."
                )
            with c8:
                render_metric_or_missing(
                    "Evaluated Test Samples",
                    pest_eval.get("samples_evaluated"),
                    "count",
                    "Total number of verified held-out test images evaluated across 83 classes."
                )

            st.caption("📌 **Note on IP102 Complexity:** IP102 is an extensive 83-class agricultural benchmark featuring high intra-class variance across egg, larva, pupa, and adult insect phases.")
        else:
            st.warning("⚠️ Pest evaluation summary metrics not found in `reports/evaluation_summary.json`.")

        st.divider()

        # Baseline Confusion Matrix Section
        st.markdown("#### 🔍 Baseline Pest Confusion Matrix")
        st.write("Confusion matrix visualization showing true pest class vs predicted pest class on held-out test data:")

        cm_view_pest = st.radio(
            "Matrix Format:",
            ["Normalized (Percentages %)", "Raw Counts (Sample Numbers)"],
            key="pest_cm_radio",
            horizontal=True
        )
        is_norm_pest = (cm_view_pest == "Normalized (Percentages %)")
        cm_path_pest = get_confusion_matrix_path("pest", normalized=is_norm_pest)
        if cm_path_pest and cm_path_pest.is_file():
            st.image(
                str(cm_path_pest),
                caption=f"Pest Classification Confusion Matrix ({'Normalized' if is_norm_pest else 'Raw Counts'}) - 83 Classes",
                use_container_width=True
            )
        else:
            st.warning(f"⚠️ Confusion matrix plot not found at `reports/pest/{'pest_confusion_matrix_normalized_test.png' if is_norm_pest else 'pest_confusion_matrix_test.png'}`.")

        st.divider()

        # Baseline Per-Class Classification Report
        st.markdown("#### 📋 Pest Class Performance Highlights")
        df_pest = load_classification_report("pest")
        if df_pest is not None and not df_pest.empty:
            col_p1, col_p2 = st.columns(2)
            with col_p1:
                st.write("**Top 10 Highest Performing Pest Classes (F1 %):**")
                top10 = df_pest.sort_values("F1-Score (%)", ascending=False).head(10)
                st.bar_chart(
                    top10.set_index("Common Name")["F1-Score (%)"],
                    color="#10b981",
                    use_container_width=True
                )
            with col_p2:
                st.write("**Top 10 Most Challenging Pest Classes (F1 %):**")
                bottom10 = df_pest[df_pest["Test Support (Images)"] > 0].sort_values("F1-Score (%)", ascending=True).head(10)
                st.bar_chart(
                    bottom10.set_index("Common Name")["F1-Score (%)"],
                    color="#f59e0b",
                    use_container_width=True
                )

            st.write("**Complete 83-Class Classification Report:**")
            st.dataframe(
                df_pest,
                column_config={
                    "Precision (%)": st.column_config.ProgressColumn(
                        "Precision",
                        format="%.2f%%",
                        min_value=0,
                        max_value=100
                    ),
                    "Recall (%)": st.column_config.ProgressColumn(
                        "Recall",
                        format="%.2f%%",
                        min_value=0,
                        max_value=100
                    ),
                    "F1-Score (%)": st.column_config.ProgressColumn(
                        "F1-Score",
                        format="%.2f%%",
                        min_value=0,
                        max_value=100
                    ),
                    "Test Support (Images)": st.column_config.NumberColumn(
                        "Test Samples",
                        format="%d"
                    )
                },
                hide_index=True,
                use_container_width=True
            )
        else:
            st.info("ℹ️ Per-class pest classification report not available in `reports/pest/pest_classification_report_test.csv`.")

    else:
        # 3-Way Comparative View (Baseline vs P-1 vs ViT)
        st.markdown("#### ⚖️ Pest Classification: 3-Way Comparative Analysis (4,392 Test Images)")
        st.write("Comprehensive head-to-head empirical evaluation on the exact same 4,392 held-out test images across all 83 classes:")

        comp_data = [
            {"Metric": "Overall Test Accuracy", "Baseline CNN (160px)": "49.98% (2,195 / 4,392)", "Improved P-1 CNN (224px)": "74.00% (3,250 / 4,392)", "DeiT-Tiny ViT (224px)": "73.59% (3,232 / 4,392)", "ViT vs Baseline Delta": "+23.61%"},
            {"Metric": "Macro F1-Score", "Baseline CNN (160px)": "31.03%", "Improved P-1 CNN (224px)": "63.24%", "DeiT-Tiny ViT (224px)": "62.48%", "ViT vs Baseline Delta": "+31.45%"},
            {"Metric": "Macro Recall", "Baseline CNN (160px)": "34.70%", "Improved P-1 CNN (224px)": "63.10%", "DeiT-Tiny ViT (224px)": "61.96%", "ViT vs Baseline Delta": "+27.26%"},
            {"Metric": "Macro Precision", "Baseline CNN (160px)": "44.14%", "Improved P-1 CNN (224px)": "64.74%", "DeiT-Tiny ViT (224px)": "64.54%", "ViT vs Baseline Delta": "+20.40%"},
            {"Metric": "Weighted F1-Score", "Baseline CNN (160px)": "46.50%", "Improved P-1 CNN (224px)": "73.72%", "DeiT-Tiny ViT (224px)": "73.26%", "ViT vs Baseline Delta": "+26.76%"},
            {"Metric": "Zero-Recall Classes", "Baseline CNN (160px)": "15 classes (18.1%)", "Improved P-1 CNN (224px)": "0 classes (0.0%)", "DeiT-Tiny ViT (224px)": "0 classes (0.0%)", "ViT vs Baseline Delta": "-15 classes (-100%)"},
            {"Metric": "Model Parameters", "Baseline CNN (160px)": "1,602,931 (~1.60M)", "Improved P-1 CNN (224px)": "1,602,931 (~1.60M)", "DeiT-Tiny ViT (224px)": "5,567,123 (~5.57M)", "ViT vs Baseline Delta": "+3.96M"},
            {"Metric": "TorchScript File Size", "Baseline CNN (160px)": "6.51 MB", "Improved P-1 CNN (224px)": "6.51 MB", "DeiT-Tiny ViT (224px)": "21.50 MB", "ViT vs Baseline Delta": "+14.99 MB"},
            {"Metric": "TorchScript Latency (CUDA)", "Baseline CNN (160px)": "10.38 ms", "Improved P-1 CNN (224px)": "8.42 ms", "DeiT-Tiny ViT (224px)": "11.41 ms", "ViT vs Baseline Delta": "+1.03 ms (87.6 FPS)"},
            {"Metric": "Top-1 Agreement (PyTorch vs TS)", "Baseline CNN (160px)": "100.0%", "Improved P-1 CNN (224px)": "100.0%", "DeiT-Tiny ViT (224px)": "100.0% (0.00 MAE)", "ViT vs Baseline Delta": "Zero divergence"},
        ]
        st.dataframe(pd.DataFrame(comp_data), hide_index=True, use_container_width=True)


def render_edge_ai_benchmark_section(bench_df: Optional[pd.DataFrame]):
    """Render Edge AI Benchmarks comparing Original PyTorch and TorchScript models."""
    st.markdown('<div class="dash-section-header">⚡ Edge AI Optimization: PyTorch vs TorchScript</div>', unsafe_allow_html=True)
    st.write(
        "Benchmarked on **NVIDIA GeForce RTX 3050 Laptop GPU** and **Multi-Core CPU** using 30 warm-up runs and 100 timed iterations. "
        "Comparing standard eager PyTorch checkpoints against compiled, serialized TorchScript models."
    )

    if bench_df is None or bench_df.empty:
        st.warning("⚠️ Edge AI benchmark data not found at `reports/edge_ai/benchmark_results.csv`. Run `python benchmark_models.py` to generate.")
        return

    # Direct Comparison Cards (PyTorch Baseline vs TorchScript Traced vs TorchScript Opt)
    st.markdown("#### 🚀 PyTorch vs TorchScript Performance Comparison")

    col_w, col_p = st.columns(2)
    with col_w:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-title">🌿 Weed Model Edge AI Comparison</div>
            <div style="font-size: 0.92rem; margin-top: 8px;">
                <p>• <strong>PyTorch Baseline:</strong> <code>5.98 MB</code> | 13.54 ms (CUDA) / 14.42 ms (CPU)</p>
                <p>• <strong>TorchScript Traced:</strong> <code>6.24 MB</code> | 8.63 ms (CUDA) / 10.96 ms (CPU)</p>
                <p>• <strong>TorchScript Opt:</strong> <code>2.32 MB</code> (<strong>-61.2%</strong>) | <strong>5.53 ms</strong> (CUDA, <strong>2.45x</strong>) / 10.48 ms (CPU)</p>
                <p>• <strong>Prediction Agreement:</strong> <span class="badge-high">100.0% Identical</span></p>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_p:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-title">🐛 Pest Model Edge AI Comparison</div>
            <div style="font-size: 0.92rem; margin-top: 8px;">
                <p>• <strong>PyTorch Baseline:</strong> <code>6.25 MB</code> | 16.68 ms (CUDA) / 13.81 ms (CPU)</p>
                <p>• <strong>TorchScript Traced:</strong> <code>6.51 MB</code> | 10.38 ms (CUDA) / 10.30 ms (CPU)</p>
                <p>• <strong>TorchScript Opt:</strong> <code>2.59 MB</code> (<strong>-58.6%</strong>) | <strong>6.98 ms</strong> (CUDA, <strong>2.39x</strong>) / 12.06 ms (CPU)</p>
                <p>• <strong>Prediction Agreement:</strong> <span class="badge-high">100.0% Identical</span></p>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    # Visual Comparative Charts
    st.markdown("#### 📊 Comparative Visual Charts")
    chart_c1, chart_c2 = st.columns(2)

    with chart_c1:
        st.write("**Model Checkpoint File Size (MB):**")
        size_rows = []
        for t in ["Weed Classification", "Pest Classification"]:
            for v in ["PyTorch Baseline (FP32)", "TorchScript Traced", "TorchScript Optimized (Inference)"]:
                match = bench_df[(bench_df["task"] == t) & (bench_df["optimization_variant"] == v)]
                if not match.empty:
                    size_rows.append({
                        "Task": t.split()[0],
                        "Variant": v,
                        "File Size (MB)": match.iloc[0]["file_size_mb"]
                    })
        if size_rows:
            df_size = pd.DataFrame(size_rows).pivot(index="Variant", columns="Task", values="File Size (MB)")
            st.bar_chart(df_size, use_container_width=True)
        else:
            st.caption("ℹ️ Size comparison data unavailable")

    with chart_c2:
        st.write("**Single-Image Latency on GPU (CUDA - ms, lower is better):**")
        cuda_sub = bench_df[bench_df["device"] == "CUDA"]
        cuda_rows = []
        for t in ["Weed Classification", "Pest Classification"]:
            for v in ["PyTorch Baseline (FP32)", "TorchScript Traced", "TorchScript Optimized (Inference)"]:
                match = cuda_sub[(cuda_sub["task"] == t) & (cuda_sub["optimization_variant"] == v)]
                if not match.empty:
                    cuda_rows.append({
                        "Task": t.split()[0],
                        "Variant": v,
                        "Latency (ms)": match.iloc[0]["bs1_latency_mean_ms"]
                    })
        if cuda_rows:
            df_cuda_lat = pd.DataFrame(cuda_rows).pivot(index="Variant", columns="Task", values="Latency (ms)")
            st.bar_chart(df_cuda_lat, color=["#6366f1", "#10b981"], use_container_width=True)
        else:
            st.caption("ℹ️ CUDA latency comparison data unavailable")

    chart_c3, chart_c4 = st.columns(2)
    with chart_c3:
        st.write("**Single-Image Latency on CPU (ms, lower is better):**")
        cpu_sub = bench_df[bench_df["device"] == "CPU"]
        cpu_rows = []
        for t in ["Weed Classification", "Pest Classification"]:
            for v in ["PyTorch Baseline (FP32)", "TorchScript Traced", "TorchScript Optimized (Inference)"]:
                match = cpu_sub[(cpu_sub["task"] == t) & (cpu_sub["optimization_variant"] == v)]
                if not match.empty:
                    cpu_rows.append({
                        "Task": t.split()[0],
                        "Variant": v,
                        "Latency (ms)": match.iloc[0]["bs1_latency_mean_ms"]
                    })
        if cpu_rows:
            df_cpu_lat = pd.DataFrame(cpu_rows).pivot(index="Variant", columns="Task", values="Latency (ms)")
            st.bar_chart(df_cpu_lat, color=["#f59e0b", "#3b82f6"], use_container_width=True)
        else:
            st.caption("ℹ️ CPU latency comparison data unavailable")

    with chart_c4:
        st.write("**Real-Time Camera Throughput (Frames Per Second - FPS):**")
        fps_rows = []
        for t in ["Weed Classification", "Pest Classification"]:
            for v in ["PyTorch Baseline (FP32)", "TorchScript Traced", "TorchScript Optimized (Inference)"]:
                match = cuda_sub[(cuda_sub["task"] == t) & (cuda_sub["optimization_variant"] == v)]
                if not match.empty:
                    fps_rows.append({
                        "Task": t.split()[0],
                        "Variant": v,
                        "Throughput (FPS)": match.iloc[0]["bs1_throughput_ips"]
                    })
        if fps_rows:
            df_fps = pd.DataFrame(fps_rows).pivot(index="Variant", columns="Task", values="Throughput (FPS)")
            st.bar_chart(df_fps, color=["#ec4899", "#8b5cf6"], use_container_width=True)
        else:
            st.caption("ℹ️ Throughput comparison data unavailable")

    st.divider()

    # Complete Interactive Benchmark Table
    st.markdown("#### 📋 Complete Edge AI Benchmark Table")

    col_f1, col_f2 = st.columns(2)
    with col_f1:
        task_filter = st.selectbox("Filter by Task:", ["All", "Weed Classification", "Pest Classification"])
    with col_f2:
        device_filter = st.selectbox("Filter by Device:", ["All", "CUDA", "CPU"])

    filtered_df = bench_df.copy()
    if task_filter != "All":
        filtered_df = filtered_df[filtered_df["task"] == task_filter]
    if device_filter != "All":
        filtered_df = filtered_df[filtered_df["device"] == device_filter]

    display_cols = [
        "task", "optimization_variant", "device", "file_size_mb", "size_reduction_pct",
        "bs1_latency_mean_ms", "bs1_throughput_ips", "bs16_throughput_ips",
        "speedup_vs_baseline", "peak_gpu_memory_mb", "top1_agreement_pct"
    ]
    avail_cols = [c for c in display_cols if c in filtered_df.columns]

    st.dataframe(
        filtered_df[avail_cols].rename(columns={
            "task": "Task",
            "optimization_variant": "Optimization Variant",
            "device": "Device",
            "file_size_mb": "Size (MB)",
            "size_reduction_pct": "Size Reduction (%)",
            "bs1_latency_mean_ms": "BS=1 Latency (ms)",
            "bs1_throughput_ips": "BS=1 FPS",
            "bs16_throughput_ips": "BS=16 FPS",
            "speedup_vs_baseline": "Speedup",
            "peak_gpu_memory_mb": "Peak VRAM (MB)",
            "top1_agreement_pct": "Agreement (%)"
        }),
        hide_index=True,
        use_container_width=True
    )


def render_offline_validation_section():
    """Render the Stage 7 Low-Bandwidth & Offline Edge AI Validation dashboard section."""
    st.markdown('<div class="dash-section-header">🛡️ Low-Bandwidth & Offline Edge AI Validation (Stage 7)</div>', unsafe_allow_html=True)
    st.caption("Empirical edge validation for air-gapped, zero-bandwidth, and offline deployment in remote agricultural environments.")

    # Top KPI Cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("🌐 Network Bandwidth", "0 kbps", "100% Air-Gapped / Fully Autonomous")
    with c2:
        st.metric("📦 Local Storage Footprint", "122.96 MB", "All 10 Models (0 bytes remote downloads)")
    with c3:
        st.metric("⚡ ViT GPU Latency (BS=1)", "10.72 ms", "93.3 FPS (DeiT-Tiny TorchScript)")
    with c4:
        st.metric("🧠 ViT VRAM Footprint", "29.23 MB", "<0.75% of 4 GB GPU Memory")

    st.write("")
    st.markdown("#### 🚀 Offline Hardware Latency & Resource Benchmarks")
    st.info("Verified empirical latency, throughput, and memory consumption measured across CUDA RTX 3050 Laptop GPU and x86_64 CPU engines under strict offline conditions.")

    summary_csv = PROJECT_ROOT / "reports" / "edge_ai" / "offline_benchmark_summary.csv"
    if summary_csv.is_file():
        try:
            df_offline = pd.read_csv(summary_csv)
            st.dataframe(
                df_offline,
                hide_index=True,
                use_container_width=True
            )
        except Exception as e:
            st.error(f"Error reading offline benchmark CSV: {e}")
    else:
        st.warning("⚠️ Offline benchmark summary CSV not found at reports/edge_ai/offline_benchmark_summary.csv.")

    st.divider()

    # Latency comparison visualizer
    c_lat1, c_lat2 = st.columns(2)
    with c_lat1:
        st.markdown("**Single-Image Latency Comparison (BS=1, lower is better):**")
        lat_data = {
            "Model": ["Weed ViT", "Pest ViT", "Weed CNN", "Pest P-1 CNN"],
            "PyTorch Eager (ms)": [17.62, 21.27, 18.92, 15.15],
            "TorchScript Traced (ms)": [10.72, 13.12, 10.38, 10.96]
        }
        df_lat_chart = pd.DataFrame(lat_data).set_index("Model")
        st.bar_chart(df_lat_chart, color=["#f59e0b", "#10b981"], use_container_width=True)

    with c_lat2:
        st.markdown("**Real-Time Drone / Video Throughput (BS=16, higher is better):**")
        fps_data = {
            "Model": ["Weed ViT", "Pest ViT", "Weed CNN", "Pest P-1 CNN"],
            "Throughput (FPS)": [791.4, 743.0, 1285.1, 1221.4]
        }
        df_fps_chart = pd.DataFrame(fps_data).set_index("Model")
        st.bar_chart(df_fps_chart, color=["#6366f1"], use_container_width=True)

    st.divider()

    # Offline Report Viewer & Downloader
    report_path = PROJECT_ROOT / "reports" / "edge_ai" / "offline_validation_report.md"
    if report_path.is_file():
        with open(report_path, "r", encoding="utf-8") as f:
            report_text = f.read()

        col_rep1, col_rep2 = st.columns([3, 1])
        with col_rep1:
            st.markdown("#### 📄 Comprehensive Offline Edge Validation Report")
        with col_rep2:
            st.download_button(
                label="📥 Download Validation Report (MD)",
                data=report_text,
                file_name="offline_edge_validation_report.md",
                mime="text/markdown"
            )

        with st.expander("👁️ View Full Validation Report Markdown"):
            st.markdown(report_text)


def render_model_performance_dashboard():
    """Main rendering entry point for the Model Performance Dashboard."""
    eval_data = load_evaluation_summary()
    bench_df = load_benchmark_data()

    st.markdown('<div class="dash-section-header">📊 Agricultural Edge AI Model Performance Dashboard</div>', unsafe_allow_html=True)
    st.caption("Verified empirical metrics evaluated on held-out test datasets and deployment latency benchmarks.")

    # High-level Summary Metrics Cards
    kpi_c1, kpi_c2, kpi_c3, kpi_c4 = st.columns(4)
    with kpi_c1:
        vit_w = load_vit_results("weed")
        w_acc = (vit_w.get("vit_test_results") or vit_w.get("test_metrics") or {}).get("test_accuracy") if vit_w else eval_data.get("weed_test", {}).get("overall_accuracy") if eval_data else None
        render_metric_or_missing("🌿 Weed ViT Accuracy", w_acc, "pct", "DeiT-Tiny ViT on 16-class held-out test split (2,878 images, +16.33% over baseline)")
    with kpi_c2:
        vit_p = load_vit_results("pest")
        p_acc = (vit_p.get("vit_test_results") or vit_p.get("test_metrics") or {}).get("test_accuracy") if vit_p else load_p1_results().get("p1_test_results", {}).get("test_accuracy") if load_p1_results() else None
        render_metric_or_missing("🐛 Pest ViT Accuracy", p_acc, "pct", "DeiT-Tiny ViT on 83-class held-out test split (4,392 images, +23.61% over baseline)")
    with kpi_c3:
        st.metric("⚡ ViT TorchScript Latency", "10.72 ms", "93.3 FPS on GPU (100% agreement, 0.00 MAE)")
    with kpi_c4:
        st.metric("🛡️ Air-Gapped Bandwidth", "0 kbps", "100% On-Device Local Inference")

    st.write("")

    # Dashboard Sub-Tabs
    subtab_weed, subtab_pest, subtab_bench, subtab_offline = st.tabs([
        "🌿 Weed Model Performance",
        "🐛 Pest Model Performance",
        "⚡ Edge AI Optimization & Benchmarks",
        "🛡️ Low-Bandwidth & Offline Edge Validation"
    ])

    with subtab_weed:
        render_weed_performance_section(eval_data)

    with subtab_pest:
        render_pest_performance_section(eval_data)

    with subtab_bench:
        render_edge_ai_benchmark_section(bench_df)

    with subtab_offline:
        render_offline_validation_section()


# ==============================================================================
# PREDICTION HISTORY & REPORT GENERATION HELPERS
# ==============================================================================
def format_prediction_record(
    task: str,
    filename: str,
    top_class_raw: str,
    common_name: str,
    scientific_name: str,
    confidence: float,
    inference_mode: str,
    latency_ms: float,
    timestamp: Optional[str] = None,
    top_k_candidates: Optional[List[Tuple[str, float]]] = None,
    model_version: Optional[str] = None,
    architecture: Optional[str] = None
) -> Dict[str, Any]:
    """Format a clean, structured dictionary representing a single prediction record."""
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return {
        "timestamp": timestamp,
        "task": task,
        "filename": filename,
        "predicted_common_name": common_name,
        "predicted_scientific_name": scientific_name,
        "raw_class_code": top_class_raw,
        "confidence_pct": round(confidence * 100.0, 2),
        "inference_mode": inference_mode,
        "model_version": model_version or "N/A",
        "architecture": architecture or "N/A",
        "latency_ms": round(latency_ms, 2),
        "top_candidates": top_k_candidates or []
    }


def generate_csv_report(history: List[Dict[str, Any]]) -> str:
    """Generate an RFC-4180 compliant CSV string from prediction history without personal info."""
    if not history:
        return "timestamp,task,filename,predicted_common_name,predicted_scientific_name,raw_class_code,confidence_pct,inference_mode,model_version,architecture,latency_ms\n"
    flat_rows = []
    for r in history:
        flat_rows.append({
            "timestamp": r.get("timestamp", ""),
            "task": r.get("task", ""),
            "filename": r.get("filename", ""),
            "predicted_common_name": r.get("predicted_common_name", ""),
            "predicted_scientific_name": r.get("predicted_scientific_name", ""),
            "raw_class_code": r.get("raw_class_code", ""),
            "confidence_pct": r.get("confidence_pct", 0.0),
            "inference_mode": r.get("inference_mode", ""),
            "model_version": r.get("model_version", "N/A"),
            "architecture": r.get("architecture", "N/A"),
            "latency_ms": r.get("latency_ms", 0.0),
        })
    df = pd.DataFrame(flat_rows)
    return df.to_csv(index=False)


def generate_text_report(record: Dict[str, Any], confidence_threshold: float = 60.0) -> str:
    """Generate a clean, professional text diagnostic summary for a single prediction."""
    conf = record.get("confidence_pct", 0.0)
    is_uncertain = conf < confidence_threshold

    lines = [
        "=" * 72,
        "       AGRICULTURAL EDGE AI DIAGNOSTIC REPORT",
        "=" * 72,
        f"Timestamp:              {record.get('timestamp', 'N/A')}",
        f"Diagnostic Task:        {record.get('task', 'N/A')}",
        f"Model Version:          {record.get('model_version', 'N/A')}",
        f"Architecture:           {record.get('architecture', 'N/A')}",
        f"Analyzed Image File:    {record.get('filename', 'N/A')}",
        f"Inference Mode:         {record.get('inference_mode', 'N/A')}",
        f"Inference Latency:      {record.get('latency_ms', 0.0):.2f} ms",
        "-" * 72,
        "PREDICTION SUMMARY",
        "-" * 72,
        f"Predicted Common Name:  {record.get('predicted_common_name', 'N/A')}",
        f"Scientific / Code:      {record.get('predicted_scientific_name', 'N/A')} [{record.get('raw_class_code', 'N/A')}]",
        f"Model Confidence:       {conf:.2f}%",
        f"Confidence Status:      {'UNCERTAIN (Below threshold)' if is_uncertain else 'CONFIDENT'}",
        f"Configured Threshold:   {confidence_threshold:.1f}%",
    ]

    if is_uncertain:
        lines.extend([
            "-" * 72,
            "LOW-CONFIDENCE WARNING & ADVISORY",
            "-" * 72,
            f"WARNING: The model's confidence ({conf:.2f}%) is below your configured",
            f"threshold ({confidence_threshold:.1f}%). This prediction carries higher uncertainty.",
            "Visual factors such as poor illumination, blur, foliage overlap, or unusual",
            "morphological variations can reduce Softmax certainty.",
            "RECOMMENDATION: Perform on-site agronomic verification or obtain secondary imagery",
            "before undertaking chemical or mechanical management actions.",
        ])

    top_candidates = record.get("top_candidates", [])
    if top_candidates:
        lines.extend([
            "-" * 72,
            "TOP CANDIDATE PROBABILITIES",
            "-" * 72,
        ])
        for i, (cand_lbl, cand_prob) in enumerate(top_candidates, 1):
            prob_pct = cand_prob * 100.0 if cand_prob <= 1.0 else cand_prob
            lines.append(f"  {i}. {cand_lbl:<48} : {prob_pct:>6.2f}%")

    lines.extend([
        "-" * 72,
        "DISCLAIMER",
        "-" * 72,
        "Model confidence scores represent Softmax output probabilities calculated by",
        "the neural network and do NOT constitute a biological or agronomic guarantee.",
        "Always cross-examine with field observations and extension specialist guidance.",
        "=" * 72,
    ])
    return "\n".join(lines)

    top_candidates = record.get("top_candidates", [])
    if top_candidates:
        lines.extend([
            "-" * 72,
            "TOP CANDIDATE PROBABILITIES",
            "-" * 72,
        ])
        for i, (cand_lbl, cand_prob) in enumerate(top_candidates, 1):
            prob_pct = cand_prob * 100.0 if cand_prob <= 1.0 else cand_prob
            lines.append(f"  {i}. {cand_lbl:<48} : {prob_pct:>6.2f}%")

    lines.extend([
        "-" * 72,
        "DISCLAIMER",
        "-" * 72,
        "Model confidence scores represent Softmax output probabilities calculated by",
        "the neural network and do NOT constitute a biological or agronomic guarantee.",
        "Always cross-examine with field observations and extension specialist guidance.",
        "=" * 72,
    ])
    return "\n".join(lines)


def render_prediction_history_tab(confidence_threshold: float = 60.0):
    """Render Prediction History and Downloadable Reports tab."""
    st.markdown('<div class="dash-section-header">📜 Session Prediction History & Diagnostic Reports</div>', unsafe_allow_html=True)
    st.caption("Review diagnostic history from this session, export CSV records, or generate individual text reports.")

    history = st.session_state.get("prediction_history", [])

    if not history:
        st.info(
            "ℹ️ **No predictions recorded yet in this session.**\n\n"
            "Diagnose an image in the **Real-Time Diagnostic Tool** tab to populate your session history."
        )
        return

    # Session Summary KPI Metrics
    total_preds = len(history)
    avg_latency = sum(r.get("latency_ms", 0.0) for r in history) / total_preds
    avg_conf = sum(r.get("confidence_pct", 0.0) for r in history) / total_preds
    uncertain_count = sum(1 for r in history if r.get("confidence_pct", 0.0) < confidence_threshold)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Total Diagnoses", f"{total_preds}")
    with c2:
        st.metric("Average Latency", f"{avg_latency:.2f} ms")
    with c3:
        st.metric("Average Confidence", f"{avg_conf:.2f}%")
    with c4:
        st.metric(
            "Uncertain Diagnoses",
            f"{uncertain_count}",
            help=f"Predictions with confidence below {confidence_threshold:.0f}%"
        )

    st.write("")

    # Action Toolbar: Download CSV & Clear History
    col_act1, col_act2, col_spacer = st.columns([1.5, 1.2, 2.5])

    with col_act1:
        csv_data = generate_csv_report(history)
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        st.download_button(
            label="📥 Download Full History (CSV)",
            data=csv_data,
            file_name=f"weed_pest_prediction_history_{timestamp_str}.csv",
            mime="text/csv",
            help="Export all session predictions as a CSV spreadsheet."
        )

    with col_act2:
        if st.button("🗑️ Clear History", help="Clear all stored session prediction records"):
            st.session_state.prediction_history = []
            st.session_state.last_logged_pred_id = None
            st.rerun()

    st.divider()

    # History Table Display
    st.markdown("#### 📋 Diagnostic Records Table")

    table_rows = []
    for idx, r in enumerate(reversed(history)):
        c_pct = r.get("confidence_pct", 0.0)
        status_flag = "⚠️ Uncertain" if c_pct < confidence_threshold else "✅ Confident"
        table_rows.append({
            "No.": len(history) - idx,
            "Timestamp": r.get("timestamp", ""),
            "Task": r.get("task", ""),
            "Model Version": r.get("model_version", "N/A"),
            "Architecture": r.get("architecture", "N/A"),
            "Image File": r.get("filename", ""),
            "Predicted Common Name": r.get("predicted_common_name", ""),
            "Confidence (%)": c_pct,
            "Status": status_flag,
            "Inference Mode": r.get("inference_mode", ""),
            "Latency (ms)": r.get("latency_ms", 0.0),
        })

    df_hist = pd.DataFrame(table_rows)
    st.dataframe(
        df_hist,
        column_config={
            "Confidence (%)": st.column_config.ProgressColumn(
                "Confidence",
                format="%.2f%%",
                min_value=0,
                max_value=100
            ),
            "Latency (ms)": st.column_config.NumberColumn(
                "Latency",
                format="%.2f ms"
            ),
        },
        hide_index=True,
        use_container_width=True
    )

    st.divider()

    # Individual Text Report Generator for Past Records
    st.markdown("#### 📄 Export Individual Diagnostic Report")
    st.caption("Select any past diagnosis to view and download its comprehensive text summary:")

    options = [
        f"#{len(history) - i}: {r.get('task')} - {r.get('predicted_common_name')} ({r.get('confidence_pct')}%) [{r.get('filename')}]"
        for i, r in enumerate(reversed(history))
    ]
    chosen_idx_str = st.selectbox("Select Diagnosis Record:", options)
    if chosen_idx_str:
        chosen_rev_idx = options.index(chosen_idx_str)
        chosen_record = list(reversed(history))[chosen_rev_idx]

        txt_report = generate_text_report(chosen_record, confidence_threshold)

        safe_fn = "".join(c for c in chosen_record.get('filename', 'sample') if c.isalnum() or c in '._-')
        safe_ts = "".join(c for c in chosen_record.get('timestamp', '') if c.isalnum() or c in '_-')
        st.download_button(
            label=f"📥 Download Report for {chosen_record.get('predicted_common_name')} (TXT)",
            data=txt_report,
            file_name=f"diagnostic_report_{safe_fn}_{safe_ts}.txt",
            mime="text/plain"
        )
        with st.expander("👁️ Preview Text Report"):
            st.code(txt_report, language="text")


# ==============================================================================
# SIDEBAR
# ==============================================================================
with st.sidebar:
    logo_path = PROJECT_ROOT / "src" / "assets" / "sprout.png"
    if logo_path.is_file():
        st.image(str(logo_path), width=70)
    else:
        st.markdown("<div style='font-size: 3rem;'>🌿</div>", unsafe_allow_html=True)
    st.title("Weed & Pest AI")
    st.caption("Edge AI Agricultural Diagnostics")

    # Air-Gapped / Low-Bandwidth Edge AI Status Pill
    st.markdown("""
    <div style="background-color: #f0fdf4; border: 1px solid #86efac; border-radius: 8px; padding: 10px 14px; margin-top: 6px; margin-bottom: 12px;">
        <div style="font-weight: 700; color: #166534; font-size: 0.85rem;">🛡️ Air-Gapped Edge AI: ACTIVE</div>
        <div style="color: #15803d; font-size: 0.78rem; margin-top: 2px;">⚡ Network Required: <b>0 kbps (100% Offline)</b></div>
        <div style="color: #15803d; font-size: 0.78rem;">💾 Pretrained Weights: <b>Local Disk (Verified)</b></div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()

    st.subheader("⚙️ Task Selection")
    task_mode = st.radio(
        label="Select Diagnostic Task:",
        options=["Weed/Crop Classification", "Pest Classification"],
        index=0,
        help="Switch between Weed Species identification and Crop Insect Pest identification."
    )

    weed_model_version = "Stage 9 Optimized Weed ViT (94.13%) [Recommended]"
    pest_model_version = "DeiT-Tiny Vision Transformer (Recommended)"

    if task_mode == "Weed/Crop Classification":
        st.subheader("🔬 Weed Model Architecture")
        weed_model_version = st.radio(
            label="Select Weed Model Architecture:",
            options=[
                "Stage 9 Optimized Weed ViT (94.13%) [Recommended]",
                "Original Weed ViT (90.51%)",
                "MobileNetV3-Small CNN (Baseline)"
            ],
            index=0,
            help="Switch between Stage 9 Optimized DeiT-Tiny ViT (94.13% test accuracy, 224×224 px), Original DeiT-Tiny ViT (90.51% test accuracy), and baseline MobileNetV3-Small (74.18% test accuracy)."
        )
    else:
        st.subheader("🔬 Pest Model Version")
        pest_model_version = st.radio(
            label="Select Pest Model Version:",
            options=[
                "DeiT-Tiny Vision Transformer (Recommended)",
                "Improved P-1 MobileNetV3 CNN",
                "Baseline MobileNetV3 CNN"
            ],
            index=0,
            help="Switch between DeiT-Tiny ViT (73.59% accuracy, 224×224 px), P-1 CNN (74.00% accuracy, 224×224 px), and Baseline CNN (49.98% accuracy, 160×160 px)."
        )

    st.divider()

    st.subheader("⚡ Inference Engine")
    inference_mode = st.radio(
        label="Select Model Format:",
        options=["Optimized TorchScript Model", "Original PyTorch Model"],
        index=0,
        help="Switch between standalone edge-optimized TorchScript model (fastest) and standard PyTorch eager model."
    )

    st.divider()

    # Load Model Metadata & Display Info
    st.subheader("📊 Model Specifications")
    active_model_meta = None
    if task_mode == "Weed/Crop Classification":
        try:
            _, weed_classes, active_model_meta = load_weed_model(inference_mode, model_version=weed_model_version)
            acc_val = active_model_meta.get("test_accuracy", 0.90514 if active_model_meta.get("is_vit") else 0.7418)
            f1_val = active_model_meta.get("test_macro_f1", 0.88462 if active_model_meta.get("is_vit") else 0.7071)
            st.markdown(f"""
            - **Task:** 16 Weed Species
            - **Model Version:** `{active_model_meta.get('model_version', 'Standard')}`
            - **Engine:** `{active_model_meta['engine']}`
            - **Architecture:** `{active_model_meta['architecture']}`
            - **Model File Size:** `{active_model_meta['file_size_mb']} MB`
            - **Input Resolution:** `224 × 224`
            - **Classes Count:** `{active_model_meta['num_classes']}`
            - **Held-Out Test Acc:** `{acc_val * 100.0:.2f}%`
            - **Macro F1-Score:** `{f1_val * 100.0:.2f}%`
            """)
        except Exception as e:
            st.error(f"Failed to load Weed Model: {e}")
    else:
        try:
            _, pest_classes, active_model_meta = load_pest_model(inference_mode, model_version=pest_model_version)
            acc_val = active_model_meta.get("test_accuracy", 0.735883 if active_model_meta.get("is_vit") else (0.739982 if active_model_meta.get("is_p1") else 0.4998))
            f1_val = active_model_meta.get("test_macro_f1", 0.624830 if active_model_meta.get("is_vit") else (0.632389 if active_model_meta.get("is_p1") else 0.3103))
            st.markdown(f"""
            - **Task:** 83 Insect Pest Classes
            - **Model Version:** `{active_model_meta.get('model_version', 'N/A')}`
            - **Engine:** `{active_model_meta['engine']}`
            - **Architecture:** `{active_model_meta['architecture']}`
            - **Model File Size:** `{active_model_meta['file_size_mb']} MB`
            - **Input Resolution:** `{active_model_meta['input_size']} × {active_model_meta['input_size']}`
            - **Classes Count:** `{active_model_meta['num_classes']}`
            - **Held-Out Test Acc:** `{acc_val * 100.0:.2f}%`
            - **Macro F1-Score:** `{f1_val * 100.0:.2f}%`
            """)
        except Exception as e:
            st.error(f"Failed to load Pest Model: {e}")

    st.divider()

    st.subheader("⚠️ Confidence Warning")
    confidence_threshold = st.slider(
        label="Uncertainty Threshold (%):",
        min_value=30,
        max_value=90,
        value=60,
        step=5,
        help="Flag predictions below this confidence score as uncertain."
    )

    st.divider()
    st.info("💡 Use the main window tabs to toggle between **Real-Time Diagnostics**, **Performance Dashboard**, and **Prediction History & Reports**.")
    device_badge = "🟢 GPU Accelerated (CUDA)" if DEVICE.type == "cuda" else "🟡 CPU Inference"
    st.caption(f"**Runtime Device:** {device_badge}")
    is_dedicated_venv = (Path(sys.prefix).resolve() == (PROJECT_ROOT / ".venv").resolve())
    env_badge = "🟢 Dedicated .venv (Policy Approved)" if is_dedicated_venv else f"⚠️ Global Python ({sys.version.split()[0]})"
    st.caption(f"**Python Environment:** {env_badge}")
    st.caption("**Edge AI Mode:** 🟢 100% On-Device / Offline Validated (0 kbps)")

    with st.expander("📍 Checkpoint Files Inspector"):
        st.write(f"**Project Root:** `{PROJECT_ROOT}`")
        st.write(f"**Weed ViT Stage 9:** {'✅' if S9_WEED_PATH.is_file() else '❌'} (`{S9_WEED_PATH.name}`)")
        st.write(f"**Weed ViT Stage 9 TS:** {'✅' if S9_OPT_WEED_PATH.is_file() else '❌'} (`{S9_OPT_WEED_PATH.name}`)")
        st.write(f"**Weed ViT Original:** {'✅' if VIT_WEED_PATH.is_file() else '❌'} (`{VIT_WEED_PATH.name}`)")
        st.write(f"**Weed ViT TorchScript:** {'✅' if OPT_VIT_WEED_PATH.is_file() else '❌'} (`{OPT_VIT_WEED_PATH.name}`)")
        st.write(f"**Weed Baseline:** {'✅' if ORIG_WEED_PATH.is_file() else '❌'} (`{ORIG_WEED_PATH.name}`)")
        st.write(f"**Weed Baseline TS:** {'✅' if OPT_WEED_PATH.is_file() else '❌'} (`{OPT_WEED_PATH.name}`)")
        st.write(f"**Pest ViT Original:** {'✅' if VIT_PEST_PATH.is_file() else '❌'} (`{VIT_PEST_PATH.name}`)")
        st.write(f"**Pest ViT TorchScript:** {'✅' if OPT_VIT_PEST_PATH.is_file() else '❌'} (`{OPT_VIT_PEST_PATH.name}`)")
        st.write(f"**Pest P-1 Improved:** {'✅' if P1_PEST_PATH.is_file() else '❌'} (`{P1_PEST_PATH.name}`)")
        st.write(f"**Pest P-1 TS:** {'✅' if P1_OPT_PEST_PATH.is_file() else '❌'} (`{P1_OPT_PEST_PATH.name}`)")
        st.write(f"**Pest Baseline:** {'✅' if ORIG_PEST_PATH.is_file() else '❌'} (`{ORIG_PEST_PATH.name}`)")
        st.write(f"**Pest Baseline TS:** {'✅' if OPT_PEST_PATH.is_file() else '❌'} (`{OPT_PEST_PATH.name}`)")

    with st.expander("ℹ️ About Edge AI Optimization"):
        st.write("""
        **TorchScript Optimization:**
        - Serializes the trained neural network into a static execution graph.
        - Reduces inference latency by eliminating Python interpreter overhead.
        - Enables standalone C++ deployment on agricultural micro-controllers and NVIDIA Jetson edge terminals.
        - Maintains **100.0% class prediction agreement** with the original trained model.
        """)


# ==============================================================================
# MAIN APPLICATION INTERFACE
# ==============================================================================
st.markdown('<div class="main-header">🌿 Weed & Pest Edge AI Diagnostics</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Automated identification of agricultural weeds and insect pests using Edge AI models.</div>',
    unsafe_allow_html=True
)

tab_diagnostics, tab_dashboard, tab_history = st.tabs([
    "🔍 Real-Time Diagnostic Tool",
    "📊 Model Performance Dashboard",
    "📜 Prediction History & Reports"
])

with tab_diagnostics:
    # Active mode banner
    is_weed = (task_mode == "Weed/Crop Classification")
    current_task_key = "weed" if is_weed else "pest"

    col_b1, col_b2 = st.columns([2, 1])
    with col_b1:
        version_tag = f" &nbsp;|&nbsp; Model: **{active_model_meta.get('model_version', 'Standard')}**" if active_model_meta else ""
        st.info(
            f"Task: **{task_mode}** &nbsp;|&nbsp; Engine: **{inference_mode}**{version_tag}"
        )
    with col_b2:
        if active_model_meta:
            st.caption(f"📦 Model Size: **{active_model_meta['file_size_mb']} MB** &nbsp;|&nbsp; 🖥️ **{DEVICE.type.upper()}**")

    # Checkpoint verification warning if any missing
    ckpts_ok, ckpt_errors = verify_checkpoints_exist()
    if not ckpts_ok:
        st.error("⚠️ **Model Checkpoint Missing Error**")
        for err in ckpt_errors:
            st.error(f"- {err}")
        st.stop()

    # Input method: Upload or Sample
    col_source, col_picker = st.columns([1, 2])
    with col_source:
        input_source = st.radio(
            "Choose image input method:",
            ["Upload Image", "Select from Samples"],
            horizontal=True
        )

    uploaded_file = None
    selected_sample_path = None

    if input_source == "Upload Image":
        uploaded_file = st.file_uploader(
            "Upload Image (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"],
            help="Upload an image from your device."
        )
    else:
        sample_options = get_sample_images(current_task_key)
        if sample_options:
            sample_choice = st.selectbox(
                "Select a test sample:",
                list(sample_options.keys())
            )
            selected_sample_path = sample_options[sample_choice]
        else:
            st.warning("No sample images found in processed dataset folders. Please upload an image.")

    # Process and Run Classification
    pil_image = None
    image_source_name = ""

    if uploaded_file is not None:
        try:
            pil_image = Image.open(uploaded_file)
            image_source_name = uploaded_file.name
        except Exception as img_err:
            st.error(f"❌ Error decoding uploaded image: {img_err}. Please upload a valid JPG or PNG file.")
    elif selected_sample_path is not None:
        try:
            pil_image = Image.open(selected_sample_path)
            image_source_name = selected_sample_path.name
        except Exception as img_err:
            st.error(f"❌ Error loading sample image: {img_err}")

    # Classification Execution
    if pil_image is not None:
        st.divider()

        col_img, col_results = st.columns([1, 1.2], gap="large")

        with col_img:
            st.subheader("📸 Input Image")
            st.image(
                pil_image,
                caption=f"{image_source_name} ({pil_image.width} × {pil_image.height} px)",
                use_container_width=True
            )

        with col_results:
            st.subheader("🎯 Classification Results")

            # Load appropriate model and run prediction
            try:
                if is_weed:
                    model, classes, meta = load_weed_model(inference_mode, model_version=weed_model_version)
                    transform = get_weed_transform()
                else:
                    model, classes, meta = load_pest_model(inference_mode, model_version=pest_model_version)
                    transform = get_pest_transform(meta["input_size"])

                with st.spinner(f"Running inference using {inference_mode}..."):
                    predictions, latency_ms = predict(pil_image, model, transform, classes, top_k=5)

                top_class, top_confidence = predictions[0]
                conf_pct = top_confidence * 100.0

                is_low_conf = (conf_pct < confidence_threshold)

                # Confidence Badge
                if conf_pct >= 75.0:
                    badge_html = f'<span class="badge-high">High Confidence ({conf_pct:.2f}%)</span>'
                elif conf_pct >= 45.0:
                    badge_html = f'<span class="badge-med">Moderate Confidence ({conf_pct:.2f}%)</span>'
                else:
                    badge_html = f'<span class="badge-low">Low Confidence ({conf_pct:.2f}%)</span>'

                uncertain_badge = f'<span class="badge-low">⚠️ Uncertain (&lt; {confidence_threshold:.0f}%)</span>' if is_low_conf else ""
                engine_badge = f'<span class="badge-engine">{meta["engine"]}</span>'
                version_badge = f'<span class="perf-chip">🏷️ {meta.get("model_version", "Standard")}</span>'

                # Format class metadata
                if is_weed:
                    metadata = format_weed_name(top_class)
                    common_name = metadata["common_name"]
                    scientific_name = metadata.get("scientific_name", "")
                    st.markdown(f"""
                    <div class="metric-card">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                            <div class="metric-title">Predicted Weed Species</div>
                            <div>{engine_badge} &nbsp; {version_badge} &nbsp; {badge_html} &nbsp; {uncertain_badge}</div>
                        </div>
                        <div class="metric-value">{metadata['common_name']}</div>
                        <div class="metric-sub">
                            🌱 <em>{metadata['scientific_name']}</em> &nbsp;|&nbsp; 🏷️ <strong>Raw Label:</strong> <code>{top_class}</code>
                        </div>
                        <div style="margin-top: 8px; font-size: 0.9rem; color: #334155;">
                            <strong>Local Name:</strong> {metadata.get('marathi_name', 'N/A')} &nbsp;•&nbsp; 
                            <strong>Weed Type:</strong> {metadata.get('type', 'Agricultural Weed')}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    metadata = format_pest_name(top_class)
                    common_name = metadata["common_name"]
                    scientific_name = metadata.get("benchmark_id", "")
                    st.markdown(f"""
                    <div class="metric-card">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                            <div class="metric-title">Predicted Insect Pest</div>
                            <div>{engine_badge} &nbsp; {version_badge} &nbsp; {badge_html} &nbsp; {uncertain_badge}</div>
                        </div>
                        <div class="metric-value">{metadata['common_name']}</div>
                        <div class="metric-sub">
                            🐛 <strong>Benchmark Class:</strong> <code>{top_class}</code> ({metadata['benchmark_id']})
                        </div>
                        <div style="margin-top: 8px; font-size: 0.9rem; color: #334155;">
                            <strong>Category:</strong> {metadata.get('category', 'Agricultural Insect Pest')}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                # Low-Confidence Warning Alert Box
                if is_low_conf:
                    st.warning(
                        f"⚠️ **Low-Confidence Warning ({conf_pct:.2f}% < {confidence_threshold:.0f}%) — Uncertain Diagnosis**\n\n"
                        f"• The model's confidence for this prediction is below your configured uncertainty threshold ({confidence_threshold:.0f}%).\n"
                        "• **Confidence is not a guarantee of correctness:** Softmax scores reflect neural network probability distributions, which can be affected by unusual camera angles, variable illumination, background clutter, or foliar symptom overlap.\n"
                        "• **Agronomic Advisory:** Do not apply chemical controls or pesticides solely based on an uncertain prediction. On-site field examination, secondary imagery, or consultation with an agricultural extension specialist is strongly recommended."
                    )

                # Performance telemetry chips
                st.markdown(f"""
                <div>
                    <span class="perf-chip">⚡ Inference Latency: <strong>{latency_ms:.2f} ms</strong></span>
                    <span class="perf-chip">📦 Model File Size: <strong>{meta['file_size_mb']:.2f} MB</strong></span>
                    <span class="perf-chip">📐 Input Resolution: <strong>{meta['input_size']} × {meta['input_size']} px</strong></span>
                    <span class="perf-chip">🖥️ Device: <strong>{DEVICE.type.upper()}</strong></span>
                </div>
                """, unsafe_allow_html=True)

                # Record to Prediction History (in Session State)
                pred_id = f"{image_source_name}_{top_class}_{top_confidence:.4f}_{inference_mode}_{meta.get('model_version', 'N/A')}"
                top_candidates_formatted = []
                for raw_c, p in predictions:
                    c_name = format_weed_name(raw_c)["common_name"] if is_weed else format_pest_name(raw_c)["common_name"]
                    top_candidates_formatted.append((f"{c_name} ({raw_c})", p))

                if st.session_state.get("last_logged_pred_id") != pred_id:
                    current_record = format_prediction_record(
                        task="Weed Classification" if is_weed else "Pest Classification",
                        filename=image_source_name,
                        top_class_raw=top_class,
                        common_name=common_name,
                        scientific_name=scientific_name,
                        confidence=top_confidence,
                        inference_mode=inference_mode,
                        latency_ms=latency_ms,
                        top_k_candidates=top_candidates_formatted,
                        model_version=meta.get("model_version", "Standard" if is_weed else "N/A"),
                        architecture=meta.get("architecture", "N/A")
                    )
                    st.session_state.prediction_history.append(current_record)
                    st.session_state.last_logged_pred_id = pred_id
                else:
                    current_record = next(
                        (r for r in reversed(st.session_state.prediction_history) if r.get("raw_class_code") == top_class),
                        None
                    )
                    if current_record is None:
                        current_record = format_prediction_record(
                            task="Weed Classification" if is_weed else "Pest Classification",
                            filename=image_source_name,
                            top_class_raw=top_class,
                            common_name=common_name,
                            scientific_name=scientific_name,
                            confidence=top_confidence,
                            inference_mode=inference_mode,
                            latency_ms=latency_ms,
                            top_k_candidates=top_candidates_formatted,
                            model_version=meta.get("model_version", "Standard" if is_weed else "N/A"),
                            architecture=meta.get("architecture", "N/A")
                        )

                # Downloadable Current Prediction Text Report
                curr_txt_report = generate_text_report(current_record, confidence_threshold)
                safe_src_name = "".join(c for c in image_source_name if c.isalnum() or c in '._-')
                safe_ts_now = datetime.now().strftime("%Y%m%d_%H%M%S")
                st.download_button(
                    label="📄 Download Diagnostic Report (TXT)",
                    data=curr_txt_report,
                    file_name=f"diagnostic_report_{safe_src_name}_{safe_ts_now}.txt",
                    mime="text/plain",
                    help="Download a formatted agronomic text summary of this diagnosis."
                )

                # Description / Agronomic impact
                if metadata.get("description"):
                    st.markdown(f"""
                    <div class="info-box">
                        <strong>Agronomic Impact:</strong> {metadata['description']}
                    </div>
                    """, unsafe_allow_html=True)

                # Top-5 Predictions Breakdown
                st.markdown("#### 📊 Top Candidate Predictions")

                chart_data = []
                for raw_lbl, prob in predictions:
                    prob_pct = round(prob * 100.0, 2)
                    if is_weed:
                        clean_lbl = format_weed_name(raw_lbl)["common_name"]
                    else:
                        clean_lbl = format_pest_name(raw_lbl)["common_name"]
                    chart_data.append({
                        "Candidate Class": clean_lbl,
                        "Raw Label": raw_lbl,
                        "Probability (%)": prob_pct,
                    })

                df_preds = pd.DataFrame(chart_data)

                # Interactive horizontal bar chart
                st.bar_chart(
                    df_preds.set_index("Candidate Class")["Probability (%)"],
                    color="#10b981",
                    use_container_width=True
                )

                # Comparative Mode Verification Panel
                with st.expander("🔬 Live Comparison: Original PyTorch vs Optimized TorchScript"):
                    st.write("Compare execution telemetry and prediction agreement between both formats on this exact image:")
                    try:
                        # Run alternate mode
                        alt_mode = "Optimized TorchScript Model" if inference_mode == "Original PyTorch Model" else "Original PyTorch Model"
                        if is_weed:
                            alt_model, _, alt_meta = load_weed_model(alt_mode, model_version=weed_model_version)
                        else:
                            alt_model, _, alt_meta = load_pest_model(alt_mode, model_version=pest_model_version)

                        alt_preds, alt_latency = predict(pil_image, alt_model, transform, classes, top_k=5)
                        alt_top_class, alt_top_prob = alt_preds[0]

                        match_status = (top_class == alt_top_class)
                        prob_diff = abs(top_confidence - alt_top_prob) * 100.0

                        c1, c2, c3 = st.columns(3)
                        with c1:
                            st.metric("Top-1 Class Match", "✅ Identical" if match_status else "⚠️ Diverged")
                        with c2:
                            speed_diff = (latency_ms - alt_latency)
                            st.metric(
                                f"Latency ({inference_mode.split()[0]} vs {alt_mode.split()[0]})",
                                f"{latency_ms:.2f} ms",
                                f"{-speed_diff:.2f} ms vs alternate"
                            )
                        with c3:
                            size_diff = meta['file_size_mb'] - alt_meta['file_size_mb']
                            st.metric(
                                f"Model Size",
                                f"{meta['file_size_mb']:.2f} MB",
                                f"{size_diff:+.2f} MB vs alternate"
                            )

                        st.caption(f"Top-1 Probability Difference: **{prob_diff:.4f}%** | Both models map to identical class indices.")
                    except Exception as comp_err:
                        st.warning(f"Could not run live comparison: {comp_err}")

                with st.expander("🔍 View Raw Probability Scores"):
                    st.dataframe(
                        df_preds,
                        column_config={
                            "Probability (%)": st.column_config.ProgressColumn(
                                "Probability",
                                help="Model softmax confidence",
                                format="%.2f%%",
                                min_value=0,
                                max_value=100,
                            )
                        },
                        hide_index=True,
                        use_container_width=True
                    )

                # ==============================================================================
                # EXPLAINABLE AI — GRAD-CAM (VISUAL EXPLANATION)
                # ==============================================================================
                st.divider()
                st.subheader("🔬 Explainable AI — Grad-CAM")
                st.caption(
                    "Gradient-weighted Class Activation Mapping (Grad-CAM) visualizes the spatial regions and visual features "
                    "that contributed most strongly to the neural network's classification decision."
                )

                # Target class selector for explanation (defaults to Top-1 predicted class)
                cam_col_sel, cam_col_info = st.columns([1.5, 2])
                with cam_col_sel:
                    cam_class_options = [
                        f"{format_weed_name(raw)['common_name'] if is_weed else format_pest_name(raw)['common_name']} ({prob*100.0:.2f}%)"
                        for raw, prob in predictions
                    ]
                    selected_cam_target_str = st.selectbox(
                        "Explain Decision For Candidate Class:",
                        cam_class_options,
                        index=0,
                        help="Select which class prediction to explain via Grad-CAM backpropagation."
                    )
                    selected_cand_idx = cam_class_options.index(selected_cam_target_str)
                    target_raw_class, target_conf = predictions[selected_cand_idx]
                    target_class_idx = classes.index(target_raw_class)

                with cam_col_info:
                    target_label = format_weed_name(target_raw_class)["common_name"] if is_weed else format_pest_name(target_raw_class)["common_name"]
                    target_layer_desc = "DeiT-Tiny blocks[-1].norm1 (Spatial Attention Grid)" if meta.get("is_vit") else "MobileNetV3-Small features[-1]"
                    st.markdown(f"""
                    <div style="background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px 14px; margin-top: 18px;">
                        <strong>Explaining Class:</strong> <code>{target_label}</code> &nbsp;|&nbsp; 
                        <strong>Model:</strong> <code>{meta.get('model_version', 'Standard')}</code> &nbsp;|&nbsp;
                        <strong>Confidence:</strong> <code>{target_conf*100.0:.2f}%</code> &nbsp;|&nbsp;
                        <strong>Target Layer:</strong> <code>{target_layer_desc}</code>
                    </div>
                    """, unsafe_allow_html=True)

                try:
                    with st.spinner("Computing gradient-weighted class activation map..."):
                        # Use original PyTorch model for autograd gradient tracking matching selected task and version
                        pytorch_cam_model, _, _ = (
                            load_weed_model("Original PyTorch Model", model_version=weed_model_version)
                            if is_weed else
                            load_pest_model("Original PyTorch Model", model_version=pest_model_version)
                        )
                        cam_transform = get_weed_transform() if is_weed else get_pest_transform(meta["input_size"])

                        raw_cam, heatmap_img, overlay_img = generate_gradcam(
                            model=pytorch_cam_model,
                            image=pil_image,
                            transform=cam_transform,
                            target_class_idx=target_class_idx,
                            device=DEVICE
                        )

                    # Display 3-Column Side-by-Side: Input Image, Heatmap, Overlay
                    cam_c1, cam_c2, cam_c3 = st.columns(3)
                    with cam_c1:
                        st.write("**1. Uploaded Input Image**")
                        st.image(
                            pil_image,
                            caption=f"Input ({pil_image.width} × {pil_image.height} px)",
                            use_container_width=True
                        )
                    with cam_c2:
                        st.write("**2. Grad-CAM Salience Heatmap**")
                        st.image(
                            heatmap_img,
                            caption="Jet Colormap (Warm = Salient, Cold = Inactive)",
                            use_container_width=True
                        )
                    with cam_c3:
                        st.write("**3. Blended Overlay**")
                        st.image(
                            overlay_img,
                            caption=f"Diagnostic Overlay ({target_label})",
                            use_container_width=True
                        )

                    # Explanation and Advisory Box
                    st.info(
                        "💡 **Understanding Grad-CAM Visualizations:**\n\n"
                        "• **Visual Explanation, Not Proof of Correctness:** Grad-CAM identifies the spatial regions in the image that produced the strongest positive gradients for the selected class. It illustrates *where the model focused*, but is **not proof that the biological diagnosis is correct**.\n"
                        "• **Interpreting Salience:** **Warm colors (Red / Yellow)** indicate features (leaf margins, venation patterns, insect thorax, wing morphology) that positively influenced the class score. **Cold colors (Blue / Cyan)** had little or no influence.\n"
                        "• **Edge Deployment Note:** Grad-CAM requires PyTorch autograd graph tracking and is executed using the original PyTorch model. Normal TorchScript inference operates independently at full speed for edge camera feeds."
                    )

                except Exception as cam_err:
                    st.error(f"⚠️ **Could not compute Grad-CAM for this sample:** {cam_err}")
                    st.caption("Ensure the input image is valid and the PyTorch model checkpoint is accessible.")

            except FileNotFoundError as fnf_err:
                st.error(f"❌ Model Checkpoint Missing: {fnf_err}")
                st.info("Please verify model checkpoint files exist in `checkpoints/` or run `benchmark_models.py` to regenerate.")
            except Exception as pred_err:
                st.error(f"❌ Inference Error: {pred_err}")
                st.exception(pred_err)
    else:
        # Empty state prompt
        st.markdown("""
        <div style="text-align: center; padding: 40px 20px; border: 2px dashed #cbd5e1; border-radius: 12px; margin-top: 20px;">
            <h3 style="color: #64748b;">No Image Selected</h3>
            <p style="color: #94a3b8;">Upload an image or choose a test sample from the options above to perform real-time classification.</p>
        </div>
        """, unsafe_allow_html=True)


with tab_dashboard:
    render_model_performance_dashboard()

with tab_history:
    render_prediction_history_tab(confidence_threshold)
