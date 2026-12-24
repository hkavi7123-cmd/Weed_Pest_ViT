"""
Experiment P-1: MobileNetV3-Small with ImageNet Pretrained Weights,
224x224 Resolution, Class-Weighted CrossEntropyLoss, and Cosine Annealing LR.

Safety Rules:
- Does NOT modify checkpoints/pest/best_model.pth (saves to checkpoints/pest_p1/best_model.pth)
- Does NOT modify app.py
- Does NOT overwrite test dataset or existing baseline reports
- Only evaluates test set AFTER training and model selection are complete
- Saves all artifacts to reports/accuracy_improvement/P-1/
"""

import os
import sys
import time
import json
from pathlib import Path
from collections import Counter
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import functools
print = functools.partial(print, flush=True)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.class_mappings import format_pest_name

# ==============================================================================
# CONFIGURATION
# ==============================================================================
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "pest"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "pest_p1"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_PATH = CHECKPOINT_DIR / "best_model.pth"

REPORT_DIR = PROJECT_ROOT / "reports" / "accuracy_improvement" / "P-1"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 224
BATCH_SIZE = 16
MAX_EPOCHS = 35
EARLY_STOPPING_PATIENCE = 8
BASE_LR = 5e-4
WEIGHT_DECAY = 0.01
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==============================================================================
# DATASET DEFINITION & TRANSFORMS
# ==============================================================================
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class PestDataset(Dataset):
    def __init__(self, folder: Path, class_to_idx: Dict[str, int], transform: transforms.Compose):
        self.samples: List[Tuple[Path, int]] = []
        self.transform = transform
        self.class_to_idx = class_to_idx
        valid_extensions = {".jpg", ".jpeg", ".png", ".bmp"}

        for class_name, label in class_to_idx.items():
            class_folder = folder / class_name
            if not class_folder.is_dir():
                continue
            for image_path in class_folder.iterdir():
                if image_path.is_file() and image_path.suffix.lower() in valid_extensions:
                    self.samples.append((image_path, label))

        if not self.samples:
            raise RuntimeError(f"No usable images found in {folder} matching class_to_idx keys.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        image_path, label = self.samples[index]
        try:
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                image = self.transform(image)
        except Exception as error:
            raise RuntimeError(f"Cannot read image: {image_path}") from error
        return image, label


def get_class_mappings() -> Tuple[List[str], Dict[str, int]]:
    """Preserve exact 83 class mappings from the baseline checkpoint."""
    baseline_ckpt_path = PROJECT_ROOT / "checkpoints" / "pest" / "best_model.pth"
    if not baseline_ckpt_path.exists():
        raise FileNotFoundError(f"Baseline checkpoint not found at {baseline_ckpt_path}")
    ckpt = torch.load(baseline_ckpt_path, map_location="cpu", weights_only=False)
    class_names = ckpt["class_names"]
    class_to_idx = ckpt["class_to_idx"]
    return class_names, class_to_idx


def compute_class_weights(train_dataset: PestDataset, num_classes: int) -> torch.Tensor:
    """
    Calculate inverse square-root class weights from the training set only.
    Clamps weights to [0.25, 4.0] and normalizes mean to 1.0 for training stability.
    """
    counts = np.zeros(num_classes, dtype=np.float32)
    for _, label in train_dataset.samples:
        counts[label] += 1.0

    # Handle zero counts safely
    counts = np.maximum(counts, 1.0)
    median_count = np.median(counts)

    # Smoothed inverse square root frequency
    raw_weights = (median_count / counts) ** 0.5
    normalized_weights = raw_weights / np.mean(raw_weights)
    clamped_weights = np.clip(normalized_weights, 0.25, 4.0)

    print(f"\n[Class Weighting Computed on Train Set]")
    print(f"  Train samples per class: min={counts.min():.0f}, max={counts.max():.0f}, median={median_count:.0f}")
    print(f"  Clamped weights: min={clamped_weights.min():.3f}, max={clamped_weights.max():.3f}, mean={clamped_weights.mean():.3f}")

    return torch.tensor(clamped_weights, dtype=torch.float32)


# ==============================================================================
# EVALUATION HELPER
# ==============================================================================
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                outputs = model(images)
                loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / max(len(all_labels), 1)
    acc = accuracy_score(all_labels, all_preds)
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="macro", zero_division=0.0
    )
    p_wt, r_wt, f1_wt, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="weighted", zero_division=0.0
    )

    return {
        "loss": avg_loss,
        "accuracy": acc,
        "macro_precision": p_macro,
        "macro_recall": r_macro,
        "macro_f1": f1_macro,
        "weighted_precision": p_wt,
        "weighted_recall": r_wt,
        "weighted_f1": f1_wt,
        "y_true": all_labels,
        "y_pred": all_preds,
    }


# ==============================================================================
# MAIN TRAINING PIPELINE
# ==============================================================================
def main():
    print("=" * 70)
    print("EXPERIMENT P-1: PEST CLASSIFICATION ACCURACY IMPROVEMENT")
    print("=" * 70)
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'CPU'})")
    print(f"Input Resolution: {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Max Epochs: {MAX_EPOCHS} (Early Stopping Patience: {EARLY_STOPPING_PATIENCE})")
    print(f"Target Checkpoint: {CHECKPOINT_PATH}")

    # 1. Load exact class mappings
    class_names, class_to_idx = get_class_mappings()
    num_classes = len(class_names)
    print(f"Classes: {num_classes} preserved from baseline.")

    # 2. Datasets & Loaders
    train_dataset = PestDataset(DATA_DIR / "train", class_to_idx, train_transform)
    val_dataset = PestDataset(DATA_DIR / "val", class_to_idx, eval_transform)
    test_dataset = PestDataset(DATA_DIR / "test", class_to_idx, eval_transform)

    print(f"Samples: Train={len(train_dataset)}, Val={len(val_dataset)}, Test={len(test_dataset)}")

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=(DEVICE.type == "cuda")
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=(DEVICE.type == "cuda")
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=(DEVICE.type == "cuda")
    )

    # 3. Model Architecture with Pretrained Weights
    print("\nLoading ImageNet-1K pretrained weights (MobileNet_V3_Small_Weights.DEFAULT)...")
    weights = models.MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=weights)

    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    model = model.to(DEVICE)
    print("Model initialized with pretrained backbone and customized linear classification head.")

    # 4. Class-Weighted Loss & Optimizer
    class_weights = compute_class_weights(train_dataset, num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Differential learning rates: lower for pretrained backbone, higher for new classifier head
    backbone_params = [p for n, p in model.named_parameters() if not n.startswith("classifier.3")]
    head_params = [p for n, p in model.named_parameters() if n.startswith("classifier.3")]

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": BASE_LR * 0.2},
        {"params": head_params, "lr": BASE_LR},
    ], weight_decay=WEIGHT_DECAY)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    # 5. Training Loop
    history = {
        "epoch": [],
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_macro_f1": [],
        "val_macro_precision": [],
        "val_macro_recall": [],
        "lr": [],
    }

    best_val_f1 = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    start_time = time.time()

    print("\n" + "-" * 70)
    print("STARTING TRAINING LOOP")
    print("-" * 70)

    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_t0 = time.time()
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for batch_idx, (images, labels) in enumerate(train_loader, 1):
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)

            if batch_idx % 300 == 0 or batch_idx == len(train_loader):
                batch_acc = train_correct / max(train_total, 1)
                batch_loss = train_loss / max(train_total, 1)
                print(f"  [Epoch {epoch:02d} Step {batch_idx:03d}/{len(train_loader):03d}] Loss: {batch_loss:.4f}, Acc: {batch_acc*100:.2f}%")

        scheduler.step()
        current_lr = optimizer.param_groups[1]["lr"]

        avg_train_loss = train_loss / max(train_total, 1)
        train_acc = train_correct / max(train_total, 1)

        # Validation
        val_res = evaluate(model, val_loader, criterion, DEVICE)
        val_loss = val_res["loss"]
        val_acc = val_res["accuracy"]
        val_f1 = val_res["macro_f1"]
        val_prec = val_res["macro_precision"]
        val_rec = val_res["macro_recall"]

        epoch_time = time.time() - epoch_t0

        history["epoch"].append(epoch)
        history["train_loss"].append(avg_train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_macro_f1"].append(val_f1)
        history["val_macro_precision"].append(val_prec)
        history["val_macro_recall"].append(val_rec)
        history["lr"].append(current_lr)

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS:02d} ({epoch_time:.1f}s) | "
            f"Train Loss: {avg_train_loss:.4f}, Acc: {train_acc*100:.2f}% | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc*100:.2f}%, "
            f"Macro F1: {val_f1*100:.2f}%, Rec: {val_rec*100:.2f}%"
        )

        # Checkpoint selection strictly based on validation macro F1
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            epochs_no_improve = 0

            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "class_to_idx": class_to_idx,
                "image_size": IMAGE_SIZE,
                "architecture": "mobilenet_v3_small",
                "best_val_macro_f1": best_val_f1,
                "val_accuracy": val_acc,
                "val_macro_precision": val_prec,
                "val_macro_recall": val_rec,
                "trained_epoch": epoch,
                "experiment": "P-1",
                "backbone": "MobileNetV3-Small (Pretrained ImageNet-1K)",
            }, CHECKPOINT_PATH)

            print(f"  ⭐ Best model saved! (Val Macro F1: {val_f1*100:.2f}% at Epoch {epoch})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
                print(f"\n[Early Stopping Triggered] No validation F1 improvement for {EARLY_STOPPING_PATIENCE} consecutive epochs.")
                break

    total_training_time = time.time() - start_time
    print(f"\nTraining completed in {total_training_time/60:.2f} minutes.")
    print(f"Best Validation Macro F1: {best_val_f1*100:.2f}% at Epoch {best_epoch}")

    # ==============================================================================
    # 6. FINAL EVALUATION ON HELD-OUT TEST DATASET
    # ==============================================================================
    print("\n" + "=" * 70)
    print("EVALUATING BEST CHECKPOINT ON HELD-OUT TEST DATASET")
    print("=" * 70)

    # Load the best saved checkpoint
    best_checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
    model.load_state_dict(best_checkpoint["model_state_dict"])
    model.eval()

    test_res = evaluate(model, test_loader, criterion, DEVICE)
    y_true = np.array(test_res["y_true"])
    y_pred = np.array(test_res["y_pred"])

    test_acc = test_res["accuracy"]
    test_p_macro = test_res["macro_precision"]
    test_r_macro = test_res["macro_recall"]
    test_f1_macro = test_res["macro_f1"]
    test_f1_weighted = test_res["weighted_f1"]
    test_p_weighted = test_res["weighted_precision"]
    test_r_weighted = test_res["weighted_recall"]

    print("\n" + "=" * 70)
    print("EXPERIMENT P-1: FINAL HELD-OUT TEST RESULTS")
    print("=" * 70)
    print(f"Overall Test Accuracy:    {test_acc * 100:.2f}%  (Baseline: 49.98%)")
    print(f"Macro F1-Score:           {test_f1_macro * 100:.2f}%  (Baseline: 31.03%)")
    print(f"Macro Recall:             {test_r_macro * 100:.2f}%  (Baseline: 34.70%)")
    print(f"Macro Precision:          {test_p_macro * 100:.2f}%  (Baseline: 44.14%)")
    print(f"Weighted F1-Score:        {test_f1_weighted * 100:.2f}%  (Baseline: 46.50%)")
    print(f"Absolute Accuracy Delta:  {(test_acc - 0.4998) * 100:+.2f}%")
    print(f"Absolute Macro F1 Delta:  {(test_f1_macro - 0.3103) * 100:+.2f}%")

    # ==============================================================================
    # 7. GENERATE ARTIFACTS & REPORTS
    # ==============================================================================
    # 7.1 Classification Report Table
    target_names = [format_pest_name(c)["common_name"] for c in class_names]
    report_dict = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0.0
    )

    table_rows = []
    zero_recall_count = 0
    for idx, c in enumerate(class_names):
        info = format_pest_name(c)
        c_stats = report_dict.get(c, {})
        r_val = c_stats.get("recall", 0.0) * 100.0
        p_val = c_stats.get("precision", 0.0) * 100.0
        f_val = c_stats.get("f1-score", 0.0) * 100.0
        supp = int(c_stats.get("support", 0))
        if r_val == 0.0:
            zero_recall_count += 1
        table_rows.append({
            "Class Index": idx,
            "Raw Class Code": c,
            "Common Name": info["common_name"],
            "Benchmark ID": info.get("benchmark_id", ""),
            "Precision (%)": round(p_val, 2),
            "Recall (%)": round(r_val, 2),
            "F1-Score (%)": round(f_val, 2),
            "Test Support (Images)": supp,
        })

    df_report = pd.DataFrame(table_rows)
    df_report.to_csv(REPORT_DIR / "pest_p1_classification_report.csv", index=False)

    print(f"\nZero-Recall Classes: {zero_recall_count} (Baseline: 15 classes)")

    # 7.2 Text Classification Report
    txt_report = classification_report(
        y_true, y_pred, target_names=[f"{c} ({format_pest_name(c)['common_name']})" for c in class_names], zero_division=0.0
    )
    with open(REPORT_DIR / "pest_p1_classification_report.txt", "w", encoding="utf-8") as f:
        f.write("EXPERIMENT P-1: PEST CLASSIFICATION TEST REPORT\n")
        f.write(f"Model: MobileNetV3-Small (Pretrained ImageNet-1K, 224x224)\n")
        f.write(f"Checkpoint: {CHECKPOINT_PATH}\n")
        f.write(f"Test Accuracy: {test_acc*100:.2f}%\n")
        f.write(f"Macro F1-Score: {test_f1_macro*100:.2f}%\n\n")
        f.write(txt_report)

    # 7.3 Training Curves Plot
    plt.figure(figsize=(14, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history["epoch"], history["train_loss"], label="Train Loss", color="#ef4444", lw=2)
    plt.plot(history["epoch"], history["val_loss"], label="Val Loss", color="#3b82f6", lw=2)
    plt.axvline(best_epoch, color="#10b981", linestyle="--", label=f"Best Model (Epoch {best_epoch})")
    plt.title("P-1: Training & Validation Loss", fontsize=12, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(history["epoch"], [a * 100 for a in history["train_acc"]], label="Train Acc (%)", color="#ef4444", lw=2)
    plt.plot(history["epoch"], [a * 100 for a in history["val_acc"]], label="Val Acc (%)", color="#3b82f6", lw=2)
    plt.plot(history["epoch"], [f * 100 for f in history["val_macro_f1"]], label="Val Macro F1 (%)", color="#8b5cf6", lw=2)
    plt.axvline(best_epoch, color="#10b981", linestyle="--", label=f"Best Model (Epoch {best_epoch})")
    plt.title("P-1: Accuracy & Macro F1 Curves", fontsize=12, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Percentage (%)")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(REPORT_DIR / "p1_training_curves.png", dpi=200)
    plt.close()

    # 7.4 Confusion Matrix Heatmaps
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(np.float32) / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)

    # Normalized Confusion Matrix Plot
    plt.figure(figsize=(24, 22))
    sns.heatmap(cm_norm, cmap="Blues", cbar=True, xticklabels=class_names, yticklabels=class_names)
    plt.title(f"Experiment P-1 Normalized Confusion Matrix (Test Accuracy: {test_acc*100:.2f}%)", fontsize=16, fontweight="bold")
    plt.xlabel("Predicted Class", fontsize=12)
    plt.ylabel("True Class", fontsize=12)
    plt.xticks(rotation=90, fontsize=7)
    plt.yticks(rotation=0, fontsize=7)
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "pest_p1_confusion_matrix_normalized.png", dpi=200)
    plt.close()

    # Raw Counts Confusion Matrix Plot
    plt.figure(figsize=(24, 22))
    sns.heatmap(cm, cmap="YlGnBu", cbar=True, xticklabels=class_names, yticklabels=class_names)
    plt.title(f"Experiment P-1 Raw Counts Confusion Matrix", fontsize=16, fontweight="bold")
    plt.xlabel("Predicted Class", fontsize=12)
    plt.ylabel("True Class", fontsize=12)
    plt.xticks(rotation=90, fontsize=7)
    plt.yticks(rotation=0, fontsize=7)
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "pest_p1_confusion_matrix_raw.png", dpi=200)
    plt.close()

    # 7.5 JSON Summary
    summary_data = {
        "experiment_id": "P-1",
        "task": "Pest Classification",
        "model_architecture": "MobileNetV3-Small",
        "pretrained_weights": "ImageNet-1K V1",
        "input_resolution": [224, 224],
        "batch_size": BATCH_SIZE,
        "epochs_trained": len(history["epoch"]),
        "best_epoch": best_epoch,
        "early_stopping_triggered": (epochs_no_improve >= EARLY_STOPPING_PATIENCE),
        "total_training_minutes": round(total_training_time / 60.0, 2),
        "loss_function": "Class-Weighted CrossEntropyLoss (Smoothed Clamped)",
        "lr_scheduler": "CosineAnnealingLR (eta_min=1e-6)",
        "baseline_comparison": {
            "baseline_test_accuracy": 0.4998,
            "baseline_macro_f1": 0.3103,
            "baseline_macro_recall": 0.3470,
            "baseline_macro_precision": 0.4414,
            "baseline_zero_recall_classes": 15,
        },
        "p1_test_results": {
            "test_accuracy": round(test_acc, 6),
            "macro_precision": round(test_p_macro, 6),
            "macro_recall": round(test_r_macro, 6),
            "macro_f1": round(test_f1_macro, 6),
            "weighted_precision": round(test_p_weighted, 6),
            "weighted_recall": round(test_r_weighted, 6),
            "weighted_f1": round(test_f1_weighted, 6),
            "zero_recall_classes": zero_recall_count,
            "accuracy_delta": round(test_acc - 0.4998, 6),
            "macro_f1_delta": round(test_f1_macro - 0.3103, 6),
        },
        "checkpoint_path": str(CHECKPOINT_PATH),
        "history": history,
    }

    with open(REPORT_DIR / "pest_p1_experiment_results.json", "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)

    # 7.6 Markdown Report
    md_content = f"""# 🐛 Experiment P-1: Pest Classification Results Report

**Model**: MobileNetV3-Small (ImageNet-1K Pretrained)  
**Input Resolution**: $224 \\times 224$ pixels  
**Checkpoint Path**: `{CHECKPOINT_PATH}`  
**Training Duration**: {total_training_time/60.0:.2f} minutes across {len(history['epoch'])} epochs (Best model: Epoch {best_epoch})  

---

## 🎯 Comparative Metrics: Baseline vs Experiment P-1

| Metric | Baseline (Scratch, 160px) | Experiment P-1 (Pretrained, 224px, Weighted) | Absolute Improvement |
| :--- | :---: | :---: | :---: |
| **Overall Test Accuracy** | 49.98% | **{test_acc*100:.2f}%** | **{(test_acc - 0.4998)*100:+.2f}%** |
| **Macro F1-Score** | 31.03% | **{test_f1_macro*100:.2f}%** | **{(test_f1_macro - 0.3103)*100:+.2f}%** |
| **Macro Recall** | 34.70% | **{test_r_macro*100:.2f}%** | **{(test_r_macro - 0.3470)*100:+.2f}%** |
| **Macro Precision** | 44.14% | **{test_p_macro*100:.2f}%** | **{(test_p_macro - 0.4414)*100:+.2f}%** |
| **Weighted F1-Score** | 46.50% | **{test_f1_weighted*100:.2f}%** | **{(test_f1_weighted - 0.4650)*100:+.2f}%** |
| **Zero-Recall Classes** | 15 classes | **{zero_recall_count} classes** | **{zero_recall_count - 15:+d} classes** |

---

## 📁 Generated Artifacts

- **Model Checkpoint**: `{CHECKPOINT_PATH}`
- **Training Curves**: `reports/accuracy_improvement/P-1/p1_training_curves.png`
- **Normalized Confusion Matrix**: `reports/accuracy_improvement/P-1/pest_p1_confusion_matrix_normalized.png`
- **Raw Counts Confusion Matrix**: `reports/accuracy_improvement/P-1/pest_p1_confusion_matrix_raw.png`
- **Classification Report CSV**: `reports/accuracy_improvement/P-1/pest_p1_classification_report.csv`
- **Classification Report TXT**: `reports/accuracy_improvement/P-1/pest_p1_classification_report.txt`
- **Summary JSON**: `reports/accuracy_improvement/P-1/pest_p1_experiment_results.json`
"""

    with open(REPORT_DIR / "pest_p1_experiment_report.md", "w", encoding="utf-8") as f:
        f.write(md_content)

    print(f"\nAll P-1 artifacts successfully saved to {REPORT_DIR}")


if __name__ == "__main__":
    main()
