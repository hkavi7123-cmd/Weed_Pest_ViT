"""Training script for Weed Classification using DeiT-Tiny Patch16-224 (Vision Transformer).

Architecture: deit_tiny_patch16_224 (ImageNet-1K Pretrained)
Target: Weed Classification (16 classes)
Hardware: NVIDIA GeForce RTX 3050 Laptop GPU (4GB VRAM)
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

# Paths & Directories
PROJECT_ROOT = Path("C:/Users/ASUS/Desktop/Weed_Pest_ViT")
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "weed"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "weed_vit"
REPORT_DIR = PROJECT_ROOT / "reports" / "vit_migration"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Hardware setup
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")
if DEVICE.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Allocated VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**2):.1f} MB")

# Hyperparameters
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
MAX_EPOCHS = 25
PATIENCE = 6
BASE_LR = 1e-4
HEAD_LR = 5e-4
WEIGHT_DECAY = 0.01
MIN_LR = 1e-6


class WeedDataset(Dataset):
    """Custom Dataset enforcing exact class mapping from baseline metadata."""

    def __init__(self, folder: Path, class_to_idx: Dict[str, int], transform: transforms.Compose):
        self.folder = folder
        self.class_to_idx = class_to_idx
        self.transform = transform
        self.samples: List[Tuple[Path, int]] = []

        valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        for class_name, label in class_to_idx.items():
            class_dir = folder / class_name
            if not class_dir.exists():
                continue
            for img_path in class_dir.iterdir():
                if img_path.suffix.lower() in valid_extensions and img_path.is_file():
                    self.samples.append((img_path, label))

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


def get_weed_class_mappings() -> Tuple[List[str], Dict[str, int]]:
    """Load exact 16 class mappings from baseline weed checkpoint or metadata."""
    class_names_path = PROJECT_ROOT / "checkpoints" / "weed" / "class_names.json"
    if class_names_path.exists():
        with open(class_names_path, "r", encoding="utf-8") as f:
            class_names = json.load(f)
    else:
        baseline_ckpt = torch.load(PROJECT_ROOT / "checkpoints" / "weed" / "best_model.pth", map_location="cpu")
        class_to_idx = baseline_ckpt["class_to_idx"]
        class_names = [k for k, v in sorted(class_to_idx.items(), key=lambda item: item[1])]

    class_to_idx = {name: i for i, name in enumerate(class_names)}
    return class_names, class_to_idx


def get_transforms() -> Tuple[transforms.Compose, transforms.Compose]:
    """Return train and eval transforms."""
    train_transform = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    return train_transform, eval_transform


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    """Evaluate model on a dataloader and return loss, accuracy, and macro F1 metrics."""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            with torch.amp.autocast("cuda"):
                outputs = model(images)
                loss = criterion(outputs, targets)

            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(targets.cpu().numpy())

    total_samples = len(loader.dataset)
    avg_loss = total_loss / total_samples
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    acc = (all_preds == all_targets).mean()
    macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
    macro_prec = precision_score(all_targets, all_preds, average="macro", zero_division=0)
    macro_rec = recall_score(all_targets, all_preds, average="macro", zero_division=0)
    weighted_f1 = f1_score(all_targets, all_preds, average="weighted", zero_division=0)

    return {
        "loss": avg_loss,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "weighted_f1": weighted_f1,
        "preds": all_preds,
        "targets": all_targets,
    }


def train_weed_vit():
    """Main training execution function for Weed ViT."""
    print("=" * 70)
    print("  STAGE 3: TRAINING WEED VISION TRANSFORMER (DeiT-Tiny Patch16-224)")
    print("=" * 70)

    # 1. Class Mappings
    class_names, class_to_idx = get_weed_class_mappings()
    num_classes = len(class_names)
    print(f"Number of Weed classes: {num_classes}")

    # 2. Datasets & Loaders
    train_tf, eval_tf = get_transforms()
    train_ds = WeedDataset(DATA_DIR / "train", class_to_idx, train_tf)
    val_ds = WeedDataset(DATA_DIR / "val", class_to_idx, eval_tf)
    test_ds = WeedDataset(DATA_DIR / "test", class_to_idx, eval_tf)

    print(f"Dataset Splits: Train={len(train_ds)}, Val={len(val_ds)}, Test={len(test_ds)}")

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=0, pin_memory=(DEVICE.type == "cuda")
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=0, pin_memory=(DEVICE.type == "cuda")
    )
    test_loader = DataLoader(
        test_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=0, pin_memory=(DEVICE.type == "cuda")
    )

    # 3. Model Creation
    print("\nCreating DeiT-Tiny model (ImageNet-1K pretrained)...")
    model = timm.create_model("deit_tiny_patch16_224", pretrained=True, num_classes=num_classes)
    model = model.to(DEVICE)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # 4. Optimization Setup
    # Differentiate learning rates for backbone vs new classification head
    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
        if "head" in name:
            head_params.append(param)
        else:
            backbone_params.append(param)

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": BASE_LR},
        {"params": head_params, "lr": HEAD_LR},
    ], weight_decay=WEIGHT_DECAY)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=MAX_EPOCHS, eta_min=MIN_LR
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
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

    best_val_macro_f1 = -1.0
    best_epoch = -1
    best_model_state = None
    epochs_no_improve = 0
    checkpoint_save_path = CHECKPOINT_DIR / "best_model.pth"

    start_train_time = time.time()
    print("\nStarting training loop...", flush=True)

    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_start = time.time()
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        current_lr = optimizer.param_groups[0]["lr"]

        for images, targets in train_loader:
            images = images.to(DEVICE, non_blocking=True)
            targets = targets.to(DEVICE, non_blocking=True)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                outputs = model(images)
                loss = criterion(outputs, targets)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=-1)
            correct_train += (preds == targets).sum().item()
            total_train += images.size(0)

        scheduler.step()

        train_epoch_loss = running_loss / total_train
        train_epoch_acc = correct_train / total_train

        # Validation
        val_metrics = evaluate(model, val_loader, criterion, DEVICE)
        epoch_duration = time.time() - epoch_start

        # Record history
        history["epoch"].append(epoch)
        history["train_loss"].append(train_epoch_loss)
        history["train_acc"].append(train_epoch_acc)
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["accuracy"])
        history["val_macro_f1"].append(val_metrics["macro_f1"])
        history["val_macro_precision"].append(val_metrics["macro_precision"])
        history["val_macro_recall"].append(val_metrics["macro_recall"])
        history["lr"].append(current_lr)

        print(
            f"Epoch [{epoch:02d}/{MAX_EPOCHS:02d}] ({epoch_duration:.1f}s) | "
            f"Train Loss: {train_epoch_loss:.4f} Acc: {train_epoch_acc * 100:.2f}% | "
            f"Val Loss: {val_metrics['loss']:.4f} Acc: {val_metrics['accuracy'] * 100:.2f}% | "
            f"Val Macro F1: {val_metrics['macro_f1'] * 100:.2f}% | LR: {current_lr:.6f}",
            flush=True
        )

        # Early stopping and checkpointing
        if val_metrics["macro_f1"] > best_val_macro_f1:
            best_val_macro_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            epochs_no_improve = 0
            best_model_state = {k: v.cpu() for k, v in model.state_dict().items()}

            # Save checkpoint immediately
            torch.save({
                "model_state_dict": best_model_state,
                "class_names": class_names,
                "class_to_idx": class_to_idx,
                "image_size": list(IMAGE_SIZE),
                "architecture": "deit_tiny_patch16_224",
                "backbone": "DeiT-Tiny Patch16-224 (ImageNet-1K Pretrained)",
                "num_classes": num_classes,
                "trained_epoch": best_epoch,
                "best_val_macro_f1": float(best_val_macro_f1),
                "val_accuracy": float(val_metrics["accuracy"]),
                "val_macro_precision": float(val_metrics["macro_precision"]),
                "val_macro_recall": float(val_metrics["macro_recall"]),
            }, checkpoint_save_path)
            print(f"  >>> Best Weed ViT Checkpoint saved at Epoch {epoch} (Val Macro F1: {best_val_macro_f1 * 100:.2f}%)", flush=True)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                print(f"\n[Early Stopping] No improvement in validation macro F1 for {PATIENCE} epochs.")
                break

    total_training_minutes = (time.time() - start_train_time) / 60
    print(f"\nTraining completed in {total_training_minutes:.2f} minutes. Best Epoch: {best_epoch}")

    # 6. Evaluation on Held-Out Test Set
    print("\n" + "=" * 70)
    print("  FINAL EVALUATION ON HELD-OUT TEST SET (2,878 IMAGES)")
    print("=" * 70)

    # Load best weights
    best_checkpoint = torch.load(checkpoint_save_path, map_location=DEVICE)
    model.load_state_dict(best_checkpoint["model_state_dict"])
    model.eval()

    test_metrics = evaluate(model, test_loader, criterion, DEVICE)

    print(f"\nWeed ViT Held-Out Test Results:")
    print(f"  Accuracy:         {test_metrics['accuracy'] * 100:.2f}%")
    print(f"  Macro Precision:  {test_metrics['macro_precision'] * 100:.2f}%")
    print(f"  Macro Recall:     {test_metrics['macro_recall'] * 100:.2f}%")
    print(f"  Macro F1:         {test_metrics['macro_f1'] * 100:.2f}%")
    print(f"  Weighted F1:      {test_metrics['weighted_f1'] * 100:.2f}%")

    # Classification report
    cr_dict = classification_report(
        test_metrics["targets"],
        test_metrics["preds"],
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cr_df = pd.DataFrame(cr_dict).transpose()
    cr_csv_path = REPORT_DIR / "weed_vit_classification_report.csv"
    cr_df.to_csv(cr_csv_path)
    print(f"Saved classification report to {cr_csv_path}")

    # Confusion matrix
    cm = confusion_matrix(test_metrics["targets"], test_metrics["preds"])
    cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm_norm, annot=True, fmt=".2f", cmap="Greens",
        xticklabels=class_names, yticklabels=class_names
    )
    plt.title("Weed ViT (DeiT-Tiny) - Normalized Test Confusion Matrix", fontsize=14, pad=15)
    plt.xlabel("Predicted Class", fontsize=12)
    plt.ylabel("True Class", fontsize=12)
    plt.xticks(rotation=90, fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    cm_plot_path = REPORT_DIR / "weed_vit_confusion_matrix.png"
    plt.savefig(cm_plot_path, dpi=200)
    plt.close()
    print(f"Saved confusion matrix plot to {cm_plot_path}")

    # Training curves plot
    plt.figure(figsize=(14, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history["epoch"], history["train_loss"], label="Train Loss", marker="o", markersize=4)
    plt.plot(history["epoch"], history["val_loss"], label="Val Loss", marker="s", markersize=4)
    plt.axvline(best_epoch, color="red", linestyle="--", label=f"Best Epoch ({best_epoch})")
    plt.title("Weed ViT - Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history["epoch"], [a * 100 for a in history["train_acc"]], label="Train Acc (%)", marker="o", markersize=4)
    plt.plot(history["epoch"], [a * 100 for a in history["val_acc"]], label="Val Acc (%)", marker="s", markersize=4)
    plt.plot(history["epoch"], [f * 100 for f in history["val_macro_f1"]], label="Val Macro F1 (%)", marker="^", markersize=4)
    plt.axvline(best_epoch, color="red", linestyle="--", label=f"Best Epoch ({best_epoch})")
    plt.title("Weed ViT - Accuracy & Macro F1 Curves")
    plt.xlabel("Epoch")
    plt.ylabel("Score (%)")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()
    curves_plot_path = REPORT_DIR / "weed_vit_training_curves.png"
    plt.savefig(curves_plot_path, dpi=200)
    plt.close()
    print(f"Saved training curves plot to {curves_plot_path}")

    # Comparison against baseline CNN
    baseline_weed_acc = 0.741835
    baseline_weed_f1 = 0.707082
    acc_delta = test_metrics["accuracy"] - baseline_weed_acc
    f1_delta = test_metrics["macro_f1"] - baseline_weed_f1

    print("\n" + "=" * 70)
    print("  COMPARISON: BASELINE CNN vs WEED ViT")
    print("=" * 70)
    print(f"  Baseline MobileNetV3-Small Accuracy: {baseline_weed_acc * 100:.2f}%")
    print(f"  Weed DeiT-Tiny ViT Accuracy:        {test_metrics['accuracy'] * 100:.2f}%  ({acc_delta * 100:+.2f}%)")
    print(f"  Baseline MobileNetV3-Small Macro F1: {baseline_weed_f1 * 100:.2f}%")
    print(f"  Weed DeiT-Tiny ViT Macro F1:        {test_metrics['macro_f1'] * 100:.2f}%  ({f1_delta * 100:+.2f}%)")

    # Save summary results JSON
    summary_results = {
        "task": "Weed Classification",
        "architecture": "DeiT-Tiny Patch16-224",
        "pretrained_weights": "ImageNet-1K V1 (fb_in1k)",
        "input_resolution": list(IMAGE_SIZE),
        "batch_size": BATCH_SIZE,
        "epochs_trained": len(history["epoch"]),
        "best_epoch": best_epoch,
        "total_training_minutes": total_training_minutes,
        "baseline_comparison": {
            "baseline_model": "MobileNetV3-Small (Trained from Scratch)",
            "baseline_test_accuracy": baseline_weed_acc,
            "baseline_macro_f1": baseline_weed_f1,
        },
        "vit_test_results": {
            "test_accuracy": float(test_metrics["accuracy"]),
            "macro_precision": float(test_metrics["macro_precision"]),
            "macro_recall": float(test_metrics["macro_recall"]),
            "macro_f1": float(test_metrics["macro_f1"]),
            "weighted_f1": float(test_metrics["weighted_f1"]),
            "accuracy_delta": float(acc_delta),
            "macro_f1_delta": float(f1_delta),
        },
        "checkpoint_path": str(checkpoint_save_path),
        "history": history,
    }

    results_json_path = REPORT_DIR / "weed_vit_results.json"
    with open(results_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_results, f, indent=2)
    print(f"Saved full experiment results to {results_json_path}")
    print("\nStage 3 Weed ViT Training completed successfully!")


if __name__ == "__main__":
    train_weed_vit()
