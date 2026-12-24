"""Training script for Pest Classification using DeiT-Tiny Patch16-224 (Vision Transformer).

Architecture: deit_tiny_patch16_224 (ImageNet-1K Pretrained)
Target: Pest Classification (83 classes)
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

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Paths & Directories
PROJECT_ROOT = Path("C:/Users/ASUS/Desktop/Weed_Pest_ViT")
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "pest"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "pest_vit"
REPORT_DIR = PROJECT_ROOT / "reports" / "vit_migration"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Hardware setup
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}", flush=True)
if DEVICE.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"Total VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**2):.1f} MB", flush=True)

# Hyperparameters
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
MAX_EPOCHS = 35
WARMUP_EPOCHS = 3
PATIENCE = 7
BASE_LR = 1e-4
HEAD_LR = 5e-4
WEIGHT_DECAY = 0.01
MIN_LR = 1e-6


class PestDataset(Dataset):
    """Custom Dataset enforcing exact 83 class mapping from baseline metadata."""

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


def get_pest_class_mappings() -> Tuple[List[str], Dict[str, int]]:
    """Inherit exact 83 class mappings from baseline pest checkpoint."""
    baseline_ckpt_path = PROJECT_ROOT / "checkpoints" / "pest" / "best_model.pth"
    if not baseline_ckpt_path.exists():
        baseline_ckpt_path = PROJECT_ROOT / "checkpoints" / "pest_p1" / "best_model.pth"
    if not baseline_ckpt_path.exists():
        raise FileNotFoundError(f"No baseline pest checkpoint found at {baseline_ckpt_path}")

    ckpt = torch.load(baseline_ckpt_path, map_location="cpu")
    class_names = ckpt["class_names"]
    class_to_idx = ckpt["class_to_idx"]
    return class_names, class_to_idx


def compute_class_weights(train_dataset: PestDataset, num_classes: int) -> torch.Tensor:
    """Compute balanced class weights with square-root smoothing and clamping."""
    counts = np.zeros(num_classes, dtype=np.float32)
    for _, label in train_dataset.samples:
        counts[label] += 1.0

    print(f"Pest Train sample counts: Min={int(counts.min())}, Max={int(counts.max())}, Mean={counts.mean():.1f}", flush=True)

    weights = np.zeros(num_classes, dtype=np.float32)
    nonzero = counts > 0
    total = counts.sum()
    weights[nonzero] = total / (num_classes * counts[nonzero])
    weights[nonzero] = np.sqrt(weights[nonzero])

    # Clamp to [0.5, 5.0] to prevent gradient explosion on rare classes
    weights = np.clip(weights, 0.5, 5.0)
    # Normalize to mean = 1.0
    weights = weights / weights.mean()

    return torch.tensor(weights, dtype=torch.float32)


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

    # Calculate zero-recall classes across all present classes
    per_class_recall = recall_score(all_targets, all_preds, average=None, zero_division=0)
    zero_recall_count = int((per_class_recall == 0.0).sum())

    return {
        "loss": avg_loss,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "weighted_f1": weighted_f1,
        "zero_recall_classes": zero_recall_count,
        "preds": all_preds,
        "targets": all_targets,
    }


def train_pest_vit():
    """Main training execution function for Pest ViT."""
    print("=" * 70, flush=True)
    print("  STAGE 4: TRAINING PEST VISION TRANSFORMER (DeiT-Tiny Patch16-224)", flush=True)
    print("=" * 70, flush=True)

    # 1. Class Mappings Verification
    class_names, class_to_idx = get_pest_class_mappings()
    num_classes = len(class_names)
    print(f"Number of Pest classes: {num_classes} (Preserved strictly from baseline)", flush=True)
    assert num_classes == 83, f"Expected 83 classes, but found {num_classes}!"

    # 2. Datasets & Loaders
    train_tf, eval_tf = get_transforms()
    train_ds = PestDataset(DATA_DIR / "train", class_to_idx, train_tf)
    val_ds = PestDataset(DATA_DIR / "val", class_to_idx, eval_tf)
    test_ds = PestDataset(DATA_DIR / "test", class_to_idx, eval_tf)

    print(f"Dataset Splits: Train={len(train_ds)}, Val={len(val_ds)}, Test={len(test_ds)}", flush=True)

    # Check classes in validation set (confirm expected 3 absent classes)
    val_labels = set(label for _, label in val_ds.samples)
    absent_val_classes = [class_names[i] for i in range(num_classes) if i not in val_labels]
    print(f"Classes absent from validation split: {len(absent_val_classes)} -> {absent_val_classes}", flush=True)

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
    print("\nCreating DeiT-Tiny model (ImageNet-1K pretrained)...", flush=True)
    model = timm.create_model("deit_tiny_patch16_224", pretrained=True, num_classes=num_classes)
    model = model.to(DEVICE)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    # 4. Class Weights & Optimization Setup
    class_weights = compute_class_weights(train_ds, num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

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

    # Cosine Annealing with Warmup
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=WARMUP_EPOCHS
    )
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=MAX_EPOCHS - WARMUP_EPOCHS, eta_min=MIN_LR
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[WARMUP_EPOCHS]
    )

    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    # Reset peak memory stats
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats(DEVICE)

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
        "val_zero_recall_classes": [],
        "lr": [],
    }

    best_val_macro_f1 = -1.0
    best_epoch = -1
    best_model_state = None
    epochs_no_improve = 0
    checkpoint_save_path = CHECKPOINT_DIR / "best_model.pth"

    start_train_time = time.time()
    print("\nStarting pest training loop...", flush=True)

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
        history["val_zero_recall_classes"].append(val_metrics["zero_recall_classes"])
        history["lr"].append(current_lr)

        print(
            f"Epoch [{epoch:02d}/{MAX_EPOCHS:02d}] ({epoch_duration:.1f}s) | "
            f"Train Loss: {train_epoch_loss:.4f} Acc: {train_epoch_acc * 100:.2f}% | "
            f"Val Loss: {val_metrics['loss']:.4f} Acc: {val_metrics['accuracy'] * 100:.2f}% | "
            f"Val Macro F1: {val_metrics['macro_f1'] * 100:.2f}% | Zero-Recall: {val_metrics['zero_recall_classes']} | LR: {current_lr:.6f}",
            flush=True
        )

        # Early stopping and checkpointing
        if val_metrics["macro_f1"] > best_val_macro_f1:
            best_val_macro_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            epochs_no_improve = 0
            best_model_state = {k: v.cpu() for k, v in model.state_dict().items()}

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
                "val_zero_recall_classes": val_metrics["zero_recall_classes"],
            }, checkpoint_save_path)
            print(f"  >>> Best Pest ViT Checkpoint saved at Epoch {epoch} (Val Macro F1: {best_val_macro_f1 * 100:.2f}%)", flush=True)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                print(f"\n[Early Stopping] No improvement in validation macro F1 for {PATIENCE} epochs.", flush=True)
                break

    total_training_minutes = (time.time() - start_train_time) / 60
    peak_vram_mb = torch.cuda.max_memory_allocated(DEVICE) / (1024**2) if DEVICE.type == "cuda" else 0.0
    print(f"\nPest Training completed in {total_training_minutes:.2f} minutes. Best Epoch: {best_epoch}", flush=True)
    print(f"Peak GPU VRAM allocated during training: {peak_vram_mb:.1f} MB", flush=True)

    # 6. Evaluation on Held-Out Test Set
    print("\n" + "=" * 70, flush=True)
    print("  FINAL EVALUATION ON HELD-OUT TEST SET (4,392 IMAGES)", flush=True)
    print("=" * 70, flush=True)

    best_checkpoint = torch.load(checkpoint_save_path, map_location=DEVICE)
    model.load_state_dict(best_checkpoint["model_state_dict"])
    model.eval()

    test_metrics = evaluate(model, test_loader, criterion, DEVICE)

    # Benchmark GPU Inference Latency
    dummy_input = torch.randn(1, 3, 224, 224, device=DEVICE)
    with torch.no_grad():
        for _ in range(50):
            _ = model(dummy_input)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            _ = model(dummy_input)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        inference_latency_ms = (time.perf_counter() - t0) / 100 * 1000

    print(f"\nPest ViT Held-Out Test Results:", flush=True)
    print(f"  Accuracy:            {test_metrics['accuracy'] * 100:.2f}%", flush=True)
    print(f"  Macro Precision:     {test_metrics['macro_precision'] * 100:.2f}%", flush=True)
    print(f"  Macro Recall:        {test_metrics['macro_recall'] * 100:.2f}%", flush=True)
    print(f"  Macro F1:            {test_metrics['macro_f1'] * 100:.2f}%", flush=True)
    print(f"  Weighted F1:         {test_metrics['weighted_f1'] * 100:.2f}%", flush=True)
    print(f"  Zero-Recall Classes: {test_metrics['zero_recall_classes']}", flush=True)
    print(f"  Inference Latency:   {inference_latency_ms:.2f} ms / image (GPU)", flush=True)

    # Classification report
    cr_dict = classification_report(
        test_metrics["targets"],
        test_metrics["preds"],
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cr_df = pd.DataFrame(cr_dict).transpose()
    cr_csv_path = REPORT_DIR / "pest_vit_classification_report.csv"
    cr_df.to_csv(cr_csv_path)
    print(f"Saved classification report to {cr_csv_path}", flush=True)

    # Confusion matrix
    cm = confusion_matrix(test_metrics["targets"], test_metrics["preds"])
    cm_norm = cm.astype("float") / np.maximum(cm.sum(axis=1)[:, np.newaxis], 1)

    plt.figure(figsize=(18, 16))
    sns.heatmap(
        cm_norm, cmap="Blues", cbar=True,
        xticklabels=False, yticklabels=False
    )
    plt.title("Pest ViT (DeiT-Tiny) - Normalized Test Confusion Matrix (83 Classes)", fontsize=14, pad=15)
    plt.xlabel("Predicted Class Index (0-82)", fontsize=12)
    plt.ylabel("True Class Index (0-82)", fontsize=12)
    plt.tight_layout()
    cm_plot_path = REPORT_DIR / "pest_vit_confusion_matrix.png"
    plt.savefig(cm_plot_path, dpi=200)
    plt.close()
    print(f"Saved confusion matrix plot to {cm_plot_path}", flush=True)

    # Training curves plot
    plt.figure(figsize=(14, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history["epoch"], history["train_loss"], label="Train Loss", marker="o", markersize=4)
    plt.plot(history["epoch"], history["val_loss"], label="Val Loss", marker="s", markersize=4)
    plt.axvline(best_epoch, color="red", linestyle="--", label=f"Best Epoch ({best_epoch})")
    plt.title("Pest ViT - Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history["epoch"], [a * 100 for a in history["train_acc"]], label="Train Acc (%)", marker="o", markersize=4)
    plt.plot(history["epoch"], [a * 100 for a in history["val_acc"]], label="Val Acc (%)", marker="s", markersize=4)
    plt.plot(history["epoch"], [f * 100 for f in history["val_macro_f1"]], label="Val Macro F1 (%)", marker="^", markersize=4)
    plt.axvline(best_epoch, color="red", linestyle="--", label=f"Best Epoch ({best_epoch})")
    plt.title("Pest ViT - Accuracy & Macro F1 Curves")
    plt.xlabel("Epoch")
    plt.ylabel("Score (%)")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()
    curves_plot_path = REPORT_DIR / "pest_vit_training_curves.png"
    plt.savefig(curves_plot_path, dpi=200)
    plt.close()
    print(f"Saved training curves plot to {curves_plot_path}", flush=True)

    # Benchmark comparison
    baseline_acc = 0.4998
    baseline_f1 = 0.3103
    p1_acc = 0.739982
    p1_f1 = 0.632389

    summary_results = {
        "task": "Pest Classification",
        "architecture": "DeiT-Tiny Patch16-224",
        "pretrained_weights": "ImageNet-1K V1 (fb_in1k)",
        "input_resolution": list(IMAGE_SIZE),
        "batch_size": BATCH_SIZE,
        "epochs_trained": len(history["epoch"]),
        "best_epoch": best_epoch,
        "total_training_minutes": total_training_minutes,
        "peak_vram_mb": float(peak_vram_mb),
        "inference_latency_ms": float(inference_latency_ms),
        "baseline_comparison": {
            "baseline_cnn_accuracy": baseline_acc,
            "baseline_cnn_macro_f1": baseline_f1,
            "baseline_zero_recall_classes": 15,
            "p1_cnn_accuracy": p1_acc,
            "p1_cnn_macro_f1": p1_f1,
            "p1_zero_recall_classes": 0,
        },
        "vit_test_results": {
            "test_accuracy": float(test_metrics["accuracy"]),
            "macro_precision": float(test_metrics["macro_precision"]),
            "macro_recall": float(test_metrics["macro_recall"]),
            "macro_f1": float(test_metrics["macro_f1"]),
            "weighted_f1": float(test_metrics["weighted_f1"]),
            "zero_recall_classes": test_metrics["zero_recall_classes"],
            "accuracy_vs_baseline_delta": float(test_metrics["accuracy"] - baseline_acc),
            "macro_f1_vs_baseline_delta": float(test_metrics["macro_f1"] - baseline_f1),
            "accuracy_vs_p1_delta": float(test_metrics["accuracy"] - p1_acc),
            "macro_f1_vs_p1_delta": float(test_metrics["macro_f1"] - p1_f1),
        },
        "checkpoint_path": str(checkpoint_save_path),
        "history": history,
    }

    results_json_path = REPORT_DIR / "pest_vit_results.json"
    with open(results_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_results, f, indent=2)
    print(f"Saved full pest experiment results to {results_json_path}", flush=True)
    print("\nStage 4 Pest ViT Training completed successfully!", flush=True)


if __name__ == "__main__":
    train_pest_vit()
