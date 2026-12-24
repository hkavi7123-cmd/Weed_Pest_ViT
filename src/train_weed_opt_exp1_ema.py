#!/usr/bin/env python3
"""
================================================================================
Experiment 1: Exponential Moving Average (EMA) Fine-Tuning
Target: Pushing Weed Vision Transformer toward 95%+ Held-Out Test Accuracy
================================================================================
Starting Checkpoint: checkpoints/stage9_weed/best_model.pth
Target Directory:    checkpoints/weed_optimization/exp1_ema/
Reports Directory:   reports/weed_optimization/exp1_ema/

Configuration:
  - Architecture: DeiT-Tiny Patch16-224 (16 weed classes)
  - EMA decay rate: 0.999
  - Backbone Learning Rate: 1.8e-5
  - Head Learning Rate:     9.0e-5
  - Cosine decay to:        1.0e-7
  - Label Smoothing:        0.05
  - RandomResizedCrop scale: (0.88, 1.0)
  - Mixed Precision:        FP16 AMP (RTX 3050 compatible)
  - Batch Size:             16
  - Max Epochs:             15 with Early Stopping (patience=5)
  - Model Selection Metric: Validation Macro F1 strictly on validation data
  - STRICT: Zero test set leakage. Held-out test set is never touched.
================================================================================
"""

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# Enable line buffering and UTF-8 for immediate logging
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "weed"
START_CKPT_PATH = PROJECT_ROOT / "checkpoints" / "stage9_weed" / "best_model.pth"
EXP_DIR = PROJECT_ROOT / "checkpoints" / "weed_optimization" / "exp1_ema"
REPORT_DIR = PROJECT_ROOT / "reports" / "weed_optimization" / "exp1_ema"
CLASS_NAMES_PATH = PROJECT_ROOT / "checkpoints" / "weed" / "class_names.json"

EXP_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Hyperparameters
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
MAX_EPOCHS = 15
WARMUP_EPOCHS = 1
PATIENCE = 5
BACKBONE_LR = 1.8e-5
HEAD_LR = 9.0e-5
MIN_LR = 1.0e-7
WEIGHT_DECAY = 0.02
LABEL_SMOOTHING = 0.05
EMA_DECAY = 0.999
CROP_SCALE = (0.88, 1.0)

# Stage 9 Baseline Validation Reference
STAGE9_VAL_ACCURACY = 0.942877
STAGE9_VAL_MACRO_F1 = 0.931124


class WeedDataset(Dataset):
    """Custom Dataset enforcing exact 16 class mapping."""
    def __init__(self, folder: Path, class_to_idx: Dict[str, int], transform: transforms.Compose):
        self.folder = folder
        self.class_to_idx = class_to_idx
        self.transform = transform
        self.samples: List[Tuple[Path, int]] = []

        valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        for class_name, label in class_to_idx.items():
            cdir = folder / class_name
            if not cdir.is_dir():
                continue
            for img_path in cdir.iterdir():
                if img_path.is_file() and img_path.suffix.lower() in valid_exts:
                    self.samples.append((img_path, label))

        if not self.samples:
            raise RuntimeError(f"No usable images found in {folder}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[index]
        with Image.open(img_path) as im:
            im = im.convert("RGB")
            tensor = self.transform(im)
        return tensor, label


def get_exp1_transforms() -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Botanically-tuned augmentations:
    - High-scale crop (0.88, 1.0) preserves fine leaf veins and margins
    - Subtle color jitter preserves chloroplastic distinctions
    - Gentle RandomErasing (p=0.1, scale=(0.02, 0.1))
    """
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=CROP_SCALE, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.08, contrast=0.08, saturation=0.08, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.10, scale=(0.02, 0.10), value="random"),
    ])

    eval_tf = transforms.Compose([
        transforms.Resize(IMAGE_SIZE, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return train_tf, eval_tf


class ModelEMA:
    """
    Exponential Moving Average (EMA) of model parameters.
    Maintains smoothed shadow weights: W_ema = decay * W_ema + (1 - decay) * W_model
    """
    def __init__(self, model: nn.Module, decay: float = 0.999, device: torch.device = None):
        self.decay = decay
        self.device = device
        self.ema_model = copy.deepcopy(model)
        self.ema_model.eval()
        if self.device:
            self.ema_model.to(self.device)
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

    def update(self, model: nn.Module):
        with torch.no_grad():
            for ema_p, model_p in zip(self.ema_model.parameters(), model.parameters()):
                ema_p.data.mul_(self.decay).add_(model_p.data, alpha=1.0 - self.decay)
            for ema_b, model_b in zip(self.ema_model.buffers(), model.buffers()):
                ema_b.copy_(model_b)


def compute_smoothed_class_weights(dataset: WeedDataset, num_classes: int) -> torch.Tensor:
    """Square-root smoothed inverse class frequencies for loss weighting."""
    counts = np.zeros(num_classes, dtype=np.float32)
    for _, label in dataset.samples:
        counts[label] += 1.0
    counts = np.maximum(counts, 1.0)
    total = counts.sum()
    weights = np.sqrt(total / (counts * num_classes))
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, num_classes: int = 16) -> Dict[str, float]:
    """Validation evaluation using pure NumPy (WDAC compliant)."""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(DEVICE, non_blocking=True)
            targets = targets.to(DEVICE, non_blocking=True)
            with torch.amp.autocast("cuda"):
                outputs = model(images)
                loss = criterion(outputs, targets)
            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(targets.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    acc = float((all_preds == all_targets).mean())

    f1s = []
    for c in range(num_classes):
        tp = float(((all_preds == c) & (all_targets == c)).sum())
        fp = float(((all_preds == c) & (all_targets != c)).sum())
        fn = float(((all_preds != c) & (all_targets == c)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        f1s.append(f1)

    macro_f1 = float(np.mean(f1s))

    return {
        "loss": round(avg_loss, 4),
        "accuracy": round(acc, 6),
        "macro_f1": round(macro_f1, 6),
        "correct": int((all_preds == all_targets).sum()),
        "total": len(all_targets),
    }


def verify_configuration():
    """Verify paths, environment, checkpoint existence, and GPU compatibility."""
    print("=" * 76)
    print("VERIFYING EXPERIMENT 1: EMA FINE-TUNING CONFIGURATION")
    print("=" * 76)
    print(f"Device:                 {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    if torch.cuda.is_available():
        vram_mb = torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)
        print(f"VRAM Capacity:          {vram_mb:.0f} MB")
        assert vram_mb >= 3500, f"VRAM too low: {vram_mb} MB"

    print(f"Starting Checkpoint:    {START_CKPT_PATH.resolve()}")
    assert START_CKPT_PATH.is_file(), f"Starting checkpoint missing: {START_CKPT_PATH}"

    print(f"Class Names JSON:       {CLASS_NAMES_PATH.resolve()}")
    assert CLASS_NAMES_PATH.is_file(), f"Class names JSON missing: {CLASS_NAMES_PATH}"

    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
        class_names = json.load(f)
    print(f"Classes Preserved:      {len(class_names)} classes")
    assert len(class_names) == 16, f"Expected 16 classes, got {len(class_names)}"

    train_dir = DATA_DIR / "train"
    val_dir = DATA_DIR / "val"
    assert train_dir.is_dir(), f"Train directory missing: {train_dir}"
    assert val_dir.is_dir(), f"Val directory missing: {val_dir}"

    print(f"Train Directory:        {train_dir.resolve()}")
    print(f"Validation Directory:   {val_dir.resolve()}")

    print(f"Hyperparameters:")
    print(f"  - Batch Size:         {BATCH_SIZE}")
    print(f"  - Backbone LR:        {BACKBONE_LR}")
    print(f"  - Head LR:            {HEAD_LR}")
    print(f"  - Min LR:             {MIN_LR}")
    print(f"  - Weight Decay:       {WEIGHT_DECAY}")
    print(f"  - Label Smoothing:    {LABEL_SMOOTHING}")
    print(f"  - EMA Decay:          {EMA_DECAY}")
    print(f"  - Crop Scale:         {CROP_SCALE}")
    print(f"  - Max Epochs:         {MAX_EPOCHS} (patience={PATIENCE})")
    print(f"  - Stage 9 Val Target: Acc={STAGE9_VAL_ACCURACY*100:.2f}%, Macro F1={STAGE9_VAL_MACRO_F1*100:.2f}%")
    print("-" * 76)
    print("Configuration Verification: ALL CHECKS PASSED [OK]")
    print("=" * 76)
    return True


def train_exp1_ema():
    verify_configuration()

    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
        class_names = json.load(f)
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    num_classes = len(class_names)

    train_tf, eval_tf = get_exp1_transforms()
    train_ds = WeedDataset(DATA_DIR / "train", class_to_idx, train_tf)
    val_ds = WeedDataset(DATA_DIR / "val", class_to_idx, eval_tf)

    print(f"\nDataset Sample Counts: Train={len(train_ds)}, Val={len(val_ds)}")
    print("NOTE: Test dataset is strictly isolated and excluded from training/selection.")

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        drop_last=False
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    print(f"\nInitializing model from Stage 9 best checkpoint: {START_CKPT_PATH.name}...")
    model = timm.create_model("deit_tiny_patch16_224", pretrained=False, num_classes=num_classes)
    ckpt = torch.load(START_CKPT_PATH, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(DEVICE)

    # Initialize ModelEMA
    print(f"Initializing ModelEMA with decay={EMA_DECAY}...")
    ema = ModelEMA(model, decay=EMA_DECAY, device=DEVICE)

    # Class-weighted loss with refined label smoothing (0.05)
    class_weights = compute_smoothed_class_weights(train_ds, num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=LABEL_SMOOTHING)

    # Differential learning rates
    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
        if "head" in name:
            head_params.append(param)
        else:
            backbone_params.append(param)

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": BACKBONE_LR},
        {"params": head_params, "lr": HEAD_LR},
    ], weight_decay=WEIGHT_DECAY)

    # Cosine scheduler with 1 warmup epoch
    def lr_lambda(epoch):
        if epoch < WARMUP_EPOCHS:
            return float(epoch + 1) / float(WARMUP_EPOCHS)
        else:
            progress = float(epoch - WARMUP_EPOCHS) / float(max(1, MAX_EPOCHS - WARMUP_EPOCHS))
            return max(MIN_LR / BACKBONE_LR, 0.5 * (1.0 + np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda")

    # Initial zero-epoch validation evaluation of starting weights
    print("\nEvaluating initial checkpoint on Validation Set before fine-tuning...")
    init_val = evaluate(model, val_loader, criterion, num_classes)
    print(f"  Starting Val Loss:     {init_val['loss']:.4f}")
    print(f"  Starting Val Accuracy: {init_val['accuracy']*100:.2f}% ({init_val['correct']} / {init_val['total']})")
    print(f"  Starting Val Macro F1: {init_val['macro_f1']*100:.2f}%\n")

    best_val_macro_f1 = init_val["macro_f1"]
    best_val_acc = init_val["accuracy"]
    best_epoch = 0
    best_model_type = "baseline"
    patience_counter = 0

    history: List[Dict] = []
    start_epoch = 1

    latest_ckpt_file = EXP_DIR / "latest_checkpoint.pth"
    if latest_ckpt_file.is_file():
        try:
            print(f"\nFound existing checkpoint: {latest_ckpt_file.name}. Resuming training...")
            latest = torch.load(latest_ckpt_file, map_location=DEVICE, weights_only=False)
            model.load_state_dict(latest["model_state_dict"])
            ema.ema_model.load_state_dict(latest["ema_state_dict"])
            optimizer.load_state_dict(latest["optimizer_state_dict"])
            start_epoch = latest["epoch"] + 1
            history = latest.get("history", [])

            # Advance scheduler to matching epoch
            for _ in range(1, start_epoch):
                scheduler.step()

            # Restore best tracking
            if (EXP_DIR / "best_model.pth").is_file():
                best_ckpt = torch.load(EXP_DIR / "best_model.pth", map_location="cpu", weights_only=False)
                best_val_macro_f1 = best_ckpt.get("val_macro_f1", init_val["macro_f1"])
                best_val_acc = best_ckpt.get("val_accuracy", init_val["accuracy"])
                best_epoch = best_ckpt.get("epoch", 0)
                best_model_type = best_ckpt.get("model_type", "EMA")
            print(f"Resumed at Epoch {start_epoch}. Current Best Val Macro F1: {best_val_macro_f1*100:.2f}% (Epoch {best_epoch}, {best_model_type})")
        except Exception as e:
            print(f"Warning: Could not resume from {latest_ckpt_file} ({e}). Starting from epoch 1.")

    start_time = time.time()

    print("=" * 96)
    print(f"{'Epoch':<6} {'TrainLoss':<11} {'OnlineValAcc':<14} {'OnlineValF1':<13} {'EMAValAcc':<12} {'EMAValF1':<11} {'LR_Head':<10} {'Status':<14}")
    print("=" * 96)

    for epoch in range(start_epoch, MAX_EPOCHS + 1):
        epoch_start = time.time()
        model.train()
        running_train_loss = 0.0

        for images, targets in train_loader:
            images = images.to(DEVICE, non_blocking=True)
            targets = targets.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                outputs = model(images)
                loss = criterion(outputs, targets)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            # Update EMA shadow weights after every batch
            ema.update(model)

            running_train_loss += loss.item() * images.size(0)

        epoch_train_loss = running_train_loss / len(train_loader.dataset)
        curr_head_lr = optimizer.param_groups[1]["lr"]
        scheduler.step()

        # Evaluate both Online Model and EMA Model on Validation Set
        val_online = evaluate(model, val_loader, criterion, num_classes)
        val_ema = evaluate(ema.ema_model, val_loader, criterion, num_classes)

        # Determine which model performed better this epoch
        if val_ema["macro_f1"] >= val_online["macro_f1"]:
            epoch_best_f1 = val_ema["macro_f1"]
            epoch_best_acc = val_ema["accuracy"]
            epoch_best_type = "EMA"
            epoch_best_state = ema.ema_model.state_dict()
        else:
            epoch_best_f1 = val_online["macro_f1"]
            epoch_best_acc = val_online["accuracy"]
            epoch_best_type = "Online"
            epoch_best_state = model.state_dict()

        is_new_best = epoch_best_f1 > best_val_macro_f1
        status_tag = ""

        if is_new_best:
            best_val_macro_f1 = epoch_best_f1
            best_val_acc = epoch_best_acc
            best_epoch = epoch
            best_model_type = epoch_best_type
            patience_counter = 0
            status_tag = f"BEST ({epoch_best_type})"

            # Save best checkpoint
            torch.save({
                "epoch": epoch,
                "model_type": epoch_best_type,
                "model_architecture": "deit_tiny_patch16_224",
                "model_state_dict": epoch_best_state,
                "class_to_idx": class_to_idx,
                "class_names": class_names,
                "val_accuracy": epoch_best_acc,
                "val_macro_f1": epoch_best_f1,
                "hyperparameters": {
                    "backbone_lr": BACKBONE_LR,
                    "head_lr": HEAD_LR,
                    "weight_decay": WEIGHT_DECAY,
                    "label_smoothing": LABEL_SMOOTHING,
                    "ema_decay": EMA_DECAY,
                    "crop_scale": CROP_SCALE,
                    "batch_size": BATCH_SIZE,
                }
            }, EXP_DIR / "best_model.pth")
        else:
            patience_counter += 1
            status_tag = f"patience {patience_counter}/{PATIENCE}"

        epoch_elapsed = (time.time() - epoch_start) / 60.0

        print(
            f"{epoch:<6} "
            f"{epoch_train_loss:<11.4f} "
            f"{val_online['accuracy']*100:<14.2f}% "
            f"{val_online['macro_f1']*100:<13.2f}% "
            f"{val_ema['accuracy']*100:<12.2f}% "
            f"{val_ema['macro_f1']*100:<11.2f}% "
            f"{curr_head_lr:<10.2e} "
            f"{status_tag} ({epoch_elapsed:.1f}m)",
            flush=True
        )

        history.append({
            "epoch": epoch,
            "train_loss": round(epoch_train_loss, 4),
            "online_val_acc": val_online["accuracy"],
            "online_val_macro_f1": val_online["macro_f1"],
            "ema_val_acc": val_ema["accuracy"],
            "ema_val_macro_f1": val_ema["macro_f1"],
            "head_lr": curr_head_lr,
            "is_best": is_new_best,
            "best_type": epoch_best_type if is_new_best else None,
            "epoch_minutes": round(epoch_elapsed, 2),
        })

        # Save latest checkpoint after each epoch
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "ema_state_dict": ema.ema_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "history": history,
        }, EXP_DIR / "latest_checkpoint.pth")

        # Save history log after each epoch
        with open(REPORT_DIR / "exp1_ema_history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        if patience_counter >= PATIENCE:
            print(f"\n[EARLY STOPPING TRIGGERED] Validation Macro F1 has not improved for {PATIENCE} epochs.")
            break

    total_training_minutes = (time.time() - start_time) / 60.0
    print("\n" + "=" * 76)
    print("EXPERIMENT 1 TRAINING COMPLETE")
    print(f"Total Time:               {total_training_minutes:.2f} minutes")
    print(f"Best Epoch:               {best_epoch} ({best_model_type} model)")
    print(f"Best Validation Accuracy: {best_val_acc * 100:.2f}%")
    print(f"Best Validation Macro F1: {best_val_macro_f1 * 100:.2f}%")
    print("-" * 76)
    print("STAGE 9 vs EXPERIMENT 1 VALIDATION COMPARISON:")
    print(f"  - Stage 9 Val Accuracy:    {STAGE9_VAL_ACCURACY * 100:.2f}%")
    print(f"  - Exp 1 Val Accuracy:      {best_val_acc * 100:.2f}% (delta = {(best_val_acc - STAGE9_VAL_ACCURACY)*100:+.2f}%)")
    print(f"  - Stage 9 Val Macro F1:    {STAGE9_VAL_MACRO_F1 * 100:.2f}%")
    print(f"  - Exp 1 Val Macro F1:      {best_val_macro_f1 * 100:.2f}% (delta = {(best_val_macro_f1 - STAGE9_VAL_MACRO_F1)*100:+.2f}%)")
    print("=" * 76)

    # Save summary results
    summary = {
        "experiment": "exp1_ema",
        "description": "EMA Fine-Tuning from Stage 9 Checkpoint",
        "starting_checkpoint": str(START_CKPT_PATH),
        "saved_best_checkpoint": str(EXP_DIR / "best_model.pth"),
        "best_epoch": best_epoch,
        "best_model_type": best_model_type,
        "total_training_minutes": round(total_training_minutes, 2),
        "validation_metrics": {
            "best_val_accuracy": best_val_acc,
            "best_val_macro_f1": best_val_macro_f1,
            "stage9_val_accuracy": STAGE9_VAL_ACCURACY,
            "stage9_val_macro_f1": STAGE9_VAL_MACRO_F1,
            "accuracy_delta": round(best_val_acc - STAGE9_VAL_ACCURACY, 6),
            "macro_f1_delta": round(best_val_macro_f1 - STAGE9_VAL_MACRO_F1, 6),
        },
        "hyperparameters": {
            "backbone_lr": BACKBONE_LR,
            "head_lr": HEAD_LR,
            "weight_decay": WEIGHT_DECAY,
            "label_smoothing": LABEL_SMOOTHING,
            "ema_decay": EMA_DECAY,
            "crop_scale": CROP_SCALE,
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
        }
    }

    with open(REPORT_DIR / "exp1_ema_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Experiment summary saved to: {REPORT_DIR / 'exp1_ema_results.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true", help="Verify configuration without launching training")
    args = parser.parse_args()

    if args.verify_only:
        verify_configuration()
    else:
        train_exp1_ema()
