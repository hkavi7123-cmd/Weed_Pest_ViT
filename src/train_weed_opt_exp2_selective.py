#!/usr/bin/env python3
"""
================================================================================
Experiment 2: Selective Class-Aware Confusion Weighting & Mild MixUp
Target: Pushing Weed Vision Transformer toward 95%+ Genuine Accuracy
================================================================================
Starting Checkpoint: checkpoints/weed_optimization/exp1_ema/best_model.pth
Target Directory:    checkpoints/weed_optimization/exp2_selective/
Reports Directory:   reports/weed_optimization/exp2_selective/

Innovations applied:
  1. Selective Confusion-Focus Loss Weights targeting the top 3 error clusters:
     - Cluster A: 2.Lamber_Quarter_plant (1.40x) & 0.Kena (1.20x)
     - Cluster B: 9.Digitaria_SP (1.30x), 1..Lavhala (1.20x), 13.Harali (1.25x)
     - Cluster C: 11.Graceful_Sandmart (1.35x, minority class)
  2. Mild MixUp (alpha=0.2, p=0.35) with soft-target cross-entropy
  3. Feature-preserving botanical transforms (mild erasing p=0.08, high crop scale 0.88-1.0)
  4. Continued EMA weight smoothing (decay=0.999)
  5. Refined differential LR: Backbone 1.2e-5, Head 6.0e-5, Cosine decay to 1e-7
  6. Strict validation-only model selection. Zero test set evaluation during training.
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
START_CKPT_PATH = PROJECT_ROOT / "checkpoints" / "weed_optimization" / "exp1_ema" / "best_model.pth"
EXP_DIR = PROJECT_ROOT / "checkpoints" / "weed_optimization" / "exp2_selective"
REPORT_DIR = PROJECT_ROOT / "reports" / "weed_optimization" / "exp2_selective"
CLASS_NAMES_PATH = PROJECT_ROOT / "checkpoints" / "weed" / "class_names.json"

EXP_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Hyperparameters
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
MAX_EPOCHS = 12
WARMUP_EPOCHS = 1
PATIENCE = 4
BACKBONE_LR = 1.2e-5
HEAD_LR = 6.0e-5
MIN_LR = 1.0e-7
WEIGHT_DECAY = 0.015
LABEL_SMOOTHING = 0.03
EMA_DECAY = 0.999
CROP_SCALE = (0.88, 1.0)
MIXUP_ALPHA = 0.20
MIXUP_PROB = 0.35

# Baseline References on Validation Set
STAGE9_VAL_ACCURACY = 0.942877
STAGE9_VAL_MACRO_F1 = 0.931124
EXP1_VAL_ACCURACY = 0.944619
EXP1_VAL_MACRO_F1 = 0.934199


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
            for img_path in sorted(cdir.iterdir()):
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


def get_exp2_transforms() -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Botanical feature-preserving transforms:
    - High-scale crop (0.88, 1.0) keeps high-frequency vein/margin textures
    - Milder RandomErasing (p=0.08, scale=(0.02, 0.08)) prevents erasing narrow grass blades
    """
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=CROP_SCALE, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.08, contrast=0.08, saturation=0.08, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.08, scale=(0.02, 0.08), value="random"),
    ])

    eval_tf = transforms.Compose([
        transforms.Resize(IMAGE_SIZE, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return train_tf, eval_tf


class ModelEMA:
    """Exponential Moving Average (EMA) of model parameters."""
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


def compute_selective_confusion_weights(dataset: WeedDataset, num_classes: int) -> torch.Tensor:
    """
    Compute base square-root smoothed inverse class weights, then apply targeted
    multipliers to the known confusion clusters identified on validation data.
    """
    counts = np.zeros(num_classes, dtype=np.float32)
    for _, label in dataset.samples:
        counts[label] += 1.0
    counts = np.maximum(counts, 1.0)
    total = counts.sum()
    base_weights = np.sqrt(total / (counts * num_classes))

    # Targeted multipliers for known validation error clusters
    multipliers = np.ones(num_classes, dtype=np.float32)
    # Cluster A: Lamber Quarter (Class 8) & Kena (Class 0)
    multipliers[8] = 1.40  # 2.Lamber_Quarter_plant (lowest F1 on validation: 81.0%)
    multipliers[0] = 1.20  # 0.Kena (confused with Lamber Quarter)
    # Cluster B: Grasses/Sedges: Digitaria (Class 15), Harali (Class 5), Lavhala (Class 1)
    multipliers[15] = 1.30  # 9.Digitaria_SP (28 FNs on validation)
    multipliers[5] = 1.25   # 13.Harali (creeping grass)
    multipliers[1] = 1.20   # 1..Lavhala (sedge)
    # Cluster C: Minority Euphorbia (Class 3)
    multipliers[3] = 1.35   # 11.Graceful_Sandmart (smallest class)

    weighted = base_weights * multipliers
    weighted = weighted / weighted.mean()
    return torch.tensor(weighted, dtype=torch.float32)


def apply_mild_mixup(images: torch.Tensor, targets: torch.Tensor, alpha: float = 0.20) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Applies mild MixUp between batch samples using Beta(alpha, alpha)."""
    lam = float(np.random.beta(alpha, alpha))
    batch_size = images.size(0)
    index = torch.randperm(batch_size, device=images.device)
    mixed_images = lam * images + (1.0 - lam) * images[index]
    targets_a = targets
    targets_b = targets[index]
    return mixed_images, targets_a, targets_b, lam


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
    print("VERIFYING EXPERIMENT 2: SELECTIVE CONFUSION WEIGHTING & MILD MIXUP")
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

    print(f"Hyperparameters:")
    print(f"  - Batch Size:         {BATCH_SIZE}")
    print(f"  - Backbone LR:        {BACKBONE_LR}")
    print(f"  - Head LR:            {HEAD_LR}")
    print(f"  - Min LR:             {MIN_LR}")
    print(f"  - Weight Decay:       {WEIGHT_DECAY}")
    print(f"  - Label Smoothing:    {LABEL_SMOOTHING}")
    print(f"  - EMA Decay:          {EMA_DECAY}")
    print(f"  - MixUp:              alpha={MIXUP_ALPHA}, prob={MIXUP_PROB}")
    print(f"  - Crop Scale:         {CROP_SCALE}")
    print(f"  - Max Epochs:         {MAX_EPOCHS} (patience={PATIENCE})")
    print(f"  - Exp 1 Val Target:   Acc={EXP1_VAL_ACCURACY*100:.2f}%, Macro F1={EXP1_VAL_MACRO_F1*100:.2f}%")
    print("-" * 76)
    print("Configuration Verification: ALL CHECKS PASSED [OK]")
    print("=" * 76)
    return True


def train_exp2_selective():
    verify_configuration()

    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
        class_names = json.load(f)
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    num_classes = len(class_names)

    train_tf, eval_tf = get_exp2_transforms()
    train_ds = WeedDataset(DATA_DIR / "train", class_to_idx, train_tf)
    val_ds = WeedDataset(DATA_DIR / "val", class_to_idx, eval_tf)

    print(f"\nDataset Sample Counts: Train={len(train_ds)}, Val={len(val_ds)}")
    print("NOTE: Held-out test set is strictly isolated and excluded from training/selection.")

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

    print(f"\nInitializing model from Experiment 1 best checkpoint: {START_CKPT_PATH.name}...")
    model = timm.create_model("deit_tiny_patch16_224", pretrained=False, num_classes=num_classes)
    ckpt = torch.load(START_CKPT_PATH, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(DEVICE)

    # Initialize ModelEMA
    print(f"Initializing ModelEMA with decay={EMA_DECAY}...")
    ema = ModelEMA(model, decay=EMA_DECAY, device=DEVICE)

    # Selective confusion-focused class weights
    selective_weights = compute_selective_confusion_weights(train_ds, num_classes).to(DEVICE)
    print(f"Selective Class Weights computed: min={selective_weights.min():.2f}, max={selective_weights.max():.2f}")
    criterion = nn.CrossEntropyLoss(weight=selective_weights, label_smoothing=LABEL_SMOOTHING)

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
    print("\nEvaluating initial checkpoint on Validation Set before training...")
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
    start_time = time.time()

    print("=" * 96)
    print(f"{'Epoch':<6} {'TrainLoss':<11} {'OnlineValAcc':<14} {'OnlineValF1':<13} {'EMAValAcc':<12} {'EMAValF1':<11} {'LR_Head':<10} {'Status':<14}")
    print("=" * 96)

    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_start = time.time()
        model.train()
        running_train_loss = 0.0

        for images, targets in train_loader:
            images = images.to(DEVICE, non_blocking=True)
            targets = targets.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            # Apply mild MixUp with probability MIXUP_PROB
            use_mixup = (np.random.rand() < MIXUP_PROB)
            if use_mixup:
                mixed_imgs, tgts_a, tgts_b, lam = apply_mild_mixup(images, targets, alpha=MIXUP_ALPHA)
                with torch.amp.autocast("cuda"):
                    outputs = model(mixed_imgs)
                    loss = lam * criterion(outputs, tgts_a) + (1.0 - lam) * criterion(outputs, tgts_b)
            else:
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
                    "mixup_alpha": MIXUP_ALPHA,
                    "mixup_prob": MIXUP_PROB,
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
        with open(REPORT_DIR / "exp2_selective_history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        if patience_counter >= PATIENCE:
            print(f"\n[EARLY STOPPING TRIGGERED] Validation Macro F1 has not improved for {PATIENCE} epochs.")
            break

    total_training_minutes = (time.time() - start_time) / 60.0
    print("\n" + "=" * 76)
    print("EXPERIMENT 2 TRAINING COMPLETE")
    print(f"Total Time:               {total_training_minutes:.2f} minutes")
    print(f"Best Epoch:               {best_epoch} ({best_model_type} model)")
    print(f"Best Validation Accuracy: {best_val_acc * 100:.2f}%")
    print(f"Best Validation Macro F1: {best_val_macro_f1 * 100:.2f}%")
    print("-" * 76)
    print("STAGE 9 vs EXP 1 vs EXP 2 VALIDATION COMPARISON:")
    print(f"  - Stage 9 Val Accuracy:    {STAGE9_VAL_ACCURACY * 100:.2f}%")
    print(f"  - Exp 1 Val Accuracy:      {EXP1_VAL_ACCURACY * 100:.2f}%")
    print(f"  - Exp 2 Val Accuracy:      {best_val_acc * 100:.2f}% (delta vs Exp 1 = {(best_val_acc - EXP1_VAL_ACCURACY)*100:+.2f}%)")
    print(f"  - Stage 9 Val Macro F1:    {STAGE9_VAL_MACRO_F1 * 100:.2f}%")
    print(f"  - Exp 1 Val Macro F1:      {EXP1_VAL_MACRO_F1 * 100:.2f}%")
    print(f"  - Exp 2 Val Macro F1:      {best_val_macro_f1 * 100:.2f}% (delta vs Exp 1 = {(best_val_macro_f1 - EXP1_VAL_MACRO_F1)*100:+.2f}%)")
    print("=" * 76)

    # Save summary results
    summary = {
        "experiment": "exp2_selective",
        "description": "Selective Class-Aware Confusion Weighting & Mild MixUp Fine-Tuning",
        "starting_checkpoint": str(START_CKPT_PATH),
        "saved_best_checkpoint": str(EXP_DIR / "best_model.pth"),
        "best_epoch": best_epoch,
        "best_model_type": best_model_type,
        "total_training_minutes": round(total_training_minutes, 2),
        "validation_metrics": {
            "best_val_accuracy": best_val_acc,
            "best_val_macro_f1": best_val_macro_f1,
            "exp1_val_accuracy": EXP1_VAL_ACCURACY,
            "exp1_val_macro_f1": EXP1_VAL_MACRO_F1,
            "stage9_val_accuracy": STAGE9_VAL_ACCURACY,
            "stage9_val_macro_f1": STAGE9_VAL_MACRO_F1,
            "accuracy_delta_vs_exp1": round(best_val_acc - EXP1_VAL_ACCURACY, 6),
            "macro_f1_delta_vs_exp1": round(best_val_macro_f1 - EXP1_VAL_MACRO_F1, 6),
            "accuracy_delta_vs_stage9": round(best_val_acc - STAGE9_VAL_ACCURACY, 6),
            "macro_f1_delta_vs_stage9": round(best_val_macro_f1 - STAGE9_VAL_MACRO_F1, 6),
        },
        "hyperparameters": {
            "backbone_lr": BACKBONE_LR,
            "head_lr": HEAD_LR,
            "weight_decay": WEIGHT_DECAY,
            "label_smoothing": LABEL_SMOOTHING,
            "ema_decay": EMA_DECAY,
            "mixup_alpha": MIXUP_ALPHA,
            "mixup_prob": MIXUP_PROB,
            "crop_scale": CROP_SCALE,
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
        }
    }

    with open(REPORT_DIR / "exp2_selective_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Experiment summary saved to: {REPORT_DIR / 'exp2_selective_results.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true", help="Verify configuration without launching training")
    args = parser.parse_args()

    if args.verify_only:
        verify_configuration()
    else:
        train_exp2_selective()
