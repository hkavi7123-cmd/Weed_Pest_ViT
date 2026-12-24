#!/usr/bin/env python3
"""
Stage 9: Advanced Accuracy Optimization - Weed Classification (DeiT-Tiny ViT).
Target: Pushing Weed Classification toward 95% held-out test accuracy.

Techniques applied:
  1. Realistic agricultural domain augmentations (RandomResizedCrop, Flips, Rotations, Jitter, RandomErasing).
  2. Class-weighted CrossEntropyLoss with Label Smoothing (eps=0.1) using smoothed inverse class frequencies.
  3. Differential learning rates (backbone vs. classification head).
  4. Cosine Annealing with linear warmup.
  5. Validation Macro F1 model selection (Strict isolation of held-out test set).
  6. Standalone TorchScript edge compilation and zero-leakage test evaluation.
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# Windows console encoding
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "weed"
CKPT_DIR = PROJECT_ROOT / "checkpoints" / "stage9_weed"
OPT_DIR = PROJECT_ROOT / "checkpoints" / "optimized" / "stage9_weed"
REPORT_DIR = PROJECT_ROOT / "reports" / "stage9_optimization"

CKPT_DIR.mkdir(parents=True, exist_ok=True)
OPT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Hyperparameters
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
MAX_EPOCHS = 20
WARMUP_EPOCHS = 2
PATIENCE = 6
BACKBONE_LR = 8e-5
HEAD_LR = 4e-4
MIN_LR = 1e-6
WEIGHT_DECAY = 0.05
LABEL_SMOOTHING = 0.1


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


def get_stage9_transforms() -> Tuple[transforms.Compose, transforms.Compose]:
    """Domain-specific agricultural augmentations with RandomErasing."""
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.2), value="random"),
    ])

    eval_tf = transforms.Compose([
        transforms.Resize(IMAGE_SIZE, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return train_tf, eval_tf


def compute_smoothed_class_weights(dataset: WeedDataset, num_classes: int) -> torch.Tensor:
    """Compute square-root smoothed inverse class frequencies for loss weighting."""
    counts = np.zeros(num_classes, dtype=np.float32)
    for _, label in dataset.samples:
        counts[label] += 1.0
    # Avoid zero division
    counts = np.maximum(counts, 1.0)
    # Smoothed inverse frequency: sqrt(N_total / (N_c * num_classes))
    total = counts.sum()
    weights = np.sqrt(total / (counts * num_classes))
    # Normalize weights so mean is 1.0
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module) -> Dict[str, float]:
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

    # Per-class metrics
    num_classes = model.head.out_features if hasattr(model, "head") else 16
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
    }


def train_stage9_weed():
    print("=" * 76)
    print("STAGE 9: ADVANCED ACCURACY OPTIMIZATION - WEED DeiT-Tiny ViT")
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print("=" * 76)

    with open(PROJECT_ROOT / "checkpoints" / "weed" / "class_names.json", "r", encoding="utf-8") as f:
        class_names = json.load(f)
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    num_classes = len(class_names)

    train_tf, eval_tf = get_stage9_transforms()
    train_ds = WeedDataset(DATA_DIR / "train", class_to_idx, train_tf)
    val_ds = WeedDataset(DATA_DIR / "val", class_to_idx, eval_tf)
    test_ds = WeedDataset(DATA_DIR / "test", class_to_idx, eval_tf)

    print(f"Dataset Counts: Train={len(train_ds)}, Val={len(val_ds)}, Test={len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    # Load from the previous best Weed ViT checkpoint as warm-start representation
    prev_ckpt_path = PROJECT_ROOT / "checkpoints" / "weed_vit" / "best_model.pth"
    print(f"Initializing model from warm-start checkpoint: {prev_ckpt_path.name}...")
    model = timm.create_model("deit_tiny_patch16_224", pretrained=False, num_classes=num_classes)
    prev_ckpt = torch.load(prev_ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(prev_ckpt["model_state_dict"])
    model.to(DEVICE)

    # Class-weighted loss with label smoothing
    class_weights = compute_smoothed_class_weights(train_ds, num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=LABEL_SMOOTHING)

    # Differential learning rate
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

    # Cosine scheduler with warmup
    def lr_lambda(epoch):
        if epoch < WARMUP_EPOCHS:
            return float(epoch + 1) / float(WARMUP_EPOCHS)
        else:
            progress = float(epoch - WARMUP_EPOCHS) / float(max(1, MAX_EPOCHS - WARMUP_EPOCHS))
            return max(MIN_LR / BACKBONE_LR, 0.5 * (1.0 + np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda")

    # Initial validation before Stage 9 fine-tuning
    init_val = evaluate(model, val_loader, criterion)
    print(f"Pre-Stage 9 Validation: Loss={init_val['loss']:.4f}, Acc={init_val['accuracy']*100:.2f}%, Macro F1={init_val['macro_f1']*100:.2f}%\n")

    best_val_macro_f1 = init_val["macro_f1"]
    best_epoch = 0
    patience_counter = 0
    history = []
    t_start = time.time()

    best_ckpt_path = CKPT_DIR / "best_model.pth"

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        train_loss = 0.0
        t0 = time.time()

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

            train_loss += loss.item() * images.size(0)

        scheduler.step()
        train_loss /= len(train_ds)
        ep_time = time.time() - t0

        val_metrics = evaluate(model, val_loader, criterion)
        current_f1 = val_metrics["macro_f1"]
        current_acc = val_metrics["accuracy"]

        is_best = current_f1 > best_val_macro_f1
        if is_best:
            best_val_macro_f1 = current_f1
            best_epoch = epoch
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_macro_f1": best_val_macro_f1,
                "val_accuracy": current_acc,
                "class_names": class_names,
                "class_to_idx": class_to_idx,
                "architecture": "DeiT-Tiny Patch16-224 (Stage 9)",
                "input_size": 224,
            }, best_ckpt_path)
            mark = " ★ BEST"
        else:
            patience_counter += 1
            mark = f" (patience {patience_counter}/{PATIENCE})"

        lr_curr = optimizer.param_groups[0]["lr"]
        print(f"Epoch [{epoch:02d}/{MAX_EPOCHS}] ({ep_time:.1f}s) | Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_metrics['loss']:.4f} | Val Acc: {current_acc*100:.2f}% | "
              f"Val Macro F1: {current_f1*100:.2f}% | LR: {lr_curr:.2e}{mark}")

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": val_metrics["loss"],
            "val_accuracy": current_acc,
            "val_macro_f1": current_f1,
        })

        if patience_counter >= PATIENCE:
            print(f"\n[Early Stopping] No validation Macro F1 improvement for {PATIENCE} epochs.")
            break

    total_time = (time.time() - t_start) / 60.0
    print(f"\nTraining Completed in {total_time:.2f} minutes. Best Epoch: {best_epoch} (Val Macro F1: {best_val_macro_f1*100:.2f}%)")

    # =========================================================================
    # PHASE 5: FINAL EVALUATION ON HELD-OUT TEST SET
    # =========================================================================
    print("\n" + "=" * 76)
    print("PHASE 5: FINAL EVALUATION ON HELD-OUT TEST SET (2,878 IMAGES)")
    print("=" * 76)

    # Load best checkpoint
    best_ckpt = torch.load(best_ckpt_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.eval()

    cm = np.zeros((num_classes, num_classes), dtype=int)
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for images, targets in test_loader:
            images = images.to(DEVICE, non_blocking=True)
            with torch.amp.autocast("cuda"):
                outputs = model(images)
            preds = outputs.argmax(dim=-1).cpu().numpy()
            targs = targets.numpy()
            all_preds.extend(preds)
            all_targets.extend(targs)
            for t, p in zip(targs, preds):
                cm[t, p] += 1

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    test_acc = float((all_preds == all_targets).mean())

    per_class_rows = []
    f1s = []
    precs = []
    recs = []

    for i in range(num_classes):
        tp = float(cm[i, i])
        fp = float(cm[:, i].sum() - tp)
        fn = float(cm[i, :].sum() - tp)
        supp = int(cm[i, :].sum())

        p_val = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r_val = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_val = (2 * p_val * r_val) / (p_val + r_val) if (p_val + r_val) > 0 else 0.0

        precs.append(p_val)
        recs.append(r_val)
        f1s.append(f1_val)

        per_class_rows.append({
            "class_idx": i,
            "class_name": class_names[i],
            "support": supp,
            "precision": round(p_val, 4),
            "recall": round(r_val, 4),
            "f1_score": round(f1_val, 4),
        })

    test_macro_prec = float(np.mean(precs))
    test_macro_rec = float(np.mean(recs))
    test_macro_f1 = float(np.mean(f1s))
    supp_weights = np.array([r["support"] for r in per_class_rows], dtype=float)
    supp_weights /= supp_weights.sum()
    test_weighted_f1 = float(np.sum(np.array(f1s) * supp_weights))

    print(f"\n>>> FINAL TEST METRICS (Stage 9 Weed ViT) <<<")
    print(f"  • Top-1 Accuracy:  {test_acc*100:.2f}%  (Baseline ViT: 90.51%)")
    print(f"  • Macro F1-Score:  {test_macro_f1*100:.2f}%  (Baseline ViT: 88.46%)")
    print(f"  • Macro Precision: {test_macro_prec*100:.2f}%")
    print(f"  • Macro Recall:    {test_macro_rec*100:.2f}%")
    print(f"  • Weighted F1:     {test_weighted_f1*100:.2f}%")

    # =========================================================================
    # TORCHSCRIPT EXPORT & VERIFICATION
    # =========================================================================
    print("\n--- Compiling Stage 9 Weed ViT to TorchScript ---")
    model.eval().to("cpu")
    dummy = torch.randn(1, 3, 224, 224)
    traced_model = torch.jit.trace(model, dummy)
    traced_path = OPT_DIR / "weed_vit_s9_traced.pt"
    traced_model.save(traced_path)
    ts_size_mb = os.path.getsize(traced_path) / (1024**2)
    print(f"  - TorchScript model saved: {traced_path} ({ts_size_mb:.2f} MB)")

    # Test numerical parity
    with torch.no_grad():
        out_py = model(dummy)
        out_ts = traced_model(dummy)
        mae = float(torch.mean(torch.abs(out_py - out_ts)))
    print(f"  - PyTorch vs. TorchScript numerical MAE: {mae:.8f}")

    # Save summary report
    results = {
        "task": "Weed Classification",
        "stage": 9,
        "model_architecture": "DeiT-Tiny Patch16-224 (Stage 9 Optimized)",
        "input_resolution": "224x224",
        "batch_size": BATCH_SIZE,
        "epochs_trained": len(history),
        "best_epoch": best_epoch,
        "total_training_minutes": round(total_time, 2),
        "best_val_macro_f1": round(best_val_macro_f1, 6),
        "test_results": {
            "test_accuracy": round(test_acc, 6),
            "macro_precision": round(test_macro_prec, 6),
            "macro_recall": round(test_macro_rec, 6),
            "macro_f1": round(test_macro_f1, 6),
            "weighted_f1": round(test_weighted_f1, 6),
            "baseline_vit_accuracy": 0.905142,
            "baseline_vit_macro_f1": 0.884620,
            "accuracy_delta": round(test_acc - 0.905142, 6),
            "macro_f1_delta": round(test_macro_f1 - 0.884620, 6),
        },
        "torchscript": {
            "path": str(traced_path),
            "size_mb": round(ts_size_mb, 2),
            "parity_mae": mae,
        },
        "history": history,
    }

    with open(REPORT_DIR / "weed_stage9_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    df_per_class = pd.DataFrame(per_class_rows)
    df_per_class.to_csv(REPORT_DIR / "weed_stage9_classification_report.csv", index=False)
    print(f"[Results Saved] {REPORT_DIR / 'weed_stage9_results.json'}")


if __name__ == "__main__":
    train_stage9_weed()
