#!/usr/bin/env python3
"""
================================================================================
Stage 9: Baseline Pest ViT Validation Evaluation & Confusion Analysis
================================================================================
Evaluates existing checkpoints/pest_vit/best_model.pth on the VALIDATION split
(data/processed/pest/val, 2,606 images across 83 classes).
STRICT RULE: Held-out test set is NEVER accessed.
================================================================================
"""

import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CKPT_PATH = PROJECT_ROOT / "checkpoints" / "pest_vit" / "best_model.pth"
VAL_DIR = PROJECT_ROOT / "data" / "processed" / "pest" / "val"
REPORT_DIR = PROJECT_ROOT / "reports" / "pest_optimization"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PestValDataset(Dataset):
    def __init__(self, folder: Path, class_to_idx: Dict[str, int], transform: transforms.Compose):
        self.folder = folder
        self.class_to_idx = class_to_idx
        self.transform = transform
        self.samples: List[Tuple[Path, int]] = []
        valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        for cname, cid in class_to_idx.items():
            cdir = folder / cname
            if not cdir.is_dir():
                continue
            for img_path in cdir.iterdir():
                if img_path.is_file() and img_path.suffix.lower() in valid_exts:
                    self.samples.append((img_path, cid))

        if not self.samples:
            raise RuntimeError(f"No validation images found in {folder}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        p, y = self.samples[index]
        with Image.open(p) as im:
            im = im.convert("RGB")
            tensor = self.transform(im)
        return tensor, y


def analyze_baseline_pest_vit():
    print("=" * 80)
    print("ANALYZING BASELINE PEST ViT ON VALIDATION SPLIT")
    print(f"Device:     {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"Checkpoint: {CKPT_PATH.resolve()}")
    print(f"Val Dir:    {VAL_DIR.resolve()}")
    print("=" * 80)

    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    class_names = ckpt["class_names"]
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    num_classes = len(class_names)
    arch = ckpt.get("architecture", "deit_tiny_patch16_224")

    print(f"Architecture: {arch} | Total Classes: {num_classes}")

    val_tf = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    val_ds = PestValDataset(VAL_DIR, class_to_idx, val_tf)
    print(f"Total Validation Images Loaded: {len(val_ds)}")

    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)

    model = timm.create_model("deit_tiny_patch16_224", pretrained=False, num_classes=num_classes)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    all_preds = []
    all_targets = []

    print("\nRunning forward pass on validation images...")
    with torch.no_grad():
        for images, targets in val_loader:
            images = images.to(DEVICE, non_blocking=True)
            with torch.amp.autocast("cuda"):
                outputs = model(images)
            preds = outputs.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(targets.numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    correct_count = int((all_preds == all_targets).sum())
    total_val_samples = len(all_targets)
    accuracy = correct_count / total_val_samples

    conf_matrix = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(all_targets, all_preds):
        conf_matrix[t, p] += 1

    per_class = []
    precisions = []
    recalls = []
    f1s = []
    supports = []

    for c in range(num_classes):
        tp = int(conf_matrix[c, c])
        fp = int(conf_matrix[:, c].sum() - tp)
        fn = int(conf_matrix[c, :].sum() - tp)
        support = int(conf_matrix[c, :].sum())

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        supports.append(support)

        per_class.append({
            "class_idx": c,
            "class_name": class_names[c],
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
        })

    macro_prec = float(np.mean(precisions))
    macro_rec = float(np.mean(recalls))
    macro_f1 = float(np.mean(f1s))

    weights = np.array(supports) / float(total_val_samples)
    weighted_f1 = float(np.sum(np.array(f1s) * weights))

    print("\n" + "=" * 80)
    print("BASELINE PEST ViT VALIDATION METRICS:")
    print("=" * 80)
    print(f"Top-1 Accuracy:       {accuracy * 100:.2f}% ({correct_count} / {total_val_samples} correct, {total_val_samples - correct_count} errors)")
    print(f"Macro Precision:      {macro_prec * 100:.2f}%")
    print(f"Macro Recall:         {macro_rec * 100:.2f}%")
    print(f"Macro F1-Score:       {macro_f1 * 100:.2f}%")
    print(f"Weighted F1-Score:    {weighted_f1 * 100:.2f}%")

    # Sort classes by F1 score to identify weak classes
    classes_with_support = [r for r in per_class if r["support"] > 0]
    classes_with_support.sort(key=lambda x: x["f1_score"])

    zero_recall_classes = [r["class_name"] for r in per_class if r["support"] > 0 and r["recall"] == 0.0]
    sub_50_classes = [r for r in classes_with_support if r["f1_score"] < 0.50]

    print(f"\nZero-Recall Classes in Validation ({len(zero_recall_classes)}): {zero_recall_classes}")
    print(f"Sub-50% F1 Classes in Validation ({len(sub_50_classes)} / {len(classes_with_support)}):")
    for r in sub_50_classes[:15]:
        print(f"  - {r['class_name']:12s} | Supp={r['support']:3d} | Prec={r['precision']*100:5.1f}% | Rec={r['recall']*100:5.1f}% | F1={r['f1_score']*100:5.1f}%")

    # Top confusing class pairs
    conf_pairs = []
    for i in range(num_classes):
        for j in range(num_classes):
            if i != j and conf_matrix[i, j] > 0:
                conf_pairs.append({
                    "true_idx": i,
                    "pred_idx": j,
                    "true_class": class_names[i],
                    "pred_class": class_names[j],
                    "count": int(conf_matrix[i, j]),
                })
    conf_pairs.sort(key=lambda x: x["count"], reverse=True)

    print("\nTOP 15 CONFUSION PAIRS ON VALIDATION SET:")
    for pair in conf_pairs[:15]:
        print(f"  - True: {pair['true_class']:12s} -> Pred: {pair['pred_class']:12s} ({pair['count']} errors)")

    # Save validation artifacts
    results = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoint": str(CKPT_PATH),
        "architecture": arch,
        "num_classes": num_classes,
        "total_val_samples": total_val_samples,
        "correct_samples": correct_count,
        "error_samples": total_val_samples - correct_count,
        "accuracy": round(accuracy, 6),
        "macro_precision": round(macro_prec, 6),
        "macro_recall": round(macro_rec, 6),
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
        "zero_recall_classes_count": len(zero_recall_classes),
        "zero_recall_classes": zero_recall_classes,
        "sub_50_classes_count": len(sub_50_classes),
    }

    with open(REPORT_DIR / "baseline_pest_vit_val_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    with open(REPORT_DIR / "baseline_pest_vit_val_confusion_matrix.json", "w", encoding="utf-8") as f:
        json.dump({"class_names": class_names, "matrix": conf_matrix.tolist(), "top_confusions": conf_pairs[:30]}, f, indent=2)

    # Save CSV
    csv_path = REPORT_DIR / "baseline_pest_vit_val_per_class.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class_idx", "class_name", "support", "tp", "fp", "fn", "precision", "recall", "f1_score"])
        for r in per_class:
            writer.writerow([r["class_idx"], r["class_name"], r["support"], r["tp"], r["fp"], r["fn"], r["precision"], r["recall"], r["f1_score"]])

    print(f"\nAll Baseline Validation Artifacts Saved to: {REPORT_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    analyze_baseline_pest_vit()
