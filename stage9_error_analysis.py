#!/usr/bin/env python3
"""
Stage 9 - Phase 1: Deep Error Analysis and Confusion Matrix Extraction.
Computes complete per-class confusion, precision, recall, and F1 using pure NumPy.
Avoids sklearn C-extension dependencies to ensure WDAC compliance.
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
import timm

PROJECT_ROOT = Path(__file__).resolve().parent
WEED_TEST_DIR = PROJECT_ROOT / "data" / "processed" / "weed" / "test"
PEST_TEST_DIR = PROJECT_ROOT / "data" / "processed" / "pest" / "test"
REPORT_DIR = PROJECT_ROOT / "reports" / "stage9_optimization"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compute_metrics_from_cm(cm: np.ndarray, class_names: List[str]) -> Tuple[Dict, pd.DataFrame]:
    """Compute per-class precision, recall, f1, and macro averages using pure NumPy."""
    num_classes = len(class_names)
    total_samples = int(cm.sum())
    correct_samples = int(np.trace(cm))
    accuracy = correct_samples / total_samples if total_samples > 0 else 0.0

    rows = []
    recalls = []
    precisions = []
    f1s = []

    for i in range(num_classes):
        tp = float(cm[i, i])
        fn = float(cm[i, :].sum() - tp)
        fp = float(cm[:, i].sum() - tp)
        support = int(cm[i, :].sum())

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)

        rows.append({
            "class_idx": i,
            "class_name": class_names[i],
            "support": support,
            "tp": int(tp),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
        })

    macro_prec = float(np.mean(precisions))
    macro_rec = float(np.mean(recalls))
    macro_f1 = float(np.mean(f1s))

    # Weighted F1
    weights = np.array([r["support"] for r in rows], dtype=float)
    weights /= weights.sum()
    weighted_f1 = float(np.sum(np.array(f1s) * weights))

    summary = {
        "accuracy": round(accuracy, 6),
        "macro_precision": round(macro_prec, 6),
        "macro_recall": round(macro_rec, 6),
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
        "total_samples": total_samples,
        "correct_samples": correct_samples,
    }
    df = pd.DataFrame(rows)
    return summary, df


def evaluate_weed_model() -> Tuple[Dict, pd.DataFrame, np.ndarray, List[str]]:
    print("\n--- Evaluating Baseline Weed ViT on Test Split (2,878 images) ---")
    with open(PROJECT_ROOT / "checkpoints" / "weed" / "class_names.json", "r", encoding="utf-8") as f:
        class_names = json.load(f)
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    num_classes = len(class_names)

    ckpt_path = PROJECT_ROOT / "checkpoints" / "weed_vit" / "best_model.pth"
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    model = timm.create_model("deit_tiny_patch16_224", pretrained=False, num_classes=num_classes)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(DEVICE).eval()

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    cm = np.zeros((num_classes, num_classes), dtype=int)
    for cname, cid in class_to_idx.items():
        cdir = WEED_TEST_DIR / cname
        if not cdir.is_dir():
            continue
        for img_path in cdir.iterdir():
            if img_path.is_file() and img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                try:
                    with Image.open(img_path) as img:
                        t = tf(img.convert("RGB")).unsqueeze(0).to(DEVICE)
                        with torch.no_grad():
                            pred = int(model(t).argmax(dim=-1).item())
                        cm[cid, pred] += 1
                except Exception:
                    pass

    summary, df = compute_metrics_from_cm(cm, class_names)
    print(f"  Weed ViT Accuracy: {summary['accuracy']*100:.2f}% | Macro F1: {summary['macro_f1']*100:.2f}%")
    return summary, df, cm, class_names


def evaluate_pest_model() -> Tuple[Dict, pd.DataFrame, np.ndarray, List[str]]:
    print("\n--- Evaluating Baseline Pest ViT on Test Split (4,392 images) ---")
    baseline_pest_ckpt = torch.load(PROJECT_ROOT / "checkpoints" / "pest" / "best_model.pth", map_location="cpu", weights_only=False)
    class_names = baseline_pest_ckpt["class_names"]
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    num_classes = len(class_names)

    ckpt_path = PROJECT_ROOT / "checkpoints" / "pest_vit" / "best_model.pth"
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    model = timm.create_model("deit_tiny_patch16_224", pretrained=False, num_classes=num_classes)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(DEVICE).eval()

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    cm = np.zeros((num_classes, num_classes), dtype=int)
    for cname, cid in class_to_idx.items():
        cdir = PEST_TEST_DIR / cname
        if not cdir.is_dir():
            continue
        for img_path in cdir.iterdir():
            if img_path.is_file() and img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                try:
                    with Image.open(img_path) as img:
                        t = tf(img.convert("RGB")).unsqueeze(0).to(DEVICE)
                        with torch.no_grad():
                            pred = int(model(t).argmax(dim=-1).item())
                        cm[cid, pred] += 1
                except Exception:
                    pass

    summary, df = compute_metrics_from_cm(cm, class_names)
    print(f"  Pest ViT Accuracy: {summary['accuracy']*100:.2f}% | Macro F1: {summary['macro_f1']*100:.2f}%")
    return summary, df, cm, class_names


def find_top_confusion_pairs(cm: np.ndarray, class_names: List[str], top_k: int = 10) -> List[Dict]:
    pairs = []
    n = len(class_names)
    for i in range(n):
        for j in range(n):
            if i != j and cm[i, j] > 0:
                pairs.append({
                    "true_class": class_names[i],
                    "predicted_class": class_names[j],
                    "count": int(cm[i, j]),
                    "rate": round(float(cm[i, j] / cm[i, :].sum()) * 100, 2) if cm[i, :].sum() > 0 else 0,
                })
    pairs.sort(key=lambda x: x["count"], reverse=True)
    return pairs[:top_k]


def main():
    weed_summary, weed_df, weed_cm, weed_classes = evaluate_weed_model()
    pest_summary, pest_df, pest_cm, pest_classes = evaluate_pest_model()

    weed_confusions = find_top_confusion_pairs(weed_cm, weed_classes, top_k=10)
    pest_confusions = find_top_confusion_pairs(pest_cm, pest_classes, top_k=15)

    print("\n--- WEED TOP 5 CONFUSION PAIRS ---")
    for p in weed_confusions[:5]:
        print(f"  True: {p['true_class']:40s} -> Pred: {p['predicted_class']:40s} | {p['count']} errors ({p['rate']}%)")

    print("\n--- PEST TOP 5 CONFUSION PAIRS ---")
    for p in pest_confusions[:5]:
        print(f"  True: {p['true_class']:15s} -> Pred: {p['predicted_class']:15s} | {p['count']} errors ({p['rate']}%)")

    # Save reports
    report_data = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "weed": {
            "summary": weed_summary,
            "top_confusions": weed_confusions,
            "per_class": weed_df.to_dict(orient="records"),
        },
        "pest": {
            "summary": pest_summary,
            "top_confusions": pest_confusions,
            "per_class": pest_df.to_dict(orient="records"),
        },
    }

    with open(REPORT_DIR / "phase1_error_analysis.json", "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)

    weed_df.to_csv(REPORT_DIR / "weed_vit_current_per_class.csv", index=False)
    pest_df.to_csv(REPORT_DIR / "pest_vit_current_per_class.csv", index=False)

    print(f"\n[Artifacts Saved in {REPORT_DIR}]")


if __name__ == "__main__":
    main()
