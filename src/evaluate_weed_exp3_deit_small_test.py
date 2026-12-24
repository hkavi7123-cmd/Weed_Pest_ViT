#!/usr/bin/env python3
"""
================================================================================
Independent Held-Out Test Evaluation: Weed ViT Experiment 3 (DeiT-Small)
================================================================================
Candidate Checkpoint: checkpoints/weed_optimization/exp3_deit_small/best_model.pth
Model Architecture:   DeiT-Small Patch16-224 (21.67M parameters, D=384, 6 heads)
Dataset:              data/processed/weed/test (2,878 held-out test images)
Output Directory:     reports/weed_optimization/exp3_deit_small/final_test/

Calculates:
  - Top-1 Accuracy
  - Macro Precision, Recall, F1
  - Weighted F1
  - Per-class Precision, Recall, F1, Support, TP, FP, FN
  - 16x16 Confusion Matrix & Visualization
  - Latency and Throughput on NVIDIA RTX 3050 GPU
  - Comparison vs Experiment 1 (Test Acc: 94.54%, Macro F1: 93.97%)
  - Comparison vs Stage 9 Baseline (Test Acc: 94.13%, Macro F1: 92.88%)
  - Clear determination of whether test accuracy exceeds 95.0%
================================================================================
"""

import copy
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
import timm
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CKPT_PATH = PROJECT_ROOT / "checkpoints" / "weed_optimization" / "exp3_deit_small" / "best_model.pth"
TEST_DIR = PROJECT_ROOT / "data" / "processed" / "weed" / "test"
CLASS_NAMES_PATH = PROJECT_ROOT / "checkpoints" / "weed" / "class_names.json"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "weed_optimization" / "exp3_deit_small" / "final_test"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Baseline References on Held-Out Test Set
STAGE9_TEST_ACCURACY = 0.941279
STAGE9_TEST_MACRO_F1 = 0.928836
STAGE9_TEST_WEIGHTED_F1 = 0.941039
STAGE9_TEST_MACRO_PRECISION = 0.925933
STAGE9_TEST_MACRO_RECALL = 0.932550

EXP1_TEST_ACCURACY = 0.945448
EXP1_TEST_MACRO_F1 = 0.939665
EXP1_TEST_WEIGHTED_F1 = 0.945328
EXP1_TEST_MACRO_PRECISION = 0.939768
EXP1_TEST_MACRO_RECALL = 0.939794

EXP2_TEST_ACCURACY = 0.942321
EXP2_TEST_MACRO_F1 = 0.935270
EXP2_TEST_WEIGHTED_F1 = 0.942138

# Validation Benchmark for Exp 3
EXP3_VAL_ACCURACY = 0.939046
EXP3_VAL_MACRO_F1 = 0.928375


class WeedTestDataset(Dataset):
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
            raise RuntimeError(f"No test images found in {folder}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[index]
        with Image.open(img_path) as im:
            im = im.convert("RGB")
            tensor = self.transform(im)
        return tensor, label


def get_test_transforms() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def evaluate_test_set():
    print("=" * 80)
    print("INDEPENDENT HELD-OUT TEST EVALUATION: WEED ViT EXPERIMENT 3 (DeiT-Small)")
    print(f"Device:               {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"Candidate Checkpoint: {CKPT_PATH.resolve()}")
    print(f"Test Set Directory:   {TEST_DIR.resolve()}")
    print("=" * 80)

    assert CKPT_PATH.is_file(), f"Candidate checkpoint missing: {CKPT_PATH}"
    assert TEST_DIR.is_dir(), f"Test directory missing: {TEST_DIR}"

    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
        class_names = json.load(f)
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    num_classes = len(class_names)

    test_tf = get_test_transforms()
    test_ds = WeedTestDataset(TEST_DIR, class_to_idx, test_tf)
    total_test_samples = len(test_ds)
    print(f"Total Held-Out Test Images: {total_test_samples} (across {num_classes} classes)")
    assert total_test_samples == 2878, f"Expected 2878 test images, got {total_test_samples}"

    test_loader = DataLoader(
        test_ds,
        batch_size=16,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    print("\nLoading model checkpoint...")
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    epoch = ckpt.get("epoch", "unknown")
    model_type = ckpt.get("model_type", "unknown")
    arch = ckpt.get("model_architecture", "deit_small_patch16_224")
    print(f"Checkpoint Metadata: Epoch {epoch}, Model Type: {model_type}, Architecture: {arch}")

    model = timm.create_model("deit_small_patch16_224", pretrained=False, num_classes=num_classes)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    print(f"\nExecuting forward pass on all {total_test_samples} held-out test images...")

    all_preds = []
    all_targets = []
    latencies = []

    # Warmup
    dummy = torch.randn(1, 3, 224, 224, device=DEVICE)
    for _ in range(10):
        with torch.no_grad():
            with torch.amp.autocast("cuda"):
                _ = model(dummy)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    t_start_total = time.time()
    with torch.no_grad():
        for images, targets in test_loader:
            images = images.to(DEVICE, non_blocking=True)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.time()
            with torch.amp.autocast("cuda"):
                outputs = model(images)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            batch_time = time.time() - t0
            latencies.append(batch_time / images.size(0))

            preds = outputs.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(targets.numpy())

    total_eval_time = time.time() - t_start_total
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    # Compute Metrics using pure NumPy
    correct_count = int((all_preds == all_targets).sum())
    error_count = total_test_samples - correct_count
    accuracy = correct_count / total_test_samples

    conf_matrix = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(all_targets, all_preds):
        conf_matrix[t, p] += 1

    per_class_metrics = []
    precisions = []
    recalls = []
    f1_scores = []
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
        f1_scores.append(f1)
        supports.append(support)

        per_class_metrics.append({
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
    macro_f1 = float(np.mean(f1_scores))

    weights = np.array(supports) / float(total_test_samples)
    weighted_f1 = float(np.sum(np.array(f1_scores) * weights))

    avg_latency_ms = float(np.mean(latencies)) * 1000.0
    fps = 1000.0 / avg_latency_ms

    acc_delta_vs_exp1 = accuracy - EXP1_TEST_ACCURACY
    macro_f1_delta_vs_exp1 = macro_f1 - EXP1_TEST_MACRO_F1
    acc_delta_vs_stage9 = accuracy - STAGE9_TEST_ACCURACY
    macro_f1_delta_vs_stage9 = macro_f1 - STAGE9_TEST_MACRO_F1

    reached_95 = accuracy >= 0.95

    print("\n" + "=" * 80)
    print("HELD-OUT TEST EVALUATION RESULTS: WEED ViT EXPERIMENT 3 (DeiT-Small)")
    print("=" * 80)
    print(f"Top-1 Accuracy:       {accuracy * 100:.2f}% ({correct_count} / {total_test_samples} correct, {error_count} errors)")
    print(f"Macro Precision:      {macro_prec * 100:.2f}%")
    print(f"Macro Recall:         {macro_rec * 100:.2f}%")
    print(f"Macro F1-Score:       {macro_f1 * 100:.2f}%")
    print(f"Weighted F1-Score:    {weighted_f1 * 100:.2f}%")
    print(f"Evaluation Latency:   {avg_latency_ms:.2f} ms/image ({fps:.1f} FPS)")
    print("-" * 80)
    print("COMPARISON: EXPERIMENT 1 vs EXPERIMENT 3 ON HELD-OUT TEST SET:")
    print(f"  - Exp 1 Test Accuracy:     {EXP1_TEST_ACCURACY * 100:.2f}%  (2,721 / 2,878)")
    print(f"  - Exp 3 Test Accuracy:     {accuracy * 100:.2f}%  ({correct_count} / {total_test_samples}, delta = {acc_delta_vs_exp1 * 100:+.2f}%)")
    print(f"  - Exp 1 Test Macro F1:     {EXP1_TEST_MACRO_F1 * 100:.2f}%")
    print(f"  - Exp 3 Test Macro F1:     {macro_f1 * 100:.2f}%  (delta = {macro_f1_delta_vs_exp1 * 100:+.2f}%)")
    print(f"  - Exp 1 Weighted F1:       {EXP1_TEST_WEIGHTED_F1 * 100:.2f}%")
    print(f"  - Exp 3 Weighted F1:       {weighted_f1 * 100:.2f}%  (delta = {(weighted_f1 - EXP1_TEST_WEIGHTED_F1) * 100:+.2f}%)")
    print("-" * 80)
    print("COMPARISON: STAGE 9 BASELINE vs EXPERIMENT 3 ON HELD-OUT TEST SET:")
    print(f"  - Stage 9 Test Accuracy:   {STAGE9_TEST_ACCURACY * 100:.2f}%  (2,709 / 2,878)")
    print(f"  - Exp 3 Test Accuracy:     {accuracy * 100:.2f}%  (delta vs Stage 9 = {acc_delta_vs_stage9 * 100:+.2f}%)")
    print(f"  - Stage 9 Test Macro F1:   {STAGE9_TEST_MACRO_F1 * 100:.2f}%")
    print(f"  - Exp 3 Test Macro F1:     {macro_f1 * 100:.2f}%  (delta vs Stage 9 = {macro_f1_delta_vs_stage9 * 100:+.2f}%)")
    print("-" * 80)
    print("VALIDATION vs HELD-OUT TEST COMPARISON (EXP 3):")
    print(f"  - Validation Accuracy:     {EXP3_VAL_ACCURACY * 100:.2f}% (2,696 / 2,871)")
    print(f"  - Validation Macro F1:     {EXP3_VAL_MACRO_F1 * 100:.2f}%")
    print(f"  - Held-Out Test Accuracy:  {accuracy * 100:.2f}% ({correct_count} / {total_test_samples})")
    print(f"  - Held-Out Test Macro F1:  {macro_f1 * 100:.2f}%")
    print(f"  - Val-to-Test Delta:       {(accuracy - EXP3_VAL_ACCURACY) * 100:+.2f}% Acc, {(macro_f1 - EXP3_VAL_MACRO_F1) * 100:+.2f}% F1")
    print("=" * 80)

    if reached_95:
        print(f">>> TARGET REACHED: Accuracy {accuracy * 100:.2f}% EXCEEDS 95.0% on held-out test set! <<<")
    else:
        diff_samples = int(np.ceil(0.95 * total_test_samples)) - correct_count
        print(f">>> HONEST ASSESSMENT: Target 95.0% was NOT reached on held-out test set. <<<")
        print(f"    Achieved: {accuracy * 100:.2f}% (Distance to 95.0%: {diff_samples} more correct samples needed out of {error_count} errors).")

    print("\nPER-CLASS HELD-OUT TEST PERFORMANCE:")
    print(f"{'Idx':<4} {'Class Name':<42} {'Supp':<6} {'Prec':<8} {'Rec':<8} {'F1':<8} {'TP':<5} {'FP':<5} {'FN':<5}")
    print("-" * 96)
    for row in per_class_metrics:
        print(
            f"{row['class_idx']:<4} "
            f"{row['class_name'][:40]:<42} "
            f"{row['support']:<6} "
            f"{row['precision']*100:<7.2f}% "
            f"{row['recall']*100:<7.2f}% "
            f"{row['f1_score']*100:<7.2f}% "
            f"{row['tp']:<5} "
            f"{row['fp']:<5} "
            f"{row['fn']:<5}"
        )

    # Top Confusion Pairs
    conf_pairs = []
    for i in range(num_classes):
        for j in range(num_classes):
            if i != j and conf_matrix[i, j] > 0:
                conf_pairs.append({
                    "true_idx": i,
                    "pred_idx": j,
                    "true_class": class_names[i],
                    "pred_class": class_names[j],
                    "count": int(conf_matrix[i, j])
                })
    conf_pairs.sort(key=lambda x: x["count"], reverse=True)

    print("\nTOP CONFUSION PAIRS ON HELD-OUT TEST SET:")
    for pair in conf_pairs[:8]:
        print(f"  - True: {pair['true_class']} -> Predicted: {pair['pred_class']} ({pair['count']} samples)")

    # Save artifacts
    # 1. Classification Report CSV
    csv_path = OUTPUT_DIR / "classification_report.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class_idx", "class_name", "support", "tp", "fp", "fn", "precision", "recall", "f1_score"])
        for row in per_class_metrics:
            writer.writerow([
                row["class_idx"], row["class_name"], row["support"], row["tp"], row["fp"], row["fn"],
                row["precision"], row["recall"], row["f1_score"]
            ])
    print(f"\nSaved Classification Report CSV: {csv_path}")

    # 2. Test Results JSON
    test_results = {
        "candidate_checkpoint": str(CKPT_PATH),
        "model_architecture": "deit_small_patch16_224",
        "parameters": 21671824,
        "dataset": "data/processed/weed/test",
        "total_test_samples": total_test_samples,
        "correct_samples": correct_count,
        "error_samples": error_count,
        "accuracy": round(accuracy, 6),
        "macro_precision": round(macro_prec, 6),
        "macro_recall": round(macro_rec, 6),
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
        "reached_95_percent": bool(reached_95),
        "latency_ms_per_image": round(avg_latency_ms, 2),
        "throughput_fps": round(fps, 2),
        "evaluation_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(OUTPUT_DIR / "test_results.json", "w", encoding="utf-8") as f:
        json.dump(test_results, f, indent=2)

    # 3. Confusion Matrix JSON
    cm_dict = {
        "class_names": class_names,
        "matrix": conf_matrix.tolist(),
        "top_confusion_pairs": conf_pairs[:20],
    }
    with open(OUTPUT_DIR / "confusion_matrix.json", "w", encoding="utf-8") as f:
        json.dump(cm_dict, f, indent=2)

    # 4. Comparison vs Exp 1 and Stage 9 JSON
    comparison = {
        "stage9_baseline": {
            "test_accuracy": STAGE9_TEST_ACCURACY,
            "macro_precision": STAGE9_TEST_MACRO_PRECISION,
            "macro_recall": STAGE9_TEST_MACRO_RECALL,
            "macro_f1": STAGE9_TEST_MACRO_F1,
            "weighted_f1": STAGE9_TEST_WEIGHTED_F1,
        },
        "experiment1_ema": {
            "test_accuracy": EXP1_TEST_ACCURACY,
            "macro_precision": EXP1_TEST_MACRO_PRECISION,
            "macro_recall": EXP1_TEST_MACRO_RECALL,
            "macro_f1": EXP1_TEST_MACRO_F1,
            "weighted_f1": EXP1_TEST_WEIGHTED_F1,
        },
        "experiment2_selective": {
            "test_accuracy": EXP2_TEST_ACCURACY,
            "macro_f1": EXP2_TEST_MACRO_F1,
            "weighted_f1": EXP2_TEST_WEIGHTED_F1,
        },
        "experiment3_deit_small": {
            "test_accuracy": round(accuracy, 6),
            "macro_precision": round(macro_prec, 6),
            "macro_recall": round(macro_rec, 6),
            "macro_f1": round(macro_f1, 6),
            "weighted_f1": round(weighted_f1, 6),
            "val_accuracy": EXP3_VAL_ACCURACY,
            "val_macro_f1": EXP3_VAL_MACRO_F1,
        },
        "deltas_vs_exp1": {
            "accuracy_delta": round(acc_delta_vs_exp1, 6),
            "macro_precision_delta": round(macro_prec - EXP1_TEST_MACRO_PRECISION, 6),
            "macro_recall_delta": round(macro_rec - EXP1_TEST_MACRO_RECALL, 6),
            "macro_f1_delta": round(macro_f1_delta_vs_exp1, 6),
            "weighted_f1_delta": round(weighted_f1 - EXP1_TEST_WEIGHTED_F1, 6),
        },
        "deltas_vs_stage9": {
            "accuracy_delta": round(acc_delta_vs_stage9, 6),
            "macro_f1_delta": round(macro_f1_delta_vs_stage9, 6),
        },
        "reached_95_percent": bool(reached_95),
    }
    with open(OUTPUT_DIR / "comparison_vs_exp1_and_stage9.json", "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)

    # 5. Confusion Matrix PNG Plot
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(conf_matrix, interpolation="nearest", cmap=plt.cm.Greens)
    ax.figure.colorbar(im, ax=ax)
    short_labels = [c.split(".")[1][:15] if "." in c else c[:15] for c in class_names]
    ax.set(
        xticks=np.arange(num_classes),
        yticks=np.arange(num_classes),
        xticklabels=short_labels,
        yticklabels=short_labels,
        title=f"Weed DeiT-Small Exp 3 Held-Out Test Confusion Matrix - Acc: {accuracy*100:.2f}%",
        ylabel="True Label",
        xlabel="Predicted Label"
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    fig.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=200, bbox_inches="tight")
    plt.close()

    print(f"Saved All Test Artifacts to: {OUTPUT_DIR.resolve()}")
    print("=" * 80)


if __name__ == "__main__":
    evaluate_test_set()
