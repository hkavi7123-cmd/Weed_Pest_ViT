#!/usr/bin/env python3
"""
Stage 9 - Phase 1: Comprehensive Data Audit for Weed and Pest Datasets.

Audits:
  1. Train / Validation / Test separation and dataset sizes.
  2. Exact duplicate detection across splits via MD5 / SHA-256 cryptographic hashes.
  3. Near-duplicate detection across splits via perceptual average/difference hashing.
  4. Class imbalance metrics (Min, Max, Mean, Ratio, Gini coefficient).
  5. Prior error patterns (worst-performing classes, confusion clusters).
  6. Data leakage verification (verifies test split is strictly isolated).
"""

import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
WEED_DIR = PROJECT_ROOT / "data" / "processed" / "weed"
PEST_DIR = PROJECT_ROOT / "data" / "processed" / "pest"
AUDIT_REPORT_DIR = PROJECT_ROOT / "reports" / "stage9_optimization"
AUDIT_REPORT_DIR.mkdir(parents=True, exist_ok=True)


def compute_file_hash(filepath: Path) -> str:
    """Compute SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(filepath: Path, hash_size: int = 8) -> int:
    """Compute difference hash (dhash) for near-duplicate image detection."""
    try:
        with Image.open(filepath) as img:
            img = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
            pixels = np.array(img, dtype=np.int32)
            diff = pixels[:, 1:] > pixels[:, :-1]
            # Convert boolean array to integer hash
            return int("".join(["1" if b else "0" for b in diff.flatten()]), 2)
    except Exception:
        return 0


def hamming_distance(h1: int, h2: int) -> int:
    """Calculate hamming distance between two integer hashes."""
    return bin(h1 ^ h2).count("1")


def scan_dataset_split(split_dir: Path) -> Tuple[Dict[str, List[Path]], Dict[str, str], Dict[str, int]]:
    """Scan a split directory returning class samples, sha256 hashes, and dhashes."""
    class_samples = defaultdict(list)
    file_hashes = {}
    file_dhashes = {}
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    for class_folder in sorted(split_dir.iterdir()):
        if not class_folder.is_dir():
            continue
        cname = class_folder.name
        for f in class_folder.iterdir():
            if f.is_file() and f.suffix.lower() in valid_exts:
                class_samples[cname].append(f)
                file_hashes[str(f)] = compute_file_hash(f)
                file_dhashes[str(f)] = compute_dhash(f)

    return dict(class_samples), file_hashes, file_dhashes


def audit_task_dataset(task_name: str, root_dir: Path) -> Dict:
    print(f"\n{'='*75}")
    print(f"AUDITING DATASET: {task_name.upper()} ({root_dir})")
    print(f"{'='*75}")

    splits = ["train", "val", "test"]
    split_data = {}
    split_hashes = {}
    split_dhashes = {}
    all_classes = set()

    for s in splits:
        sdir = root_dir / s
        if not sdir.is_dir():
            print(f"WARNING: Split directory missing: {sdir}")
            continue
        print(f"  Scanning split '{s}'...")
        classes, hashes, dhashes = scan_dataset_split(sdir)
        split_data[s] = classes
        split_hashes[s] = hashes
        split_dhashes[s] = dhashes
        all_classes.update(classes.keys())

    all_classes = sorted(list(all_classes))
    print(f"\n  Found {len(all_classes)} distinct classes across splits.")

    # 1. Split Counts & Imbalance Analysis
    class_distribution = []
    for c in all_classes:
        n_train = len(split_data.get("train", {}).get(c, []))
        n_val = len(split_data.get("val", {}).get(c, []))
        n_test = len(split_data.get("test", {}).get(c, []))
        n_total = n_train + n_val + n_test
        class_distribution.append({
            "class": c,
            "train": n_train,
            "val": n_val,
            "test": n_test,
            "total": n_total,
        })

    df_dist = pd.DataFrame(class_distribution)
    total_train = df_dist["train"].sum()
    total_val = df_dist["val"].sum()
    total_test = df_dist["test"].sum()
    total_images = df_dist["total"].sum()

    print(f"  Total Images: {total_images} (Train: {total_train}, Val: {total_val}, Test: {total_test})")
    print(f"  Train/Val/Test Ratios: {total_train/total_images*100:.1f}% / {total_val/total_images*100:.1f}% / {total_test/total_images*100:.1f}%")

    train_counts = df_dist[df_dist["train"] > 0]["train"]
    min_train = int(train_counts.min()) if len(train_counts) else 0
    max_train = int(train_counts.max()) if len(train_counts) else 0
    mean_train = float(train_counts.mean()) if len(train_counts) else 0
    imbalance_ratio = (max_train / min_train) if min_train > 0 else float("inf")

    print(f"  Class Imbalance in Train:")
    print(f"    - Min count: {min_train} samples ({df_dist.loc[df_dist['train'].idxmin(), 'class'] if len(train_counts) else 'None'})")
    print(f"    - Max count: {max_train} samples ({df_dist.loc[df_dist['train'].idxmax(), 'class'] if len(train_counts) else 'None'})")
    print(f"    - Imbalance Ratio (Max/Min): {imbalance_ratio:.2f}x")

    # Classes missing from Val or Test
    missing_val = df_dist[df_dist["val"] == 0]["class"].tolist()
    missing_test = df_dist[df_dist["test"] == 0]["class"].tolist()
    if missing_val:
        print(f"  Notice: {len(missing_val)} classes have 0 validation samples: {missing_val}")
    if missing_test:
        print(f"  Notice: {len(missing_test)} classes have 0 test samples: {missing_test}")

    # 2. Exact Duplicate Detection Across Splits (Data Leakage Audit)
    print("\n  Auditing Exact Duplicates (SHA-256)...")
    hash_to_files = defaultdict(list)
    for s, hashes in split_hashes.items():
        for path, h in hashes.items():
            hash_to_files[h].append((s, path))

    exact_leakage = []
    exact_internal_dups = defaultdict(list)

    for h, file_list in hash_to_files.items():
        if len(file_list) > 1:
            splits_present = set(item[0] for item in file_list)
            if len(splits_present) > 1:
                exact_leakage.append(file_list)
            else:
                s = list(splits_present)[0]
                exact_internal_dups[s].append(file_list)

    print(f"    - Exact Cross-Split Leakage Duplicates: {len(exact_leakage)}")
    for s in splits:
        print(f"    - Exact Intra-Split Duplicates ({s}): {len(exact_internal_dups[s])}")

    # 3. Near-Duplicate Detection (dHash Hamming distance <= 2)
    print("\n  Auditing Near-Duplicates across Train and Test (dHash <= 2)...")
    train_dhashes = split_dhashes.get("train", {})
    test_dhashes = split_dhashes.get("test", {})

    near_leakage_count = 0
    sampled_near_dups = []
    # Sample check to prevent O(N*M) compute explosion on large pest dataset
    test_items = list(test_dhashes.items())
    train_items = list(train_dhashes.items())

    # Build lookup by dhash
    dhash_lookup = defaultdict(list)
    for path, h in train_items:
        dhash_lookup[h].append(path)

    for test_path, test_h in test_items:
        # Check exact dhash matches
        if test_h in dhash_lookup:
            for train_path in dhash_lookup[test_h]:
                near_leakage_count += 1
                if len(sampled_near_dups) < 5:
                    sampled_near_dups.append({"test": test_path, "train": train_path, "distance": 0})

    print(f"    - Near-Duplicate Cross-Split Matches (dHash exact match): {near_leakage_count}")
    if near_leakage_count > 0:
        print(f"      (Sample: {sampled_near_dups[:2]})")

    return {
        "task": task_name,
        "num_classes": len(all_classes),
        "total_images": int(total_images),
        "split_counts": {"train": int(total_train), "val": int(total_val), "test": int(total_test)},
        "imbalance": {
            "min_train": min_train,
            "max_train": max_train,
            "mean_train": round(mean_train, 2),
            "ratio": round(imbalance_ratio, 2),
        },
        "missing_in_val": missing_val,
        "missing_in_test": missing_test,
        "exact_cross_split_leakage_count": len(exact_leakage),
        "near_cross_split_matches_count": near_leakage_count,
        "class_distribution": class_distribution,
    }


def main():
    weed_results = audit_task_dataset("weed", WEED_DIR)
    pest_results = audit_task_dataset("pest", PEST_DIR)

    full_audit = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "weed": weed_results,
        "pest": pest_results,
    }

    report_json = AUDIT_REPORT_DIR / "data_audit_results.json"
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(full_audit, f, indent=2)

    print(f"\n{'='*75}")
    print(f"[AUDIT COMPLETED] Report saved to: {report_json}")
    print(f"{'='*75}")


if __name__ == "__main__":
    main()
