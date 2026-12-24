"""
Figure 10: MH-Weed16 Dataset Integrity & Cross-Split Leakage Audit (IEEE Double-Column)
Filename: fig10_dataset_integrity_audit.png (.pdf, .svg)

Programmatically scans SHA-256 hashes and raw '*Copy*' filenames across
data/processed/weed/ and data/raw/weed/Individual Weed_Species/, and verifies
totals against reports/stage9_optimization/data_audit_results.json.
"""

import os
import json
import hashlib
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
from ieee_style import apply_ieee_style, save_ieee_figure, PALETTE, PROJECT_ROOT, IEEE_DOUBLE_COL_W


def sha256_file(path: os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    apply_ieee_style()
    with open(PROJECT_ROOT / "reports/stage9_optimization/data_audit_results.json", "r", encoding="utf-8") as f:
        audit_json = json.load(f)["weed"]

    # Compute exact SHA-256 cross-split pair counts directly from processed dataset
    weed_proc = PROJECT_ROOT / "data/processed/weed"
    hash_map = defaultdict(list)
    for split in ("train", "val", "test"):
        sp_dir = weed_proc / split
        for cls in os.listdir(sp_dir):
            cdir = sp_dir / cls
            if not cdir.is_dir():
                continue
            for fn in os.listdir(cdir):
                fp = cdir / fn
                if fp.is_file():
                    hash_map[sha256_file(fp)].append((split, cls, str(fp)))

    pair_counts = defaultdict(int)
    cross_total = 0
    for h, items in hash_map.items():
        splits = tuple(sorted(set(it[0] for it in items)))
        if len(splits) > 1:
            cross_total += 1
            for i in range(len(splits)):
                for j in range(i + 1, len(splits)):
                    pair_counts[(splits[i], splits[j])] += 1

    # Verify against reported data_audit_results.json
    assert cross_total == int(audit_json["exact_cross_split_leakage_count"]) == 126
    near_matches = int(audit_json["near_cross_split_matches_count"])  # 59 dHash Train-Test matches

    # Scan raw filenames containing 'copy'
    raw_dir = PROJECT_ROOT / "data/raw/weed/Individual Weed_Species"
    copy_by_cls = {}
    for cls in sorted(os.listdir(raw_dir)):
        cdir = raw_dir / cls
        if cdir.is_dir():
            cnt = sum(1 for fn in os.listdir(cdir) if "copy" in fn.lower())
            if cnt > 0:
                copy_by_cls[cls] = cnt
    copy_items = sorted(copy_by_cls.items(), key=lambda kv: kv[1], reverse=True)
    total_copies = sum(v for _, v in copy_items)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(IEEE_DOUBLE_COL_W, 3.25), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Exact Cross-Split vs Near-Duplicate Breakdown
    cats = [
        "SHA-256\nTrain-Test\n(2.02% Test)",
        "SHA-256\nTrain-Val\n(1.99% Val)",
        "SHA-256\nVal-Test",
        "Total Exact\nCross-Split\n(Union)",
        "dHash\nNear-Dup\nTrain-Test",
    ]
    vals = [
        pair_counts[("test", "train")],
        pair_counts[("train", "val")],
        pair_counts[("test", "val")],
        cross_total,
        near_matches,
    ]
    cols = [PALETTE["crimson"], PALETTE["crimson"], PALETTE["crimson"], PALETTE["navy"], PALETTE["amber"]]
    bars1 = ax1.bar(range(len(cats)), vals, color=cols, edgecolor="#1E293B", linewidth=0.6, width=0.58, zorder=3)
    bars1[4].set_hatch("//")
    bars1[3].set_hatch("..")

    for b, v in zip(bars1, vals):
        ax1.text(b.get_x() + b.get_width() / 2.0, v + 2.5, str(v), ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0F172A")

    ax1.set_xticks(range(len(cats)))
    ax1.set_xticklabels(cats, fontsize=6.4)
    ax1.set_ylabel("Number of Duplicate Image Groups", fontsize=8.2)
    ax1.set_title("(a) Cross-Split Exact vs. Near-Duplicate Overlap", fontsize=8.8)
    ax1.set_ylim(0, max(vals) * 1.2)

    # Panel B: Raw '* - Copy*' File Origin Causing File-Level Split Leakage
    c_names = [k for k, _ in copy_items]
    c_counts = [v for _, v in copy_items]
    y2 = np.arange(len(c_names))
    bars2 = ax2.barh(y2, c_counts, color=PALETTE["slate"], edgecolor="#1E293B", linewidth=0.55, height=0.62, zorder=3)
    for b, v in zip(bars2, c_counts):
        ax2.text(b.get_width() + 3.0, b.get_y() + b.get_height() / 2.0, str(v), va="center", ha="left", fontsize=7.0, fontweight="bold", color="#0F172A")

    ax2.set_yticks(y2)
    ax2.set_yticklabels(c_names, fontsize=6.6)
    ax2.invert_yaxis()
    ax2.set_xlabel(f"Raw '*Copy*' Files (Total = {total_copies})", fontsize=8.0)
    ax2.set_title("(b) Source '* - Copy' Files in Raw Dataset", fontsize=8.8)
    ax2.set_xlim(0, max(c_counts) * 1.18)
    ax2.xaxis.grid(True, zorder=0)
    ax2.yaxis.grid(False)

    fig.text(
        0.5, -0.02,
        "Integrity Disclosure: split_weed_dataset.py performed random file-level splitting without prior hashing; therefore the original 2,878-image test split is NOT strictly leakage-free.",
        ha="center", va="top", fontsize=6.4, style="italic", color=PALETTE["crimson"]
    )

    fig.tight_layout(pad=0.6)
    save_ieee_figure(fig, "fig10_dataset_integrity_audit")


if __name__ == "__main__":
    main()
