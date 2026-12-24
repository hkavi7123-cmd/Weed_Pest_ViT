"""
Figure 2: MH-Weed16 Dataset Class Distribution & Split Summary (IEEE Double-Column)
Filename: fig2_dataset_distribution.png (.pdf, .svg)

Reads exact counts directly from WEED_VIT_DATASET_SUMMARY.csv and
cross-checks against reports/stage9_optimization/data_audit_results.json.
"""

import json
import pandas as pd
import matplotlib.pyplot as plt
from ieee_style import apply_ieee_style, save_ieee_figure, PALETTE, PROJECT_ROOT, DOC_DIR, IEEE_DOUBLE_COL_W


def main() -> None:
    apply_ieee_style()
    csv_path = DOC_DIR / "WEED_VIT_DATASET_SUMMARY.csv"
    audit_path = PROJECT_ROOT / "reports" / "stage9_optimization" / "data_audit_results.json"

    df = pd.read_csv(csv_path)
    df_cls = df[df["class_idx"] != "ALL"].copy()
    tot_row = df[df["class_idx"] == "ALL"].iloc[0]

    with open(audit_path, "r", encoding="utf-8") as f:
        audit = json.load(f)["weed"]

    # Programmatic integrity check against data_audit_results.json
    assert int(tot_row["total_count"]) == int(audit["total_images"]) == 19141
    assert int(tot_row["train_count"]) == int(audit["split_counts"]["train"]) == 13392
    assert int(tot_row["val_count"]) == int(audit["split_counts"]["val"]) == 2871
    assert int(tot_row["test_count"]) == int(audit["split_counts"]["test"]) == 2878
    assert len(df_cls) == int(audit["num_classes"]) == 16
    imbalance_ratio = float(audit["imbalance"]["ratio"])

    df_sorted = df_cls.sort_values("train_count", ascending=True).reset_index(drop=True)
    min_count = int(df_sorted["train_count"].min())
    max_count = int(df_sorted["train_count"].max())

    fig = plt.figure(figsize=(IEEE_DOUBLE_COL_W, 4.75))
    gs = fig.add_gridspec(1, 2, width_ratios=[3.1, 1.25], wspace=0.18)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    # Panel (a): Training images across all 16 classes
    colors = []
    for c in df_sorted["train_count"]:
        if c == max_count:
            colors.append(PALETTE["navy"])
        elif c == min_count:
            colors.append(PALETTE["crimson"])
        else:
            colors.append(PALETTE["blue"])

    y_pos = range(len(df_sorted))
    bars = ax1.barh(y_pos, df_sorted["train_count"], color=colors, edgecolor="#1E293B", linewidth=0.55, height=0.72, zorder=3)
    ax1.set_yticks(list(y_pos))
    ax1.set_yticklabels(df_sorted["class_folder_name"], fontsize=7.0)
    ax1.set_xlabel("Number of training images", fontsize=8.5)
    ax1.set_title("(a) Training Set Class Distribution (16 Classes)", fontsize=9.0, pad=6)
    ax1.set_xlim(0, max_count * 1.24)
    ax1.xaxis.grid(True, zorder=0)
    ax1.yaxis.grid(False)

    for bar, val in zip(bars, df_sorted["train_count"]):
        tag = f"{int(val):,}"
        if int(val) == max_count:
            tag += " (Max)"
        elif int(val) == min_count:
            tag += " (Min)"
        ax1.text(
            bar.get_width() + 28,
            bar.get_y() + bar.get_height() / 2.0,
            tag,
            va="center", ha="left",
            fontsize=6.8,
            fontweight=("bold" if int(val) in (max_count, min_count) else "normal"),
            color=(PALETTE["crimson"] if int(val) == min_count else "#0F172A"),
        )

    # Summary annotation box inside panel (a) bottom-right
    summary_text = (
        f"Dataset Summary (MH-Weed16)\n"
        f"Total Images: {int(tot_row['total_count']):,}\n"
        f"Train Split: {int(tot_row['train_count']):,}\n"
        f"Min Class: {min_count:,} | Max: {max_count:,}\n"
        f"Imbalance Ratio: {imbalance_ratio:.2f}:1"
    )
    ax1.text(
        0.97, 0.06, summary_text,
        transform=ax1.transAxes, ha="right", va="bottom",
        fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=0.7),
        zorder=4,
    )

    # Panel (b): Compact Train / Val / Test split sizes
    splits = ["Train\n(69.96%)", "Val\n(15.00%)", "Test\n(15.04%)"]
    split_vals = [int(tot_row["train_count"]), int(tot_row["val_count"]), int(tot_row["test_count"])]
    split_cols = [PALETTE["navy"], PALETTE["teal"], PALETTE["slate"]]
    x_pos = range(len(splits))
    b2 = ax2.bar(x_pos, split_vals, color=split_cols, edgecolor="#1E293B", linewidth=0.6, width=0.55, zorder=3)
    ax2.set_xticks(list(x_pos))
    ax2.set_xticklabels(splits, fontsize=7.0)
    ax2.set_ylabel("Number of images", fontsize=8.5)
    ax2.set_title("(b) Dataset Splits\n(Total = 19,141)", fontsize=9.0, pad=6)
    ax2.set_ylim(0, max(split_vals) * 1.18)
    ax2.yaxis.grid(True, zorder=0)
    ax2.xaxis.grid(False)

    for bar, v in zip(b2, split_vals):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 260,
            f"{v:,}",
            ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0F172A"
        )

    save_ieee_figure(fig, "fig2_dataset_distribution")


if __name__ == "__main__":
    main()
