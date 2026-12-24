"""
Figure 6: Per-Class F1-Score Progression Across Optimization Stages (IEEE Double-Column)
Filename: fig6_per_class_f1_comparison.png (.pdf, .svg)

Sources:
- reports/weed/weed_classification_report_test.csv (Baseline CNN)
- reports/vit_migration/weed_vit_classification_report.csv (Stage 3 DeiT-Tiny)
- reports/stage9_optimization/weed_stage9_classification_report.csv (Stage 9 DeiT-Tiny)
- reports/weed_optimization/exp1_ema/final_test/classification_report.csv (Exp 1 EMA Champion)

All 16 classes displayed, sorted by F1 gain (Exp 1 - Baseline CNN) descending.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ieee_style import apply_ieee_style, save_ieee_figure, PALETTE, PROJECT_ROOT, IEEE_DOUBLE_COL_W


def main() -> None:
    apply_ieee_style()

    cnn_df = pd.read_csv(PROJECT_ROOT / "reports/weed/weed_classification_report_test.csv")
    s3_df = pd.read_csv(PROJECT_ROOT / "reports/vit_migration/weed_vit_classification_report.csv")
    s9_df = pd.read_csv(PROJECT_ROOT / "reports/stage9_optimization/weed_stage9_classification_report.csv")
    e1_df = pd.read_csv(PROJECT_ROOT / "reports/weed_optimization/exp1_ema/final_test/classification_report.csv")

    cnn_map = dict(zip(cnn_df["Raw Class Code"], cnn_df["F1-Score (%)"]))
    s3_cls = s3_df[~s3_df.iloc[:, 0].isin(["accuracy", "macro avg", "weighted avg"])]
    s3_map = dict(zip(s3_cls.iloc[:, 0], s3_cls["f1-score"] * 100.0))
    s9_map = dict(zip(s9_df["class_name"], s9_df["f1_score"] * 100.0))
    e1_map = dict(zip(e1_df["class_name"], e1_df["f1_score"] * 100.0))

    classes = list(e1_df["class_name"])
    assert len(classes) == 16

    rows = []
    for c in classes:
        rows.append({
            "class_name": c,
            "cnn": float(cnn_map[c]),
            "s3": float(s3_map[c]),
            "s9": float(s9_map[c]),
            "e1": float(e1_map[c]),
            "gain": float(e1_map[c]) - float(cnn_map[c]),
        })
    df = pd.DataFrame(rows).sort_values("gain", ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(IEEE_DOUBLE_COL_W, 6.2))
    y = np.arange(len(df))
    h = 0.19

    ax.barh(y - 1.5 * h, df["cnn"], height=h, color=PALETTE["slate"], edgecolor="#1E293B", linewidth=0.35, label="Baseline MobileNetV3-Small (70.71% Macro F1)")
    ax.barh(y - 0.5 * h, df["s3"], height=h, color=PALETTE["blue"], edgecolor="#1E293B", linewidth=0.35, label="Stage 3 DeiT-Tiny (88.46% Macro F1)")
    ax.barh(y + 0.5 * h, df["s9"], height=h, color=PALETTE["teal"], edgecolor="#1E293B", linewidth=0.35, label="Stage 9 DeiT-Tiny (92.88% Macro F1)")
    ax.barh(y + 1.5 * h, df["e1"], height=h, color=PALETTE["navy"], edgecolor="#0F172A", linewidth=0.45, label="Exp 1 EMA DeiT-Tiny (93.97% Macro F1)")

    # Annotate net gain (Exp 1 vs CNN) on the right margin & highlight top-5 gains
    top_gain_threshold = df["gain"].nlargest(5).min()
    for idx, row in df.iterrows():
        is_top = row["gain"] >= top_gain_threshold
        ax.text(
            101.2, idx,
            f"Exp1: {row['e1']:.1f}% ({row['gain']:+.1f}%)",
            va="center", ha="left", fontsize=6.4,
            fontweight=("bold" if is_top else "normal"),
            color=(PALETTE["navy"] if is_top else "#334155")
        )

    ax.set_yticks(y)
    ax.set_yticklabels(df["class_name"], fontsize=6.9)
    for tick_label, (_, row) in zip(ax.get_yticklabels(), df.iterrows()):
        if row["gain"] >= top_gain_threshold:
            tick_label.set_fontweight("bold")
            tick_label.set_color(PALETTE["navy"])
        elif row["e1"] < 85.0:
            tick_label.set_color(PALETTE["crimson"])

    ax.set_xlabel("Held-Out Test F1-Score (%)  [N = 2,878 Test Images]", fontsize=8.5)
    ax.set_title("Per-Class Test F1-Score Progression (Sorted Bottom-to-Top by Net Improvement over CNN)", fontsize=9.0, pad=28)
    ax.set_xlim(0, 128.0)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.xaxis.grid(True, zorder=0)
    ax.yaxis.grid(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, fontsize=6.5, frameon=True)

    fig.tight_layout()
    save_ieee_figure(fig, "fig6_per_class_f1_comparison")


if __name__ == "__main__":
    main()
