"""
Figure 3: Experimental Validation vs. Held-Out Test Accuracy Comparison (IEEE Double-Column)
Filename: fig3_experiment_accuracy_comparison.png (.pdf, .svg)

Loads directly from WEED_VIT_EXPERIMENT_COMPARISON.csv and cross-checks
exact JSON reports for Stage 3, Stage 9, Exp 1, Exp 2, Exp 3, and Baseline CNN.
Missing Validation Accuracy for Baseline CNN is explicitly marked 'N/A' (never plotted as 0%).
"""

import json
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from ieee_style import apply_ieee_style, save_ieee_figure, PALETTE, PROJECT_ROOT, DOC_DIR, IEEE_DOUBLE_COL_W


def parse_pct(val):
    if pd.isna(val):
        return None
    s = str(val)
    if "NOT FOUND" in s.upper():
        return None
    m = re.search(r"(\d+\.\d+)%", s)
    return float(m.group(1)) if m else None


def main() -> None:
    apply_ieee_style()
    csv_path = DOC_DIR / "WEED_VIT_EXPERIMENT_COMPARISON.csv"
    df = pd.read_csv(csv_path)

    weed_ids = [
        "WEED-BASE-CNN",
        "WEED-STAGE3-VIT",
        "WEED-STAGE9-VIT",
        "WEED-OPT-EXP1",
        "WEED-OPT-EXP2",
        "WEED-OPT-EXP3",
    ]
    labels = [
        "Baseline\nMobileNetV3-S",
        "Stage 3\nDeiT-Tiny",
        "Stage 9\nDeiT-Tiny",
        "Exp 1\nEMA (0.999)",
        "Exp 2\nSel.+MixUp",
        "Exp 3\nDeiT-Small",
    ]

    df_w = df.set_index("experiment_id").loc[weed_ids]
    val_accs = [parse_pct(v) for v in df_w["val_accuracy_pct"]]
    test_accs = [parse_pct(v) for v in df_w["test_accuracy_pct"]]

    # Cross-verify against primary JSON artifacts
    with open(PROJECT_ROOT / "reports/weed/weed_evaluation_summary_test.json") as f:
        assert round(json.load(f)["overall_accuracy"] * 100, 2) == test_accs[0]
    with open(PROJECT_ROOT / "reports/vit_migration/weed_vit_results.json") as f:
        assert round(json.load(f)["vit_test_results"]["test_accuracy"] * 100, 2) == test_accs[1]
    with open(PROJECT_ROOT / "reports/stage9_optimization/weed_stage9_results.json") as f:
        assert round(json.load(f)["test_results"]["test_accuracy"] * 100, 2) == test_accs[2]
    with open(PROJECT_ROOT / "reports/weed_optimization/exp1_ema/final_test/test_results.json") as f:
        assert round(json.load(f)["accuracy"] * 100, 2) == test_accs[3]
    with open(PROJECT_ROOT / "reports/weed_optimization/exp2_selective/final_test/test_results.json") as f:
        assert round(json.load(f)["accuracy"] * 100, 2) == test_accs[4]
    with open(PROJECT_ROOT / "reports/weed_optimization/exp3_deit_small/final_test/test_results.json") as f:
        assert round(json.load(f)["accuracy"] * 100, 2) == test_accs[5]

    fig, ax = plt.subplots(figsize=(IEEE_DOUBLE_COL_W, 3.75))
    x = np.arange(len(labels))
    w = 0.37

    # Plot Validation bars only where available (Baseline CNN has Val=None -> N/A annotation)
    val_x = [i - w / 2 for i, v in enumerate(val_accs) if v is not None]
    val_y = [v for v in val_accs if v is not None]
    bars_val = ax.bar(
        val_x, val_y, width=w,
        color=PALETTE["blue"], edgecolor="#1E293B", linewidth=0.6,
        label="Validation Accuracy (N = 2,871, Best Selected Epoch)", zorder=3
    )

    test_colors = [PALETTE["navy"] if i == 3 else PALETTE["teal"] for i in range(len(test_accs))]
    bars_test = ax.bar(
        x + w / 2, test_accs, width=w,
        color=test_colors, edgecolor="#1E293B", linewidth=0.6,
        label="Held-Out Test Accuracy (N = 2,878, Single Evaluation)", zorder=3
    )

    # Explicitly annotate Exp 1 as champion in legend / callout
    bars_test[3].set_hatch("//")
    bars_test[3].set_edgecolor("#0F172A")

    # Missing Val annotation for Baseline CNN (never zero)
    ax.text(x[0] - w / 2, 62.5, "Val:\nNOT\nFOUND", ha="center", va="bottom",
            fontsize=6.4, style="italic", color="#475569",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.6))

    for bx, by in zip(val_x, val_y):
        ax.text(bx - 0.015, by + 0.45, f"{by:.2f}%", ha="center", va="bottom", fontsize=6.1, color="#1E3A8A")

    for i, bar in enumerate(bars_test):
        v = test_accs[i]
        lbl = f"{v:.2f}%"
        if i == 3:
            lbl = f"{v:.2f}%*"
        ax.text(bar.get_x() + bar.get_width() / 2.0 + 0.015, v + 0.45, lbl,
                ha="center", va="bottom", fontsize=6.1,
                fontweight=("bold" if i == 3 else "normal"),
                color=(PALETTE["navy"] if i == 3 else "#0F172A"))

    # Reference line at 95% target placed cleanly over open Baseline headroom
    ax.axhline(95.0, color=PALETTE["crimson"], linestyle=":", linewidth=1.0, zorder=2)
    ax.text(0.05, 95.35, "95.00% Target (Not Reached)", ha="left", va="bottom",
            fontsize=6.8, color=PALETTE["crimson"], style="italic")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("Classification Accuracy (%)", fontsize=8.5)
    ax.set_ylim(60.0, 105.0)
    ax.yaxis.grid(True, zorder=0)
    ax.xaxis.grid(False)
    ax.legend(loc="lower right", frameon=True, fontsize=7.2)

    ax.text(
        0.01, 0.97,
        "*Best Held-Out Test: Exp 1 EMA (94.54%) | Deployed App Default: Stage 9 (94.13%)\n"
        "Note: Y-axis starts at 60%; Stage 9 validation JSON=94.29% (Exp 2/3 code refs 94.04%).",
        transform=ax.transAxes, ha="left", va="top", fontsize=6.5, color="#334155",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.6)
    )

    save_ieee_figure(fig, "fig3_experiment_accuracy_comparison")


if __name__ == "__main__":
    main()
