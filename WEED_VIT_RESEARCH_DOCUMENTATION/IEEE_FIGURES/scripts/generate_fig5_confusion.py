"""
Figure 5: Experiment 1 (EMA Fine-Tuning) Held-Out Test Confusion Matrix (IEEE Double-Column)
Filename: fig5_exp1_confusion_matrix.png (.pdf, .svg)

Source: reports/weed_optimization/exp1_ema/final_test/confusion_matrix.json
Strictly uses actual 16x16 integer prediction counts summing to N = 2,878.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from ieee_style import apply_ieee_style, save_ieee_figure, PROJECT_ROOT, IEEE_DOUBLE_COL_W


def main() -> None:
    apply_ieee_style()
    cm_path = PROJECT_ROOT / "reports" / "weed_optimization" / "exp1_ema" / "final_test" / "confusion_matrix.json"
    with open(cm_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    class_names = data["class_names"]
    mat = np.array(data["matrix"], dtype=int)
    total = int(mat.sum())
    correct = int(np.trace(mat))
    assert total == 2878, f"Expected 2878 test images, got {total}"
    assert mat.shape == (16, 16)

    fig, ax = plt.subplots(figsize=(IEEE_DOUBLE_COL_W, 6.2))
    im = ax.imshow(mat, interpolation="nearest", cmap="Blues", aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.036, pad=0.025)
    cbar.set_label("Prediction Count", fontsize=8.0)
    cbar.ax.tick_params(labelsize=7.0)

    n = len(class_names)
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(class_names, rotation=48, ha="right", fontsize=6.4)
    ax.set_yticklabels(class_names, fontsize=6.5)
    ax.set_xlabel("Predicted Class", fontsize=9.0, labelpad=6)
    ax.set_ylabel("True Class", fontsize=9.0, labelpad=6)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.75)

    thresh = mat.max() / 2.0
    for i in range(n):
        for j in range(n):
            val = int(mat[i, j])
            if val == 0:
                ax.text(j, i, "0", ha="center", va="center", fontsize=5.5, color="#94A3B8")
            else:
                color = "white" if val > thresh else "#0F172A"
                weight = "bold" if i == j or val >= 8 else "normal"
                ax.text(j, i, str(val), ha="center", va="center", fontsize=6.2, fontweight=weight, color=color)

    acc = correct / total * 100.0
    ax.set_title(
        f"Experiment 1 (EMA) Held-Out Test Confusion Matrix (N = {total:,} | Correct = {correct:,} | Acc = {acc:.2f}%)",
        fontsize=8.8, pad=8
    )

    fig.tight_layout()
    save_ieee_figure(fig, "fig5_exp1_confusion_matrix")


if __name__ == "__main__":
    main()
