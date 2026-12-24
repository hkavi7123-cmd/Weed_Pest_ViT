"""
Figure 4 & 4b: Training and Validation Curves Across ViT Experiments (IEEE Double-Column)
Filenames:
  - fig4_training_validation_curves.png (.pdf, .svg)  [3 panels: Loss, Accuracy, Val Macro F1]
  - fig4b_exp1_ema_dynamics.png (.pdf, .svg)          [Standalone Exp 1 Online vs EMA comparison]

Strict schema fidelity:
- Stage 3 (weed_vit_results.json): has train_loss, val_loss, train_acc, val_acc, val_macro_f1 (epochs 1..11)
- Stage 9 (weed_stage9_results.json): has train_loss, val_loss, val_accuracy, val_macro_f1 (epochs 1..20; NO train_acc)
- Exp 1 (exp1_ema_history.json): has train_loss, online/ema val_acc & val_macro_f1 (epochs 1..11; NO val_loss, NO train_acc)
- Exp 2 (exp2_selective_history.json): same schema (epochs 1..5)
- Exp 3 (training_history.json): same schema (epochs 1..10)
Missing series are never fabricated or interpolated.
"""

import json
import matplotlib.pyplot as plt
from ieee_style import apply_ieee_style, save_ieee_figure, PALETTE, PROJECT_ROOT, IEEE_DOUBLE_COL_W


def load_histories():
    with open(PROJECT_ROOT / "reports/vit_migration/weed_vit_results.json", "r", encoding="utf-8") as f:
        s3 = json.load(f)
    with open(PROJECT_ROOT / "reports/stage9_optimization/weed_stage9_results.json", "r", encoding="utf-8") as f:
        s9 = json.load(f)
    with open(PROJECT_ROOT / "reports/weed_optimization/exp1_ema/exp1_ema_history.json", "r", encoding="utf-8") as f:
        e1 = json.load(f)
    with open(PROJECT_ROOT / "reports/weed_optimization/exp2_selective/exp2_selective_history.json", "r", encoding="utf-8") as f:
        e2 = json.load(f)
    with open(PROJECT_ROOT / "reports/weed_optimization/exp3_deit_small/training_history.json", "r", encoding="utf-8") as f:
        e3 = json.load(f)
    return s3, s9, e1, e2, e3


def main() -> None:
    apply_ieee_style()
    s3, s9, e1, e2, e3 = load_histories()

    # Extract per-experiment verified series
    s3_ep = s3["history"]["epoch"]
    s9_hist = s9["history"]
    s9_ep = [r["epoch"] for r in s9_hist]
    e1_ep = [r["epoch"] for r in e1]
    e2_ep = [r["epoch"] for r in e2]
    e3_ep = [r["epoch"] for r in e3]

    # --- MAIN 3-PANEL FIGURE ---
    fig, axes = plt.subplots(1, 3, figsize=(IEEE_DOUBLE_COL_W, 2.85))
    ax_loss, ax_acc, ax_f1 = axes

    # Panel A: Training Loss (all 5) & Validation Loss (Stage 3 & Stage 9 only)
    ax_loss.plot(s3_ep, s3["history"]["train_loss"], color=PALETTE["blue"], lw=1.2, marker="o", ms=2.5, label="Stage 3 Train")
    ax_loss.plot(s3_ep, s3["history"]["val_loss"], color=PALETTE["blue"], lw=1.1, ls="--", label="Stage 3 Val")
    ax_loss.plot(s9_ep, [r["train_loss"] for r in s9_hist], color=PALETTE["teal"], lw=1.2, marker="s", ms=2.2, label="Stage 9 Train")
    ax_loss.plot(s9_ep, [r["val_loss"] for r in s9_hist], color=PALETTE["teal"], lw=1.1, ls="--", label="Stage 9 Val")
    ax_loss.plot(e1_ep, [r["train_loss"] for r in e1], color=PALETTE["navy"], lw=1.4, marker="^", ms=2.6, label="Exp 1 Train")
    ax_loss.plot(e2_ep, [r["train_loss"] for r in e2], color=PALETTE["amber"], lw=1.2, marker="d", ms=2.6, label="Exp 2 Train")
    ax_loss.plot(e3_ep, [r["train_loss"] for r in e3], color=PALETTE["purple"], lw=1.2, marker="v", ms=2.5, label="Exp 3 Train")
    ax_loss.set_title("(a) Loss Across Epochs", fontsize=8.8)
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Cross-Entropy Loss")
    ax_loss.set_xlim(0.5, 20.5)
    ax_loss.set_ylim(0.28, 1.16)
    ax_loss.legend(loc="upper right", fontsize=5.3, ncol=2)
    ax_loss.text(0.50, 0.03, "Val loss not logged for Exp 1, 2, 3.",
                 transform=ax_loss.transAxes, ha="center", va="bottom", fontsize=5.8, color="#475569", style="italic")

    # Panel B: Train Accuracy (Stage 3 only) & Validation Accuracy
    ax_acc.plot(s3_ep, [v * 100 for v in s3["history"]["train_acc"]], color=PALETTE["blue"], lw=1.0, ls=":", label="Stage 3 Train")
    ax_acc.plot(s3_ep, [v * 100 for v in s3["history"]["val_acc"]], color=PALETTE["blue"], lw=1.2, marker="o", ms=2.5, label="Stage 3 Val (Online)")
    ax_acc.plot(s9_ep, [r["val_accuracy"] * 100 for r in s9_hist], color=PALETTE["teal"], lw=1.2, marker="s", ms=2.2, label="Stage 9 Val (Online)")
    ax_acc.plot(e1_ep, [r["ema_val_acc"] * 100 for r in e1], color=PALETTE["navy"], lw=1.5, marker="^", ms=2.6, label="Exp 1 Val (EMA)")
    ax_acc.plot(e2_ep, [r["ema_val_acc"] * 100 for r in e2], color=PALETTE["amber"], lw=1.2, marker="d", ms=2.6, label="Exp 2 Val (EMA)")
    ax_acc.plot(e3_ep, [r["online_val_acc"] * 100 for r in e3], color=PALETTE["purple"], lw=1.2, marker="v", ms=2.5, label="Exp 3 Val (Online)")
    ax_acc.set_title("(b) Accuracy Trajectory", fontsize=8.8)
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.set_xlim(0.5, 20.5)
    ax_acc.set_ylim(78.0, 98.5)
    ax_acc.legend(loc="lower right", fontsize=5.8)

    # Panel C: Validation Macro F1 (Primary Selection Criterion)
    ax_f1.plot(s3_ep, [v * 100 for v in s3["history"]["val_macro_f1"]], color=PALETTE["blue"], lw=1.2, label="Stage 3 (Best Ep 5)")
    ax_f1.plot(s9_ep, [r["val_macro_f1"] * 100 for r in s9_hist], color=PALETTE["teal"], lw=1.2, label="Stage 9 (Best Ep 18)")
    ax_f1.plot(e1_ep, [r["ema_val_macro_f1"] * 100 for r in e1], color=PALETTE["navy"], lw=1.5, label="Exp 1 EMA (Best Ep 6)")
    ax_f1.plot(e2_ep, [r["ema_val_macro_f1"] * 100 for r in e2], color=PALETTE["amber"], lw=1.2, label="Exp 2 EMA (Best Ep 1)")
    ax_f1.plot(e3_ep, [r["online_val_macro_f1"] * 100 for r in e3], color=PALETTE["purple"], lw=1.2, label="Exp 3 Online (Best Ep 8)")

    # Best-epoch star markers on Validation Macro F1
    best_pts = [
        (5, s3["history"]["val_macro_f1"][4] * 100, PALETTE["blue"]),
        (18, s9_hist[17]["val_macro_f1"] * 100, PALETTE["teal"]),
        (6, e1[5]["ema_val_macro_f1"] * 100, PALETTE["navy"]),
        (1, e2[0]["ema_val_macro_f1"] * 100, PALETTE["amber"]),
        (8, e3[7]["online_val_macro_f1"] * 100, PALETTE["purple"]),
    ]
    for bx, by, bc in best_pts:
        ax_f1.scatter([bx], [by], marker="*", s=55, color=bc, edgecolor="#0F172A", linewidth=0.5, zorder=5)

    ax_f1.set_title("(c) Validation Macro F1", fontsize=8.8)
    ax_f1.set_xlabel("Epoch")
    ax_f1.set_ylabel("Validation Macro F1 (%)")
    ax_f1.set_xlim(0.5, 20.5)
    ax_f1.set_ylim(82.0, 95.8)
    ax_f1.legend(loc="lower right", fontsize=5.8)

    fig.tight_layout(pad=0.6)
    save_ieee_figure(fig, "fig4_training_validation_curves")

    # --- STANDALONE FIGURE 4b: EXPERIMENT 1 ONLINE vs EMA DYNAMICS ---
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(IEEE_DOUBLE_COL_W, 2.75))

    ax1.plot(e1_ep, [r["online_val_acc"] * 100 for r in e1], color=PALETTE["slate"], ls="--", marker="o", ms=3.2, lw=1.1, label="Online Model Val Acc")
    ax1.plot(e1_ep, [r["ema_val_acc"] * 100 for r in e1], color=PALETTE["navy"], marker="^", ms=3.8, lw=1.5, label="EMA (decay=0.999) Val Acc")
    ax1.scatter([6], [e1[5]["ema_val_acc"] * 100], marker="*", s=90, color=PALETTE["amber"], edgecolor="#0F172A", zorder=5, label=f"Best Ep 6 ({e1[5]['ema_val_acc']*100:.2f}%)")
    ax1.set_title("(a) Exp 1 Validation Accuracy: Online vs. EMA", fontsize=8.8)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Validation Accuracy (%)")
    ax1.set_xticks(e1_ep)
    ax1.set_ylim(93.3, 94.75)
    ax1.legend(loc="lower right", fontsize=6.6)

    ax2.plot(e1_ep, [r["online_val_macro_f1"] * 100 for r in e1], color=PALETTE["slate"], ls="--", marker="o", ms=3.2, lw=1.1, label="Online Model Macro F1")
    ax2.plot(e1_ep, [r["ema_val_macro_f1"] * 100 for r in e1], color=PALETTE["teal"], marker="^", ms=3.8, lw=1.5, label="EMA (decay=0.999) Macro F1")
    ax2.scatter([6], [e1[5]["ema_val_macro_f1"] * 100], marker="*", s=90, color=PALETTE["amber"], edgecolor="#0F172A", zorder=5, label=f"Selected Ep 6 ({e1[5]['ema_val_macro_f1']*100:.2f}%)")
    ax2.set_title("(b) Exp 1 Validation Macro F1: Online vs. EMA", fontsize=8.8)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation Macro F1 (%)")
    ax2.set_xticks(e1_ep)
    ax2.set_ylim(92.1, 93.75)
    ax2.legend(loc="lower right", fontsize=6.6)

    fig2.tight_layout(pad=0.6)
    save_ieee_figure(fig2, "fig4b_exp1_ema_dynamics")


if __name__ == "__main__":
    main()
