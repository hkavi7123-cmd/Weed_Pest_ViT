"""
Figure 1: Complete Weed ViT System Architecture Diagram (IEEE Double-Column)
Filename: fig1_system_architecture.png (.pdf, .svg)

Represents strictly implemented components, pipeline separation (Training vs. Deployment),
all 6 Weed experiments (Baseline CNN, Stage 3, Stage 9, Exp 1, Exp 2, Exp 3), and
clearly distinguishes the Deployed App Default (Stage 9, 94.13% TorchScript) from the
Best Experimental Checkpoint (Exp 1 EMA, 94.54% Test Accuracy, .pth only).
"""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from ieee_style import apply_ieee_style, save_ieee_figure, PALETTE, IEEE_DOUBLE_COL_W


def draw_box(ax, x, y, w, h, text, fc="white", ec="#334155", lw=0.9, ls="-", fs=7.0, bold=False, text_color="#0F172A"):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=3
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2.0, y + h / 2.0, text,
        ha="center", va="center", fontsize=fs,
        fontweight=("bold" if bold else "normal"),
        color=text_color, zorder=4, linespacing=1.18
    )


def draw_arrow(ax, p1, p2, color="#334155", lw=0.95, ls="-", rad=0.0):
    arr = FancyArrowPatch(
        p1, p2,
        arrowstyle="-|>,head_length=4.2,head_width=2.6",
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=2
    )
    ax.add_patch(arr)


def main() -> None:
    apply_ieee_style()
    fig, ax = plt.subplots(figsize=(IEEE_DOUBLE_COL_W, 4.35))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Background Zone Containers (Subtle borders, white interior)
    zones = [
        (0.01, 0.05, 0.19, 0.90, "#F8FAFC", "#94A3B8", "I. Dataset & Audit"),
        (0.22, 0.05, 0.49, 0.90, "#F8FAFC", "#94A3B8", "II. Training & Optimization (RTX 3050, FP16 AMP)"),
        (0.73, 0.05, 0.26, 0.90, "#F8FAFC", "#94A3B8", "III. Deployment & Inference"),
    ]
    for zx, zy, zw, zh, zfc, zec, ztitle in zones:
        zbox = FancyBboxPatch(
            (zx, zy), zw, zh,
            boxstyle="round,pad=0.008,rounding_size=0.015",
            facecolor=zfc, edgecolor=zec, linewidth=0.8, linestyle="--", zorder=1
        )
        ax.add_patch(zbox)
        ax.text(zx + zw / 2.0, zy + zh - 0.025, ztitle, ha="center", va="top",
                fontsize=7.3, fontweight="bold", color="#1E293B", zorder=2)

    # --- Zone I: Dataset & Audit ---
    draw_box(ax, 0.025, 0.75, 0.16, 0.13,
             "MH-Weed16 Corpus\n16 Weed Classes\n19,141 PNG Images\n(224x224 & 512x512)",
             fc="white", ec=PALETTE["navy"], bold=True, fs=6.7)
    draw_box(ax, 0.025, 0.54, 0.16, 0.14,
             "Class-Level Splitting\nsplit_weed_dataset.py\nTrain: 13,392 | Val: 2,871\nTest: 2,878 (seed=42)",
             fc="white", ec="#475569", fs=6.4)
    draw_box(ax, 0.025, 0.33, 0.16, 0.14,
             "Transforms & Aug.\nRGB, BICUBIC 224x224\nRRC, Flip, Rot, Jitter\nRandomErasing / Norm.",
             fc="white", ec="#475569", fs=6.4)
    draw_box(ax, 0.025, 0.09, 0.16, 0.16,
             "Integrity Audit\nstage9_data_audit.py\nImbalance: 11.48:1\n126 Cross-Split Dups*",
             fc="#FEF2F2", ec=PALETTE["crimson"], fs=6.3, text_color="#7F1D1D")

    draw_arrow(ax, (0.105, 0.75), (0.105, 0.68))
    draw_arrow(ax, (0.105, 0.54), (0.105, 0.47))
    draw_arrow(ax, (0.185, 0.61), (0.20, 0.61), lw=0.7, ls=":")
    draw_arrow(ax, (0.105, 0.54), (0.04, 0.25), color=PALETTE["crimson"], ls="--", lw=0.75, rad=0.25)

    # --- Zone II: Training & Optimization Branches ---
    # Branch 1: Baseline CNN
    draw_box(ax, 0.24, 0.76, 0.20, 0.12,
             "Baseline MobileNetV3-S\nScratch (1.53M params)\nTest: 74.18% | F1: 70.71%",
             fc="white", ec=PALETTE["slate"], fs=6.5)

    # Branch 2: Main DeiT-Tiny Progressive Progression
    draw_box(ax, 0.24, 0.56, 0.20, 0.14,
             "Stage 3: DeiT-Tiny\nPatch16-224 (5.53M)\nImageNet-1K Transfer\nTest: 90.51% | F1: 88.46%",
             fc="#EFF6FF", ec=PALETTE["blue"], fs=6.4)
    draw_box(ax, 0.24, 0.35, 0.20, 0.15,
             "Stage 9: Prog. Opt.\nWarm-Start, Weighted CE\nLS=0.10, BS=32, Geom. Aug\nTest: 94.13% | F1: 92.88%",
             fc="#F0FDF4", ec=PALETTE["teal"], lw=1.1, bold=True, fs=6.4)
    draw_box(ax, 0.24, 0.11, 0.20, 0.17,
             "Exp 1: EMA Fine-Tuning\nEMA=0.999, Crop(0.88,1.0)\nLR 1.8e-5/9e-5 | Ep 6 Best\nTest: 94.54% | F1: 93.97%",
             fc="#EFF6FF", ec=PALETTE["navy"], lw=1.45, bold=True, fs=6.4)

    # Secondary Experimental Branches (Right column of Zone II)
    draw_box(ax, 0.49, 0.11, 0.20, 0.17,
             "Exp 2: Selective + MixUp\nConfusion Mults (1.2-1.4x)\nMixUp (alpha=0.2, p=0.35)\nVal: 94.64% -> Test: 94.23%",
             fc="#FFFBEB", ec=PALETTE["amber"], fs=6.3)
    draw_box(ax, 0.49, 0.74, 0.20, 0.14,
             "Exp 3: DeiT-Small\nCold-Start (21.67M, D=384)\n10 Epochs, BS=8x2 Accum.\nTest: 93.85% | F1: 93.01%",
             fc="#F5F3FF", ec=PALETTE["purple"], fs=6.3)

    # Validation & One-Time Test Gate
    draw_box(ax, 0.49, 0.42, 0.20, 0.19,
             "Validation Selection\nStrict Val Macro F1\n(N = 2,871 Val Only)\n----------------------\nOne-Time Test Eval.\n(N = 2,878 Held-Out)",
             fc="white", ec="#1E293B", lw=1.0, bold=True, fs=6.3)

    # Arrows into Training Branches
    draw_arrow(ax, (0.185, 0.40), (0.24, 0.82), rad=-0.08)
    draw_arrow(ax, (0.185, 0.40), (0.24, 0.63))
    draw_arrow(ax, (0.185, 0.40), (0.49, 0.81), ls="--", rad=-0.22)

    # Progressive Transfer Chain
    draw_arrow(ax, (0.34, 0.56), (0.34, 0.50), color=PALETTE["teal"], lw=1.1)
    draw_arrow(ax, (0.34, 0.35), (0.34, 0.28), color=PALETTE["navy"], lw=1.2)
    draw_arrow(ax, (0.44, 0.195), (0.49, 0.195), color=PALETTE["amber"], lw=1.0)

    # Evaluation Connections
    draw_arrow(ax, (0.44, 0.80), (0.49, 0.59), ls="--", lw=0.8)
    draw_arrow(ax, (0.44, 0.63), (0.49, 0.57), ls="--", lw=0.8)
    draw_arrow(ax, (0.44, 0.42), (0.49, 0.53), color=PALETTE["teal"], lw=0.95)
    draw_arrow(ax, (0.44, 0.23), (0.49, 0.48), color=PALETTE["navy"], lw=1.1)
    draw_arrow(ax, (0.59, 0.28), (0.59, 0.46), color=PALETTE["amber"], lw=0.9)
    draw_arrow(ax, (0.59, 0.74), (0.59, 0.65), color=PALETTE["purple"], lw=0.9)

    # --- Zone III: Deployment & Inference Pipeline ---
    draw_box(ax, 0.75, 0.68, 0.22, 0.15,
             "TorchScript Export\nStage 9: weed_vit_s9_traced.pt\n21.45 MB | 0.0 MAE Parity\n(Exp 1 .pth Only - Not Exported)",
             fc="#F0FDF4", ec=PALETTE["teal"], lw=1.05, fs=6.3)
    draw_box(ax, 0.75, 0.46, 0.22, 0.15,
             "Streamlit App (app.py)\nDefault: Stage 9 ViT (94.13%)\n100% Offline (0 kbps Verified)\nStages: Stage 9 / Stage 3 / CNN",
             fc="#F0FDF4", ec=PALETTE["teal"], lw=1.05, bold=True, fs=6.3)
    draw_box(ax, 0.75, 0.25, 0.22, 0.15,
             "Prediction & Explainability\n16-Species Probabilities\nViT Grad-CAM (14x14 Grid)\nHooks blocks[-1].norm1",
             fc="white", ec="#334155", fs=6.3)

    # Distinct Callout: Best Experimental vs Currently Deployed
    draw_box(ax, 0.75, 0.08, 0.22, 0.12,
             "STATUS DISTINCTION:\nBest Test: Exp 1 EMA (94.54%)\nApp Default: Stage 9 (94.13%)\nExp 1 is NOT integrated in app.py",
             fc="#FEF3C7", ec=PALETTE["amber"], lw=1.0, ls="-", fs=6.0, text_color="#78350F")

    # Connection Stage 9 -> TorchScript (Deployed path) vs Exp 1 stop
    draw_arrow(ax, (0.44, 0.45), (0.75, 0.755), color=PALETTE["teal"], lw=1.25, rad=-0.20)
    ax.text(0.585, 0.675, "Deployed Path\n(Stage 9)", fontsize=6.0, fontweight="bold",
            color=PALETTE["teal"], ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=PALETTE["teal"], lw=0.5, alpha=0.95), zorder=5)

    draw_arrow(ax, (0.86, 0.68), (0.86, 0.61), color=PALETTE["teal"], lw=1.1)
    draw_arrow(ax, (0.86, 0.46), (0.86, 0.40), color="#334155", lw=1.0)

    # Footnote on dataset audit
    ax.text(0.5, 0.015,
            "*Original split preserved unmodified across all models; SHA-256 audit shows 126 exact cross-split duplicates (58 train-test).",
            ha="center", va="center", fontsize=6.5, style="italic", color="#475569")

    save_ieee_figure(fig, "fig1_system_architecture")


if __name__ == "__main__":
    main()
