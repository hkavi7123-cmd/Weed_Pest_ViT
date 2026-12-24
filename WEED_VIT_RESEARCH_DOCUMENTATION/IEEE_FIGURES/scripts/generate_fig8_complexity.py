"""
Figure 8: Model Complexity Comparison — Parameter Count vs. Checkpoint Size (IEEE Double-Column)
Filename: fig8_model_complexity_comparison.png (.pdf, .svg)

Compares Baseline MobileNetV3-Small, DeiT-Tiny (16-class), and DeiT-Small (16-class).
Strictly separates exact parameter count (Panel A) from measured disk checkpoint sizes (Panel B),
and transparently annotates minor parameter reporting discrepancies found across repository reports.
"""

import os
import json
import pandas as pd
import matplotlib.pyplot as plt
from ieee_style import apply_ieee_style, save_ieee_figure, PALETTE, PROJECT_ROOT, IEEE_DOUBLE_COL_W


def calc_deit_16class_params(embed_dim: int, depth: int = 12, patch_size: int = 16, img_size: int = 224, mlp_ratio: float = 4.0, num_classes: int = 16) -> int:
    num_patches = (img_size // patch_size) ** 2
    patch_embed = (3 * patch_size * patch_size * embed_dim) + embed_dim
    tokens_pos = embed_dim + (num_patches + 1) * embed_dim
    h = int(embed_dim * mlp_ratio)
    block = (2 * embed_dim) + (3 * embed_dim * embed_dim + 3 * embed_dim) + (embed_dim * embed_dim + embed_dim) + (2 * embed_dim) + (embed_dim * h + h) + (h * embed_dim + embed_dim)
    norm = 2 * embed_dim
    head = embed_dim * num_classes + num_classes
    return patch_embed + tokens_pos + depth * block + norm + head


def main() -> None:
    apply_ieee_style()

    # Load verified values from source CSV/JSON & filesystem
    bench_df = pd.read_csv(PROJECT_ROOT / "reports/edge_ai/benchmark_results.csv")
    cnn_params = int(bench_df[bench_df["task"] == "Weed Classification"]["parameters_count"].iloc[0])

    deit_tiny_params = calc_deit_16class_params(embed_dim=192)
    with open(PROJECT_ROOT / "reports/weed_optimization/exp3_deit_small/final_test/test_results.json", "r", encoding="utf-8") as f:
        deit_small_params = int(json.load(f)["parameters"])
    assert deit_tiny_params == 5_527_504
    assert deit_small_params == calc_deit_16class_params(embed_dim=384) == 21_671_824

    # Measure actual checkpoint byte sizes directly on disk
    def mb(rel_path: str) -> float:
        return os.path.getsize(PROJECT_ROOT / rel_path) / (1024 * 1024)

    ckpt_items = [
        ("MobileNetV3-S\n(.pth Weights)", mb("checkpoints/weed/best_model.pth"), PALETTE["slate"]),
        ("MobileNetV3-S\n(TorchScript .pt)", mb("checkpoints/optimized/weed/weed_traced.pt"), PALETTE["slate"]),
        ("DeiT-Tiny Exp 1\n(.pth Weights)", mb("checkpoints/weed_optimization/exp1_ema/best_model.pth"), PALETTE["navy"]),
        ("DeiT-Tiny Stage 9\n(TorchScript .pt)", mb("checkpoints/optimized/stage9_weed/weed_vit_s9_traced.pt"), PALETTE["teal"]),
        ("DeiT-Tiny Stage 9\n(.pth + Opt. State)", mb("checkpoints/stage9_weed/best_model.pth"), PALETTE["blue"]),
        ("DeiT-Small Exp 3\n(.pth Weights)", mb("checkpoints/weed_optimization/exp3_deit_small/best_model.pth"), PALETTE["purple"]),
        ("DeiT-Small Exp 3\n(TorchScript .pt)", mb("checkpoints/weed_optimization/exp3_deit_small/weed_deit_small_traced.pt"), PALETTE["purple"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(IEEE_DOUBLE_COL_W, 3.35), gridspec_kw={"width_ratios": [1.0, 1.45]})

    # Panel A: Exact 16-class Parameter Count
    models = ["Baseline\nMobileNetV3-S", "DeiT-Tiny\nPatch16-224", "DeiT-Small\nPatch16-224"]
    params_m = [cnn_params / 1e6, deit_tiny_params / 1e6, deit_small_params / 1e6]
    cols_p = [PALETTE["slate"], PALETTE["navy"], PALETTE["purple"]]
    bars_p = ax1.bar(models, params_m, width=0.52, color=cols_p, edgecolor="#1E293B", linewidth=0.65, zorder=3)
    for b, raw in zip(bars_p, [cnn_params, deit_tiny_params, deit_small_params]):
        ax1.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.55,
                 f"{raw / 1e6:.2f}M\n({raw:,})", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#0F172A")
    ax1.set_title("(a) 16-Class Model Parameters", fontsize=8.8)
    ax1.set_ylabel("Trainable Parameters (Millions)", fontsize=8.2)
    ax1.set_ylim(0, 26.8)
    ax1.tick_params(axis="x", labelsize=7.2)

    # Panel B: Measured Disk Sizes (explicitly distinguishing weights-only vs optimizer-included vs TorchScript)
    c_labels = [x[0] for x in ckpt_items]
    c_vals = [x[1] for x in ckpt_items]
    c_cols = [x[2] for x in ckpt_items]
    y_pos = range(len(ckpt_items))
    bars_c = ax2.barh(y_pos, c_vals, color=c_cols, edgecolor="#1E293B", linewidth=0.55, height=0.64, zorder=3)
    for b, v in zip(bars_c, c_vals):
        ax2.text(b.get_width() + 1.3, b.get_y() + b.get_height() / 2.0,
                 f"{v:.2f} MB", va="center", ha="left", fontsize=6.7, fontweight="bold", color="#0F172A")
    ax2.set_yticks(list(y_pos))
    ax2.set_yticklabels(c_labels, fontsize=6.7)
    ax2.invert_yaxis()
    ax2.set_title("(b) Measured Checkpoint & Artifact Size on Disk", fontsize=8.8)
    ax2.set_xlabel("File Size (MB)", fontsize=8.2)
    ax2.set_xlim(0, 102.0)
    ax2.xaxis.grid(True, zorder=0)
    ax2.yaxis.grid(False)

    fig.text(
        0.5, -0.02,
        "Conflict Note: Repo files also cite MobileNetV3=1,529,824, DeiT-Tiny=5,532,496 (app.py) / 5,538,064 (Stage 9 report), and DeiT-Small=22,050,664 (1000-class pre-adaptation count).",
        ha="center", va="top", fontsize=6.3, style="italic", color="#475569"
    )

    fig.tight_layout(pad=0.6)
    save_ieee_figure(fig, "fig8_model_complexity_comparison")


if __name__ == "__main__":
    main()
