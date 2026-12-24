"""
Figure 7: Edge Inference Performance Comparison (IEEE Double-Column)
Filename: fig7_edge_inference_performance.png (.pdf, .svg)

Source: reports/edge_ai/offline_benchmark_summary.csv & offline_validation_report.md
Strictly separates Batch Size = 1 single-image latency (Panel A) from
Batch Size = 16 batched throughput (Panel B), and GPU vs CPU, PyTorch vs TorchScript.
Measured on Stage 7 baseline Weed ViT (checkpoints/weed_vit), NOT Experiment 1 EMA.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ieee_style import apply_ieee_style, save_ieee_figure, PALETTE, PROJECT_ROOT, IEEE_DOUBLE_COL_W


def main() -> None:
    apply_ieee_style()
    csv_path = PROJECT_ROOT / "reports/edge_ai/offline_benchmark_summary.csv"
    df = pd.read_csv(csv_path)

    # Filter strictly to Weed models (DeiT-Tiny Stage 7 vs MobileNetV3-Small Baseline)
    weed_df = df[df["Model"].isin(["Weed ViT (DeiT-Tiny)", "Weed Baseline CNN"])].copy()
    assert len(weed_df) == 4

    order = [
        ("Weed Baseline CNN", "PyTorch"),
        ("Weed Baseline CNN", "TorchScript"),
        ("Weed ViT (DeiT-Tiny)", "PyTorch"),
        ("Weed ViT (DeiT-Tiny)", "TorchScript"),
    ]
    row_labels = [
        "Baseline CNN\n(PyTorch)",
        "Baseline CNN\n(TorchScript)",
        "Weed ViT*\n(PyTorch)",
        "Weed ViT*\n(TorchScript)",
    ]

    ordered = []
    for m, e in order:
        sub = weed_df[(weed_df["Model"] == m) & (weed_df["Engine"] == e)]
        assert len(sub) == 1
        ordered.append(sub.iloc[0])
    odf = pd.DataFrame(ordered).reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(IEEE_DOUBLE_COL_W, 3.25))
    x = np.arange(len(odf))
    w = 0.35

    # Panel A: Single-Image Latency (Batch Size = 1, ms, lower is better)
    b1_gpu = ax1.bar(x - w / 2, odf["GPU BS=1 Latency (ms)"], width=w,
                     color=PALETTE["navy"], edgecolor="#1E293B", linewidth=0.6, label="GPU (RTX 3050 4 GB)")
    b1_cpu = ax1.bar(x + w / 2, odf["CPU BS=1 Latency (ms)"], width=w,
                     color=PALETTE["slate"], edgecolor="#1E293B", linewidth=0.6, label="CPU (x86_64 Host)")

    for b in b1_gpu:
        val = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2.0, val + 0.6, f"{val:.2f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=PALETTE["navy"])
    for b in b1_cpu:
        val = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2.0, val + 0.6, f"{val:.2f}", ha="center", va="bottom", fontsize=6.6, color="#334155")

    ax1.axhline(33.33, color=PALETTE["crimson"], linestyle=":", linewidth=0.9, zorder=2)
    ax1.text(-0.42, 34.0, "30 FPS Real-Time Threshold (33.3 ms)", ha="left", va="bottom", fontsize=6.1, color=PALETTE["crimson"], style="italic")

    ax1.set_title("(a) Single-Image Latency (BS = 1, Lower Better)", fontsize=8.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(row_labels, fontsize=7.0)
    ax1.set_ylabel("Mean Latency (ms / image)", fontsize=8.2)
    ax1.set_ylim(0, 42.5)
    ax1.legend(loc="upper left", fontsize=6.8)

    # Panel B: Batched Throughput (Batch Size = 16, FPS, higher is better)
    b2_gpu = ax2.bar(x - w / 2, odf["GPU BS=16 Throughput (FPS)"], width=w,
                     color=PALETTE["teal"], edgecolor="#1E293B", linewidth=0.6, label="GPU BS=16 (FPS)")
    b2_cpu = ax2.bar(x + w / 2, odf["CPU BS=16 Throughput (FPS)"], width=w,
                     color=PALETTE["amber"], edgecolor="#1E293B", linewidth=0.6, label="CPU BS=16 (FPS)")

    for b in b2_gpu:
        val = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2.0, val + 32, f"{val:.1f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=PALETTE["teal"])
    for b in b2_cpu:
        val = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2.0, val + 32, f"{val:.1f}", ha="center", va="bottom", fontsize=6.5, color="#92400E")

    ax2.set_title("(b) Batched Throughput (BS = 16, Higher Better)", fontsize=8.6)
    ax2.set_xticks(x)
    ax2.set_xticklabels(row_labels, fontsize=7.0)
    ax2.set_ylabel("Throughput (images / sec, FPS)", fontsize=8.2)
    ax2.set_ylim(0, 2000)
    ax2.legend(loc="upper right", fontsize=6.8)

    fig.text(
        0.5, -0.02,
        "*Stage 7 Weed ViT (DeiT-Tiny, checkpoints/weed_vit; NOT Exp 1): TorchScript GPU BS=1 = 10.72 ms (93.3 FPS), active peak GPU VRAM = 29.23 MB (RAM = 1,108.22 MB).",
        ha="center", va="top", fontsize=6.5, style="italic", color="#334155"
    )

    fig.tight_layout(pad=0.6)
    save_ieee_figure(fig, "fig7_edge_inference_performance")


if __name__ == "__main__":
    main()
