"""
Master generator script for all reproducible Weed ViT IEEE figures (non-PyTorch).
Generates Figures 1, 2, 3, 4 (+ 4b), 5, 6, 7, 8, and 10 in:
  WEED_VIT_RESEARCH_DOCUMENTATION/IEEE_FIGURES/
"""

import generate_fig1_architecture
import generate_fig2_dataset
import generate_fig3_accuracy
import generate_fig4_curves
import generate_fig5_confusion
import generate_fig6_per_class_f1
import generate_fig7_edge_inference
import generate_fig8_complexity
import generate_fig10_integrity_audit


def main() -> None:
    print("=" * 72)
    print("GENERATING WEED ViT IEEE CONFERENCE FIGURES (300 DPI PNG + PDF + SVG)")
    print("=" * 72)
    generate_fig1_architecture.main()
    generate_fig2_dataset.main()
    generate_fig3_accuracy.main()
    generate_fig4_curves.main()
    generate_fig5_confusion.main()
    generate_fig6_per_class_f1.main()
    generate_fig7_edge_inference.main()
    generate_fig8_complexity.main()
    generate_fig10_integrity_audit.main()
    print("=" * 72)
    print("ALL 10 NON-TORCH FIGURE FILES COMPLETED (Fig 9 Grad-CAM requires PyTorch outside WDAC sandbox).")


if __name__ == "__main__":
    main()
