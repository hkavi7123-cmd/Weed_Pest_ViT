"""
Shared Matplotlib styling and IEEE figure export utilities for Weed ViT research papers.

Design guidelines:
- Single-column width: 3.50 in | Double-column width: 7.16 in
- Typography: Times New Roman (with DejaVu Serif fallback), STIX math fontset
- Export: 300 DPI PNG (raster) + vector PDF + vector SVG
- Clean white background, muted colorblind-safe palette, zero overlapping text
"""

from pathlib import Path
from typing import Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DOC_DIR = PROJECT_ROOT / "WEED_VIT_RESEARCH_DOCUMENTATION"
FIG_DIR = DOC_DIR / "IEEE_FIGURES"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Academic colorblind-safe palette
PALETTE = {
    "navy": "#1B365D",       # Champion / Primary ViT
    "blue": "#3B75AF",       # Validation / Standard ViT
    "teal": "#1F8A70",       # Positive improvement / Stage 9 / EMA
    "amber": "#D97706",      # Experimental ablation / Warning
    "crimson": "#B91C1C",    # Leakage / Degradation / Min minority
    "slate": "#64748B",      # Baseline / Neutral reference
    "purple": "#6D28D9",     # DeiT-Small / Secondary variant
    "light_gray": "#F1F5F9", # Diagram fill
    "border_gray": "#CBD5E1",
}

IEEE_SINGLE_COL_W = 3.50
IEEE_DOUBLE_COL_W = 7.16


def apply_ieee_style() -> None:
    """Apply standardized IEEE publication rcParams."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "axes.labelweight": "normal",
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#CBD5E1",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.75,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.55,
        "savefig.dpi": 300,
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def save_ieee_figure(fig: plt.Figure, filename_stem: str, save_pdf: bool = True, save_svg: bool = True) -> Tuple[Path, ...]:
    """Save a figure in 300 DPI PNG plus optional vector PDF and SVG formats."""
    saved = []
    png_path = FIG_DIR / f"{filename_stem}.png"
    fig.savefig(png_path, dpi=300, format="png", facecolor="white", bbox_inches="tight", pad_inches=0.04)
    saved.append(png_path)
    if save_pdf:
        pdf_path = FIG_DIR / f"{filename_stem}.pdf"
        fig.savefig(pdf_path, format="pdf", facecolor="white", bbox_inches="tight", pad_inches=0.04)
        saved.append(pdf_path)
    if save_svg:
        svg_path = FIG_DIR / f"{filename_stem}.svg"
        fig.savefig(svg_path, format="svg", facecolor="white", bbox_inches="tight", pad_inches=0.04)
        saved.append(svg_path)
    plt.close(fig)
    print(f"[SAVED] {filename_stem}: " + ", ".join(p.name for p in saved))
    return tuple(saved)
