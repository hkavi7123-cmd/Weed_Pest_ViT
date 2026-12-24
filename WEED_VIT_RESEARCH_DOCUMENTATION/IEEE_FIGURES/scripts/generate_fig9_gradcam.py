"""
Figure 9 Generator Script (Requires PyTorch/timm Execution Outside Restricted Sandbox)
Target Filename: fig9_gradcam_explainability.png (.pdf, .svg)

STATUS IN THIS SESSION:
- No pre-saved Grad-CAM PNG outputs exist in the repository.
- Inside the sandbox environment, `import torch` fails with:
  OSError: [WinError 4551] An Application Control policy has blocked this file (torch\\lib\\torch.dll).
- Per strict scientific integrity rules, NO synthetic or illustrative heatmaps were fabricated.

To generate Figure 9 in an unrestricted local terminal, run:
  .venv\\Scripts\\python.exe WEED_VIT_RESEARCH_DOCUMENTATION\\IEEE_FIGURES\\scripts\\generate_fig9_gradcam.py
"""

import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ieee_style import apply_ieee_style, save_ieee_figure, IEEE_DOUBLE_COL_W


def main() -> None:
    import timm
    import torch
    from torchvision import transforms
    from src.vit_explainability import generate_vit_gradcam, overlay_vit_heatmap

    apply_ieee_style()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(PROJECT_ROOT / "checkpoints/weed/class_names.json", "r", encoding="utf-8") as f:
        class_names = json.load(f)

    # Load Experiment 1 EMA Champion Checkpoint (or Stage 9 Deployed Default)
    ckpt_path = PROJECT_ROOT / "checkpoints/weed_optimization/exp1_ema/best_model.pth"
    model = timm.create_model("deit_tiny_patch16_224", pretrained=False, num_classes=len(class_names))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    tf = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # Representative held-out test samples (high-accuracy & difficult broadleaf/grass classes)
    sample_classes = [
        "7.Bilayat_(Mexicana_Argemone)",
        "0.Kena_(Commplina_benghalensio)",
        "2.Lamber_Quarter_plant(Chenopodium )",
        "9.Digitaria_SP_(Digitaria Sanguinalis )",
    ]

    fig, axes = plt.subplots(len(sample_classes), 3, figsize=(IEEE_DOUBLE_COL_W, 6.8))
    col_titles = ["Original Held-Out Test Image", "ViT Grad-CAM (14x14 Blocks[-1].norm1)", "Heatmap Overlay (alpha=0.5)"]

    for r_idx, cls_name in enumerate(sample_classes):
        cls_dir = PROJECT_ROOT / "data/processed/weed/test" / cls_name
        img_path = sorted(cls_dir.glob("*.png"))[0]
        orig_pil = Image.open(img_path).convert("RGB")
        inp = tf(orig_pil).unsqueeze(0)

        cam_np, pred_idx, conf = generate_vit_gradcam(model, inp, target_class_idx=None, device=device)
        overlay_pil = overlay_vit_heatmap(orig_pil, cam_np, alpha=0.5, colormap_name="jet")

        axes[r_idx, 0].imshow(orig_pil)
        axes[r_idx, 1].imshow(cam_np, cmap="jet", vmin=0.0, vmax=1.0)
        axes[r_idx, 2].imshow(overlay_pil)

        axes[r_idx, 0].set_ylabel(cls_name.split("(")[0].strip(), fontsize=7.5, fontweight="bold")
        axes[r_idx, 2].set_xlabel(f"Pred: {class_names[pred_idx].split('(')[0].strip()} ({conf*100:.1f}%)", fontsize=6.8)

        for c_idx in range(3):
            axes[r_idx, c_idx].set_xticks([])
            axes[r_idx, c_idx].set_yticks([])
            if r_idx == 0:
                axes[r_idx, c_idx].set_title(col_titles[c_idx], fontsize=8.0, pad=5)

    fig.tight_layout(pad=0.5)
    save_ieee_figure(fig, "fig9_gradcam_explainability")


if __name__ == "__main__":
    main()
