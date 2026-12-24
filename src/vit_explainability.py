"""Vision Transformer Explainability Module (ViT Grad-CAM & Attention Mapping).

Provides explainable AI for Vision Transformers by extracting token activations
from the final transformer block and reconstructing spatial salience heatmaps.
"""

from typing import Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def generate_vit_gradcam(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    target_class_idx: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, int, float]:
    """Generate a Grad-CAM heatmap for a Vision Transformer (DeiT / ViT).

    Args:
        model: Vision Transformer model (in eval mode).
        input_tensor: Tensor of shape (1, 3, 224, 224).
        target_class_idx: Target class index. If None, uses top predicted class.
        device: Torch device.

    Returns:
        cam_normalized: 2D numpy array of shape (224, 224) in range [0, 1].
        pred_idx: Predicted class index.
        confidence: Confidence probability for predicted class.
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    input_tensor = input_tensor.to(device).requires_grad_(True)

    activations = []
    gradients = []

    def forward_hook(module, inp, out):
        activations.append(out)

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    # Target the normalization layer of the final transformer block
    if hasattr(model, "blocks") and len(model.blocks) > 0:
        target_layer = model.blocks[-1].norm1
    elif hasattr(model, "norm"):
        target_layer = model.norm
    else:
        raise ValueError("Model does not expose standard transformer blocks or norm layers.")

    handle_fwd = target_layer.register_forward_hook(forward_hook)
    handle_bwd = target_layer.register_full_backward_hook(backward_hook)

    try:
        logits = model(input_tensor)
        probs = F.softmax(logits, dim=-1)

        pred_idx = logits.argmax(dim=-1).item()
        confidence = probs[0, pred_idx].item()

        if target_class_idx is None:
            target_class_idx = pred_idx

        model.zero_grad()
        score = logits[0, target_class_idx]
        score.backward()

        if not activations or not gradients:
            raise RuntimeError("Failed to capture ViT forward activations or backward gradients.")

        # Token separation: Token 0 is [CLS], Tokens 1:197 are spatial patch tokens (196 = 14x14)
        act = activations[0][:, 1:, :]  # [1, 196, 192]
        grad = gradients[0][:, 1:, :]   # [1, 196, 192]

        B, N, C = act.shape
        H = W = int(N**0.5)

        # Reshape to 2D spatial feature map: [1, C, H, W]
        act_spatial = act.permute(0, 2, 1).reshape(B, C, H, W)
        grad_spatial = grad.permute(0, 2, 1).reshape(B, C, H, W)

        # Grad-CAM formula: Channel weights = Global Average Pooling of gradients
        weights = grad_spatial.mean(dim=(2, 3), keepdim=True)
        cam = (weights * act_spatial).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        # Upsample to match input tensor resolution (e.g. 224x224)
        cam = F.interpolate(
            cam,
            size=(input_tensor.shape[2], input_tensor.shape[3]),
            mode="bilinear",
            align_corners=False,
        )
        cam_np = cam.squeeze().detach().cpu().numpy()

        # Min-max normalization
        val_range = cam_np.max() - cam_np.min()
        if val_range > 1e-8:
            cam_normalized = (cam_np - cam_np.min()) / val_range
        else:
            cam_normalized = np.zeros_like(cam_np)

        return cam_normalized, pred_idx, confidence

    finally:
        handle_fwd.remove()
        handle_bwd.remove()


def overlay_vit_heatmap(
    original_image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.5,
    colormap_name: str = "jet",
) -> Image.Image:
    """Overlay a normalized 2D heatmap on the original PIL image.

    Args:
        original_image: Original RGB PIL image.
        heatmap: 2D numpy array [0, 1].
        alpha: Heatmap blend opacity.
        colormap_name: Colormap ('jet', 'plasma', 'viridis').

    Returns:
        blended_pil: Blended RGB PIL Image.
    """
    import matplotlib

    orig_w, orig_h = original_image.size
    heatmap_resized = Image.fromarray((heatmap * 255).astype(np.uint8)).resize(
        (orig_w, orig_h), Image.Resampling.BILINEAR
    )
    heatmap_norm = np.array(heatmap_resized) / 255.0

    if hasattr(matplotlib, "colormaps"):
        cmap = matplotlib.colormaps.get(colormap_name, matplotlib.colormaps["viridis"])
    else:
        cmap = matplotlib.cm.get_cmap(colormap_name)
    colored_cam = cmap(heatmap_norm)[:, :, :3]  # RGB, range 0..1
    colored_cam = (colored_cam * 255).astype(np.uint8)

    orig_np = np.array(original_image.convert("RGB"))
    blended = (orig_np * (1.0 - alpha) + colored_cam * alpha).clip(0, 255).astype(np.uint8)

    return Image.fromarray(blended)
