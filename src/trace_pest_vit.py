"""Trace and optimize Pest ViT (DeiT-Tiny) to TorchScript format.

Target: checkpoints/optimized/pest_vit/pest_vit_traced.pt
"""

import sys
import time
from pathlib import Path

import timm
import torch

PROJECT_ROOT = Path("C:/Users/ASUS/Desktop/Weed_Pest_ViT")
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "pest_vit" / "best_model.pth"
OPTIMIZED_DIR = PROJECT_ROOT / "checkpoints" / "optimized" / "pest_vit"
OPTIMIZED_DIR.mkdir(parents=True, exist_ok=True)
TRACED_OUTPUT_PATH = OPTIMIZED_DIR / "pest_vit_traced.pt"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def trace_pest_vit():
    print("=" * 70, flush=True)
    print("  TRACING PEST ViT (DeiT-Tiny Patch16-224) TO TORCHSCRIPT", flush=True)
    print("=" * 70, flush=True)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found at {CHECKPOINT_PATH}")

    ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu")
    num_classes = ckpt.get("num_classes", len(ckpt.get("class_names", [])))
    print(f"Loading checkpoint from {CHECKPOINT_PATH} (Classes: {num_classes})...", flush=True)

    model = timm.create_model("deit_tiny_patch16_224", pretrained=False, num_classes=num_classes)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    model = model.to(DEVICE)

    dummy_input = torch.randn(1, 3, 224, 224, device=DEVICE)

    with torch.no_grad():
        eager_out = model(dummy_input)

    print("Tracing with torch.jit.trace at (1, 3, 224, 224)...", flush=True)
    traced_model = torch.jit.trace(model, dummy_input)

    with torch.no_grad():
        traced_out = traced_model(dummy_input)

    mae = (eager_out - traced_out).abs().mean().item()
    max_diff = (eager_out - traced_out).abs().max().item()
    top1_match = eager_out.argmax(dim=-1).item() == traced_out.argmax(dim=-1).item()

    print(f"Numerical Verification:", flush=True)
    print(f"  Top-1 Class Match: {'YES' if top1_match else 'NO'}", flush=True)
    print(f"  Mean Absolute Error: {mae:.8f}", flush=True)
    print(f"  Max Absolute Difference: {max_diff:.8f}", flush=True)

    if not top1_match or mae > 1e-4:
        raise RuntimeError("TorchScript tracing numerical verification failed!")

    torch.jit.save(traced_model, str(TRACED_OUTPUT_PATH))
    file_size_mb = TRACED_OUTPUT_PATH.stat().st_size / (1024**2)
    print(f"Saved traced model to {TRACED_OUTPUT_PATH} ({file_size_mb:.2f} MB)", flush=True)

    loaded_model = torch.jit.load(str(TRACED_OUTPUT_PATH), map_location=DEVICE)
    with torch.no_grad():
        reloaded_out = loaded_model(dummy_input)
    reloaded_mae = (eager_out - reloaded_out).abs().mean().item()
    print(f"Reload verification MAE: {reloaded_mae:.8f}", flush=True)

    for _ in range(20):
        _ = model(dummy_input)
        _ = loaded_model(dummy_input)

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(100):
        _ = model(dummy_input)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    eager_time = (time.perf_counter() - t0) / 100 * 1000

    t0 = time.perf_counter()
    for _ in range(100):
        _ = loaded_model(dummy_input)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    traced_time = (time.perf_counter() - t0) / 100 * 1000

    print(f"\nLatency Benchmark (Batch=1, 100 runs):", flush=True)
    print(f"  Eager PyTorch: {eager_time:.2f} ms", flush=True)
    print(f"  TorchScript:   {traced_time:.2f} ms", flush=True)
    print(f"  Speedup:       {eager_time / traced_time:.2f}x", flush=True)
    print("\nPest TorchScript tracing completed successfully!", flush=True)


if __name__ == "__main__":
    trace_pest_vit()
