"""Trace and optimize Weed ViT (DeiT-Tiny) to TorchScript format.

Target: checkpoints/optimized/weed_vit/weed_vit_traced.pt
"""

import sys
import time
from pathlib import Path

import timm
import torch

PROJECT_ROOT = Path("C:/Users/ASUS/Desktop/Weed_Pest_ViT")
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "weed_vit" / "best_model.pth"
OPTIMIZED_DIR = PROJECT_ROOT / "checkpoints" / "optimized" / "weed_vit"
OPTIMIZED_DIR.mkdir(parents=True, exist_ok=True)
TRACED_OUTPUT_PATH = OPTIMIZED_DIR / "weed_vit_traced.pt"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def trace_weed_vit():
    print("=" * 70)
    print("  TRACING WEED ViT (DeiT-Tiny Patch16-224) TO TORCHSCRIPT")
    print("=" * 70)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found at {CHECKPOINT_PATH}")

    # Load eager model
    ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu")
    num_classes = ckpt.get("num_classes", len(ckpt.get("class_names", [])))
    print(f"Loading checkpoint from {CHECKPOINT_PATH} (Classes: {num_classes})...")

    model = timm.create_model("deit_tiny_patch16_224", pretrained=False, num_classes=num_classes)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    model = model.to(DEVICE)

    # Create dummy input
    dummy_input = torch.randn(1, 3, 224, 224, device=DEVICE)

    # 1. Measure eager baseline
    with torch.no_grad():
        eager_out = model(dummy_input)

    # 2. Trace
    print("Tracing with torch.jit.trace at (1, 3, 224, 224)...")
    traced_model = torch.jit.trace(model, dummy_input)

    # 3. Verify numerical parity
    with torch.no_grad():
        traced_out = traced_model(dummy_input)

    mae = (eager_out - traced_out).abs().mean().item()
    max_diff = (eager_out - traced_out).abs().max().item()
    top1_match = eager_out.argmax(dim=-1).item() == traced_out.argmax(dim=-1).item()

    print(f"Numerical Verification:")
    print(f"  Top-1 Class Match: {'YES' if top1_match else 'NO'}")
    print(f"  Mean Absolute Error: {mae:.8f}")
    print(f"  Max Absolute Difference: {max_diff:.8f}")

    if not top1_match or mae > 1e-4:
        raise RuntimeError("TorchScript tracing numerical verification failed!")

    # 4. Save traced model
    torch.jit.save(traced_model, str(TRACED_OUTPUT_PATH))
    file_size_mb = TRACED_OUTPUT_PATH.stat().st_size / (1024**2)
    print(f"Saved traced model to {TRACED_OUTPUT_PATH} ({file_size_mb:.2f} MB)")

    # 5. Reload and test
    loaded_model = torch.jit.load(str(TRACED_OUTPUT_PATH), map_location=DEVICE)
    with torch.no_grad():
        reloaded_out = loaded_model(dummy_input)
    reloaded_mae = (eager_out - reloaded_out).abs().mean().item()
    print(f"Reload verification MAE: {reloaded_mae:.8f}")

    # 6. Benchmark speed
    # Warmup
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

    print(f"\nLatency Benchmark (Batch=1, 100 runs):")
    print(f"  Eager PyTorch: {eager_time:.2f} ms")
    print(f"  TorchScript:   {traced_time:.2f} ms")
    print(f"  Speedup:       {eager_time / traced_time:.2f}x")
    print("\nTorchScript tracing completed successfully!")


if __name__ == "__main__":
    trace_weed_vit()
