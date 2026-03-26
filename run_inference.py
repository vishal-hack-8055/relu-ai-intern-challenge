"""
Task 4: Edge Simulation + Demo Inference Script
Usage:
    python run_inference.py --model baseline
    python run_inference.py --model optimized
    python run_inference.py --model optimized --image path/to/image.jpg
"""

import os
import time
import argparse
import torch
import torchvision.transforms as transforms
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from PIL import Image
import numpy as np

DEVICE    = torch.device("cpu")    # Edge: CPU only
MODEL_DIR = "./models"
DATA_DIR  = "./data"

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# ──────────────────────────────────────────────
# Model loader
# ──────────────────────────────────────────────
def load_model(model_type: str):
    m = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
    m.classifier[1] = torch.nn.Linear(m.last_channel, 10)

    if model_type == "baseline":
        path = os.path.join(MODEL_DIR, "baseline_mobilenetv2.pth")
        label = "Baseline MobileNetV2"

    elif model_type == "quantized":
        path = os.path.join(MODEL_DIR, "quantized_mobilenetv2.pth")
        label = "Quantized (INT8) MobileNetV2"

    elif model_type == "pruned":
        path = os.path.join(MODEL_DIR, "pruned_mobilenetv2.pth")
        label = "Pruned (30%) MobileNetV2"

    elif model_type == "optimized":          # default "best" = combined
        path = os.path.join(MODEL_DIR, "combined_optimized.pth")
        label = "Optimized (Pruned + Quantized) MobileNetV2"

    else:
        raise ValueError(f"Unknown model type: {model_type}")

    if os.path.exists(path):
        m.load_state_dict(torch.load(path, map_location=DEVICE))
        print(f"[✓] Loaded: {label} from {path}")
    else:
        print(f"[!] Weights not found at {path}. Using pretrained ImageNet weights.")
        print("    Run scripts/train_baseline.py and scripts/optimize_model.py first.")

    m.eval()
    return m, label


# ──────────────────────────────────────────────
# Preprocessing
# ──────────────────────────────────────────────
preprocess = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2023, 0.1994, 0.2010)),
])


def run_on_image(model, image_path):
    img = Image.open(image_path).convert("RGB")
    inp = preprocess(img).unsqueeze(0)

    latencies = []
    with torch.no_grad():
        for _ in range(20):
            t0 = time.perf_counter()
            out = model(inp)
            latencies.append((time.perf_counter() - t0) * 1000)

    probs = torch.softmax(out, dim=1)[0]
    top5  = probs.topk(5)

    print(f"\n{'='*45}")
    print(f"Image         : {image_path}")
    print(f"Avg latency   : {np.mean(latencies):.2f} ms  (batch=1, CPU)")
    print(f"\nTop-5 predictions:")
    for score, idx in zip(top5.values, top5.indices):
        cls = CIFAR10_CLASSES[idx.item()] if idx.item() < len(CIFAR10_CLASSES) else f"class_{idx.item()}"
        print(f"  {cls:<15} {score.item()*100:6.2f}%")
    print(f"{'='*45}")


def run_edge_simulation(model, label):
    """Simulate edge inference: batch=1, batch=4, batch=16 on CPU."""
    print(f"\n{'='*55}")
    print(f"EDGE SIMULATION — {label}")
    print(f"Device: CPU only (simulates Raspberry Pi / Jetson Nano)")
    print(f"{'='*55}")

    for batch in [1, 4, 16]:
        dummy = torch.randn(batch, 3, 224, 224)

        # warm-up
        for _ in range(3):
            with torch.no_grad():
                model(dummy)

        times = []
        for _ in range(30):
            t0 = time.perf_counter()
            with torch.no_grad():
                model(dummy)
            times.append((time.perf_counter() - t0) * 1000)

        avg   = np.mean(times)
        per_i = avg / batch
        print(f"  Batch size {batch:>2} | Total: {avg:7.2f} ms | Per image: {per_i:7.2f} ms")

    print(f"\nEdge Tradeoff Notes:")
    print("  • Larger batches → better throughput but higher memory pressure")
    print("  • On real edge HW (Pi 4), latency ≈ 3-5× higher than laptop CPU")
    print("  • Quantization reduces DRAM bandwidth → significant speedup on MCUs")
    print("  • Pruning alone won't speed up unless sparse kernels are used (XNNPACK)")
    print(f"{'='*55}")


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="ReLU Tech AI Internship — Edge Inference Demo"
    )
    parser.add_argument("--model", type=str, default="optimized",
                        choices=["baseline", "quantized", "pruned", "optimized"],
                        help="Which model variant to run")
    parser.add_argument("--image", type=str, default=None,
                        help="Path to a custom image (optional)")
    args = parser.parse_args()

    model, label = load_model(args.model)

    if args.image:
        run_on_image(model, args.image)
    else:
        run_edge_simulation(model, label)
