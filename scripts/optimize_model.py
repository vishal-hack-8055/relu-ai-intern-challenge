"""
Task 2: Model Optimization
Applies two techniques:
  1. Dynamic Quantization (INT8) — reduces model size & speeds up CPU inference
  2. L1 Unstructured Pruning     — removes low-magnitude weights
"""

import os
import time
import json
import copy
import torch
import torch.nn.utils.prune as prune
import torchvision
import torchvision.transforms as transforms
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
import numpy as np

DEVICE    = torch.device("cpu")
DATA_DIR  = "./data"
MODEL_DIR = "./models"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs("benchmarks", exist_ok=True)

# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────
transform = transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2023, 0.1994, 0.2010)),
])

testset = torchvision.datasets.CIFAR10(root=DATA_DIR, train=False,
                                       download=True, transform=transform)
testset.data    = testset.data[:500]
testset.targets = testset.targets[:500]
testloader = torch.utils.data.DataLoader(testset, batch_size=32,
                                         shuffle=False, num_workers=0)


def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            total  += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    return 100.0 * correct / total


def measure_latency(model, n=50):
    model.eval()
    dummy = torch.randn(1, 3, 224, 224)
    for _ in range(5):           # warm-up
        model(dummy)
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        with torch.no_grad():
            model(dummy)
        times.append((time.perf_counter() - t0) * 1000)
    return round(float(np.mean(times)), 2)


def model_size_mb(path):
    return round(os.path.getsize(path) / (1024 ** 2), 2)


# ──────────────────────────────────────────────
# Load baseline weights
# ──────────────────────────────────────────────
def load_model():
    m = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
    m.classifier[1] = torch.nn.Linear(m.last_channel, 10)
    baseline_path = os.path.join(MODEL_DIR, "baseline_mobilenetv2.pth")
    if os.path.exists(baseline_path):
        m.load_state_dict(torch.load(baseline_path, map_location=DEVICE))
        print("Loaded fine-tuned baseline weights.")
    else:
        print("WARNING: No fine-tuned weights found. Using ImageNet pretrained head only.")
    m.eval()
    return m


# ══════════════════════════════════════════════
# TECHNIQUE 1: Dynamic Quantization (INT8)
# ══════════════════════════════════════════════
print("\n" + "="*55)
print("TECHNIQUE 1: Dynamic Quantization (INT8)")
print("="*55)

model_q = load_model()

# Apply dynamic quantization to all Linear layers
quantized_model = torch.quantization.quantize_dynamic(
    model_q,
    {torch.nn.Linear},   # quantize these layer types
    dtype=torch.qint8
)

acc_q = evaluate(quantized_model, testloader)
lat_q = measure_latency(quantized_model)

quant_path = os.path.join(MODEL_DIR, "quantized_mobilenetv2.pth")
torch.save(quantized_model.state_dict(), quant_path)
size_q = model_size_mb(quant_path)

print(f"  Accuracy : {acc_q:.2f}%")
print(f"  Size     : {size_q} MB")
print(f"  Latency  : {lat_q} ms")

metrics_q = {
    "model": "MobileNetV2 + Dynamic Quantization",
    "accuracy": round(acc_q, 2),
    "size_mb": size_q,
    "latency_ms": lat_q,
}


# ══════════════════════════════════════════════
# TECHNIQUE 2: L1 Unstructured Pruning (30%)
# ══════════════════════════════════════════════
print("\n" + "="*55)
print("TECHNIQUE 2: L1 Unstructured Pruning (30% sparsity)")
print("="*55)

model_p = load_model()

PRUNE_AMOUNT = 0.30   # remove 30% of lowest-magnitude weights

# Prune all Conv2d and Linear layers
for module in model_p.modules():
    if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
        prune.l1_unstructured(module, name="weight", amount=PRUNE_AMOUNT)
        prune.remove(module, "weight")   # make pruning permanent

acc_p = evaluate(model_p, testloader)
lat_p = measure_latency(model_p)

prune_path = os.path.join(MODEL_DIR, "pruned_mobilenetv2.pth")
torch.save(model_p.state_dict(), prune_path)
size_p = model_size_mb(prune_path)

print(f"  Accuracy : {acc_p:.2f}%")
print(f"  Size     : {size_p} MB")
print(f"  Latency  : {lat_p} ms")

metrics_p = {
    "model": "MobileNetV2 + L1 Pruning (30%)",
    "accuracy": round(acc_p, 2),
    "size_mb": size_p,
    "latency_ms": lat_p,
}


# ══════════════════════════════════════════════
# COMBINED: Pruning + Quantization
# ══════════════════════════════════════════════
print("\n" + "="*55)
print("COMBINED: Pruning + Quantization")
print("="*55)

combined = torch.quantization.quantize_dynamic(
    copy.deepcopy(model_p),
    {torch.nn.Linear},
    dtype=torch.qint8
)

acc_c = evaluate(combined, testloader)
lat_c = measure_latency(combined)

combined_path = os.path.join(MODEL_DIR, "combined_optimized.pth")
torch.save(combined.state_dict(), combined_path)
size_c = model_size_mb(combined_path)

print(f"  Accuracy : {acc_c:.2f}%")
print(f"  Size     : {size_c} MB")
print(f"  Latency  : {lat_c} ms")

metrics_c = {
    "model": "MobileNetV2 + Pruning + Quantization",
    "accuracy": round(acc_c, 2),
    "size_mb": size_c,
    "latency_ms": lat_c,
}

# Save all optimized metrics
all_metrics = {
    "quantized": metrics_q,
    "pruned": metrics_p,
    "combined": metrics_c,
}
with open("benchmarks/optimized_metrics.json", "w") as f:
    json.dump(all_metrics, f, indent=2)

print("\n✓ All optimized metrics saved to benchmarks/optimized_metrics.json")
