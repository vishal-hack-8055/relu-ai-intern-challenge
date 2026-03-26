"""
Task 1: Baseline Model Training on CIFAR-10
Trains MobileNetV2 (pretrained) and measures size, latency, accuracy.
"""

import os
import time
import torch
import torchvision
import torchvision.transforms as transforms
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
import numpy as np

DEVICE = torch.device("cpu")   # Edge simulation: CPU only
DATA_DIR = "./data"
MODEL_DIR = "./models"
os.makedirs(MODEL_DIR, exist_ok=True)

# ──────────────────────────────────────────────
# 1. Data
# ──────────────────────────────────────────────
transform = transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2023, 0.1994, 0.2010)),
])

trainset = torchvision.datasets.CIFAR10(root=DATA_DIR, train=True,
                                        download=True, transform=transform)
testset  = torchvision.datasets.CIFAR10(root=DATA_DIR, train=False,
                                        download=True, transform=transform)

# Small subset for quick demo (remove [:2000] for full training)
trainset.data = trainset.data[:2000]
trainset.targets = trainset.targets[:2000]
testset.data  = testset.data[:500]
testset.targets = testset.targets[:500]

trainloader = torch.utils.data.DataLoader(trainset, batch_size=32,
                                          shuffle=True, num_workers=0)
testloader  = torch.utils.data.DataLoader(testset,  batch_size=32,
                                          shuffle=False, num_workers=0)

# ──────────────────────────────────────────────
# 2. Model: MobileNetV2 pretrained → fine-tune head on CIFAR-10
# ──────────────────────────────────────────────
model = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
model.classifier[1] = torch.nn.Linear(model.last_channel, 10)
model = model.to(DEVICE)

# Freeze backbone, only train classifier
for name, param in model.named_parameters():
    if "classifier" not in name:
        param.requires_grad = False

optimizer = torch.optim.Adam(model.classifier.parameters(), lr=1e-3)
criterion = torch.nn.CrossEntropyLoss()

# ──────────────────────────────────────────────
# 3. Training (1 epoch for demo — increase for real submission)
# ──────────────────────────────────────────────
print("=== Training baseline model ===")
model.train()
for epoch in range(1):
    running_loss = 0.0
    for i, (inputs, labels) in enumerate(trainloader):
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    print(f"Epoch {epoch+1} | Loss: {running_loss/len(trainloader):.4f}")

# ──────────────────────────────────────────────
# 4. Evaluate accuracy
# ──────────────────────────────────────────────
def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    return 100.0 * correct / total

accuracy = evaluate(model, testloader)
print(f"Baseline Accuracy: {accuracy:.2f}%")

# ──────────────────────────────────────────────
# 5. Measure model size
# ──────────────────────────────────────────────
baseline_path = os.path.join(MODEL_DIR, "baseline_mobilenetv2.pth")
torch.save(model.state_dict(), baseline_path)
size_mb = os.path.getsize(baseline_path) / (1024 ** 2)
print(f"Baseline Model Size: {size_mb:.2f} MB")

# ──────────────────────────────────────────────
# 6. Measure inference latency (CPU, batch=1)
# ──────────────────────────────────────────────
model.eval()
dummy_input = torch.randn(1, 3, 224, 224).to(DEVICE)

# Warm-up
for _ in range(5):
    _ = model(dummy_input)

latencies = []
for _ in range(50):
    t0 = time.perf_counter()
    with torch.no_grad():
        _ = model(dummy_input)
    latencies.append((time.perf_counter() - t0) * 1000)

avg_latency = np.mean(latencies)
print(f"Baseline Avg Inference Latency: {avg_latency:.2f} ms")

# Save metrics for benchmarking
import json
metrics = {
    "model": "MobileNetV2 (Baseline)",
    "accuracy": round(accuracy, 2),
    "size_mb": round(size_mb, 2),
    "latency_ms": round(avg_latency, 2),
}
with open("benchmarks/baseline_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("\nBaseline metrics saved to benchmarks/baseline_metrics.json")
print(metrics)
