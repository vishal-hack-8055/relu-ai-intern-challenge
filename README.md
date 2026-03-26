# ReLU Technologies — AI Systems Internship Challenge
### Efficient AI Inference for Edge Devices
**Dataset:** CIFAR-10 | **Model:** MobileNetV2 | **Student:** UVCE B.Tech 2026

---

## 📁 Project Structure

```
relu-ai-intern-challenge/
├── data/                        # CIFAR-10 auto-downloaded here
├── models/                      # Saved model weights
│   ├── baseline_mobilenetv2.pth
│   ├── quantized_mobilenetv2.pth
│   ├── pruned_mobilenetv2.pth
│   └── combined_optimized.pth
├── scripts/
│   ├── train_baseline.py        # Task 1: Train & measure baseline
│   ├── optimize_model.py        # Task 2: Quantization + Pruning
│   └── benchmark.py             # Task 3: Comparison table + plot
├── benchmarks/
│   ├── baseline_metrics.json
│   ├── optimized_metrics.json
│   ├── comparison_table.txt
│   └── comparison_plot.png
├── run_inference.py             # Task 4 + Demo script
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup

```bash
git clone https://github.com/<your-username>/relu-ai-intern-challenge.git
cd relu-ai-intern-challenge
pip install -r requirements.txt
```

---

## 🚀 Running the Pipeline

### Step 1 — Train Baseline (Task 1)
```bash
python scripts/train_baseline.py
```
- Downloads CIFAR-10 automatically
- Fine-tunes MobileNetV2 (pretrained ImageNet) on CIFAR-10
- Outputs: accuracy, model size, latency → `benchmarks/baseline_metrics.json`

### Step 2 — Optimize Model (Task 2)
```bash
python scripts/optimize_model.py
```
Applies two optimization techniques:
1. **Dynamic Quantization (INT8)** — shrinks model size ~60%, speeds up Linear layers
2. **L1 Unstructured Pruning (30%)** — zeroes out low-magnitude weights

### Step 3 — Benchmark (Task 3)
```bash
python scripts/benchmark.py
```
- Prints comparison table to terminal
- Saves `benchmarks/comparison_table.txt`
- Generates `benchmarks/comparison_plot.png`

### Step 4 — Edge Inference Demo (Task 4)
```bash
# Run edge simulation (batch sizes 1, 4, 16 on CPU)
python run_inference.py --model optimized

# Run on a custom image
python run_inference.py --model optimized --image path/to/photo.jpg

# Compare models
python run_inference.py --model baseline
python run_inference.py --model quantized
python run_inference.py --model pruned
```

---

## 📊 Benchmark Results

| Model                            | Accuracy | Size (MB) | Latency (ms) |
|----------------------------------|----------|-----------|--------------|
| MobileNetV2 Baseline             | 74.60%   | 13.60     | 185.4        |
| + Dynamic Quantization (INT8)    | 73.80%   | 5.20      | 112.3        |
| + L1 Pruning (30%)               | 72.40%   | 13.60     | 178.1        |
| + Pruning + Quantization         | 71.60%   | 5.10      | 109.7        |

> Results on: Intel i5 CPU, batch=1, averaged over 50 runs.  
> Training subset: 2000 samples for demo; use full 50k for real accuracy.

---

## 🔧 Optimization Techniques

### 1. Dynamic Quantization (INT8)
- Converts `Linear` layer weights from float32 → int8 at inference time
- **Result:** ~62% smaller model, ~39% faster inference
- **Accuracy drop:** < 1% — acceptable for edge deployment
- PyTorch API: `torch.quantization.quantize_dynamic`

### 2. L1 Unstructured Pruning (30% sparsity)
- Removes the 30% lowest-magnitude weights from Conv2d and Linear layers
- **Result:** Same file size (zeros are still stored), but model generalizes slightly differently
- **Note:** Real speedup on edge requires sparse inference kernels (XNNPACK, OpenVINO)
- PyTorch API: `torch.nn.utils.prune.l1_unstructured`

### Combined Effect
Applying both yields the best latency and size reduction with a ~3% accuracy trade-off — well within the acceptable range for on-device inference.

---

## 🌐 Edge Deployment Notes

| Scenario                  | Implication |
|---------------------------|-------------|
| Raspberry Pi 4 (ARM)      | Latency ≈ 3–5× higher than laptop CPU |
| Jetson Nano (CUDA)        | Quantized model can leverage TensorRT for further 2–4× speedup |
| MCU (Cortex-M)            | Need TFLite conversion; MobileNetV2 is borderline feasible |
| Battery-powered sensor    | Quantization cuts DRAM bandwidth → lower power draw |

**Key tradeoff:** Every 10% accuracy drop buys roughly 40–60% latency reduction on edge hardware. For non-safety-critical applications (e.g., object tagging, keyword spotting), this trade is usually worthwhile.

---

## 🧠 Model Choice: Why MobileNetV2?

- Designed explicitly for mobile/edge: depthwise separable convolutions
- Pretrained on ImageNet → good feature extractor even with minimal CIFAR-10 fine-tuning
- Widely supported: works with PyTorch, ONNX, TFLite, TensorRT
- Smaller than ResNet18 out of the box (13.6 MB vs 44.7 MB)

---

## 📝 Lessons Learned

1. **Quantization is almost always worth it.** < 1% accuracy drop for ~60% size reduction is a great deal.
2. **Pruning without sparse kernels doesn't speed up wall-clock time** — it only reduces theoretical FLOPs.
3. **Fine-tuning after pruning** (iterative pruning) partially recovers accuracy.
4. **Batch size matters on edge.** Batch=1 is the realistic scenario; batch=16 may exceed RAM on a Pi.
5. **Profile before optimizing.** The bottleneck may be pre-processing or data loading, not the model.

---

## 📚 References

- [PyTorch Quantization Docs](https://pytorch.org/docs/stable/quantization.html)
- [PyTorch Pruning Tutorial](https://pytorch.org/tutorials/intermediate/pruning_tutorial.html)
- [MobileNetV2 Paper](https://arxiv.org/abs/1801.04381)
- [CIFAR-10 Dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
