# MobileNetV2 Quantization-Aware Training (QAT) for OpenVINO

OpenVINO itself is an **inference runtime**, not a training framework. To train and quantize a model for OpenVINO, the standard workflow pairs **PyTorch** with Intel's **NNCF (Neural Network Compression Framework)**:

1. **Train FP32 baseline** (`MobileNetV2`) in PyTorch.
2. **Initialize quantization ranges** with `nncf.quantize(...)` on a small calibration subset (inserts fake-quantization nodes into the PyTorch graph).
3. **Fine-tune with QAT** using a lower learning rate (`--qat-lr`). During backprop, gradients pass through rounding via the **Straight-Through Estimator (STE)** so the model adapts to INT8 rounding noise—especially helpful for MobileNet's depthwise separable convolutions.
4. **Export both models** to OpenVINO IR (`.xml` + `.bin`) via `ov.convert_model` and `ov.save_model`.
5. **Benchmark both** in OpenVINO Runtime on identical validation preprocessing, measuring accuracy delta, disk size, compression ratio, and batch-size-1 latency.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r experiments/openvino_mobilenet_qat/requirements.txt
```

## Run

Quick offline smoke test with synthetic data:

```bash
python3 experiments/openvino_mobilenet_qat/train_and_quantize.py \
  --synthetic --epochs 1 --qat-epochs 1 --warmup-runs 3 --bench-runs 10
```

Train on CIFAR-10 with ImageNet-pretrained MobileNetV2 weights:

```bash
python3 experiments/openvino_mobilenet_qat/train_and_quantize.py \
  --pretrained --epochs 5 --qat-epochs 3 --batch-size 64
```

Exported IR files are written to `artifacts/openvino_mobilenet_qat/` (gitignored).

## Key Knobs to Experiment With

- `--epochs` vs. `--qat-epochs`: how much fine-tuning recovers accuracy after calibration.
- `--qat-lr`: typically 5–10× lower than the FP32 training LR so quantization scales and weights settle gently.
- `--calibration-samples`: how many samples are used to initialize min/max ranges before QAT starts.
- `--ov-device`: target OpenVINO device (`CPU`, `GPU`, `AUTO`).
