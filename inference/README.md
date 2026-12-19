# Inference

Simple script to load an exported OpenVINO IR model (`.xml` + `.bin`), run inference, and print the outputs in the terminal.

## Usage

Run with the default MobileNetV2 FP32 model and a deterministic synthetic input:

```bash
python3 inference/run_inference.py
```

Run on a specific model (for example the QAT INT8 model):

```bash
python3 inference/run_inference.py \
  --model experiments/openvino_mobilenet_qat/artifacts/openvino_mobilenet_qat/mobilenet_v2_qat_int8.xml
```

Run on a real image (requires `pillow`):

```bash
python3 inference/run_inference.py \
  --model experiments/openvino_mobilenet_qat/artifacts/openvino_mobilenet_qat/mobilenet_v2_fp32.xml \
  --image path/to/image.jpg \
  --device CPU
```
