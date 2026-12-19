# AGENTS.md

## Core Objective

This repository exists to **learn, implement, compare, and understand quantization techniques for small vision models**. Every experiment, script, notebook, and note should prioritize clarity, intuition, and reproducible measurement over premature optimization or production boilerplate.

## Scope & Topics to Explore

- **Target models**: Small/compact vision models (e.g., MobileNet, ShuffleNet, EfficientNet-Lite/B0, ResNet-18, TinyViT, DeiT-Tiny, MobileViT, lightweight detectors/segmenters).
- **Quantization paradigms**:
  - Post-Training Quantization (PTQ): dynamic, static (with calibration), and weight-only.
  - Quantization-Aware Training (QAT): fake quantization, straight-through estimator (STE), fine-tuning schedules.
  - Precision & formats: FP32 (baseline), FP16 / BF16, INT8, INT4 / sub-8-bit (where relevant).
  - Granularity & mapping: per-tensor vs. per-channel (and per-group), symmetric vs. asymmetric, affine scaling and zero-point math.
  - Sensitivity & mixed precision: layer-wise error analysis, keeping sensitive layers (e.g., first/last conv, attention/softmax/LayerNorm) in higher precision.
  - Calibration techniques: min-max, percentile, entropy/KL-divergence, MSE.
  - Architecture-specific pitfalls: depthwise separable convolutions, BatchNorm folding, residual additions, ViT activation outliers.
- **Tooling & runtimes** (use whichever best fits the experiment):
  - PyTorch (`torchao`, `torch.ao.quantization`, or from-scratch educational implementations).
  - Export/inference comparison where useful (e.g., ONNX Runtime, OpenVINO, LiteRT/TFLite, ExecuTorch, TensorRT).

## Repository Conventions

This repository starts minimal. As content is added, keep the structure simple and organized:

- `experiments/` or `notebooks/`: Self-contained learning experiments (one technique or comparison per folder/notebook).
- `src/`: Reusable helpers (model loading, calibration data loaders, evaluation, benchmarking, quantization utilities).
- `notes/`: Concise conceptual write-ups, paper takeaways, math derivations, and observed gotchas.
- Do **not** commit large model checkpoints, exported weights, or downloaded datasets (keep them ignored via `.gitignore`).

## Experimentation Standards

When adding or modifying a quantization experiment:

1. **Always include an FP32 baseline** measured on the exact same dataset split, preprocessing, device, and runtime settings.
2. **Report meaningful trade-offs**, not just one number:
   - Task metric (e.g., Top-1/Top-5 accuracy, mAP, mIoU) and delta vs. baseline.
   - Model size on disk (MB) and theoretical compression ratio.
   - Inference latency (with warmup, multiple runs, and device/thread notes).
   - Peak memory usage when relevant.
3. **Ensure reproducibility**:
   - Fix random seeds where applicable.
   - Record key hyperparameters (bit-width, scheme, calibration sample count/method, runtime backend, library versions).
4. **Separate concepts clearly**: Keep from-scratch educational quantization code easy to read and verify against framework implementations.

## Guidelines for AI Agents

- **Optimize for learning**: Explain the *why* behind quantization choices, math, and accuracy/speed trade-offs—not just what code changed.
- **Keep it minimal and modular**: Prefer small, readable scripts over heavy frameworks or unnecessary abstractions.
- **Avoid machine-specific assumptions**: Do not hardcode absolute paths; detect CPU/GPU availability gracefully and fall back cleanly.
- **Validate what you build**: Run scripts/checks on a small sample or sanity test when feasible, and report what was actually executed vs. not tested.
- **Update docs sparingly**: Keep `README.md` and `AGENTS.md` aligned with the repository as real structure and tooling emerge; do not document unimplemented files as if they exist.
