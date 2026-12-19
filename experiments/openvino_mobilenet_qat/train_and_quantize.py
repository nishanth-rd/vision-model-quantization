"""MobileNetV2 FP32 training, NNCF Quantization-Aware Training (QAT),
and OpenVINO IR export + benchmarking.

OpenVINO itself is an inference runtime, not a training framework. The standard
training + quantization workflow for OpenVINO is:
  1. Train (or fine-tune) the FP32 model in PyTorch.
  2. Insert fake-quantization nodes via NNCF (nncf.quantize) using a small
     calibration subset to initialize scale/zero-point ranges.
  3. Fine-tune the fake-quantized model in PyTorch (QAT with STE) at a low LR.
  4. Export both FP32 and QAT INT8 models to OpenVINO IR (.xml + .bin).
  5. Evaluate and benchmark both models in OpenVINO Runtime on identical data.
"""

from __future__ import annotations

import argparse
import os
import random
import time
from pathlib import Path
from typing import Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train MobileNetV2 in PyTorch, apply NNCF QAT, and benchmark in OpenVINO."
    )
    parser.add_argument("--epochs", type=int, default=3, help="FP32 training epochs.")
    parser.add_argument("--qat-epochs", type=int, default=2, help="QAT fine-tuning epochs.")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size for train/eval.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate for FP32 training.")
    parser.add_argument(
        "--qat-lr",
        type=float,
        default=1e-4,
        help="Learning rate for QAT fine-tuning (typically 5-10x lower than FP32 LR).",
    )
    parser.add_argument(
        "--calibration-samples",
        type=int,
        default=256,
        help="Number of training images used by NNCF to initialize quantization ranges.",
    )
    parser.add_argument("--image-size", type=int, default=128, help="Input spatial resolution.")
    parser.add_argument("--num-classes", type=int, default=10, help="Number of output classes.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device for PyTorch training. OpenVINO benchmark runs on --ov-device.",
    )
    parser.add_argument(
        "--ov-device",
        type=str,
        default="CPU",
        help="Target device for OpenVINO Runtime benchmark (e.g. CPU, GPU, AUTO).",
    )
    parser.add_argument("--pretrained", action="store_true", help="Load ImageNet pretrained weights.")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use synthetic random data instead of downloading CIFAR-10 (for quick smoke tests).",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Dataset cache directory.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/openvino_mobilenet_qat"),
        help="Directory to save exported OpenVINO IR models.",
    )
    parser.add_argument("--warmup-runs", type=int, default=10, help="Warmup iterations for latency.")
    parser.add_argument("--bench-runs", type=int, default=50, help="Timed iterations for latency.")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str):
    import torch

    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(requested)


def build_dataloaders(args: argparse.Namespace) -> Tuple[object, object]:
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from torchvision import datasets, transforms

    if args.synthetic:
        g = torch.Generator().manual_seed(args.seed)
        train_x = torch.randn(256, 3, args.image_size, args.image_size, generator=g)
        train_y = torch.randint(0, args.num_classes, (256,), generator=g)
        val_x = torch.randn(128, 3, args.image_size, args.image_size, generator=g)
        val_y = torch.randint(0, args.num_classes, (128,), generator=g)
        train_ds = TensorDataset(train_x, train_y)
        val_ds = TensorDataset(val_x, val_y)
    else:
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)
        train_tf = transforms.Compose(
            [
                transforms.Resize((args.image_size, args.image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
        val_tf = transforms.Compose(
            [
                transforms.Resize((args.image_size, args.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
        train_ds = datasets.CIFAR10(root=args.data_dir, train=True, download=True, transform=train_tf)
        val_ds = datasets.CIFAR10(root=args.data_dir, train=False, download=True, transform=val_tf)

    num_workers = min(4, os.cpu_count() or 0) if not args.synthetic else 0
    pin_memory = not args.synthetic
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory
    )
    return train_loader, val_loader


def build_mobilenet_v2(num_classes: int, pretrained: bool):
    import torch.nn as nn
    from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

    weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = mobilenet_v2(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def train_one_epoch(model, loader, criterion, optimizer, device) -> float:
    model.train()
    running_loss = 0.0
    total = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        total += images.size(0)
    return running_loss / max(total, 1)


def evaluate_torch(model, loader, device) -> float:
    import torch

    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            preds = model(images).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return 100.0 * correct / max(total, 1)


def export_to_openvino(model, example_input, xml_path: Path, is_nncf_model: bool = False):
    import openvino as ov
    import torch

    xml_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.eval().cpu()
    if is_nncf_model:
        try:
            import nncf

            model_cpu = nncf.strip(model_cpu, do_copy=True).eval().cpu()
        except Exception as exc:
            print(f"Note: nncf.strip skipped ({exc}); exporting wrapped model directly.")
    example_cpu = example_input.cpu()

    with torch.no_grad():
        if hasattr(torch.jit, "trace"):
            ov_model = ov.convert_model(model_cpu, example_input=example_cpu)
        else:
            errors = []
            ov_model = None

            # PyTorch builds without torch.jit.trace: try torch.export first.
            if hasattr(torch, "export") and hasattr(torch.export, "export"):
                try:
                    batch_dim = torch.export.Dim("batch", min=1)
                    exported = torch.export.export(
                        model_cpu,
                        (example_cpu,),
                        dynamic_shapes=({0: batch_dim},),
                    )
                    ov_model = ov.convert_model(exported)
                except Exception as exc:
                    errors.append(f"torch.export (dynamic) failed: {exc}")
                    try:
                        exported = torch.export.export(model_cpu, (example_cpu,))
                        ov_model = ov.convert_model(exported)
                    except Exception as exc2:
                        errors.append(f"torch.export (static) failed: {exc2}")

            # Fall back to ONNX intermediate export if torch.export is unavailable or fails.
            if ov_model is None:
                onnx_path = xml_path.with_suffix(".onnx")
                try:
                    torch.onnx.export(
                        model_cpu,
                        example_cpu,
                        str(onnx_path),
                        input_names=["input"],
                        output_names=["output"],
                        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
                        opset_version=18,
                    )
                    ov_model = ov.convert_model(str(onnx_path))
                except Exception as exc:
                    hint = ""
                    if "onnxscript" in str(exc) or "No module named 'onnx'" in str(exc):
                        hint = " (install with: pip install onnx onnxscript)"
                    errors.append(f"ONNX fallback failed: {exc}{hint}")
                    raise RuntimeError(
                        "Failed to convert PyTorch model to OpenVINO IR "
                        "(torch.jit.trace is unavailable in this PyTorch build).\n"
                        + "\n".join(f"  - {err}" for err in errors)
                    ) from exc

    ov.save_model(ov_model, xml_path)
    return xml_path


def get_ir_size_mb(xml_path: Path) -> float:
    bin_path = xml_path.with_suffix(".bin")
    total_bytes = xml_path.stat().st_size + (bin_path.stat().st_size if bin_path.exists() else 0)
    return total_bytes / (1024 * 1024)


def benchmark_openvino(
    xml_path: Path,
    val_loader,
    image_size: int,
    ov_device: str,
    warmup_runs: int,
    bench_runs: int,
) -> Tuple[float, float]:
    import numpy as np
    import openvino as ov

    core = ov.Core()
    compiled = core.compile_model(str(xml_path), ov_device)
    infer_request = compiled.create_infer_request()
    input_port = compiled.input(0)
    output_port = compiled.output(0)

    # Accuracy over the validation split using identical preprocessing.
    static_bs1 = (
        input_port.partial_shape.rank.is_static
        and input_port.partial_shape[0].is_static
        and input_port.partial_shape[0].get_length() == 1
    )
    correct = 0
    total = 0
    for images, labels in val_loader:
        np_images = images.numpy()
        np_labels = labels.numpy()
        if static_bs1 and np_images.shape[0] > 1:
            logits = np.concatenate(
                [infer_request.infer({input_port: np_images[i : i + 1]})[output_port] for i in range(np_images.shape[0])],
                axis=0,
            )
        else:
            logits = infer_request.infer({input_port: np_images})[output_port]
        preds = np.argmax(logits, axis=1)
        correct += int(np.sum(preds == np_labels))
        total += labels.size(0)
    accuracy = 100.0 * correct / max(total, 1)

    # Latency benchmark at batch size 1.
    dummy = np.random.randn(1, 3, image_size, image_size).astype(np.float32)
    for _ in range(warmup_runs):
        infer_request.infer({input_port: dummy})

    start = time.perf_counter()
    for _ in range(bench_runs):
        infer_request.infer({input_port: dummy})
    elapsed = time.perf_counter() - start
    avg_latency_ms = (elapsed / max(bench_runs, 1)) * 1000.0
    return accuracy, avg_latency_ms


def main() -> None:
    args = parse_args()

    import nncf
    import openvino as ov
    import torch
    import torch.nn as nn
    import torchvision

    set_seed(args.seed)
    device = resolve_device(args.device)

    print("=== Environment ===")
    print(f"PyTorch:     {torch.__version__}")
    print(f"torchvision: {torchvision.__version__}")
    print(f"OpenVINO:    {ov.__version__}")
    print(f"NNCF:        {nncf.__version__}")
    print(f"Train dev:   {device}")
    print(f"OV dev:      {args.ov_device}")
    print(f"Data mode:   {'synthetic' if args.synthetic else 'CIFAR-10'}")
    print(f"Seed:        {args.seed}")
    print()

    train_loader, val_loader = build_dataloaders(args)
    criterion = nn.CrossEntropyLoss()

    # 1. FP32 baseline training
    print("=== Step 1: Training FP32 MobileNetV2 Baseline ===")
    fp32_model = build_mobilenet_v2(args.num_classes, args.pretrained).to(device)
    optimizer = torch.optim.AdamW(fp32_model.parameters(), lr=args.lr, weight_decay=1e-4)
    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(fp32_model, train_loader, criterion, optimizer, device)
        acc = evaluate_torch(fp32_model, val_loader, device)
        print(f"FP32 Epoch {epoch}/{args.epochs} | loss={loss:.4f} | val_acc={acc:.2f}%")

    example_input = torch.randn(1, 3, args.image_size, args.image_size)
    fp32_xml = export_to_openvino(fp32_model, example_input, args.output_dir / "mobilenet_v2_fp32.xml")
    print(f"Exported FP32 OpenVINO IR to {fp32_xml}")
    print()

    # 2. NNCF fake quantization (PTQ initialization) + QAT fine-tuning
    print("=== Step 2: NNCF Quantization-Aware Training (QAT) ===")
    fp32_model.to(device).eval()

    def transform_fn(data_item):
        images, _ = data_item
        return images.to(device)

    subset_size = min(args.calibration_samples, len(train_loader.dataset))
    calibration_dataset = nncf.Dataset(train_loader, transform_fn)
    qat_model = nncf.quantize(
        fp32_model,
        calibration_dataset,
        subset_size=max(1, subset_size // args.batch_size),
    )

    qat_pre_acc = evaluate_torch(qat_model, val_loader, device)
    print(f"Post-calibration (before QAT fine-tuning) val_acc={qat_pre_acc:.2f}%")

    qat_optimizer = torch.optim.AdamW(qat_model.parameters(), lr=args.qat_lr, weight_decay=1e-4)
    for epoch in range(1, args.qat_epochs + 1):
        loss = train_one_epoch(qat_model, train_loader, criterion, qat_optimizer, device)
        acc = evaluate_torch(qat_model, val_loader, device)
        print(f"QAT  Epoch {epoch}/{args.qat_epochs} | loss={loss:.4f} | val_acc={acc:.2f}%")

    qat_xml = export_to_openvino(
        qat_model,
        example_input,
        args.output_dir / "mobilenet_v2_qat_int8.xml",
        is_nncf_model=True,
    )
    print(f"Exported QAT INT8 OpenVINO IR to {qat_xml}")
    print()

    # 3. OpenVINO Runtime evaluation & benchmark
    print("=== Step 3: OpenVINO Runtime Comparison ===")
    fp32_acc, fp32_lat = benchmark_openvino(
        fp32_xml, val_loader, args.image_size, args.ov_device, args.warmup_runs, args.bench_runs
    )
    qat_acc, qat_lat = benchmark_openvino(
        qat_xml, val_loader, args.image_size, args.ov_device, args.warmup_runs, args.bench_runs
    )
    fp32_size = get_ir_size_mb(fp32_xml)
    qat_size = get_ir_size_mb(qat_xml)
    compression = fp32_size / qat_size if qat_size > 0 else float("nan")
    speedup = fp32_lat / qat_lat if qat_lat > 0 else float("nan")

    print("| Model | OV Val Acc (%) | Δ Acc | IR Size (MB) | Compression | Avg Latency BS=1 (ms) | Speedup |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    print(f"| FP32 Baseline | {fp32_acc:.2f} | — | {fp32_size:.2f} | 1.00x | {fp32_lat:.2f} | 1.00x |")
    print(
        f"| QAT INT8 (NNCF) | {qat_acc:.2f} | {qat_acc - fp32_acc:+.2f} | "
        f"{qat_size:.2f} | {compression:.2f}x | {qat_lat:.2f} | {speedup:.2f}x |"
    )


if __name__ == "__main__":
    main()
