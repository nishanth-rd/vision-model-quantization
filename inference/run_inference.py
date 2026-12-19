"""Run inference on an exported OpenVINO IR (.xml/.bin) model and print results."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

CIFAR10_CLASSES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DEFAULT_MODEL = (
    Path("experiments")
    / "openvino_mobilenet_qat"
    / "artifacts"
    / "openvino_mobilenet_qat"
    / "mobilenet_v2_fp32.xml"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load an OpenVINO IR model (.xml), run inference, and print outputs."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help="Path to the OpenVINO IR .xml model file.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="CPU",
        help="OpenVINO target device (e.g. CPU, GPU, AUTO).",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Optional path to an image file. Uses random synthetic input if omitted.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of top predicted classes to display.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used when generating synthetic input.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=128,
        help="Spatial size (H=W) used when the model has dynamic spatial dimensions.",
    )
    return parser.parse_args()


def get_ir_size_mb(xml_path: Path) -> float:
    bin_path = xml_path.with_suffix(".bin")
    total_bytes = xml_path.stat().st_size + (bin_path.stat().st_size if bin_path.exists() else 0)
    return total_bytes / (1024 * 1024)


def resolve_input_shape(partial_shape, default_size: int) -> tuple[int, ...]:
    dims = []
    for idx, dim in enumerate(partial_shape):
        if dim.is_static:
            dims.append(dim.get_length())
        elif idx == 0:
            dims.append(1)
        elif idx == 1:
            dims.append(3)
        else:
            dims.append(default_size)
    return tuple(dims)


def load_input(args: argparse.Namespace, input_shape: tuple[int, ...]):
    import numpy as np

    if args.image is None:
        rng = np.random.default_rng(args.seed)
        return rng.standard_normal(input_shape, dtype=np.float32), "synthetic random tensor"

    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "Pillow is required for --image input. Install it with: pip install pillow"
        ) from exc

    if not args.image.exists():
        raise FileNotFoundError(f"Image not found: {args.image}")

    _, _, height, width = input_shape
    img = Image.open(args.image).convert("RGB").resize((width, height))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(IMAGENET_STD, dtype=np.float32)
    arr = (arr - mean) / std
    arr = np.transpose(arr, (2, 0, 1))  # HWC -> CHW
    arr = np.expand_dims(arr, axis=0)  # CHW -> NCHW
    return np.ascontiguousarray(arr, dtype=np.float32), str(args.image)


def softmax(x):
    import numpy as np

    shifted = x - np.max(x)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def main() -> None:
    args = parse_args()

    if not args.model.exists():
        raise FileNotFoundError(f"Model file not found: {args.model}")

    import numpy as np
    import openvino as ov

    core = ov.Core()
    model = core.read_model(str(args.model))
    compiled = core.compile_model(model, args.device)

    input_port = compiled.input(0)
    output_port = compiled.output(0)
    input_shape = resolve_input_shape(input_port.partial_shape, args.image_size)
    input_tensor, input_source = load_input(args, input_shape)

    start = time.perf_counter()
    result = compiled([input_tensor])[output_port]
    latency_ms = (time.perf_counter() - start) * 1000.0

    logits = np.asarray(result[0], dtype=np.float32)
    probs = softmax(logits)
    top_k = min(max(1, args.top_k), logits.shape[0])
    top_indices = np.argsort(probs)[::-1][:top_k]

    print("=== OpenVINO Inference ===")
    print(f"OpenVINO:     {ov.__version__}")
    print(f"Model:        {args.model}")
    print(f"IR Size:      {get_ir_size_mb(args.model):.2f} MB")
    print(f"Device:       {args.device}")
    print(f"Input source: {input_source}")
    print(f"Input shape:  {tuple(input_tensor.shape)}")
    print(f"Output shape: {tuple(result.shape)}")
    print(f"Latency:      {latency_ms:.2f} ms (single run)")
    print()
    print(f"Raw logits:   {np.round(logits, 4).tolist()}")
    print()
    print(f"Top-{top_k} predictions:")
    for rank, idx in enumerate(top_indices, start=1):
        label = CIFAR10_CLASSES[idx] if logits.shape[0] == len(CIFAR10_CLASSES) else f"class_{idx}"
        print(f"  {rank}. {label} (id={idx}): prob={probs[idx] * 100:.2f}%  logit={logits[idx]:.4f}")


if __name__ == "__main__":
    main()
