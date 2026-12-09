#!/usr/bin/env python3
"""Compare native U-Ray and PyTorch CPU forward/backward kernel workloads."""

import argparse
import os
import platform
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

from _common import assert_nested_close, prepare_backends, run_interleaved

from autograd import GradTensor
from errors import RuntimeErrorUray
from tensor import NativeTensorBuffer, set_backend


def _matrix(rows, columns, rng, scale=0.1):
    return [
        [rng.uniform(-scale, scale) for _ in range(columns)]
        for _ in range(rows)
    ]


def _print_result(name, results):
    uray = results["native"]
    torch = results["pytorch"]
    ratio = uray["median"] / torch["median"]
    print(
        f"{name}: U-Ray={uray['median']:.6f}s (MAD {uray['mad']:.6f}s), "
        f"PyTorch={torch['median']:.6f}s (MAD {torch['mad']:.6f}s), "
        f"U-Ray/PyTorch={ratio:.3f}x"
    )


def _run_matmul(torch, left_values, right_values, shape, args):
    m, k, n = shape
    left_buffer = NativeTensorBuffer.from_nested(left_values, [m, k])
    right_buffer = NativeTensorBuffer.from_nested(right_values, [k, n])
    torch_left = torch.tensor(
        left_values, dtype=torch.float64, device="cpu", requires_grad=True
    )
    torch_right = torch.tensor(
        right_values, dtype=torch.float64, device="cpu", requires_grad=True
    )

    def uray_step(capture=False):
        left = GradTensor(left_buffer, requires_grad=True)
        right = GradTensor(right_buffer, requires_grad=True)
        output = left.matmul(right)
        loss = output.mul(output).mean()
        loss.backward()
        if capture:
            return output.data, loss.item(), left.grad, right.grad
        return loss.item()

    def torch_step(capture=False):
        torch_left.grad = None
        torch_right.grad = None
        output = torch.matmul(torch_left, torch_right)
        loss = (output * output).mean()
        loss.backward()
        if capture:
            return (
                output.detach().tolist(),
                float(loss.detach().item()),
                torch_left.grad.detach().tolist(),
                torch_right.grad.detach().tolist(),
            )
        return float(loss.detach().item())

    assert_nested_close(torch_step(True), uray_step(True), atol=args.atol, rtol=args.rtol)
    results = run_interleaved(
        ("native", "pytorch"),
        lambda backend: uray_step() if backend == "native" else torch_step(),
        iterations=args.iterations,
        warmups=args.warmups,
        seed=args.seed,
    )
    return results


def _image_batch(batch, channels, size, rng, scale=0.2):
    return [
        [
            [
                [rng.uniform(-scale, scale) for _ in range(size)]
                for _ in range(size)
            ]
            for _ in range(channels)
        ]
        for _ in range(batch)
    ]


def _run_conv2d(torch, functional, images, weights, biases, args):
    batch = len(images)
    channels = len(weights)
    input_channels = len(images[0])
    height = len(images[0][0])
    width = len(images[0][0][0])
    image_buffer = NativeTensorBuffer.from_nested(
        images, [batch, input_channels, height, width]
    )
    weight_buffer = NativeTensorBuffer.from_nested(
        weights, [channels, input_channels, 3, 3]
    )
    torch_images = torch.tensor(
        images, dtype=torch.float64, device="cpu", requires_grad=True
    )
    torch_weights = torch.tensor(
        weights, dtype=torch.float64, device="cpu", requires_grad=True
    )
    torch_biases = torch.tensor(
        biases, dtype=torch.float64, device="cpu", requires_grad=True
    )

    def uray_step(capture=False):
        x = GradTensor(image_buffer, requires_grad=True)
        w = GradTensor(weight_buffer, requires_grad=True)
        b = GradTensor(biases, requires_grad=True)
        output = x.conv2d(w, b, stride=1, padding=1)
        loss = output.mul(output).mean()
        loss.backward()
        if capture:
            return output.data, loss.item(), x.grad, w.grad, b.grad
        return loss.item()

    def torch_step(capture=False):
        torch_images.grad = None
        torch_weights.grad = None
        torch_biases.grad = None
        output = functional.conv2d(
            torch_images, torch_weights, torch_biases, stride=1, padding=1
        )
        loss = (output * output).mean()
        loss.backward()
        if capture:
            return (
                output.detach().tolist(),
                float(loss.detach().item()),
                torch_images.grad.detach().tolist(),
                torch_weights.grad.detach().tolist(),
                torch_biases.grad.detach().tolist(),
            )
        return float(loss.detach().item())

    assert_nested_close(torch_step(True), uray_step(True), atol=args.atol, rtol=args.rtol)
    return run_interleaved(
        ("native", "pytorch"),
        lambda backend: uray_step() if backend == "native" else torch_step(),
        iterations=args.iterations,
        warmups=args.warmups,
        seed=args.seed + 1,
    )


def _run_conv1d(torch, functional, sequences, weights, biases, stride, padding, args):
    batch = len(sequences)
    in_channels = len(sequences[0])
    length = len(sequences[0][0])
    out_channels = len(weights)
    kernel_size = len(weights[0][0])
    sequence_buffer = NativeTensorBuffer.from_nested(
        sequences, [batch, in_channels, length]
    )
    weight_buffer = NativeTensorBuffer.from_nested(
        weights, [out_channels, in_channels, kernel_size]
    )
    torch_sequences = torch.tensor(
        sequences, dtype=torch.float64, device="cpu", requires_grad=True
    )
    torch_weights = torch.tensor(
        weights, dtype=torch.float64, device="cpu", requires_grad=True
    )
    torch_biases = torch.tensor(
        biases, dtype=torch.float64, device="cpu", requires_grad=True
    )

    def uray_step(capture=False):
        x = GradTensor(sequence_buffer, requires_grad=True)
        w = GradTensor(weight_buffer, requires_grad=True)
        b = GradTensor(biases, requires_grad=True)
        output = x.conv1d(w, b, stride=stride, padding=padding)
        loss = output.mul(output).mean()
        loss.backward()
        if capture:
            return output.data, loss.item(), x.grad, w.grad, b.grad
        return loss.item()

    def torch_step(capture=False):
        torch_sequences.grad = None
        torch_weights.grad = None
        torch_biases.grad = None
        output = functional.conv1d(
            torch_sequences,
            torch_weights,
            torch_biases,
            stride=stride,
            padding=padding,
        )
        loss = (output * output).mean()
        loss.backward()
        if capture:
            return (
                output.detach().tolist(),
                float(loss.detach().item()),
                torch_sequences.grad.detach().tolist(),
                torch_weights.grad.detach().tolist(),
                torch_biases.grad.detach().tolist(),
            )
        return float(loss.detach().item())

    assert_nested_close(
        torch_step(True), uray_step(True), atol=args.atol, rtol=args.rtol
    )
    return run_interleaved(
        ("native", "pytorch"),
        lambda backend: uray_step() if backend == "native" else torch_step(),
        iterations=args.iterations,
        warmups=args.warmups,
        seed=args.seed + 2,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--matmul-shapes",
        default="64x128x64,256x64x256",
        help="comma-separated MxKxN shapes",
    )
    parser.add_argument("--conv-batch", type=int, default=4)
    parser.add_argument("--conv-size", type=int, default=28)
    parser.add_argument("--conv-in-channels", type=int, default=1)
    parser.add_argument("--conv-channels", type=int, default=8)
    parser.add_argument("--conv1d-batch", type=int, default=4)
    parser.add_argument("--conv1d-length", type=int, default=128)
    parser.add_argument("--conv1d-in-channels", type=int, default=4)
    parser.add_argument("--conv1d-out-channels", type=int, default=8)
    parser.add_argument("--conv1d-kernel", type=int, default=3)
    parser.add_argument("--conv1d-stride", type=int, default=1)
    parser.add_argument("--conv1d-padding", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=15)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--atol", type=float, default=2e-8)
    parser.add_argument("--rtol", type=float, default=2e-7)
    args = parser.parse_args(argv)

    try:
        shapes = [
            tuple(int(dimension) for dimension in part.lower().split("x"))
            for part in args.matmul_shapes.split(",")
        ]
    except ValueError:
        parser.error("--matmul-shapes must contain comma-separated MxKxN values")
    if (
        not shapes
        or any(len(shape) != 3 or any(value <= 0 for value in shape) for shape in shapes)
        or len(set(shapes)) != len(shapes)
        or min(args.conv_batch, args.conv_size, args.conv_in_channels,
               args.conv_channels, args.conv1d_batch, args.conv1d_length,
               args.conv1d_in_channels, args.conv1d_out_channels,
               args.conv1d_kernel, args.conv1d_stride,
               args.iterations, args.torch_threads) <= 0
        or args.warmups < 0
        or args.conv1d_padding < 0
        or args.atol < 0
        or args.rtol < 0
    ):
        parser.error("dimensions/counts must be positive; warmups and tolerances nonnegative")
    if args.conv1d_length + 2 * args.conv1d_padding < args.conv1d_kernel:
        parser.error("Conv1D kernel must fit the padded sequence")

    try:
        import torch
        import torch.nn.functional as functional
    except ImportError as error:
        raise SystemExit(
            "PyTorch is needed only for this optional benchmark; install it "
            "in the benchmark environment."
        ) from error

    torch.set_num_threads(args.torch_threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    try:
        set_backend("native")
    except RuntimeErrorUray as error:
        raise SystemExit(f"Не удалось запустить native backend: {error}") from error

    print(
        f"Environment: {platform.system()} {platform.release()}, "
        f"Python {platform.python_version()}, CPU={platform.processor() or platform.machine()}, "
        f"logical_cpus={os.cpu_count()}, PyTorch={torch.__version__}, "
        f"torch_threads={torch.get_num_threads()}, dtype=float64"
    )
    print(
        f"Protocol: interleaved native/PyTorch pairs, iterations={args.iterations}, "
        f"warmups={args.warmups}; medians and MAD; inputs prepared outside timing; "
        "full outputs and gradients checked first."
    )

    rng = random.Random(args.seed)
    for m, k, n in shapes:
        left = _matrix(m, k, rng)
        right = _matrix(k, n, rng)
        results = _run_matmul(torch, left, right, (m, k, n), args)
        _print_result(f"Matmul fwd+bwd {m}x{k}x{n}", results)
        print("  Full output, loss, and gradient comparison: passed.")

    images = _image_batch(
        args.conv_batch, args.conv_in_channels, args.conv_size, rng
    )
    weights = []
    for _ in range(args.conv_channels):
        output_kernel = []
        for _ in range(args.conv_in_channels):
            output_kernel.append([
                [rng.uniform(-0.1, 0.1) for _ in range(3)]
                for _ in range(3)
            ])
        weights.append(output_kernel)
    biases = [rng.uniform(-0.1, 0.1) for _ in range(args.conv_channels)]
    conv_results = _run_conv2d(
        torch, functional, images, weights, biases, args
    )
    _print_result(
        f"Conv2D fwd+bwd B{args.conv_batch} {args.conv_in_channels}x"
        f"{args.conv_size}x{args.conv_size} "
        f"F{args.conv_channels}x3x3",
        conv_results,
    )
    print("  Full output, loss, and gradient comparison: passed.")

    sequences = [
        [
            [rng.uniform(-0.2, 0.2) for _ in range(args.conv1d_length)]
            for _ in range(args.conv1d_in_channels)
        ]
        for _ in range(args.conv1d_batch)
    ]
    conv1d_weights = [
        [
            [
                rng.uniform(-0.1, 0.1)
                for _ in range(args.conv1d_kernel)
            ]
            for _ in range(args.conv1d_in_channels)
        ]
        for _ in range(args.conv1d_out_channels)
    ]
    conv1d_biases = [
        rng.uniform(-0.1, 0.1)
        for _ in range(args.conv1d_out_channels)
    ]
    conv1d_results = _run_conv1d(
        torch,
        functional,
        sequences,
        conv1d_weights,
        conv1d_biases,
        args.conv1d_stride,
        args.conv1d_padding,
        args,
    )
    _print_result(
        f"Conv1D fwd+bwd B{args.conv1d_batch} "
        f"C{args.conv1d_in_channels}x{args.conv1d_length} "
        f"F{args.conv1d_out_channels}x{args.conv1d_kernel}",
        conv1d_results,
    )
    print("  Full output, loss, and gradient comparison: passed.")
    set_backend("python")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
