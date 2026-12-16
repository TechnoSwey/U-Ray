#!/usr/bin/env python3
"""Compare one U-Ray GPT-style decoder training step with PyTorch."""

import argparse
import array
import copy
import gc
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from autograd import GradTensor
from modules import ModuleRegistry
from tensor import (
    NativeTensorBuffer,
    get_backend,
    get_native,
    get_numpy,
    set_gpu_float_dtype,
    set_backend,
)


def _make_inputs(batch, sequence, features, vocab, seed):
    input_rng = random.Random(seed)
    label_rng = random.Random(seed + 1)
    inputs = [
        [
            [input_rng.uniform(-0.25, 0.25) for _ in range(features)]
            for _ in range(sequence)
        ]
        for _ in range(batch)
    ]
    labels = [
        [label_rng.randrange(vocab) for _ in range(sequence)]
        for _ in range(batch)
    ]
    return inputs, labels


def _torch_tensor(torch, data, dtype, device="cpu"):
    if isinstance(data, NativeTensorBuffer):
        tensor = torch.frombuffer(data.values, dtype=torch.float64).reshape(
            data.shape
        )
        return tensor.to(device=device, dtype=dtype)
    if hasattr(data, "get") and callable(data.get):
        data = data.get()
    return torch.tensor(data, dtype=dtype, device=device)


def _copy_uray_parameters_to_torch(
    torch, uray_model, torch_block, torch_head, dtype
):
    device = torch_block.norm1.weight.device
    block = uray_model["layers"][0]
    output_layer = uray_model["layers"][1]
    attention = block["attention"]

    with torch.no_grad():
        for source, target in (
            (block["norm1"], torch_block.norm1),
            (block["norm2"], torch_block.norm2),
        ):
            target.weight.copy_(
                _torch_tensor(torch, source["gamma"]._data, dtype, device)
            )
            target.bias.copy_(
                _torch_tensor(torch, source["beta"]._data, dtype, device)
            )

        qkv_weights = [
            _torch_tensor(
                torch, attention[f"W{projection}"]._data, dtype, device
            ).transpose(0, 1)
            for projection in ("q", "k", "v")
        ]
        qkv_biases = [
            _torch_tensor(
                torch, attention[f"b{projection}"]._data, dtype, device
            )
            for projection in ("q", "k", "v")
        ]
        torch_block.self_attn.in_proj_weight.copy_(
            torch.cat(qkv_weights, dim=0)
        )
        torch_block.self_attn.in_proj_bias.copy_(
            torch.cat(qkv_biases, dim=0)
        )
        torch_block.self_attn.out_proj.weight.copy_(
            _torch_tensor(
                torch, attention["Wo"]._data, dtype, device
            ).transpose(0, 1)
        )
        torch_block.self_attn.out_proj.bias.copy_(
            _torch_tensor(torch, attention["bo"]._data, dtype, device)
        )

        first, _, second = block["ff_layers"]
        torch_block.linear1.weight.copy_(
            _torch_tensor(torch, first["W"]._data, dtype, device)
        )
        torch_block.linear1.bias.copy_(
            _torch_tensor(torch, first["b"]._data, dtype, device)
        )
        torch_block.linear2.weight.copy_(
            _torch_tensor(torch, second["W"]._data, dtype, device)
        )
        torch_block.linear2.bias.copy_(
            _torch_tensor(torch, second["b"]._data, dtype, device)
        )
        torch_head.weight.copy_(
            _torch_tensor(
                torch, output_layer["W"]._data, dtype, device
            )
        )
        torch_head.bias.copy_(
            _torch_tensor(
                torch, output_layer["b"]._data, dtype, device
            )
        )


def _uray_forward_loss(nn, model, inputs, labels, batch, sequence, vocab):
    source = GradTensor(inputs, requires_grad=True)
    logits = nn.members["forward_layers"].fn([model, source, True])
    loss = logits.reshape([batch * sequence, vocab]).cross_entropy_indices(
        labels
    )
    return source, logits, loss


def _torch_forward_loss(
    torch, functional, block, head, inputs, labels, causal_mask, dtype,
    device="cpu",
):
    source = (
        inputs.detach().requires_grad_(True)
        if torch.is_tensor(inputs)
        else _torch_tensor(
            torch, inputs, dtype, device
        ).requires_grad_(True)
    )
    hidden = block(source, src_mask=causal_mask, is_causal=True)
    logits = head(hidden)
    target_indices = (
        labels
        if torch.is_tensor(labels)
        else torch.tensor(labels, dtype=torch.long, device=device).reshape(-1)
    )
    loss = functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        target_indices.reshape(-1),
    )
    return source, logits, loss


def _assert_close(torch, name, actual, expected, atol, rtol, dtype):
    actual_tensor = _torch_tensor(torch, actual, dtype, "cpu")
    expected_tensor = expected.detach().to(dtype=dtype, device="cpu")
    if actual_tensor.shape != expected_tensor.shape:
        raise RuntimeError(
            f"{name} shape differs from PyTorch: "
            f"{tuple(actual_tensor.shape)} != {tuple(expected_tensor.shape)}"
        )
    shape = tuple(actual_tensor.shape)
    if not shape:
        chunks = ((actual_tensor, expected_tensor),)
    else:
        row_size = math.prod(shape[1:]) if len(shape) > 1 else 1
        chunk_rows = max(1, 262144 // max(1, row_size))
        chunks = (
            (actual_tensor[start:start + chunk_rows],
             expected_tensor[start:start + chunk_rows])
            for start in range(0, shape[0], chunk_rows)
        )
    max_abs = 0.0
    all_close = True
    for actual_chunk, expected_chunk in chunks:
        if actual_chunk.numel():
            difference = (actual_chunk - expected_chunk).abs()
            max_abs = max(max_abs, float(difference.max().item()))
        if not torch.allclose(
            actual_chunk, expected_chunk, atol=atol, rtol=rtol
        ):
            all_close = False
    if not all_close:
        raise RuntimeError(
            f"{name} differs from PyTorch: max_abs_error={max_abs:.8g}"
        )
    return max_abs


def _check_correctness(
    torch, functional, nn, uray_model, uray_parameters, torch_block,
    torch_head, uray_inputs, uray_labels, torch_inputs, torch_labels,
    batch, sequence, vocab, atol, rtol, dtype, device="cpu",
):
    for parameter in uray_parameters:
        parameter.zero_grad()
    torch_block.zero_grad(set_to_none=True)
    torch_head.zero_grad(set_to_none=True)

    source, logits, loss = _uray_forward_loss(
        nn, uray_model, uray_inputs, uray_labels, batch, sequence, vocab
    )
    loss.backward()
    uray_logits_data = logits._data
    uray_input_gradient = source._grad
    uray_loss_value = loss.item()
    del source, logits, loss
    gc.collect()

    torch_source, torch_logits, torch_loss = _torch_forward_loss(
        torch,
        functional,
        torch_block,
        torch_head,
        torch_inputs,
        torch_labels,
        torch.triu(
            torch.ones(
                (sequence, sequence), dtype=torch.bool, device=device
            ),
            diagonal=1,
        ),
        dtype,
        device,
    )
    torch_loss.backward()

    errors = {
        "logits_max_abs": _assert_close(
            torch, "logits", uray_logits_data, torch_logits,
            atol, rtol, dtype
        ),
        "loss_abs": abs(uray_loss_value - float(torch_loss.item())),
        "input_grad_max_abs": _assert_close(
            torch, "input gradient",
            uray_input_gradient, torch_source.grad,
            atol, rtol, dtype
        ),
    }
    if errors["loss_abs"] > atol + rtol * abs(float(torch_loss.item())):
        raise RuntimeError(
            f"loss differs from PyTorch: absolute_error={errors['loss_abs']:.8g}"
        )

    block = uray_model["layers"][0]
    attention = block["attention"]
    torch_qkv_weight_grads = torch_block.self_attn.in_proj_weight.grad.chunk(3, 0)
    torch_qkv_bias_grads = torch_block.self_attn.in_proj_bias.grad.chunk(3, 0)
    gradient_pairs = [
        ("norm1.gamma", block["norm1"]["gamma"]._grad, torch_block.norm1.weight.grad),
        ("norm1.beta", block["norm1"]["beta"]._grad, torch_block.norm1.bias.grad),
        ("attention.Wq", attention["Wq"]._grad, torch_qkv_weight_grads[0].T),
        ("attention.Wk", attention["Wk"]._grad, torch_qkv_weight_grads[1].T),
        ("attention.Wv", attention["Wv"]._grad, torch_qkv_weight_grads[2].T),
        ("attention.bq", attention["bq"]._grad, torch_qkv_bias_grads[0]),
        ("attention.bk", attention["bk"]._grad, torch_qkv_bias_grads[1]),
        ("attention.bv", attention["bv"]._grad, torch_qkv_bias_grads[2]),
        (
            "attention.Wo",
            attention["Wo"]._grad,
            torch_block.self_attn.out_proj.weight.grad.T,
        ),
        (
            "attention.bo",
            attention["bo"]._grad,
            torch_block.self_attn.out_proj.bias.grad,
        ),
        ("norm2.gamma", block["norm2"]["gamma"]._grad, torch_block.norm2.weight.grad),
        ("norm2.beta", block["norm2"]["beta"]._grad, torch_block.norm2.bias.grad),
        (
            "ff1.W",
            block["ff_layers"][0]["W"]._grad,
            torch_block.linear1.weight.grad,
        ),
        (
            "ff1.b",
            block["ff_layers"][0]["b"]._grad,
            torch_block.linear1.bias.grad,
        ),
        (
            "ff2.W",
            block["ff_layers"][2]["W"]._grad,
            torch_block.linear2.weight.grad,
        ),
        (
            "ff2.b",
            block["ff_layers"][2]["b"]._grad,
            torch_block.linear2.bias.grad,
        ),
        (
            "lm_head.W",
            uray_model["layers"][1]["W"]._grad,
            torch_head.weight.grad,
        ),
        (
            "lm_head.b",
            uray_model["layers"][1]["b"]._grad,
            torch_head.bias.grad,
        ),
    ]
    max_gradient_error = 0.0
    for name, actual, expected in gradient_pairs:
        if actual is None or expected is None:
            raise RuntimeError(f"{name} gradient was not produced")
        error = _assert_close(
            torch, f"{name} gradient", actual, expected, atol, rtol, dtype
        )
        max_gradient_error = max(max_gradient_error, error)
    errors["max_parameter_grad_abs"] = max_gradient_error
    errors["pytorch_loss"] = float(torch_loss.item())
    return errors


def _reset_uray(parameters, initial_parameters):
    for parameter, initial in zip(parameters, initial_parameters):
        if (
            isinstance(parameter._data, NativeTensorBuffer)
            and isinstance(initial, NativeTensorBuffer)
        ):
            parameter._data.values[:] = initial.values
        elif hasattr(initial, "shape") and hasattr(initial, "copy"):
            parameter._data = initial.copy()
        else:
            parameter._data = copy.deepcopy(initial)
        parameter.zero_grad()


def _uray_train_step(
    nn, model, parameters, inputs, labels, args, states=None
):
    if states is None:
        states = {id(parameter): {} for parameter in parameters}
    for parameter in parameters:
        parameter.zero_grad()
    _, _, loss = _uray_forward_loss(
        nn,
        model,
        inputs,
        labels,
        args.batch_size,
        args.sequence_length,
        args.vocab_size,
    )
    loss.backward()
    for parameter in parameters:
        parameter.apply_adam(args.learning_rate, states[id(parameter)])
    return loss.item()


def _torch_train_step(
    torch, functional, block, head, optimizer, inputs, labels, mask, dtype,
    device="cpu",
):
    optimizer.zero_grad(set_to_none=True)
    _, _, loss = _torch_forward_loss(
        torch, functional, block, head, inputs, labels, mask, dtype, device
    )
    loss.backward()
    optimizer.step()
    return float(loss.item())


def _median_mad(values):
    median = statistics.median(values)
    mad = statistics.median(abs(value - median) for value in values)
    return median, mad


def _precision_metadata(args):
    if args.backend == "gpu":
        return {
            "dtype_uray": f"CuPy {args.torch_dtype}",
            "uray_dtype_label": args.torch_dtype,
            "precision_matched": True,
            "matmul_precision_matched": True,
        }
    if args.uray_float32_matmul:
        dtype_uray = "float32 GEMM with double scalar/autograd"
        uray_dtype_label = "float32"
    elif args.backend == "numpy":
        dtype_uray = "NumPy float64"
        uray_dtype_label = "float64"
    else:
        dtype_uray = "Python float / native double"
        uray_dtype_label = "float64"
    return {
        "dtype_uray": dtype_uray,
        "uray_dtype_label": uray_dtype_label,
        "precision_matched": (
            not args.uray_float32_matmul
            and args.torch_dtype == "float64"
        ),
        "matmul_precision_matched": (
            args.torch_dtype == uray_dtype_label
        ),
    }


def _synchronize(torch, device):
    if device.type == "cuda":
        array_module = get_numpy()
        if array_module is not None and hasattr(array_module, "cuda"):
            array_module.cuda.get_current_stream().synchronize()
        torch.cuda.synchronize(device)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        choices=("native", "numpy", "python", "gpu"),
        default="native",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--sequence-length", type=int, default=64)
    parser.add_argument("--embed-dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--vocab-size", type=int, default=256)
    parser.add_argument("--iterations", type=int, default=7)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument(
        "--measure-backend",
        choices=("both", "uray", "pytorch"),
        default="both",
        help=(
            "Measure both backends, or isolate one after the shared correctness "
            "check to fit larger models in limited memory"
        ),
    )
    parser.add_argument(
        "--persistent-optimizer",
        action="store_true",
        help=(
            "Measure sequential training steps with persistent model and "
            "Adam state instead of resetting to a fresh first step"
        ),
    )
    parser.add_argument(
        "--sequential-backends",
        action="store_true",
        help=(
            "Run all U-Ray steps, release its Adam state, then run PyTorch; "
            "useful for larger profiles under memory limits"
        ),
    )
    parser.add_argument(
        "--sequential-order",
        choices=("uray-first", "pytorch-first"),
        default="uray-first",
        help="Backend order for --sequential-backends; reverse in a holdout",
    )
    parser.add_argument(
        "--memory-efficient-pairs",
        action="store_true",
        help=(
            "Keep measurements paired while releasing each backend's gradients "
            "and Adam state before running the other backend"
        ),
    )
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument(
        "--torch-dtype",
        choices=("float32", "float64"),
        default="float64",
        help=(
            "PyTorch dtype; with --backend=gpu this also selects matching "
            "U-Ray GPU precision"
        ),
    )
    parser.add_argument(
        "--torch-foreach",
        choices=("auto", "off"),
        default="auto",
        help="PyTorch Adam foreach mode; use off when benchmarking under memory limits",
    )
    parser.add_argument(
        "--uray-float32-matmul",
        action="store_true",
        help="Use U-Ray's optional built-in float32 GEMM kernels",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--atol", type=float, default=2e-5)
    parser.add_argument("--rtol", type=float, default=2e-4)
    parser.add_argument("--json-out")
    args = parser.parse_args(argv)

    if (
        min(
            args.batch_size,
            args.sequence_length,
            args.embed_dim,
            args.heads,
            args.hidden_dim,
            args.vocab_size,
            args.iterations,
            args.torch_threads,
        ) <= 0
        or args.embed_dim % args.heads
        or args.vocab_size < 2
        or args.warmups < 0
        or args.learning_rate <= 0
        or args.atol < 0
        or args.rtol < 0
    ):
        parser.error("invalid dimensions, counts, or tolerances")
    if args.uray_float32_matmul and args.backend != "native":
        parser.error("--uray-float32-matmul requires --backend=native")
    if args.sequential_backends and not args.persistent_optimizer:
        parser.error("--sequential-backends requires --persistent-optimizer")
    if args.memory_efficient_pairs and args.persistent_optimizer:
        parser.error("--memory-efficient-pairs cannot retain optimizer state")
    if args.memory_efficient_pairs and args.sequential_backends:
        parser.error(
            "--memory-efficient-pairs and --sequential-backends are separate modes"
        )
    if args.measure_backend != "both" and not args.persistent_optimizer:
        parser.error("--measure-backend uray/pytorch requires --persistent-optimizer")
    if args.measure_backend != "both" and (
        args.sequential_backends or args.memory_efficient_pairs
    ):
        parser.error(
            "--measure-backend cannot be combined with other memory modes"
        )

    try:
        import torch
        import torch.nn.functional as functional
    except ImportError as error:
        parser.error(
            "PyTorch is required only for this optional benchmark; "
            "install it in the benchmark environment"
        )

    torch.set_num_threads(args.torch_threads)
    torch.set_num_interop_threads(1)
    torch_version = str(torch.__dict__.get("__version__", "unknown"))
    torch_dtype = getattr(torch, args.torch_dtype)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    set_backend(args.backend)
    set_gpu_float_dtype(
        args.torch_dtype if args.backend == "gpu" else "float64"
    )
    if args.backend == "gpu" and get_backend() != "gpu":
        parser.error("CuPy/CUDA не активировались для U-Ray GPU backend")
    device = torch.device("cuda" if args.backend == "gpu" else "cpu")
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("PyTorch CUDA device is unavailable")
    if args.uray_float32_matmul:
        get_native().use_float32_matmul = True

    nn = ModuleRegistry().get("nn")
    block_layer = nn.members["transformer_block"].fn(
        [args.embed_dim, args.heads, args.hidden_dim, 0.0, True]
    )
    language_head = nn.members["linear_layer"].fn(
        [args.embed_dim, args.vocab_size]
    )
    uray_model = nn.members["sequential"].fn(
        [[block_layer, language_head]]
    )
    uray_parameters = nn.members["parameters"].fn([uray_model])

    torch_block = torch.nn.TransformerEncoderLayer(
        d_model=args.embed_dim,
        nhead=args.heads,
        dim_feedforward=args.hidden_dim,
        dropout=0.0,
        activation="relu",
        layer_norm_eps=1e-5,
        batch_first=True,
        norm_first=True,
        device=device,
        dtype=torch_dtype,
    )
    torch_head = torch.nn.Linear(
        args.embed_dim,
        args.vocab_size,
        device=device,
        dtype=torch_dtype,
    )
    torch_block.train()
    torch_head.train()
    _copy_uray_parameters_to_torch(
        torch, uray_model, torch_block, torch_head, torch_dtype
    )
    torch_mask = torch.triu(
        torch.ones(
            (args.sequence_length, args.sequence_length),
            dtype=torch.bool,
            device=device,
        ),
        diagonal=1,
    )

    inputs, labels = _make_inputs(
        args.batch_size,
        args.sequence_length,
        args.embed_dim,
        args.vocab_size,
        args.seed,
    )
    _synchronize(torch, device)
    started = time.perf_counter()
    if args.backend == "gpu":
        uray_inputs = get_numpy().asarray(inputs, dtype=float)
    else:
        uray_inputs = NativeTensorBuffer.from_nested(
            inputs, [args.batch_size, args.sequence_length, args.embed_dim]
        )
    uray_labels = [label for sample in labels for label in sample]
    _synchronize(torch, device)
    uray_input_prep_seconds = time.perf_counter() - started
    _synchronize(torch, device)
    started = time.perf_counter()
    torch_inputs = _torch_tensor(torch, inputs, torch_dtype, device)
    torch_labels = torch.tensor(
        uray_labels, dtype=torch.long, device=device
    )
    _synchronize(torch, device)
    torch_input_prep_seconds = time.perf_counter() - started
    correctness = _check_correctness(
        torch,
        functional,
        nn,
        uray_model,
        uray_parameters,
        torch_block,
        torch_head,
        uray_inputs,
        uray_labels,
        torch_inputs,
        torch_labels,
        args.batch_size,
        args.sequence_length,
        args.vocab_size,
        args.atol,
        args.rtol,
        torch_dtype,
        device,
    )
    for parameter in uray_parameters:
        parameter.zero_grad()
    torch_block.zero_grad(set_to_none=True)
    torch_head.zero_grad(set_to_none=True)
    del inputs, labels
    gc.collect()
    if args.measure_backend == "uray":
        torch_block = torch_head = None
        torch_inputs = torch_labels = torch_mask = None
    elif args.measure_backend == "pytorch":
        uray_model = uray_parameters = block_layer = language_head = None
        uray_inputs = uray_labels = nn = None
    gc.collect()

    initial_uray = None
    initial_torch = None
    if not args.persistent_optimizer:
        initial_uray = [
            NativeTensorBuffer(
                array.array("d", parameter._data.values), parameter._data.shape
            )
            if isinstance(parameter._data, NativeTensorBuffer)
            else (
                parameter._data.copy()
                if (
                    hasattr(parameter._data, "shape")
                    and hasattr(parameter._data, "copy")
                )
                else copy.deepcopy(parameter._data)
            )
            for parameter in uray_parameters
        ]
        initial_torch = {
            key: value.detach().clone()
            for key, value in {
                **torch_block.state_dict(),
                **{
                    f"head.{key}": value
                    for key, value in torch_head.state_dict().items()
                },
            }.items()
        }

    def make_torch_optimizer():
        return torch.optim.Adam(
            list(torch_block.parameters()) + list(torch_head.parameters()),
            lr=args.learning_rate,
            eps=1e-8,
            foreach=None if args.torch_foreach == "auto" else False,
        )

    def reset_torch():
        block_state = {
            key: value
            for key, value in initial_torch.items()
            if not key.startswith("head.")
        }
        head_state = {
            key.removeprefix("head."): value
            for key, value in initial_torch.items()
            if key.startswith("head.")
        }
        torch_block.load_state_dict(block_state)
        torch_head.load_state_dict(head_state)
        return make_torch_optimizer()

    samples = {"uray": [], "pytorch": []}
    losses = {"uray": [], "pytorch": []}
    paired_ratios = []
    total_runs = args.warmups + args.iterations
    persistent_states = (
        {id(parameter): {} for parameter in uray_parameters}
        if (
            args.persistent_optimizer
            and args.measure_backend in ("both", "uray")
        )
        else None
    )
    persistent_optimizer = None
    if args.measure_backend != "both":
        backend = args.measure_backend
        optimizer = (
            make_torch_optimizer() if backend == "pytorch" else None
        )
        for index in range(total_runs):
            _synchronize(torch, device)
            started = time.perf_counter()
            if backend == "uray":
                loss_value = _uray_train_step(
                    nn, uray_model, uray_parameters,
                    uray_inputs, uray_labels, args, persistent_states
                )
            else:
                loss_value = _torch_train_step(
                    torch,
                    functional,
                    torch_block,
                    torch_head,
                    optimizer,
                    torch_inputs,
                    torch_labels,
                    torch_mask,
                    torch_dtype,
                    device,
                )
            _synchronize(torch, device)
            elapsed = time.perf_counter() - started
            if index >= args.warmups:
                samples[backend].append(elapsed)
                losses[backend].append(loss_value)
    elif args.sequential_backends:
        backend_order = (
            ("uray", "pytorch")
            if args.sequential_order == "uray-first"
            else ("pytorch", "uray")
        )
        for backend in backend_order:
            optimizer = (
                make_torch_optimizer() if backend == "pytorch" else None
            )
            if backend == "uray":
                persistent_states = {
                    id(parameter): {} for parameter in uray_parameters
                }
            for index in range(total_runs):
                _synchronize(torch, device)
                started = time.perf_counter()
                if backend == "uray":
                    loss_value = _uray_train_step(
                        nn, uray_model, uray_parameters,
                        uray_inputs, uray_labels, args, persistent_states
                    )
                else:
                    loss_value = _torch_train_step(
                        torch,
                        functional,
                        torch_block,
                        torch_head,
                        optimizer,
                        torch_inputs,
                        torch_labels,
                        torch_mask,
                        torch_dtype,
                        device,
                    )
                _synchronize(torch, device)
                elapsed = time.perf_counter() - started
                if index >= args.warmups:
                    samples[backend].append(elapsed)
                    losses[backend].append(loss_value)
            if backend == "uray":
                for parameter in uray_parameters:
                    parameter.zero_grad()
                persistent_states.clear()
                persistent_states = None
                uray_model = uray_parameters = block_layer = None
                language_head = nn = None
            else:
                torch_block.zero_grad(set_to_none=True)
                torch_head.zero_grad(set_to_none=True)
                optimizer.state.clear()
                optimizer = None
                torch_block = torch_head = None
            gc.collect()
    else:
        for index in range(total_runs):
            if args.persistent_optimizer:
                if index == 0:
                    persistent_optimizer = make_torch_optimizer()
                optimizer = persistent_optimizer
            else:
                _reset_uray(uray_parameters, initial_uray)
                optimizer = reset_torch()
            order = (
                ("uray", "pytorch")
                if (index + args.seed) % 2
                else ("pytorch", "uray")
            )
            for backend in order:
                _synchronize(torch, device)
                started = time.perf_counter()
                if backend == "uray":
                    loss_value = _uray_train_step(
                        nn, uray_model, uray_parameters,
                        uray_inputs, uray_labels, args, persistent_states
                    )
                else:
                    loss_value = _torch_train_step(
                        torch,
                        functional,
                        torch_block,
                        torch_head,
                        optimizer,
                        torch_inputs,
                        torch_labels,
                        torch_mask,
                        torch_dtype,
                        device,
                    )
                _synchronize(torch, device)
                elapsed = time.perf_counter() - started
                if index >= args.warmups:
                    samples[backend].append(elapsed)
                    losses[backend].append(loss_value)
                if args.memory_efficient_pairs:
                    if backend == "uray":
                        for parameter in uray_parameters:
                            parameter.zero_grad()
                    else:
                        optimizer.state.clear()
                        torch_block.zero_grad(set_to_none=True)
                        torch_head.zero_grad(set_to_none=True)
                    gc.collect()
            if index >= args.warmups:
                paired_ratios.append(samples["uray"][-1] / samples["pytorch"][-1])

    uray_median, uray_mad = (
        _median_mad(samples["uray"]) if samples["uray"] else (None, None)
    )
    torch_median, torch_mad = (
        _median_mad(samples["pytorch"])
        if samples["pytorch"] else (None, None)
    )
    paired_ratio_median, paired_ratio_mad = (
        _median_mad(paired_ratios) if paired_ratios else (None, None)
    )
    ratio_of_medians = (
        uray_median / torch_median
        if uray_median is not None and torch_median is not None else None
    )
    speedup_ratio = (
        paired_ratio_median
        if paired_ratio_median is not None else ratio_of_medians
    )
    reported_speedup = (
        1.0 / speedup_ratio if speedup_ratio is not None else None
    )
    uray_rate = (
        args.batch_size * args.sequence_length / uray_median
        if uray_median is not None else None
    )
    torch_rate = (
        args.batch_size * args.sequence_length / torch_median
        if torch_median is not None else None
    )
    precision = _precision_metadata(args)
    report = {
        "workload": "gpt_style_decoder_block_train_step",
        "device": str(device),
        "device_name": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda" else "CPU"
        ),
        "torch_version": torch_version,
        "uray_backend": get_backend(),
        "torch_threads": torch.get_num_threads(),
        "config": {
            "batch_size": args.batch_size,
            "sequence_length": args.sequence_length,
            "embed_dim": args.embed_dim,
            "heads": args.heads,
            "hidden_dim": args.hidden_dim,
            "vocab_size": args.vocab_size,
            "iterations": args.iterations,
            "warmups": args.warmups,
            "learning_rate": args.learning_rate,
            "dtype_torch": args.torch_dtype,
            "dtype_uray": precision["dtype_uray"],
            "precision_matched": precision["precision_matched"],
            "matmul_precision_matched": precision[
                "matmul_precision_matched"
            ],
            "optimizer": "Adam",
            "torch_foreach": args.torch_foreach,
            "optimizer_state": (
                "released after each backend step"
                if args.memory_efficient_pairs
                else "persistent across timed steps"
                if args.persistent_optimizer
                else "reset to initial state for each timed step"
            ),
            "measurement_order": (
                f"isolated ({args.measure_backend})"
                if args.measure_backend != "both"
                else (
                    f"sequential ({args.sequential_order})"
                    if args.sequential_backends
                    else (
                        "interleaved; optimizer state released per backend"
                        if args.memory_efficient_pairs else "interleaved"
                    )
                )
            ),
            "input_conversion": "preloaded before timing",
        },
        "input_preparation": {
            "uray_seconds": uray_input_prep_seconds,
            "pytorch_seconds": torch_input_prep_seconds,
        },
        "correctness": correctness,
        "results": {
            "uray": {
                "median_seconds": uray_median,
                "mad_seconds": uray_mad,
                "tokens_per_second": uray_rate,
                "median_step_loss": (
                    statistics.median(losses["uray"])
                    if losses["uray"] else None
                ),
                "samples_seconds": samples["uray"],
            },
            "pytorch": {
                "median_seconds": torch_median,
                "mad_seconds": torch_mad,
                "tokens_per_second": torch_rate,
                "median_step_loss": (
                    statistics.median(losses["pytorch"])
                    if losses["pytorch"] else None
                ),
                "samples_seconds": samples["pytorch"],
            },
            "paired_uray_over_pytorch_ratio": (
                None
                if args.sequential_backends or args.measure_backend != "both"
                else {
                    "median": paired_ratio_median,
                    "mad": paired_ratio_mad,
                    "samples": paired_ratios,
                }
            ),
            "ratio_of_backend_medians": ratio_of_medians,
            "uray_speedup_over_pytorch": reported_speedup,
        },
        "scope_note": (
            "One decoder block plus LM head on fixed input embeddings; "
            "input tensors are prepared before timing; tokenization, embedding "
            "lookup, data loading, and .ur parsing are excluded; U-Ray's ML "
            "module is called directly. CUDA devices are synchronized around "
            "each timed step. The optional U-Ray float32 GEMM mode should be "
            "compared with PyTorch float32; the default double mode should be "
            "compared with PyTorch float64."
        ),
    }

    if args.measure_backend != "both":
        ratio_summary = (
            f"isolated {args.measure_backend} measurement; "
            "ratio requires a separate run of the other backend"
        )
    elif args.sequential_backends:
        ratio_summary = (
            f"ratio of backend medians={ratio_of_medians:.3f}x (unpaired)"
        )
    else:
        ratio_summary = (
            f"paired U-Ray/PyTorch={paired_ratio_median:.3f}x "
            f"(MAD {paired_ratio_mad:.3f}x)"
        )
    time_summaries = []
    if uray_median is not None:
        time_summaries.append(
            f"U-Ray={uray_median:.6f}s (MAD {uray_mad:.6f}s)"
        )
    if torch_median is not None:
        time_summaries.append(
            f"PyTorch={torch_median:.6f}s (MAD {torch_mad:.6f}s)"
        )
    print(
        f"GPT-style {device.type.upper()} training step: "
        f"{', '.join(time_summaries)}, "
        f"{ratio_summary}"
    )
    print(
        "  Correctness: "
        f"logits max abs={correctness['logits_max_abs']:.3g}, "
        f"input/parameter gradients max abs="
        f"{max(correctness['input_grad_max_abs'], correctness['max_parameter_grad_abs']):.3g}; "
        "all compared within tolerance"
    )
    print(
        f"  Shape: batch={args.batch_size}, sequence={args.sequence_length}, "
        f"embed={args.embed_dim}, heads={args.heads}, "
        f"FFN={args.hidden_dim}, vocab={args.vocab_size}; "
        f"backend={get_backend()}, torch={torch_version}, "
        f"torch_threads={torch.get_num_threads()}, "
        f"uray_gemm={precision['uray_dtype_label']}, "
        f"torch_dtype={args.torch_dtype}"
    )
    print(
        "  Input preparation (outside timed step): "
        f"U-Ray={uray_input_prep_seconds * 1000:.3f}ms, "
        f"PyTorch={torch_input_prep_seconds * 1000:.3f}ms"
    )
    if not report["config"]["precision_matched"]:
        comparison = (
            "U-Ray float32 GEMM + double scalar/autograd vs PyTorch float32"
            if args.uray_float32_matmul
            else f"U-Ray double vs PyTorch {args.torch_dtype}"
        )
        print(
            "  WARNING: mixed-precision comparison "
            f"({comparison}); inspect the mode before interpreting the ratio."
        )
    if args.json_out:
        output_path = Path(args.json_out)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"JSON report: {output_path}")
    return report


if __name__ == "__main__":
    main()
