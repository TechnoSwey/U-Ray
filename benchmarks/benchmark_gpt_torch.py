#!/usr/bin/env python3
"""Compare one U-Ray GPT-style decoder training step with PyTorch CPU."""

import argparse
import copy
import json
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from autograd import GradTensor
from modules import ModuleRegistry
from tensor import get_backend, set_backend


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
    targets = [
        [
            [1.0 if index == label else 0.0 for index in range(vocab)]
            for label in row
        ]
        for row in labels
    ]
    return inputs, labels, targets


def _torch_tensor(torch, data):
    return torch.tensor(data, dtype=torch.float32, device="cpu")


def _copy_uray_parameters_to_torch(torch, uray_model, torch_block, torch_head):
    block = uray_model["layers"][0]
    output_layer = uray_model["layers"][1]
    attention = block["attention"]

    with torch.no_grad():
        for source, target in (
            (block["norm1"], torch_block.norm1),
            (block["norm2"], torch_block.norm2),
        ):
            target.weight.copy_(_torch_tensor(torch, source["gamma"].data))
            target.bias.copy_(_torch_tensor(torch, source["beta"].data))

        qkv_weights = [
            _torch_tensor(torch, attention[f"W{projection}"].data).transpose(0, 1)
            for projection in ("q", "k", "v")
        ]
        qkv_biases = [
            _torch_tensor(torch, attention[f"b{projection}"].data)
            for projection in ("q", "k", "v")
        ]
        torch_block.self_attn.in_proj_weight.copy_(
            torch.cat(qkv_weights, dim=0)
        )
        torch_block.self_attn.in_proj_bias.copy_(
            torch.cat(qkv_biases, dim=0)
        )
        torch_block.self_attn.out_proj.weight.copy_(
            _torch_tensor(torch, attention["Wo"].data).transpose(0, 1)
        )
        torch_block.self_attn.out_proj.bias.copy_(
            _torch_tensor(torch, attention["bo"].data)
        )

        first, _, second = block["ff_layers"]
        torch_block.linear1.weight.copy_(_torch_tensor(torch, first["W"].data))
        torch_block.linear1.bias.copy_(_torch_tensor(torch, first["b"].data))
        torch_block.linear2.weight.copy_(_torch_tensor(torch, second["W"].data))
        torch_block.linear2.bias.copy_(_torch_tensor(torch, second["b"].data))
        torch_head.weight.copy_(_torch_tensor(torch, output_layer["W"].data))
        torch_head.bias.copy_(_torch_tensor(torch, output_layer["b"].data))


def _uray_forward_loss(nn, model, inputs, targets, batch, sequence, vocab):
    source = GradTensor(inputs, requires_grad=True)
    logits = nn.members["forward_layers"].fn([model, source, True])
    loss = logits.reshape([batch * sequence, vocab]).cross_entropy(
        GradTensor(
            [
                row
                for sample in targets
                for row in sample
            ]
        )
    )
    return source, logits, loss


def _torch_forward_loss(
    torch, functional, block, head, inputs, labels, causal_mask
):
    source = _torch_tensor(torch, inputs).requires_grad_(True)
    hidden = block(source, src_mask=causal_mask, is_causal=True)
    logits = head(hidden)
    loss = functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        torch.tensor(labels, dtype=torch.long, device="cpu").reshape(-1),
    )
    return source, logits, loss


def _assert_close(torch, name, actual, expected, atol, rtol):
    actual_tensor = _torch_tensor(torch, actual)
    expected_tensor = expected.detach().to(dtype=torch.float32, device="cpu")
    difference = (actual_tensor - expected_tensor).abs()
    max_abs = float(difference.max().item()) if difference.numel() else 0.0
    if not torch.allclose(actual_tensor, expected_tensor, atol=atol, rtol=rtol):
        raise RuntimeError(
            f"{name} differs from PyTorch: max_abs_error={max_abs:.8g}"
        )
    return max_abs


def _check_correctness(
    torch, functional, nn, uray_model, uray_parameters, torch_block,
    torch_head, inputs, labels, targets, batch, sequence, vocab, atol, rtol,
):
    for parameter in uray_parameters:
        parameter.zero_grad()
    torch_block.zero_grad(set_to_none=True)
    torch_head.zero_grad(set_to_none=True)

    source, logits, loss = _uray_forward_loss(
        nn, uray_model, inputs, targets, batch, sequence, vocab
    )
    torch_source, torch_logits, torch_loss = _torch_forward_loss(
        torch,
        functional,
        torch_block,
        torch_head,
        inputs,
        labels,
        torch.triu(
            torch.ones((sequence, sequence), dtype=torch.bool, device="cpu"),
            diagonal=1,
        ),
    )
    loss.backward()
    torch_loss.backward()

    errors = {
        "logits_max_abs": _assert_close(
            torch, "logits", logits.data, torch_logits, atol, rtol
        ),
        "loss_abs": abs(loss.item() - float(torch_loss.item())),
        "input_grad_max_abs": _assert_close(
            torch, "input gradient", source.grad, torch_source.grad, atol, rtol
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
        ("norm1.gamma", block["norm1"]["gamma"].grad, torch_block.norm1.weight.grad),
        ("norm1.beta", block["norm1"]["beta"].grad, torch_block.norm1.bias.grad),
        ("attention.Wq", attention["Wq"].grad, torch_qkv_weight_grads[0].T),
        ("attention.Wk", attention["Wk"].grad, torch_qkv_weight_grads[1].T),
        ("attention.Wv", attention["Wv"].grad, torch_qkv_weight_grads[2].T),
        ("attention.bq", attention["bq"].grad, torch_qkv_bias_grads[0]),
        ("attention.bk", attention["bk"].grad, torch_qkv_bias_grads[1]),
        ("attention.bv", attention["bv"].grad, torch_qkv_bias_grads[2]),
        (
            "attention.Wo",
            attention["Wo"].grad,
            torch_block.self_attn.out_proj.weight.grad.T,
        ),
        (
            "attention.bo",
            attention["bo"].grad,
            torch_block.self_attn.out_proj.bias.grad,
        ),
        ("norm2.gamma", block["norm2"]["gamma"].grad, torch_block.norm2.weight.grad),
        ("norm2.beta", block["norm2"]["beta"].grad, torch_block.norm2.bias.grad),
        (
            "ff1.W",
            block["ff_layers"][0]["W"].grad,
            torch_block.linear1.weight.grad,
        ),
        (
            "ff1.b",
            block["ff_layers"][0]["b"].grad,
            torch_block.linear1.bias.grad,
        ),
        (
            "ff2.W",
            block["ff_layers"][2]["W"].grad,
            torch_block.linear2.weight.grad,
        ),
        (
            "ff2.b",
            block["ff_layers"][2]["b"].grad,
            torch_block.linear2.bias.grad,
        ),
        (
            "lm_head.W",
            uray_model["layers"][1]["W"].grad,
            torch_head.weight.grad,
        ),
        (
            "lm_head.b",
            uray_model["layers"][1]["b"].grad,
            torch_head.bias.grad,
        ),
    ]
    max_gradient_error = 0.0
    for name, actual, expected in gradient_pairs:
        if actual is None or expected is None:
            raise RuntimeError(f"{name} gradient was not produced")
        error = _assert_close(
            torch, f"{name} gradient", actual, expected, atol, rtol
        )
        max_gradient_error = max(max_gradient_error, error)
    errors["max_parameter_grad_abs"] = max_gradient_error
    errors["pytorch_loss"] = float(torch_loss.item())
    return errors


def _reset_uray(parameters, initial_parameters):
    for parameter, initial in zip(parameters, initial_parameters):
        parameter._data = copy.deepcopy(initial)
        parameter.zero_grad()


def _uray_train_step(nn, model, parameters, inputs, targets, args):
    states = {id(parameter): {} for parameter in parameters}
    for parameter in parameters:
        parameter.zero_grad()
    _, _, loss = _uray_forward_loss(
        nn,
        model,
        inputs,
        targets,
        args.batch_size,
        args.sequence_length,
        args.vocab_size,
    )
    loss.backward()
    for parameter in parameters:
        parameter.apply_adam(args.learning_rate, states[id(parameter)])
    return loss.item()


def _torch_train_step(
    torch, functional, block, head, optimizer, inputs, labels, mask
):
    optimizer.zero_grad(set_to_none=True)
    _, _, loss = _torch_forward_loss(
        torch, functional, block, head, inputs, labels, mask
    )
    loss.backward()
    optimizer.step()
    return float(loss.item())


def _median_mad(values):
    median = statistics.median(values)
    mad = statistics.median(abs(value - median) for value in values)
    return median, mad


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("native", "numpy", "python"), default="native")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--sequence-length", type=int, default=64)
    parser.add_argument("--embed-dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--vocab-size", type=int, default=256)
    parser.add_argument("--iterations", type=int, default=7)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--torch-threads", type=int, default=1)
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
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    set_backend(args.backend)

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
        device="cpu",
        dtype=torch.float32,
    )
    torch_head = torch.nn.Linear(
        args.embed_dim, args.vocab_size, device="cpu", dtype=torch.float32
    )
    torch_block.train()
    torch_head.train()
    _copy_uray_parameters_to_torch(
        torch, uray_model, torch_block, torch_head
    )
    torch_mask = torch.triu(
        torch.ones(
            (args.sequence_length, args.sequence_length),
            dtype=torch.bool,
            device="cpu",
        ),
        diagonal=1,
    )

    inputs, labels, targets = _make_inputs(
        args.batch_size,
        args.sequence_length,
        args.embed_dim,
        args.vocab_size,
        args.seed,
    )
    correctness = _check_correctness(
        torch,
        functional,
        nn,
        uray_model,
        uray_parameters,
        torch_block,
        torch_head,
        inputs,
        labels,
        targets,
        args.batch_size,
        args.sequence_length,
        args.vocab_size,
        args.atol,
        args.rtol,
    )

    initial_uray = [copy.deepcopy(parameter.data) for parameter in uray_parameters]
    initial_torch = {
        key: value.detach().clone()
        for key, value in {
            **torch_block.state_dict(),
            **{f"head.{key}": value for key, value in torch_head.state_dict().items()},
        }.items()
    }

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
        return torch.optim.Adam(
            list(torch_block.parameters()) + list(torch_head.parameters()),
            lr=args.learning_rate,
            eps=1e-8,
        )

    samples = {"uray": [], "pytorch": []}
    losses = {"uray": [], "pytorch": []}
    paired_ratios = []
    total_runs = args.warmups + args.iterations
    for index in range(total_runs):
        _reset_uray(uray_parameters, initial_uray)
        optimizer = reset_torch()
        order = (
            ("uray", "pytorch")
            if (index + args.seed) % 2
            else ("pytorch", "uray")
        )
        for backend in order:
            started = time.perf_counter()
            if backend == "uray":
                loss_value = _uray_train_step(
                    nn, uray_model, uray_parameters, inputs, targets, args
                )
            else:
                loss_value = _torch_train_step(
                    torch,
                    functional,
                    torch_block,
                    torch_head,
                    optimizer,
                    inputs,
                    labels,
                    torch_mask,
                )
            elapsed = time.perf_counter() - started
            if index >= args.warmups:
                samples[backend].append(elapsed)
                losses[backend].append(loss_value)
        if index >= args.warmups:
            paired_ratios.append(samples["uray"][-1] / samples["pytorch"][-1])

    uray_median, uray_mad = _median_mad(samples["uray"])
    torch_median, torch_mad = _median_mad(samples["pytorch"])
    paired_ratio_median, paired_ratio_mad = _median_mad(paired_ratios)
    uray_rate = args.batch_size * args.sequence_length / uray_median
    torch_rate = args.batch_size * args.sequence_length / torch_median
    report = {
        "workload": "gpt_style_decoder_block_train_step",
        "device": "cpu",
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
            "dtype_torch": "float32",
            "dtype_uray": "Python float / native double",
            "optimizer": "Adam",
        },
        "correctness": correctness,
        "results": {
            "uray": {
                "median_seconds": uray_median,
                "mad_seconds": uray_mad,
                "tokens_per_second": uray_rate,
                "median_step_loss": statistics.median(losses["uray"]),
                "samples_seconds": samples["uray"],
            },
            "pytorch": {
                "median_seconds": torch_median,
                "mad_seconds": torch_mad,
                "tokens_per_second": torch_rate,
                "median_step_loss": statistics.median(losses["pytorch"]),
                "samples_seconds": samples["pytorch"],
            },
            "paired_uray_over_pytorch_ratio": {
                "median": paired_ratio_median,
                "mad": paired_ratio_mad,
                "samples": paired_ratios,
            },
            "ratio_of_backend_medians": uray_median / torch_median,
            "uray_speedup_over_pytorch": 1.0 / paired_ratio_median,
        },
        "scope_note": (
            "One decoder block plus LM head on fixed input embeddings; "
            "tokenization, embedding lookup, data loading, GPU, and .ur parsing "
            "are excluded; U-Ray's ML module is called directly."
        ),
    }

    print(
        "GPT-style CPU training step: "
        f"U-Ray={uray_median:.6f}s (MAD {uray_mad:.6f}s), "
        f"PyTorch={torch_median:.6f}s (MAD {torch_mad:.6f}s), "
        f"paired U-Ray/PyTorch={paired_ratio_median:.3f}x "
        f"(MAD {paired_ratio_mad:.3f}x)"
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
        f"torch_threads={torch.get_num_threads()}"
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
