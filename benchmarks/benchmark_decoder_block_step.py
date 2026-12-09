#!/usr/bin/env python3
"""Compare Python/native full decoder-block steps and their main phases."""

import argparse
import platform
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from _common import assert_nested_close, run_interleaved
from autograd import as_grad_tensor
from modules import ModuleRegistry
from tensor import NativeTensorBuffer, get_native, set_backend


def _random_matrix(rng, rows, columns):
    return [
        [rng.uniform(-1.0, 1.0) for _ in range(columns)]
        for _ in range(rows)
    ]


def _random_batch(rng, batches, rows, columns):
    return [
        _random_matrix(rng, rows, columns)
        for _ in range(batches)
    ]


def _trim_warm_step(cache, batch_size, cache_length, features):
    for layer_cache in cache["attention_caches"]:
        keys = [rows[:-1] for rows in layer_cache["keys"]]
        values = [rows[:-1] for rows in layer_cache["values"]]
        layer_cache["keys"] = keys
        layer_cache["values"] = values
        layer_cache["length"] = cache_length
        layer_cache["native_keys"] = NativeTensorBuffer.from_nested(
            keys, [batch_size, cache_length, features]
        )
        layer_cache["native_values"] = NativeTensorBuffer.from_nested(
            values, [batch_size, cache_length, features]
        )
    return cache


def _measure(nn, model, blocks, model_cache, token, cache_length, args):
    full_step = nn.members["transformer_decoder_step"].fn
    block_step = nn.members["transformer_block_step"].fn
    attention_step = nn.members["self_attention_step"].fn
    forward_layers = nn.members["forward_layers"].fn
    block = blocks[0]
    cache = model_cache["attention_caches"][0]
    ff_model = nn.members["sequential"].fn([block["ff_layers"]])
    attention_layer = block["attention"]

    def normalized_token(backend):
        set_backend(backend)
        return as_grad_tensor(token).layer_norm(
            block["norm1"]["gamma"],
            block["norm1"]["beta"],
            block["norm1"]["epsilon"],
        )

    def run_full(backend):
        set_backend(backend)
        return full_step([model, token, model_cache])["output"].to_list()

    def run_attention(backend):
        normalized = normalized_token(backend)
        return attention_step(
            [attention_layer, normalized, cache]
        )["output"].to_list()

    attention_outputs = {
        backend: run_attention(backend)
        for backend in ("python", "native")
    }

    def run_first_block(backend):
        set_backend(backend)
        return block_step([block, token, cache])["output"].to_list()

    first_block_outputs = {
        backend: run_first_block(backend)
        for backend in ("python", "native")
    }

    def run_post_attention(backend):
        set_backend(backend)
        attended = as_grad_tensor(attention_outputs[backend])
        residual = as_grad_tensor(token).add(attended)
        normalized = residual.layer_norm(
            block["norm2"]["gamma"],
            block["norm2"]["beta"],
            block["norm2"]["epsilon"],
        )
        feed_forward = forward_layers([ff_model, normalized, False])
        return residual.add(as_grad_tensor(feed_forward)).to_list()

    phases = {
        "full": run_full,
        "pre-norm + attention": run_attention,
        "post-attention + FFN": run_post_attention,
    }
    summaries = {}
    for phase_name, run_phase in phases.items():
        summaries[phase_name] = run_interleaved(
            ("python", "native"),
            run_phase,
            iterations=args.iterations,
            warmups=args.warmups,
            seed=args.seed + cache_length,
            keep_results=True,
        )

    for phase_name in ("pre-norm + attention", "post-attention + FFN"):
        assert_nested_close(
            summaries[phase_name]["python"]["last"],
            summaries[phase_name]["native"]["last"],
            atol=1e-9,
            rtol=1e-8,
        )
    assert_nested_close(
        summaries["full"]["python"]["last"],
        summaries["full"]["native"]["last"],
        atol=1e-9,
        rtol=1e-8,
    )
    for backend in ("python", "native"):
        assert_nested_close(
            first_block_outputs[backend],
            summaries["post-attention + FFN"][backend]["last"],
            atol=1e-9,
            rtol=1e-8,
        )

    print(
        f"blocks={len(blocks)}, batch={len(token)}, "
        f"KV-cache length={cache_length}"
    )
    for phase_name, summary in summaries.items():
        python_times = summary["python"]["samples"]
        native_times = summary["native"]["samples"]
        python_median = statistics.median(python_times)
        native_median = statistics.median(native_times)
        python_mad = statistics.median(
            abs(value - python_median) for value in python_times
        )
        native_mad = statistics.median(
            abs(value - native_median) for value in native_times
        )
        print(
            f"  {phase_name}: Python={python_median * 1000:.3f}ms "
            f"(MAD {python_mad * 1000:.3f}), "
            f"native={native_median * 1000:.3f}ms "
            f"(MAD {native_mad * 1000:.3f}), "
            f"native/Python={native_median / python_median:.3f}x"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-sizes", default="1,4")
    parser.add_argument("--block-counts", default="1,2,4")
    parser.add_argument("--features", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--cache-lengths", default="128,512,2048")
    parser.add_argument("--iterations", type=int, default=7)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    try:
        cache_lengths = [int(value) for value in args.cache_lengths.split(",")]
        batch_sizes = [int(value) for value in args.batch_sizes.split(",")]
        block_counts = [int(value) for value in args.block_counts.split(",")]
    except ValueError:
        parser.error(
            "--cache-lengths, --batch-sizes and --block-counts must be "
            "comma-separated positive integers"
        )
    if (
        min(
            args.features, args.heads, args.hidden_dim, args.iterations,
        ) <= 0
        or args.features % args.heads
        or args.warmups < 0
        or not cache_lengths
        or not batch_sizes
        or not block_counts
        or any(size <= 0 for size in batch_sizes)
        or any(count <= 0 for count in block_counts)
        or any(length <= 0 for length in cache_lengths)
    ):
        parser.error("invalid dimensions, lengths, or iteration counts")

    nn = ModuleRegistry().get("nn")
    set_backend("python")
    set_backend("native")
    native_kernels = get_native()
    print(
        f"Environment: {platform.system()} {platform.release()}, "
        f"Python {platform.python_version()}, "
        f"CPU={platform.processor() or platform.machine() or 'unknown'}"
    )
    print(
        f"Protocol: batches={batch_sizes}, blocks={block_counts}, "
        f"features={args.features}, "
        f"heads={args.heads}, hidden={args.hidden_dim}, "
        f"iterations={args.iterations}, warmups={args.warmups}; "
        "fixed cache, paired backend order, medians and MAD"
    )

    try:
        for block_count in block_counts:
            set_backend("python")
            nn.members["rand_seed"].fn([args.seed + block_count])
            blocks = [
                nn.members["transformer_block"].fn([
                    args.features, args.heads, args.hidden_dim, 0.0, True,
                ])
                for _ in range(block_count)
            ]
            model = nn.members["sequential"].fn([blocks])
            for batch_size in batch_sizes:
                for cache_length in cache_lengths:
                    rng = random.Random(
                        args.seed + block_count * 1009
                        + batch_size * 101 + cache_length
                    )
                    token = _random_matrix(rng, batch_size, args.features)
                    set_backend("python")
                    initial = nn.members["transformer_decoder_step"].fn(
                        [model, token]
                    )
                    model_cache = initial["cache"]
                    for block_index, block in enumerate(blocks):
                        layer_cache = model_cache["attention_caches"][block_index]
                        past_rng = random.Random(
                            args.seed + block_index * 7919
                            + batch_size * 101 + cache_length
                        )
                        past = _random_batch(
                            past_rng, batch_size, cache_length, args.features
                        )
                        layer_cache["keys"] = native_kernels.linear_project_rows(
                            past, block["attention"]["Wk"].data,
                            block["attention"]["bk"].data,
                        ).to_nested()
                        layer_cache["values"] = native_kernels.linear_project_rows(
                            past, block["attention"]["Wv"].data,
                            block["attention"]["bv"].data,
                        ).to_nested()
                        layer_cache["length"] = cache_length
                    set_backend("native")
                    model_cache = nn.members["transformer_decoder_step"].fn(
                        [model, token, model_cache]
                    )["cache"]
                    model_cache = _trim_warm_step(
                        model_cache, batch_size, cache_length, args.features
                    )
                    _measure(
                        nn, model, blocks, model_cache, token, cache_length, args
                    )
    finally:
        set_backend("python")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
