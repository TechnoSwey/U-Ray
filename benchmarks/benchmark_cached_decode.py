#!/usr/bin/env python3
"""Compare Python and native incremental Transformer decoder steps."""

import argparse
import platform
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from _common import assert_nested_close, run_interleaved
from modules import ModuleRegistry
from tensor import NativeTensorBuffer, get_native, set_backend


def _random_rows(rng, batches, rows, features):
    return [
        [
            [rng.uniform(-1.0, 1.0) for _ in range(features)]
            for _ in range(rows)
        ]
        for _ in range(batches)
    ]


def _project_rows(rows, weights, bias):
    return [
        [
            [
                sum(
                    row[feature] * weights[feature][column]
                    for feature in range(len(row))
                ) + bias[column]
                for column in range(len(bias))
            ]
            for row in sample
        ]
        for sample in rows
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--features", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument(
        "--cache-lengths", default="128,512,2048",
        help="comma-separated self-attention KV-cache lengths",
    )
    parser.add_argument("--iterations", type=int, default=7)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    try:
        cache_lengths = [int(value) for value in args.cache_lengths.split(",")]
    except ValueError:
        parser.error("--cache-lengths must be comma-separated positive integers")
    if (
        min(
            args.batch_size, args.features, args.heads, args.iterations,
        ) <= 0
        or args.features % args.heads
        or args.warmups < 0
        or not cache_lengths
        or any(length <= 0 for length in cache_lengths)
    ):
        parser.error("invalid dimensions, lengths, or iteration counts")

    nn = ModuleRegistry().get("nn")
    set_backend("python")
    nn.members["rand_seed"].fn([args.seed])
    layer = nn.members["self_attention_layer"].fn([
        args.features, args.heads, True,
    ])
    step = nn.members["self_attention_step"].fn
    set_backend("native")
    get_native()
    print(
        f"Environment: {platform.system()} {platform.release()}, "
        f"Python {platform.python_version()}, "
        f"CPU={platform.processor() or platform.machine() or 'unknown'}"
    )
    print(
        f"Protocol: batch={args.batch_size}, features={args.features}, "
        f"heads={args.heads}, iterations={args.iterations}, "
        f"warmups={args.warmups}; median and MAD; fixed KV cache"
    )

    try:
        for cache_length in cache_lengths:
            rng = random.Random(args.seed + cache_length)
            token = _random_rows(rng, args.batch_size, 1, args.features)
            token_rows = [sample[0] for sample in token]
            past = _random_rows(
                rng, args.batch_size, cache_length, args.features
            )

            set_backend("python")
            initial = step([layer, token_rows])
            cache = initial["cache"]
            cache["keys"] = _project_rows(
                past, layer["Wk"].data, layer["bk"].data
            )
            cache["values"] = _project_rows(
                past, layer["Wv"].data, layer["bv"].data
            )
            cache["length"] = cache_length
            set_backend("native")
            warmed = step([layer, token_rows, cache])
            cache = warmed["cache"]
            cache["keys"] = [rows[:-1] for rows in cache["keys"]]
            cache["values"] = [rows[:-1] for rows in cache["values"]]
            cache["length"] = cache_length
            cache["native_keys"] = NativeTensorBuffer.from_nested(
                cache["keys"], [args.batch_size, cache_length, args.features]
            )
            cache["native_values"] = NativeTensorBuffer.from_nested(
                cache["values"], [args.batch_size, cache_length, args.features]
            )

            def run_backend(backend):
                set_backend(backend)
                return step([layer, token_rows, cache])["output"].to_list()

            parity_python = run_backend("python")
            parity_native = run_backend("native")
            assert_nested_close(
                parity_python, parity_native, atol=1e-9, rtol=1e-8
            )
            results = run_interleaved(
                ("python", "native"),
                run_backend,
                iterations=args.iterations,
                warmups=args.warmups,
                seed=args.seed + cache_length,
                keep_results=True,
            )
            python_times = results["python"]["samples"]
            native_times = results["native"]["samples"]
            python_median = statistics.median(python_times)
            native_median = statistics.median(native_times)
            python_mad = statistics.median(
                abs(value - python_median) for value in python_times
            )
            native_mad = statistics.median(
                abs(value - native_median) for value in native_times
            )
            max_difference = max(
                abs(left - right)
                for left_row, right_row in zip(
                    results["python"]["last"], results["native"]["last"]
                )
                for left, right in zip(left_row, right_row)
            )
            print(
                f"cache_length={cache_length}: "
                f"python={python_median * 1000:.3f}ms "
                f"(MAD {python_mad * 1000:.3f}), "
                f"native={native_median * 1000:.3f}ms "
                f"(MAD {native_mad * 1000:.3f}), "
                f"native/python={native_median / python_median:.3f}x, "
                f"max_abs_diff={max_difference:.3g}"
            )
    finally:
        set_backend("python")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
