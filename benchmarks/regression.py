#!/usr/bin/env python3
"""Run correctness-checked CPU/GPU benchmarks and compare local baselines."""

import argparse
from datetime import datetime, timezone
import json
import math
import os
import platform
from pathlib import Path
import random
import statistics
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

from _common import assert_nested_close, configure_numpy_threads

NUMPY_THREADS = configure_numpy_threads()

from autograd import GradTensor
from modules import ModuleRegistry
from tensor import (
    get_backend,
    get_backend_fallback_reason,
    get_numpy,
    set_backend,
)


SCHEMA_VERSION = 1
EXIT_SKIPPED = 77


class BenchmarkError(Exception):
    """Invalid backend, baseline, or benchmark result."""


def _package_version(name):
    try:
        from importlib import metadata

        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not-installed"


def _fingerprint(backend):
    numpy_module = get_numpy()
    fingerprint = {
        "backend": backend,
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor() or platform.machine(),
        "logical_cpus": os.cpu_count() or 0,
        "python": platform.python_version(),
        "numpy_threads": NUMPY_THREADS,
        "numpy": _package_version("numpy"),
    }
    if backend == "gpu":
        if numpy_module is None:
            raise BenchmarkError("GPU backend has no active CuPy module")
        try:
            device_id = int(numpy_module.cuda.Device().id)
            properties = numpy_module.cuda.runtime.getDeviceProperties(device_id)
            device_name = properties.get("name", "unknown")
            if isinstance(device_name, bytes):
                device_name = device_name.decode("utf-8", errors="replace")
            fingerprint["device"] = device_name
            fingerprint["device_id"] = device_id
            fingerprint["compute_capability"] = (
                int(properties.get("major", 0)),
                int(properties.get("minor", 0)),
            )
            fingerprint["cuda_runtime"] = int(
                numpy_module.cuda.runtime.runtimeGetVersion()
            )
            fingerprint["cupy"] = str(numpy_module.__version__)
        except Exception as error:
            raise BenchmarkError(
                f"не удалось получить сведения о CUDA-устройстве: {error}"
            ) from error
    else:
        fingerprint["device"] = "cpu"
    return fingerprint


def _make_workloads(seed):
    rng = random.Random(seed)
    left_values = [
        [rng.uniform(-0.5, 0.5) for _ in range(64)]
        for _ in range(64)
    ]
    right_values = [
        [rng.uniform(-0.5, 0.5) for _ in range(64)]
        for _ in range(64)
    ]
    left = None
    right = None

    images = [
        [
            [
                [rng.uniform(-1.0, 1.0) for _ in range(10)]
                for _ in range(10)
            ]
        ]
        for _ in range(2)
    ]
    kernels = [
        [
            [
                [rng.uniform(-0.2, 0.2) for _ in range(3)]
                for _ in range(3)
            ]
        ]
        for _ in range(2)
    ]
    biases = [0.1, -0.1]

    features = [
        [rng.uniform(-1.0, 1.0) for _ in range(16)]
        for _ in range(48)
    ]
    labels = []
    for index in range(len(features)):
        target = [0.0] * 4
        target[index % 4] = 1.0
        labels.append(target)

    nn = ModuleRegistry().get("nn")
    nn.members["rand_seed"].fn([seed])
    model = nn.members["mlp"].fn([[16, 32, 4], "relu", "softmax"])

    def matmul():
        nonlocal left, right
        if left is None:
            from tensor import Tensor

            left = Tensor(left_values)
            right = Tensor(right_values)
        return left.matmul(right).data

    def conv2d_forward_backward():
        x = GradTensor(images, requires_grad=True)
        weight = GradTensor(kernels, requires_grad=True)
        bias = GradTensor(biases, requires_grad=True)
        output = x.conv2d(weight, bias, stride=1, padding=1)
        output.mean().backward()
        return output.data, x.grad, weight.grad, bias.grad

    def mlp_evaluate():
        return nn.members["evaluate"].fn([
            model, features, labels, "cce",
        ])

    return {
        "matmul_64": matmul,
        "conv2d_forward_backward": conv2d_forward_backward,
        "mlp_evaluate": mlp_evaluate,
    }


def _measure(function, iterations, warmups):
    for _ in range(warmups):
        function()
    samples = []
    result = None
    for _ in range(iterations):
        started = time.perf_counter()
        result = function()
        samples.append(time.perf_counter() - started)
    median = statistics.median(samples)
    return {
        "median_seconds": median,
        "mad_seconds": statistics.median(
            abs(sample - median) for sample in samples
        ),
        "samples_seconds": samples,
        "result": result,
    }


def run_suite(backend, *, iterations=5, warmups=1, seed=2026):
    """Run all workloads and compare their outputs with the Python backend."""
    if backend not in ("python", "native", "numpy", "gpu"):
        raise BenchmarkError(f"неизвестный backend {backend!r}")
    if iterations <= 0 or warmups < 0:
        raise BenchmarkError("iterations должен быть > 0, warmups >= 0")

    set_backend("python")
    workloads = _make_workloads(seed)
    reference = {
        name: function() for name, function in workloads.items()
    }

    try:
        actual_backend = set_backend(backend)
    except Exception:
        set_backend("python")
        raise
    if backend == "gpu" and actual_backend != "gpu":
        reason = get_backend_fallback_reason() or "CUDA недоступна"
        return {
            "schema_version": SCHEMA_VERSION,
            "status": "skipped",
            "requested_backend": backend,
            "actual_backend": actual_backend,
            "skip_reason": reason,
            "cases": {},
        }
    if actual_backend != backend:
        raise BenchmarkError(
            f"запрошен backend {backend}, активирован {actual_backend}"
        )

    measured = {}
    for name, function in workloads.items():
        result = _measure(function, iterations, warmups)
        try:
            assert_nested_close(
                reference[name],
                result["result"],
                atol=1e-6,
                rtol=1e-5,
            )
        except AssertionError as error:
            raise BenchmarkError(
                f"{name}: результат отличается от Python reference: {error}"
            ) from error
        values = result.pop("result")
        measured[name] = {
            **result,
            "quality": "passed",
            "result_shape": _shape_of(values),
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "passed",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "requested_backend": backend,
        "actual_backend": actual_backend,
        "fingerprint": _fingerprint(actual_backend),
        "protocol": {
            "iterations": iterations,
            "warmups": warmups,
            "seed": seed,
            "numpy_threads": NUMPY_THREADS,
        },
        "cases": measured,
    }


def _shape_of(value):
    if isinstance(value, tuple):
        return {"tuple": [_shape_of(item) for item in value]}
    if not isinstance(value, list):
        return []
    if not value:
        return [0]
    child_shapes = [_shape_of(item) for item in value]
    if any(shape != child_shapes[0] for shape in child_shapes[1:]):
        return [len(value), "ragged"]
    return [len(value)] + child_shapes[0]


def compare_reports(current, baseline, max_regression=0.2):
    """Compare same-machine baselines; return per-case gate outcomes."""
    if current.get("schema_version") != SCHEMA_VERSION \
            or baseline.get("schema_version") != SCHEMA_VERSION:
        raise BenchmarkError("версия формата baseline не поддерживается")
    if current.get("status") != "passed" or baseline.get("status") != "passed":
        raise BenchmarkError("сравнивать можно только успешные прогоны")
    if current.get("fingerprint") != baseline.get("fingerprint"):
        raise BenchmarkError(
            "baseline создан на другой конфигурации; нужен baseline "
            "с тем же backend, CPU/GPU, ОС и версиями runtime"
        )

    current_cases = current.get("cases", {})
    baseline_cases = baseline.get("cases", {})
    if set(current_cases) != set(baseline_cases):
        raise BenchmarkError(
            "набор benchmark cases изменился; создайте новый baseline"
        )

    comparisons = []
    passed = True
    for name in sorted(current_cases):
        baseline_time = baseline_cases[name].get("median_seconds")
        current_time = current_cases[name].get("median_seconds")
        if (
            not isinstance(baseline_time, (int, float))
            or not math.isfinite(baseline_time)
            or baseline_time <= 0
            or not isinstance(current_time, (int, float))
            or not math.isfinite(current_time)
            or current_time <= 0
        ):
            raise BenchmarkError(f"{name}: некорректное время в baseline/report")
        ratio = current_time / baseline_time
        case_passed = ratio <= 1.0 + max_regression
        passed = passed and case_passed
        comparisons.append({
            "case": name,
            "baseline_seconds": baseline_time,
            "current_seconds": current_time,
            "ratio": ratio,
            "max_ratio": 1.0 + max_regression,
            "status": "passed" if case_passed else "regression",
        })
    return {"status": "passed" if passed else "regression", "cases": comparisons}


def save_report(report, path):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=target.name + ".",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(report, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(target)
    except Exception:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise


def load_report(path):
    try:
        with Path(path).open("r", encoding="utf-8") as stream:
            value = json.load(stream)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise BenchmarkError(f"не удалось прочитать baseline: {error}") from error
    if not isinstance(value, dict):
        raise BenchmarkError("baseline должен быть JSON-объектом")
    return value


def _render(report, comparison=None):
    if report["status"] == "skipped":
        return (
            f"SKIPPED: backend={report['requested_backend']}; "
            f"GPU не запущен, активен CPU backend "
            f"{report['actual_backend']}: {report['skip_reason']}"
        )
    lines = [
        f"U-Ray benchmark regression — backend={report['actual_backend']}",
        f"Environment: {report['fingerprint']}",
        (
            "Protocol: "
            f"{report['protocol']['iterations']} iterations, "
            f"{report['protocol']['warmups']} warmups, "
            f"seed={report['protocol']['seed']}"
        ),
    ]
    for name, result in report["cases"].items():
        lines.append(
            f"  {name}: {result['median_seconds']:.6f}s median "
            f"(MAD {result['mad_seconds']:.6f}s), correctness passed"
        )
    if comparison:
        lines.append(
            f"Baseline comparison: {comparison['status']} "
            f"(max allowed slowdown {comparison['max_regression']:.1%})"
        )
        for case in comparison["cases"]:
            lines.append(
                f"  {case['case']}: {case['ratio']:.3f}x baseline "
                f"({case['status']})"
            )
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        choices=("native", "numpy", "gpu", "python"),
        default="native",
    )
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--compare",
        metavar="BASELINE.json",
        help="сравнить с baseline того же backend и той же машины",
    )
    parser.add_argument(
        "--save",
        metavar="BASELINE.json",
        help="атомарно сохранить текущий успешный прогон как baseline",
    )
    parser.add_argument(
        "--max-regression",
        type=float,
        default=0.20,
        help="допустимое замедление относительно baseline (по умолчанию 20%%)",
    )
    parser.add_argument("--format", choices=("text", "json"), default="text")
    args = parser.parse_args(argv)
    if (
        args.iterations <= 0
        or args.warmups < 0
        or args.max_regression < 0
        or args.max_regression > 10
        or not math.isfinite(args.max_regression)
    ):
        parser.error(
            "iterations должен быть > 0, warmups >= 0, "
            "max-regression должен быть в диапазоне [0, 10]"
        )

    report = None
    comparison = None
    try:
        report = run_suite(
            args.backend,
            iterations=args.iterations,
            warmups=args.warmups,
            seed=args.seed,
        )
        if report["status"] == "skipped":
            payload = {**report, "exit_code": EXIT_SKIPPED}
            print(
                json.dumps(payload, indent=2, ensure_ascii=False)
                if args.format == "json" else _render(report)
            )
            return EXIT_SKIPPED
        if args.compare:
            comparison = compare_reports(
                report, load_report(args.compare), args.max_regression
            )
            comparison["max_regression"] = args.max_regression
        if args.save and (
            comparison is None or comparison["status"] == "passed"
        ):
            save_report(report, args.save)
        if args.format == "json":
            payload = dict(report)
            if comparison is not None:
                payload["comparison"] = comparison
            payload["exit_code"] = (
                0 if comparison is None or comparison["status"] == "passed"
                else 1
            )
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(_render(report, comparison))
        return (
            1 if comparison is not None
            and comparison["status"] != "passed" else 0
        )
    except (BenchmarkError, AssertionError, OSError) as error:
        if args.format == "json":
            print(json.dumps({
                "schema_version": SCHEMA_VERSION,
                "status": "failed",
                "error": str(error),
                "exit_code": 1,
            }, indent=2, ensure_ascii=False))
        else:
            print(f"BENCHMARK FAILED: {error}", file=sys.stderr)
        return 1
    finally:
        set_backend("python")


if __name__ == "__main__":
    raise SystemExit(main())
