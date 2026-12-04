"""Environment diagnostics for optional U-Ray ML backends."""

import importlib
import json
import math
import os
import platform
import shutil
import sys


def _short_error(error):
    message = str(error).strip().splitlines()
    return (message[0] if message else type(error).__name__)[:240]


def _probe_compiler():
    requested = os.environ.get("CC")
    candidates = ([requested] if requested else []) + ["cc", "clang", "gcc"]
    for candidate in candidates:
        if candidate:
            path = shutil.which(candidate)
            if path:
                return {"available": True, "name": candidate, "path": path}
    return {"available": False, "name": None, "path": None}


def _probe_native():
    try:
        from native_backend import load_native
        load_native()
    except Exception as error:
        return {"available": False, "reason": _short_error(error)}
    return {"available": True, "reason": None}


def _probe_gpu():
    try:
        cupy = importlib.import_module("cupy")
    except Exception as error:
        message = _short_error(error)
        if "cupy" not in message.lower():
            message = f"не удалось загрузить CuPy: {message}"
        return {"available": False, "reason": message}

    try:
        device_count = int(cupy.cuda.runtime.getDeviceCount())
        if device_count < 1:
            return {
                "available": False,
                "reason": "CUDA-устройство не найдено",
            }

        properties = cupy.cuda.runtime.getDeviceProperties(0)
        name = properties.get("name", "неизвестное устройство")
        if isinstance(name, bytes):
            name = name.decode("utf-8", errors="replace")

        left = cupy.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=cupy.float32)
        right = cupy.asnumpy(left @ left).tolist()
        expected = [[7.0, 10.0], [15.0, 22.0]]
        if len(right) != 2 or any(
            not math.isclose(right[row][col], expected[row][col])
            for row in range(2)
            for col in range(2)
        ):
            raise RuntimeError("GPU smoke-test вернул неверный результат")
    except Exception as error:
        return {"available": False, "reason": _short_error(error)}

    runtime_version = None
    driver_version = None
    try:
        runtime_version = cupy.cuda.runtime.runtimeGetVersion()
    except Exception:
        pass
    try:
        driver_version = cupy.cuda.runtime.driverGetVersion()
    except Exception:
        pass
    return {
        "available": True,
        "device_count": device_count,
        "device": str(name),
        "runtime_version": runtime_version,
        "driver_version": driver_version,
        "smoke_test": "passed",
    }


def collect_diagnostics():
    """Collect optional-backend status without changing the active backend."""
    try:
        import importlib.util
        numpy_installed = importlib.util.find_spec("numpy") is not None
    except (ImportError, ValueError):
        numpy_installed = False

    return {
        "python": sys.version.split()[0],
        "platform": f"{platform.system()} {platform.machine()}",
        "c_compiler": _probe_compiler(),
        "native_cpu": _probe_native(),
        "numpy_installed": numpy_installed,
        "gpu": _probe_gpu(),
        "gpu_default": "off",
    }


def format_diagnostics(report, as_json=False):
    if as_json:
        return json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)

    compiler = report["c_compiler"]
    native = report["native_cpu"]
    gpu = report["gpu"]
    lines = [
        "U-Ray environment diagnostics",
        f"Python: {report['python']}",
        f"Platform: {report['platform']}",
        "C compiler: "
        + (
            f"{compiler['name']} ({compiler['path']})"
            if compiler["available"] else "not found"
        ),
        "Native CPU backend: "
        + (
            "ready"
            if native["available"]
            else f"unavailable ({native['reason']})"
        ),
        "NumPy: " + ("installed" if report["numpy_installed"] else "not installed"),
    ]
    if gpu["available"]:
        lines.append(
            f"GPU: available — {gpu['device']} ({gpu['device_count']} device(s))"
        )
        lines.append(f"CUDA smoke-test: {gpu['smoke_test']}")
        if gpu["runtime_version"] is not None:
            lines.append(f"CUDA runtime version: {gpu['runtime_version']}")
        if gpu["driver_version"] is not None:
            lines.append(f"CUDA driver version: {gpu['driver_version']}")
    else:
        lines.append(f"GPU mode unavailable: {gpu['reason']}")
        lines.append(
            "GPU stays off by default; U-Ray can continue on the CPU backend."
        )
    return "\n".join(lines)
