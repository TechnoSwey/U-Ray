import contextlib
import io
import json
import unittest
from unittest.mock import patch

from diagnostics import _probe_gpu
from main import main


class DiagnosticsTests(unittest.TestCase):
    def test_doctor_reports_optional_gpu_and_cpu_fallback(self):
        output = io.StringIO()
        with patch(
            "diagnostics._probe_native",
            return_value={"available": True, "reason": None},
        ), patch(
            "diagnostics._probe_gpu",
            return_value={"available": False, "reason": "CuPy не установлен"},
        ), patch(
            "diagnostics._probe_compiler",
            return_value={"available": True, "name": "cc", "path": "/usr/bin/cc"},
        ):
            with contextlib.redirect_stdout(output):
                status = main(["doctor"])

        self.assertEqual(status, 0)
        self.assertIn("GPU mode unavailable: CuPy не установлен", output.getvalue())
        self.assertIn("GPU stays off by default", output.getvalue())
        self.assertIn("continue on the CPU backend", output.getvalue())

    def test_doctor_json_is_machine_readable(self):
        output = io.StringIO()
        with patch(
            "diagnostics._probe_native",
            return_value={"available": True, "reason": None},
        ), patch(
            "diagnostics._probe_gpu",
            return_value={"available": False, "reason": "CUDA device not found"},
        ):
            with contextlib.redirect_stdout(output):
                status = main(["doctor", "--json"])

        self.assertEqual(status, 0)
        report = json.loads(output.getvalue())
        self.assertEqual(report["gpu_default"], "off")
        self.assertFalse(report["gpu"]["available"])
        self.assertIn("c_compiler", report)

    def test_gpu_probe_reports_missing_cupy(self):
        with patch(
            "diagnostics.importlib.import_module",
            side_effect=ModuleNotFoundError("No module named 'cupy'"),
        ):
            report = _probe_gpu()

        self.assertFalse(report["available"])
        self.assertIn("cupy", report["reason"].lower())

    def test_gpu_probe_reports_missing_device(self):
        class FakeRuntime:
            @staticmethod
            def getDeviceCount():
                return 0

        class FakeCuPy:
            cuda = type("Cuda", (), {"runtime": FakeRuntime})()

        with patch(
            "diagnostics.importlib.import_module",
            return_value=FakeCuPy(),
        ):
            report = _probe_gpu()

        self.assertFalse(report["available"])
        self.assertEqual(report["reason"], "CUDA-устройство не найдено")


if __name__ == "__main__":
    unittest.main()
