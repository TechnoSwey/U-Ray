import tempfile
import unittest
from pathlib import Path

from benchmarks.regression import (
    BenchmarkError,
    compare_reports,
    load_report,
    run_suite,
    save_report,
)
from tensor import get_backend, set_backend


class BenchmarkRegressionTests(unittest.TestCase):
    def tearDown(self):
        set_backend("python")

    @staticmethod
    def _report(matmul_time=1.0, backend="native"):
        return {
            "schema_version": 1,
            "status": "passed",
            "fingerprint": {
                "backend": backend,
                "system": "test",
                "device": "cpu",
            },
            "cases": {
                "matmul_64": {"median_seconds": matmul_time},
                "conv2d_forward_backward": {"median_seconds": 2.0},
            },
        }

    def test_baseline_comparison_accepts_within_threshold(self):
        baseline = self._report()
        current = self._report(matmul_time=1.15)
        result = compare_reports(current, baseline, max_regression=0.2)
        self.assertEqual(result["status"], "passed")
        self.assertAlmostEqual(result["cases"][1]["ratio"], 1.15)

    def test_baseline_comparison_detects_slowdown_and_configuration_mismatch(self):
        result = compare_reports(
            self._report(matmul_time=1.25),
            self._report(),
            max_regression=0.2,
        )
        self.assertEqual(result["status"], "regression")
        with self.assertRaisesRegex(BenchmarkError, "другой конфигурации"):
            compare_reports(
                self._report(backend="numpy"),
                self._report(),
            )

    def test_baseline_save_and_load_round_trip(self):
        expected = self._report()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cpu-baseline.json"
            save_report(expected, path)
            self.assertEqual(load_report(path), expected)
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_python_smoke_measures_all_cases_and_checks_results(self):
        report = run_suite(
            "python", iterations=1, warmups=0, seed=13,
        )
        self.assertEqual(report["status"], "passed")
        self.assertEqual(get_backend(), "python")
        self.assertEqual(
            set(report["cases"]),
            {
                "matmul_64",
                "conv2d_forward_backward",
                "mlp_evaluate",
            },
        )
        for result in report["cases"].values():
            self.assertGreater(result["median_seconds"], 0.0)
            self.assertEqual(result["quality"], "passed")

    def test_invalid_comparison_inputs_are_rejected(self):
        with self.assertRaisesRegex(BenchmarkError, "формата baseline"):
            compare_reports(
                {"schema_version": 2},
                self._report(),
            )
        with self.assertRaisesRegex(BenchmarkError, "набор benchmark cases"):
            compare_reports(
                self._report(),
                {
                    **self._report(),
                    "cases": {"matmul_64": {"median_seconds": 1.0}},
                },
            )


if __name__ == "__main__":
    unittest.main()
