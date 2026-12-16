import unittest
from types import SimpleNamespace

from benchmarks.benchmark_gpt_torch import _precision_metadata


class GPTBenchmarkPrecisionTests(unittest.TestCase):
    def test_gpu_float32_is_reported_as_precision_matched(self):
        report = _precision_metadata(SimpleNamespace(
            backend="gpu",
            torch_dtype="float32",
            uray_float32_matmul=False,
        ))
        self.assertEqual(report["dtype_uray"], "CuPy float32")
        self.assertEqual(report["uray_dtype_label"], "float32")
        self.assertTrue(report["precision_matched"])
        self.assertTrue(report["matmul_precision_matched"])

    def test_native_double_against_torch_float32_is_marked_mixed(self):
        report = _precision_metadata(SimpleNamespace(
            backend="native",
            torch_dtype="float32",
            uray_float32_matmul=False,
        ))
        self.assertEqual(
            report["dtype_uray"], "Python float / native double"
        )
        self.assertFalse(report["precision_matched"])
        self.assertFalse(report["matmul_precision_matched"])

    def test_native_float32_gemm_against_torch_float32(self):
        report = _precision_metadata(SimpleNamespace(
            backend="native",
            torch_dtype="float32",
            uray_float32_matmul=True,
        ))
        self.assertEqual(
            report["dtype_uray"],
            "float32 GEMM with double scalar/autograd",
        )
        self.assertFalse(report["precision_matched"])
        self.assertTrue(report["matmul_precision_matched"])


if __name__ == "__main__":
    unittest.main()
