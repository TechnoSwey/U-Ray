import array
import contextlib
import ctypes
import io
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from errors import RuntimeErrorUray
from autograd import GradTensor
from main import main
from native_backend import _array_pointer
from tensor import (
    NativeTensorBuffer, Tensor, get_backend, get_backend_fallback_reason,
    get_native, get_numpy, set_backend,
)


class TensorBackendTests(unittest.TestCase):
    def tearDown(self):
        set_backend("python")

    def test_array_pointer_keeps_array_owner_and_uses_buffer_address(self):
        values = array.array("d", [1.25, -2.5, 4.0])
        pointer, owner = _array_pointer(values, ctypes.c_double)

        self.assertEqual(pointer.value, values.buffer_info()[0])
        self.assertIs(owner, values)
        pointed_values = ctypes.cast(
            pointer, ctypes.POINTER(ctypes.c_double)
        )
        self.assertEqual(pointed_values[1], -2.5)

    def test_native_buffer_preserves_shape_and_materializes_mutably(self):
        values = [1.0, 2.0, 3.0, 4.0]
        buffer = NativeTensorBuffer(values, [2, 2])
        tensor = Tensor(buffer)
        self.assertIs(tensor._data, buffer)
        self.assertEqual(tensor.shape(), [2, 2])

        nested = tensor.data
        self.assertEqual(nested, [[1.0, 2.0], [3.0, 4.0]])
        nested[0][0] = 9.0
        self.assertEqual(tensor.data[0][0], 9.0)
        self.assertIsInstance(tensor._data, list)

        reshaped = buffer.reshape([4])
        self.assertIs(reshaped.values, buffer.values)
        self.assertEqual(reshaped.to_nested(), [1.0, 2.0, 3.0, 4.0])

    def test_native_buffer_zeros_allocates_contiguous_shape(self):
        buffer = NativeTensorBuffer.zeros([2, 3])
        self.assertEqual(buffer.shape, (2, 3))
        self.assertEqual(buffer.values.tolist(), [0.0] * 6)

    def test_native_adam_rejects_non_finite_buffer_before_mutating(self):
        set_backend("native")
        engine = get_native()
        for scaled in (False, True):
            engine.use_scaled_adam = scaled
            parameters = NativeTensorBuffer([1.0, float("nan")], [2])
            gradient = NativeTensorBuffer([0.1, 0.2], [2])
            first = NativeTensorBuffer.zeros([2])
            second = NativeTensorBuffer.zeros([2])

            with self.assertRaisesRegex(RuntimeErrorUray, "ошибки 2"):
                engine.adam_update(
                    parameters, gradient, first, second,
                    0.01, 0.9, 0.999, 1e-8, 1,
                )

            self.assertEqual(parameters.values[0], 1.0)
            self.assertNotEqual(parameters.values[1], parameters.values[1])
            self.assertEqual(first.values.tolist(), [0.0, 0.0])
            self.assertEqual(second.values.tolist(), [0.0, 0.0])
        engine.use_scaled_adam = False

    def test_native_scaled_adam_handles_subnormal_denominator(self):
        set_backend("native")
        engine = get_native()
        for scaled in (False, True):
            engine.use_scaled_adam = scaled
            parameters = NativeTensorBuffer([1.0] * 8, [8])
            gradient = NativeTensorBuffer([0.0] * 8, [8])
            first = NativeTensorBuffer.zeros([8])
            second = NativeTensorBuffer.zeros([8])
            updated, next_first, next_second = engine.adam_update(
                parameters, gradient, first, second,
                0.001, 0.9, 0.999, 1e-320, 1,
            )
            self.assertEqual(updated.values.tolist(), [1.0] * 8)
            self.assertEqual(next_first.values.tolist(), [0.0] * 8)
            self.assertEqual(next_second.values.tolist(), [0.0] * 8)
        engine.use_scaled_adam = False

    def test_native_add_preserves_contiguous_buffer(self):
        set_backend("native")
        result = get_native().add(
            NativeTensorBuffer([1.0, 2.0, 3.0, 4.0], [2, 2]),
            [[10.0, 20.0], [30.0, 40.0]],
        )
        self.assertIsInstance(result, NativeTensorBuffer)
        self.assertEqual(result.shape, (2, 2))
        self.assertEqual(
            result.to_nested(), [[11.0, 22.0], [33.0, 44.0]]
        )

    def test_python_backend_rejects_max_on_empty_tensors(self):
        set_backend("python")
        for data in ([], [[], []]):
            with self.subTest(data=data):
                with self.assertRaisesRegex(
                    RuntimeErrorUray, "max от пустого тензора"
                ):
                    Tensor(data).max()

    def test_numpy_backend_rejects_max_on_empty_tensors(self):
        try:
            set_backend("numpy")
        except RuntimeErrorUray:
            self.skipTest("NumPy не установлен")
        for data in ([], [[], []]):
            with self.subTest(data=data):
                with self.assertRaisesRegex(
                    RuntimeErrorUray, "max от пустого тензора"
                ):
                    Tensor(data).max()

    def test_native_backend_matmul(self):
        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))
        result = Tensor([[1.0, 2.0], [3.0, 4.0]]).matmul(
            Tensor([[5.0, 6.0], [7.0, 8.0]])
        )
        self.assertEqual(result.to_list(), [[19.0, 22.0], [43.0, 50.0]])

    def test_native_matmul_d384_ffn_panel64_matches_reference(self):
        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))

        rows, reduction, columns = 128, 1536, 384
        left = array.array("d", [0.0]) * (rows * reduction)
        for row in range(rows):
            left[row * reduction + row] = 1.0
        right = array.array(
            "d",
            (((index * 13) % 101 - 50) / 101
             for index in range(reduction * columns)),
        )
        result = get_native().matmul(
            NativeTensorBuffer(left, [rows, reduction]),
            NativeTensorBuffer(right, [reduction, columns]),
            as_buffer=True,
        )

        self.assertEqual(result.shape, (rows, columns))
        for row in range(rows):
            start = row * columns
            self.assertEqual(
                result.values[start:start + columns],
                right[start:start + columns],
            )

    def test_native_blocked_gemm_pack_matches_one_hot_reference(self):
        set_backend("native")
        engine = get_native()
        rows, reduction, columns = 64, 512, 2048
        left = array.array("d", [0.0]) * (rows * reduction)
        for row in range(rows):
            left[row * reduction] = 1.0
        right = array.array("d", [0.0]) * (columns * reduction)
        for column in range(columns):
            right[column * reduction] = (column % 31 - 15) / 31

        result = engine.matmul(
            NativeTensorBuffer(left, [rows, reduction]),
            NativeTensorBuffer(right, [columns, reduction]),
            transposed_right=True,
            as_buffer=True,
        )

        self.assertEqual(result.shape, (rows, columns))
        expected = array.array(
            "d", (right[column * reduction] for column in range(columns))
        )
        for row in range(rows):
            start = row * columns
            self.assertEqual(
                result.values[start:start + columns], expected
            )

    def test_native_blocked_column_gemm_matches_one_hot_reference(self):
        set_backend("native")
        engine = get_native()
        for reduction, columns in ((512, 2048), (2048, 512)):
            for rows in (64, 128):
                left = array.array("d", [0.0]) * (rows * reduction)
                for row in range(rows):
                    left[row * reduction] = 1.0
                right = array.array("d", [0.0]) * (reduction * columns)
                expected = array.array(
                    "d",
                    ((column % 37 - 18) / 37 for column in range(columns)),
                )
                right[:columns] = expected

                result = engine.matmul(
                    NativeTensorBuffer(left, [rows, reduction]),
                    NativeTensorBuffer(right, [reduction, columns]),
                    as_buffer=True,
                )

                self.assertEqual(result.shape, (rows, columns))
                for row in range(rows):
                    start = row * columns
                    self.assertEqual(
                        result.values[start:start + columns], expected
                    )

    def test_native_blocked_bias_gemm_matches_one_hot_reference(self):
        set_backend("native")
        engine = get_native()
        reduction, columns = 2048, 512
        right = array.array("d", [0.0]) * (columns * reduction)
        for column in range(columns):
            right[column * reduction] = (column % 29 - 14) / 29
        bias = array.array("d", (column / 1000 for column in range(columns)))

        for rows in (64, 128):
            left = array.array("d", [0.0]) * (rows * reduction)
            for row in range(rows):
                left[row * reduction] = 1.0

            result = engine.matmul_bias(
                NativeTensorBuffer(left, [rows, reduction]),
                NativeTensorBuffer(right, [columns, reduction]),
                NativeTensorBuffer(bias, [columns]),
                transpose_right=True,
                as_buffer=True,
            )

            self.assertEqual(result.shape, (rows, columns))
            for row in range(rows):
                start = row * columns
                for column in range(columns):
                    expected = right[column * reduction] + bias[column]
                    self.assertEqual(result.values[start + column], expected)

    def test_native_sum_and_mean_gradients(self):
        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))
        data = [
            [[[float(batch + channel + row + col) for col in range(3)]
              for row in range(2)]]
            for batch in range(2)
            for channel in range(2)
        ]
        tensor = GradTensor(data, requires_grad=True)
        result = tensor.mean()
        result.backward()

        expected_sum = sum(
            value
            for batch in data
            for channel in batch
            for row in channel
            for value in row
        )
        self.assertAlmostEqual(result.data, expected_sum / 24)
        self.assertEqual(tensor.grad, [[[[1.0 / 24] * 3 for _ in range(2)]]
                                      for _ in range(4)])
        self.assertIsNot(tensor.grad[0][0][0], tensor.grad[0][0][1])
        self.assertIsNot(tensor.grad[0][0][0], tensor.grad[1][0][0])
        cancellation = GradTensor([1e16, 1.0, -1e16]).sum_all()
        self.assertEqual(cancellation.data, 1.0)

    def test_native_layer_norm_matches_python_outputs_and_gradients(self):
        data = [
            [
                [float(batch * 3 + row) + feature * 0.25
                 for feature in range(4)]
                for row in range(3)
            ]
            for batch in range(2)
        ]
        gamma = [0.7, -1.2, 1.5, 0.3]
        beta = [0.1, -0.2, 0.05, 0.4]

        set_backend("python")
        expected_input = GradTensor(data, requires_grad=True)
        expected_gamma = GradTensor(gamma, requires_grad=True)
        expected_beta = GradTensor(beta, requires_grad=True)
        expected_output = expected_input.layer_norm(
            expected_gamma, expected_beta
        )
        expected_output_data = expected_output.data
        expected_output.sum_all().backward()

        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))
        actual_input = GradTensor(data, requires_grad=True)
        actual_gamma = GradTensor(gamma, requires_grad=True)
        actual_beta = GradTensor(beta, requires_grad=True)
        actual_output = actual_input.layer_norm(actual_gamma, actual_beta)
        actual_output.sum_all().backward()

        def assert_close(actual, expected):
            if isinstance(expected, list):
                self.assertIsInstance(actual, list)
                self.assertEqual(len(actual), len(expected))
                for actual_item, expected_item in zip(actual, expected):
                    assert_close(actual_item, expected_item)
            else:
                self.assertAlmostEqual(actual, expected, places=10)

        assert_close(actual_output.data, expected_output_data)
        assert_close(actual_input.grad, expected_input.grad)
        assert_close(actual_gamma.grad, expected_gamma.grad)
        assert_close(actual_beta.grad, expected_beta.grad)

    def test_native_backend_matmul_vectorized_tails(self):
        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))
        left = [
            [((row * 7 + col * 3) % 19 - 9) / 7.0 for col in range(13)]
            for row in range(10)
        ]
        right = [
            [((row * 5 + col * 11) % 23 - 11) / 9.0 for col in range(19)]
            for row in range(13)
        ]
        expected = Tensor._matmul(left, right)
        result = Tensor(left).matmul(Tensor(right)).to_list()
        for row, expected_row in zip(result, expected):
            for actual, expected_value in zip(row, expected_row):
                self.assertAlmostEqual(actual, expected_value, places=10)

    def test_native_matmul_rejects_non_finite_tensor_values(self):
        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))
        left = Tensor([[float("nan")]])
        right = Tensor([[1.0]])
        with self.assertRaisesRegex(RuntimeErrorUray, "конечными числами"):
            left.matmul(right)

    def test_native_backend_does_not_import_numpy(self):
        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))
        script = (
            "import sys; "
            "from tensor import set_backend, get_numpy; "
            "set_backend('native'); "
            "assert get_numpy() is None; "
            "assert 'numpy' not in sys.modules"
        )
        result = subprocess.run(
            [sys.executable, "-S", "-c", script],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_gpu_backend_falls_back_to_cpu_when_cupy_is_missing(self):
        with patch("tensor.importlib.import_module", side_effect=ImportError):
            active = set_backend("gpu")

        self.assertIn(active, ("native", "python"))
        self.assertEqual(get_backend(), active)
        self.assertIn("CuPy не установлен", get_backend_fallback_reason())
        self.assertIsNone(get_numpy())
        self.assertEqual(Tensor([[2.0]]).matmul(Tensor([[3.0]])).to_list(), [[6.0]])

    def test_gpu_cli_keeps_running_on_cpu_when_cupy_is_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "cpu.ur"
            script.write_text('print("CPU still runs")\n', encoding="utf-8")
            output = io.StringIO()
            errors = io.StringIO()
            with patch("tensor.importlib.import_module", side_effect=ImportError):
                with contextlib.redirect_stdout(output):
                    with contextlib.redirect_stderr(errors):
                        status = main([str(script), "--backend=gpu"])

        self.assertEqual(status, 0)
        self.assertEqual(output.getvalue(), "CPU still runs\n")
        self.assertIn("CPU backend", errors.getvalue())

    def test_gpu_active_command_warns_and_runs_on_cpu(self):
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "active.ur"
            script.write_text('print("active fallback")\n', encoding="utf-8")
            output = io.StringIO()
            errors = io.StringIO()
            with patch("tensor.importlib.import_module", side_effect=ImportError):
                with contextlib.redirect_stdout(output):
                    with contextlib.redirect_stderr(errors):
                        status = main(["gpu", "active", str(script)])

        self.assertEqual(status, 0)
        self.assertEqual(output.getvalue(), "active fallback\n")
        self.assertIn("GPU-режим недоступен", errors.getvalue())
        self.assertIn("Продолжаю работу через CPU backend", errors.getvalue())

    def test_gpu_off_command_uses_cpu_without_probing_cupy(self):
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "off.ur"
            script.write_text('print("CPU only")\n', encoding="utf-8")
            output = io.StringIO()
            with patch(
                "tensor.importlib.import_module",
                side_effect=AssertionError("gpu off must not probe CuPy"),
            ):
                with contextlib.redirect_stdout(output):
                    status = main(["gpu", "off", str(script)])

        self.assertEqual(status, 0)
        self.assertEqual(output.getvalue(), "CPU only\n")
        self.assertEqual(get_backend(), "python")

    def test_native_cnn_cli_runs_without_numpy(self):
        project_root = Path(__file__).resolve().parents[1]
        script_path = project_root / "tests" / "autograd_cnn_trainer.ur"
        script = (
            "import sys; from main import main; "
            f"status = main([{str(script_path)!r}, '--backend=native']); "
            "assert status == 0; "
            "assert 'numpy' not in sys.modules"
        )
        result = subprocess.run(
            [sys.executable, "-S", "-c", script],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("CNN training history: true", result.stdout)
        self.assertIn("CNN evaluation: true", result.stdout)
        self.assertIn("CNN predictions: true", result.stdout)


if __name__ == "__main__":
    unittest.main()
