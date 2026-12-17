import array
import copy
import math
import random
import tempfile
import unittest
import weakref
from pathlib import Path

from autograd import GradTensor
from errors import RuntimeErrorUray
from modules import ModuleRegistry, _adam_moments_match_dtype
from mnist import MNISTView, _MNISTStorage
from tensor import NativeTensorBuffer, get_native, get_numpy, set_backend
from values import DictValue


def _flatten_nested(value):
    if isinstance(value, list):
        result = []
        for item in value:
            result.extend(_flatten_nested(item))
        return result
    return [value]


def _perturb(value, path, amount):
    result = copy.deepcopy(value)
    target = result
    for index in path[:-1]:
        target = target[index]
    target[path[-1]] += amount
    return result


def _finite_difference(fn, value, path, epsilon=1e-5):
    plus = fn(_perturb(value, path, epsilon))
    minus = fn(_perturb(value, path, -epsilon))
    return (plus - minus) / (2.0 * epsilon)


class AutogradTests(unittest.TestCase):
    def setUp(self):
        set_backend("python")
        self.nn = ModuleRegistry().get("nn")

    def tearDown(self):
        engine = get_native()
        if engine is not None:
            engine.use_specialized_attention_head_gemm = False
        set_backend("python")

    def test_broadcast_graph_accumulates_gradients(self):
        x = GradTensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
        bias = GradTensor([0.5, -1.0], requires_grad=True)
        loss = x.add(bias).mul(x).mean()
        loss.backward()
        self.assertAlmostEqual(loss.item(), 6.5)
        self.assertEqual(x.grad, [[0.625, 0.75], [1.625, 1.75]])
        self.assertEqual(bias.grad, [1.0, 1.5])

    def test_parameter_count_reports_trainable_elements(self):
        model = self.nn.members["sequential"].fn([[
            self.nn.members["linear_layer"].fn([2, 3]),
            self.nn.members["embedding_layer"].fn([5, 4]),
        ]])

        self.assertEqual(
            self.nn.members["parameter_count"].fn([model]),
            6 + 3 + (5 * 4),
        )

    def test_global_gradient_norm_clipping_is_stable_on_backends(self):
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                set_backend(backend)
                parameter = GradTensor([3.0, 4.0], requires_grad=True)
                parameter.pow(2).sum_all().backward()
                original_norm = self.nn.members["clip_grad_norm"].fn([
                    [parameter], 2.0,
                ])
                self.assertAlmostEqual(original_norm, 10.0)
                self.assertAlmostEqual(parameter.grad[0], 1.2)
                self.assertAlmostEqual(parameter.grad[1], 1.6)
                clipped_norm = self.nn.members["clip_grad_norm"].fn([
                    [parameter], 0.0,
                ])
                self.assertAlmostEqual(clipped_norm, 2.0)
                self.assertEqual(parameter.grad, [0.0, 0.0])

    def test_leaf_gradients_accumulate_until_zero_grad(self):
        parameter = GradTensor([2.0, 3.0], requires_grad=True)
        parameter.pow(2).sum_all().backward()
        parameter.scalar_mul(2.0).sum_all().backward()
        self.assertEqual(parameter.grad, [6.0, 8.0])
        parameter.zero_grad()
        self.assertIsNone(parameter.grad)

    def test_tensor_arithmetic_operators_track_gradients(self):
        x = GradTensor([2.0, -1.0], requires_grad=True)
        loss = x.pow(2).sub(x.scalar_mul(3.0)).div(2.0).mean()
        loss.backward()
        self.assertAlmostEqual(loss.item(), 0.5)
        self.assertEqual(x.grad, [0.25, -1.25])

    def test_tanh_gradient_matches_finite_difference_on_builtin_backends(self):
        values = [[-0.4, 0.2], [0.6, -0.8]]
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                set_backend(backend)
                x = GradTensor(values, requires_grad=True)
                x.tanh().mean().backward()

                def objective(candidate):
                    return GradTensor(candidate).tanh().mean().item()

                for path in ([0, 0], [1, 1]):
                    self.assertAlmostEqual(
                        x.grad[path[0]][path[1]],
                        _finite_difference(objective, values, path),
                        places=7,
                    )

    def test_backward_releases_computation_graph(self):
        x = GradTensor([1.0, 2.0], requires_grad=True)
        loss = x.mul(x).mean()
        loss.backward()
        self.assertEqual(x.grad, [1.0, 2.0])
        self.assertEqual(loss._parents, ())
        self.assertIsNone(loss._backward_fn)

    def test_backward_does_not_keep_intermediate_tensors_alive(self):
        value = GradTensor([1.0, -2.0], requires_grad=True)
        intermediate = value.relu()
        intermediate_ref = weakref.ref(intermediate)
        loss = intermediate.sum_all()
        loss.backward()

        del intermediate
        self.assertIsNone(intermediate_ref())

    def test_matmul_gradient_matches_finite_difference(self):
        left = [[0.2, -0.4], [0.7, 0.3]]
        right = [[-0.1, 0.8], [0.5, -0.2]]

        def objective(value):
            return GradTensor(value).matmul(GradTensor(right)).mean().item()

        x = GradTensor(left, requires_grad=True)
        loss = x.matmul(GradTensor(right)).mean()
        loss.backward()
        self.assertAlmostEqual(
            x.grad[0][1], _finite_difference(objective, left, [0, 1]), places=6
        )

    def test_native_linear_matches_matmul_bias_outputs_and_gradients(self):
        input_values = [
            [[0.2, -0.4], [0.7, 0.3]],
            [[-0.1, 0.8], [0.5, -0.2]],
        ]
        weight_values = [[0.3, -0.2], [0.1, 0.5], [-0.4, 0.6]]
        bias_values = [0.05, -0.1, 0.2]

        set_backend("python")
        expected_input = GradTensor(input_values, requires_grad=True)
        expected_weight = GradTensor(weight_values, requires_grad=True)
        expected_bias = GradTensor(bias_values, requires_grad=True)
        expected_output = (
            expected_input.reshape([4, 2])
            .matmul(expected_weight.transpose())
            .add(expected_bias)
            .reshape([2, 2, 3])
        )
        expected_output.sum_all().backward()

        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))
        actual_input = GradTensor(input_values, requires_grad=True)
        actual_weight = GradTensor(weight_values, requires_grad=True)
        actual_bias = GradTensor(bias_values, requires_grad=True)
        actual_output = actual_input.linear(actual_weight, actual_bias)
        actual_output.sum_all().backward()

        for actual, expected in (
            (actual_output.data, expected_output.data),
            (actual_input.grad, expected_input.grad),
            (actual_weight.grad, expected_weight.grad),
            (actual_bias.grad, expected_bias.grad),
        ):
            for actual_value, expected_value in zip(
                _flatten_nested(actual), _flatten_nested(expected)
            ):
                self.assertAlmostEqual(actual_value, expected_value, places=10)

    def test_native_fused_linear_relu_matches_separate_outputs_and_gradients(self):
        input_values = [
            [[1.0, -1.0], [0.5, 2.0]],
            [[-2.0, 1.0], [3.0, -0.5]],
        ]
        weight_values = [[1.0, -0.5], [-1.0, 1.0]]
        bias_values = [0.1, -0.2]

        set_backend("python")
        expected_input = GradTensor(input_values, requires_grad=True)
        expected_weight = GradTensor(weight_values, requires_grad=True)
        expected_bias = GradTensor(bias_values, requires_grad=True)
        expected_output = expected_input.linear(
            expected_weight, expected_bias
        ).relu()
        expected_output.sum_all().backward()

        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))
        actual_input = GradTensor(input_values, requires_grad=True)
        actual_weight = GradTensor(weight_values, requires_grad=True)
        actual_bias = GradTensor(bias_values, requires_grad=True)
        actual_output = actual_input.linear(
            actual_weight, actual_bias, fused_relu=True
        )
        actual_output.sum_all().backward()

        for actual, expected in (
            (actual_output.data, expected_output.data),
            (actual_input.grad, expected_input.grad),
            (actual_weight.grad, expected_weight.grad),
            (actual_bias.grad, expected_bias.grad),
        ):
            for actual_value, expected_value in zip(
                _flatten_nested(actual), _flatten_nested(expected)
            ):
                self.assertAlmostEqual(actual_value, expected_value, places=10)

    def test_native_autograd_matmul_preserves_buffers_and_gradients(self):
        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))

        left = GradTensor(
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True
        )
        right = GradTensor(
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], requires_grad=True
        )
        output = left.matmul(right)

        self.assertIsInstance(left._data, NativeTensorBuffer)
        self.assertIsInstance(right._data, NativeTensorBuffer)
        self.assertIsInstance(output._data, NativeTensorBuffer)
        self.assertEqual(output.data, [[22.0, 28.0], [49.0, 64.0]])

        output.sum_all().backward()

        self.assertEqual(left.grad, [[3.0, 7.0, 11.0], [3.0, 7.0, 11.0]])
        self.assertEqual(right.grad, [[5.0, 5.0], [7.0, 7.0], [9.0, 9.0]])
        self.assertIsInstance(left._data, NativeTensorBuffer)
        self.assertIsInstance(right._data, NativeTensorBuffer)

    def test_native_elementwise_multiply_and_mean_keep_buffers(self):
        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))

        left_values = [[1.0, 2.0], [-3.0, 4.0]]
        right_values = [[0.5, -2.0], [1.5, 3.0]]
        left = GradTensor(left_values, requires_grad=True)
        right = GradTensor(right_values, requires_grad=True)
        product = left.mul(right)

        self.assertIsInstance(product._data, NativeTensorBuffer)
        loss = product.mean()
        loss.backward()

        self.assertAlmostEqual(loss.item(), 1.0)
        self.assertEqual(left.grad, [[0.125, -0.5], [0.375, 0.75]])
        self.assertEqual(right.grad, [[0.25, 0.5], [-0.75, 1.0]])
        self.assertIsInstance(left._grad, NativeTensorBuffer)
        self.assertIsInstance(right._grad, NativeTensorBuffer)

    def test_native_autograd_matmul_vector_matrix_gradients(self):
        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))

        matrix = GradTensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
        vector = GradTensor([5.0, 6.0], requires_grad=True)
        matrix_vector = matrix.matmul(vector)
        self.assertEqual(matrix_vector.data, [17.0, 39.0])
        matrix_vector.sum_all().backward()
        self.assertEqual(matrix.grad, [[5.0, 6.0], [5.0, 6.0]])
        self.assertEqual(vector.grad, [4.0, 6.0])
        self.assertIsInstance(matrix._data, NativeTensorBuffer)
        self.assertIsInstance(vector._data, NativeTensorBuffer)

        vector = GradTensor([5.0, 6.0], requires_grad=True)
        matrix = GradTensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
        vector_matrix = vector.matmul(matrix)
        self.assertEqual(vector_matrix.data, [23.0, 34.0])
        vector_matrix.sum_all().backward()
        self.assertEqual(vector.grad, [3.0, 7.0])
        self.assertEqual(matrix.grad, [[5.0, 5.0], [6.0, 6.0]])

    def test_native_matmul_transposes_handle_partial_dimensions(self):
        from native_backend import load_native

        try:
            backend = load_native()
        except RuntimeErrorUray as error:
            self.skipTest(str(error))

        transposed_left = [
            [0.13 * (row + 1) - 0.07 * column for column in range(5)]
            for row in range(7)
        ]
        transposed_right = [
            [0.11 * (row + 1) + 0.05 * column for column in range(7)]
            for row in range(6)
        ]
        ordinary_left = [
            [0.17 * (row + 1) - 0.03 * column for column in range(7)]
            for row in range(5)
        ]
        ordinary_right = [
            [0.09 * (row + 1) + 0.04 * column for column in range(6)]
            for row in range(7)
        ]

        for left, right, transpose_left, transpose_right in (
            (transposed_left, ordinary_right, True, False),
            (ordinary_left, transposed_right, False, True),
            (transposed_left, transposed_right, True, True),
        ):
            result = backend.matmul(
                left,
                right,
                transposed_left=transpose_left,
                transposed_right=transpose_right,
            )
            rows = len(left[0]) if transpose_left else len(left)
            inner = len(left) if transpose_left else len(left[0])
            columns = len(right) if transpose_right else len(right[0])
            expected = [
                [
                    sum(
                        (left[index][row] if transpose_left else left[row][index])
                        * (
                            right[column][index]
                            if transpose_right else right[index][column]
                        )
                        for index in range(inner)
                    )
                    for column in range(columns)
                ]
                for row in range(rows)
            ]
            for actual_row, expected_row in zip(result, expected):
                for actual, expected_value in zip(actual_row, expected_row):
                    self.assertAlmostEqual(actual, expected_value, places=10)

        # Exercise the AVX-512 direct-transpose kernel plus its row/column tails.
        left_tail = [
            [0.03 * (row + 1) - 0.01 * column for column in range(11)]
            for row in range(13)
        ]
        right_tail = [
            [0.02 * (row - column) for column in range(19)]
            for row in range(13)
        ]
        result = backend.matmul(
            left_tail, right_tail, transposed_left=True
        )
        expected = [
            [
                sum(
                    left_tail[index][row] * right_tail[index][column]
                    for index in range(13)
                )
                for column in range(19)
            ]
            for row in range(11)
        ]
        for actual_row, expected_row in zip(result, expected):
            for actual, expected_value in zip(actual_row, expected_row):
                self.assertAlmostEqual(actual, expected_value, places=10)

        # Exercise the AVX-512 8-column tail (n=27 leaves only 3 scalars).
        left_wide_tail = [
            [0.04 * (row + 1) - 0.015 * column for column in range(13)]
            for row in range(8)
        ]
        right_wide_tail = [
            [0.025 * (row - column) for column in range(27)]
            for row in range(13)
        ]
        result = backend.matmul(left_wide_tail, right_wide_tail)
        expected = [
            [
                sum(
                    left_wide_tail[row][index] * right_wide_tail[index][column]
                    for index in range(13)
                )
                for column in range(27)
            ]
            for row in range(8)
        ]
        for actual_row, expected_row in zip(result, expected):
            for actual, expected_value in zip(actual_row, expected_row):
                self.assertAlmostEqual(actual, expected_value, places=10)

        for width in (25, 31):
            right_width_tail = [
                [0.025 * (row - column) for column in range(width)]
                for row in range(13)
            ]
            result = backend.matmul(left_wide_tail, right_width_tail)
            expected = [
                [
                    sum(
                        left_wide_tail[row][index]
                        * right_width_tail[index][column]
                        for index in range(13)
                    )
                    for column in range(width)
                ]
                for row in range(8)
            ]
            for actual_row, expected_row in zip(result, expected):
                for actual, expected_value in zip(actual_row, expected_row):
                    self.assertAlmostEqual(actual, expected_value, places=10)

    def test_native_matmul_packs_long_transposed_left_tail(self):
        from native_backend import load_native

        try:
            backend = load_native()
        except RuntimeErrorUray as error:
            self.skipTest(str(error))

        reduction = 8192
        rows = 27
        columns = 16
        left = NativeTensorBuffer(
            array.array(
                "d", (float(index % rows + 1) for index in range(reduction * rows))
            ),
            [reduction, rows],
        )
        right = NativeTensorBuffer(
            array.array(
                "d",
                (float(index % columns + 1)
                 for index in range(reduction * columns)),
            ),
            [reduction, columns],
        )
        result = backend.matmul(
            left,
            right,
            transposed_left=True,
            as_buffer=True,
            output_shape=[rows, columns],
        )
        for row in range(rows):
            for column in range(columns):
                self.assertEqual(
                    result.values[row * columns + column],
                    reduction * (row + 1) * (column + 1),
                )

    def test_native_matmul_large_n_blocked_kernel(self):
        from native_backend import load_native

        try:
            backend = load_native()
        except RuntimeErrorUray as error:
            self.skipTest(str(error))

        rows = reduction = 128
        columns = 1024
        left = NativeTensorBuffer(
            array.array(
                "d",
                (
                    float(row == column)
                    for row in range(rows)
                    for column in range(reduction)
                ),
            ),
            [rows, reduction],
        )
        right = NativeTensorBuffer(
            array.array(
                "d",
                (
                    float((row * 7 + column * 2) % 13 - 6)
                    for row in range(reduction)
                    for column in range(columns)
                ),
            ),
            [reduction, columns],
        )
        result = backend.matmul(left, right, as_buffer=True)
        for row in range(rows):
            for column in range(columns):
                expected = right.values[row * columns + column]
                self.assertEqual(
                    result.values[row * columns + column], expected
                )

    def test_native_self_multiply_gradient(self):
        set_backend("native")
        values = NativeTensorBuffer(array.array("d", [1.5, -2.0, 3.25]), [3])
        tensor = GradTensor(values, requires_grad=True)
        tensor.mul(tensor).sum_all().backward()
        self.assertEqual(tensor.grad, [3.0, -4.0, 6.5])

    def test_native_adam_matches_python_state_and_parameter_updates(self):
        initial = [[0.5, -0.25], [0.75, -1.0]]
        gradients = [
            [[0.1, -0.2], [0.3, -0.4]],
            [[-0.05, 0.15], [0.2, -0.1]],
            [[0.25, -0.3], [-0.15, 0.05]],
        ]
        results = []
        for backend, scaled in (
            ("python", False),
            ("native", False),
            ("native", True),
        ):
            if backend == "native":
                try:
                    set_backend(backend)
                except RuntimeErrorUray as error:
                    self.skipTest(str(error))
                get_native().use_scaled_adam = scaled
            else:
                set_backend(backend)
            parameter = GradTensor(initial, requires_grad=True)
            state = {}
            for gradient in gradients:
                parameter.grad = gradient
                parameter.apply_adam(0.01, state)

            def state_values(key):
                value = state[key]
                return (
                    value.to_nested()
                    if isinstance(value, NativeTensorBuffer) else value
                )

            results.append((
                parameter._data.to_nested()
                if isinstance(parameter._data, NativeTensorBuffer)
                else parameter._data,
                state_values("first"),
                state_values("second"),
            ))

        get_native().use_scaled_adam = False
        for result in results[1:]:
            for actual, expected in zip(result, results[0]):
                for actual_value, expected_value in zip(
                    _flatten_nested(actual), _flatten_nested(expected)
                ):
                    self.assertAlmostEqual(
                        actual_value, expected_value, places=12
                    )

    def test_native_gradtensor_keeps_public_data_mutable(self):
        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))
        value = GradTensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
        self.assertIsInstance(value._data, NativeTensorBuffer)
        public_data = value.data
        self.assertIsInstance(public_data, list)
        public_data[0][0] = 9.0
        self.assertEqual(value.data[0][0], 9.0)
        self.assertIsInstance(value._data, list)

    def test_cross_entropy_logits_gradient(self):
        logits = GradTensor([[2.0, 0.0, -1.0], [0.0, 1.0, 2.0]], True)
        target = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        loss = logits.cross_entropy(target)
        loss.backward()
        self.assertTrue(math.isfinite(loss.item()))
        self.assertAlmostEqual(sum(logits.grad[0]), 0.0, places=12)
        self.assertAlmostEqual(sum(logits.grad[1]), 0.0, places=12)
        self.assertLess(logits.grad[0][0], 0.0)
        self.assertLess(logits.grad[1][2], 0.0)

    def test_native_cross_entropy_matches_python_values_and_gradients(self):
        cases = [
            (
                [2.0, 0.0, -1.0],
                [0.0, 1.0, 0.0],
            ),
            (
                [[2.0, 0.0, -1.0], [0.0, 1.0, 2.0]],
                [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            ),
        ]
        expected = []
        set_backend("python")
        for values, targets in cases:
            logits = GradTensor(values, requires_grad=True)
            loss = logits.cross_entropy(targets)
            loss.backward()
            expected.append((loss.item(), copy.deepcopy(logits.grad)))

        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))
        for (values, targets), (expected_loss, expected_grad) in zip(
            cases, expected
        ):
            logits = GradTensor(values, requires_grad=True)
            loss = logits.cross_entropy(targets)
            loss.backward()
            self.assertAlmostEqual(loss.item(), expected_loss, places=12)
            for actual, wanted in zip(
                _flatten_nested(logits.grad),
                _flatten_nested(expected_grad),
            ):
                self.assertAlmostEqual(actual, wanted, places=12)

    def test_cross_entropy_indices_matches_dense_labels_and_gradients(self):
        cases = [
            ([2.0, 0.0, -1.0], 1),
            ([[2.0, 0.0, -1.0], [0.0, 1.0, 2.0]], [0, 2]),
            (
                [
                    [float((index * 3) % 17 - 8) for index in range(19)],
                    [float((index * 5) % 23 - 11) for index in range(19)],
                ],
                [4, 17],
            ),
        ]
        for backend in ("python", "native"):
            try:
                set_backend(backend)
            except RuntimeErrorUray as error:
                self.skipTest(str(error))
            for values, labels in cases:
                rows = [values] if not isinstance(values[0], list) else values
                indices = [labels] if isinstance(labels, int) else labels
                dense_targets = [
                    [
                        1.0 if column == target else 0.0
                        for column in range(len(rows[0]))
                    ]
                    for target in indices
                ]
                if not isinstance(values[0], list):
                    dense_targets = dense_targets[0]

                sparse_logits = GradTensor(values, requires_grad=True)
                sparse_loss = sparse_logits.cross_entropy_indices(labels)
                sparse_loss.backward()

                dense_logits = GradTensor(values, requires_grad=True)
                dense_loss = dense_logits.cross_entropy(dense_targets)
                dense_loss.backward()

                self.assertAlmostEqual(
                    sparse_loss.item(), dense_loss.item(), places=12
                )
                for actual, expected in zip(
                    _flatten_nested(sparse_logits.grad),
                    _flatten_nested(dense_logits.grad),
                ):
                    self.assertAlmostEqual(actual, expected, places=12)

    def test_cross_entropy_indices_rejects_invalid_labels(self):
        logits = GradTensor([[1.0, 2.0, 3.0]], requires_grad=True)
        for labels in ([3], [-1], [True], [1.0], []):
            with self.subTest(labels=labels):
                with self.assertRaises(RuntimeErrorUray):
                    logits.cross_entropy_indices(labels)

    def test_native_cross_entropy_indices_rejects_nonfinite_logits(self):
        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))
        for invalid in (math.nan, math.inf, -math.inf):
            with self.subTest(invalid=invalid):
                logits = GradTensor(
                    [[float(index) for index in range(18)] + [invalid]],
                    requires_grad=True,
                )
                with self.assertRaises(RuntimeErrorUray):
                    logits.cross_entropy_indices([0])

    def test_nn_cross_entropy_indices_builtin_backpropagates(self):
        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))
        logits = GradTensor(
            [[2.0, 0.0, -1.0], [0.0, 1.0, 2.0]],
            requires_grad=True,
        )
        loss = self.nn.members["cross_entropy_indices"].fn(
            [logits, [0, 2]]
        )
        loss.backward()
        self.assertTrue(math.isfinite(loss.item()))
        for row in logits.grad:
            self.assertAlmostEqual(sum(row), 0.0, places=12)

    def test_vae_reparameterize_gradient_matches_finite_difference(self):
        mean = [[0.1, -0.2], [0.3, 0.4]]
        log_variance = [[-0.5, 0.2], [0.1, -0.3]]
        epsilon = [[1.0, -1.0], [0.5, 2.0]]
        probe = [[0.7, -0.3], [1.2, 0.4]]

        def objective_mean(value):
            return GradTensor(value).reparameterize(
                log_variance, epsilon
            ).mul(probe).sum_all().item()

        def objective_log_variance(value):
            return GradTensor(mean).reparameterize(
                value, epsilon
            ).mul(probe).sum_all().item()

        mean_tensor = GradTensor(mean, requires_grad=True)
        logvar_tensor = GradTensor(log_variance, requires_grad=True)
        sampled = self.nn.members["reparameterize"].fn([
            mean_tensor, logvar_tensor, epsilon,
        ])
        sampled.mul(probe).sum_all().backward()
        self.assertEqual(sampled.shape(), [2, 2])
        self.assertAlmostEqual(
            mean_tensor.grad[1][0],
            _finite_difference(objective_mean, mean, [1, 0]),
            places=6,
        )
        self.assertAlmostEqual(
            logvar_tensor.grad[0][1],
            _finite_difference(
                objective_log_variance, log_variance, [0, 1]
            ),
            places=6,
        )

        random_state = random.getstate()
        try:
            self.nn.members["rand_seed"].fn([8127])
            first = self.nn.members["reparameterize"].fn([
                mean, log_variance,
            ]).data
            self.nn.members["rand_seed"].fn([8127])
            second = self.nn.members["reparameterize"].fn([
                mean, log_variance,
            ]).data
            self.assertEqual(first, second)
        finally:
            random.setstate(random_state)

        with self.assertRaises(RuntimeErrorUray):
            mean_tensor.reparameterize(logvar_tensor, [[0.0]])

    def test_vae_kl_divergence_gradient_matches_finite_difference(self):
        mean = [[0.1, -0.2], [0.3, 0.4]]
        log_variance = [[-0.5, 0.2], [0.1, -0.3]]

        def objective_mean(value):
            return GradTensor(value).kl_divergence_standard_normal(
                log_variance
            ).item()

        def objective_log_variance(value):
            return GradTensor(mean).kl_divergence_standard_normal(value).item()

        mean_tensor = GradTensor(mean, requires_grad=True)
        logvar_tensor = GradTensor(log_variance, requires_grad=True)
        loss = self.nn.members["kl_divergence_standard_normal"].fn([
            mean_tensor, logvar_tensor,
        ])
        loss.backward()
        self.assertTrue(math.isfinite(loss.item()))
        self.assertAlmostEqual(
            mean_tensor.grad[1][0],
            _finite_difference(objective_mean, mean, [1, 0]),
            places=6,
        )
        self.assertAlmostEqual(
            logvar_tensor.grad[0][1],
            _finite_difference(
                objective_log_variance, log_variance, [0, 1]
            ),
            places=6,
        )
        zero_mean = GradTensor([[0.0, 0.0]], requires_grad=True)
        zero_logvar = GradTensor([[0.0, 0.0]], requires_grad=True)
        zero_kl = zero_mean.kl_divergence_standard_normal(zero_logvar)
        self.assertAlmostEqual(zero_kl.item(), 0.0)
        with self.assertRaises(RuntimeErrorUray):
            mean_tensor.kl_divergence_standard_normal([[0.0]])

    def test_diffusion_q_sample_and_gradients(self):
        schedule = self.nn.members["diffusion_schedule"].fn([
            3, 0.1, 0.3,
        ])
        self.assertEqual(len(schedule["betas"]), 3)
        self.assertAlmostEqual(schedule["betas"][0], 0.1)
        self.assertAlmostEqual(schedule["betas"][1], 0.2)
        self.assertAlmostEqual(schedule["betas"][2], 0.3)
        self.assertAlmostEqual(schedule["alpha_bars"][0], 0.9)
        self.assertAlmostEqual(schedule["alpha_bars"][2], 0.504)

        clean = [[0.1, 0.2], [0.3, 0.4]]
        noise = [[1.0, -1.0], [0.5, 2.0]]
        probe = [[0.7, -0.3], [1.2, 0.4]]

        def objective_clean(value):
            return self.nn.members["diffusion_q_sample"].fn([
                schedule, value, [0, 2], noise,
            ]).mul(probe).sum_all().item()

        def objective_noise(value):
            return self.nn.members["diffusion_q_sample"].fn([
                schedule, clean, [0, 2], value,
            ]).mul(probe).sum_all().item()

        clean_tensor = GradTensor(clean, requires_grad=True)
        noise_tensor = GradTensor(noise, requires_grad=True)
        sample = self.nn.members["diffusion_q_sample"].fn([
            schedule, clean_tensor, [0, 2], noise_tensor,
        ])
        expected = (
            math.sqrt(0.9) * clean[0][0]
            + math.sqrt(0.1) * noise[0][0]
        )
        self.assertAlmostEqual(sample.data[0][0], expected)
        sample.mul(probe).sum_all().backward()
        self.assertAlmostEqual(
            clean_tensor.grad[1][0],
            _finite_difference(objective_clean, clean, [1, 0]),
            places=6,
        )
        self.assertAlmostEqual(
            noise_tensor.grad[0][1],
            _finite_difference(objective_noise, noise, [0, 1]),
            places=6,
        )
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["diffusion_q_sample"].fn([
                schedule, clean, [0, 3], noise,
            ])
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["diffusion_q_sample"].fn([
                schedule, clean, [0, 1], [[1.0, 2.0]],
            ])
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["diffusion_schedule"].fn([4, 0.1, 1.0])

    def test_diffusion_p_sample_and_gradients(self):
        schedule = self.nn.members["diffusion_schedule"].fn([
            3, 0.1, 0.3,
        ])
        noisy = [[0.8, -0.2], [0.3, 0.9]]
        predicted = [[0.4, -0.7], [-0.1, 0.6]]
        noise = [[1.0, -1.0], [0.5, 2.0]]
        probe = [[0.7, -0.3], [1.2, 0.4]]

        def evaluate(x_value, predicted_value, noise_value):
            return self.nn.members["diffusion_p_sample"].fn([
                schedule, x_value, [0, 2], predicted_value, noise_value,
            ])

        def objective_noisy(value):
            return evaluate(value, predicted, noise).mul(probe).sum_all().item()

        def objective_predicted(value):
            return evaluate(noisy, value, noise).mul(probe).sum_all().item()

        def objective_noise(value):
            return evaluate(noisy, predicted, value).mul(probe).sum_all().item()

        noisy_tensor = GradTensor(noisy, requires_grad=True)
        predicted_tensor = GradTensor(predicted, requires_grad=True)
        noise_tensor = GradTensor(noise, requires_grad=True)
        sample = self.nn.members["diffusion_p_sample"].fn([
            schedule, noisy_tensor, [0, 2], predicted_tensor, noise_tensor,
        ])
        beta = schedule["betas"][0]
        alpha_bar = schedule["alpha_bars"][0]
        expected_t0 = (
            noisy[0][0] - beta / math.sqrt(1.0 - alpha_bar) * predicted[0][0]
        ) / math.sqrt(1.0 - beta)
        self.assertAlmostEqual(sample.data[0][0], expected_t0, places=7)
        sample.mul(probe).sum_all().backward()
        self.assertAlmostEqual(
            noisy_tensor.grad[1][0],
            _finite_difference(objective_noisy, noisy, [1, 0]),
            places=6,
        )
        self.assertAlmostEqual(
            predicted_tensor.grad[0][1],
            _finite_difference(objective_predicted, predicted, [0, 1]),
            places=6,
        )
        self.assertAlmostEqual(
            noise_tensor.grad[1][1],
            _finite_difference(objective_noise, noise, [1, 1]),
            places=6,
        )
        self.assertEqual(noise_tensor.grad[0], [0.0, 0.0])
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["diffusion_p_sample"].fn([
                schedule, noisy, [0, 3], predicted, noise,
            ])

    def test_diffusion_cosine_schedule(self):
        schedule = self.nn.members["diffusion_cosine_schedule"].fn([100])
        self.assertEqual(schedule["kind"], "diffusion_schedule")
        self.assertEqual(schedule["schedule_type"], "cosine")
        self.assertEqual(len(schedule["betas"]), 100)
        self.assertEqual(len(schedule["alpha_bars"]), 100)
        self.assertGreater(schedule["alpha_bars"][0], 0.99)
        self.assertGreater(schedule["alpha_bars"][0], schedule["alpha_bars"][-1])
        self.assertGreater(schedule["alpha_bars"][-1], 0.0)
        self.assertTrue(all(0.0 < beta < 1.0 for beta in schedule["betas"]))
        self.assertAlmostEqual(schedule["betas"][-1], 0.999)
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["diffusion_cosine_schedule"].fn([0])
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["diffusion_cosine_schedule"].fn([10, 1.0])

    def test_rbf_features_and_gradients(self):
        x = [[0.1, 0.3], [0.8, -0.4]]
        centers = [[0.0, 0.0], [1.0, 1.0]]
        probe = [[0.7, -0.3], [1.2, 0.4]]
        gamma = 0.7

        def objective_x(value):
            return self.nn.members["rbf_features"].fn([
                value, centers, gamma,
            ]).mul(probe).sum_all().item()

        def objective_centers(value):
            return self.nn.members["rbf_features"].fn([
                x, value, gamma,
            ]).mul(probe).sum_all().item()

        x_tensor = GradTensor(x, requires_grad=True)
        centers_tensor = GradTensor(centers, requires_grad=True)
        features = self.nn.members["rbf_features"].fn([
            x_tensor, centers_tensor, gamma,
        ])
        self.assertEqual(features.shape(), [2, 2])
        expected = math.exp(-gamma * (0.1 ** 2 + 0.3 ** 2))
        self.assertAlmostEqual(features.data[0][0], expected, places=7)
        features.mul(probe).sum_all().backward()
        self.assertAlmostEqual(
            x_tensor.grad[0][1],
            _finite_difference(objective_x, x, [0, 1]),
            places=6,
        )
        self.assertAlmostEqual(
            centers_tensor.grad[1][0],
            _finite_difference(objective_centers, centers, [1, 0]),
            places=6,
        )
        vector_features = self.nn.members["rbf_features"].fn([
            [0.1, 0.3], centers, gamma,
        ])
        self.assertEqual(vector_features.shape(), [2])
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["rbf_features"].fn([x, [[0.0]], gamma])
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["rbf_features"].fn([x, centers, 0.0])

    def test_som_bmu_and_neighborhood_update(self):
        codebook = [
            [[0.0, 0.0], [0.0, 1.0]],
            [[1.0, 0.0], [1.0, 1.0]],
        ]
        sample = [0.9, 0.8]
        bmu = self.nn.members["som_bmu"].fn([sample, codebook])
        self.assertEqual(bmu, [1, 1])

        updated = self.nn.members["som_update"].fn([
            codebook, sample, 0.5, 0.5,
        ])
        self.assertAlmostEqual(updated[1][1][0], 0.95)
        self.assertAlmostEqual(updated[1][1][1], 0.9)
        self.assertLess(
            abs(updated[1][0][0] - codebook[1][0][0]),
            abs(updated[1][1][0] - codebook[1][1][0]),
        )
        self.assertEqual(codebook[1][1], [1.0, 1.0])
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["som_bmu"].fn([[0.0], codebook])
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["som_update"].fn([
                codebook, sample, 1.5, 0.5,
            ])
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["som_update"].fn([
                codebook, sample, 0.5, 0.0,
            ])

    def test_pnn_predict_normalizes_kernel_probabilities(self):
        prototypes = [
            [0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0],
        ]
        labels = [0, 1, 0, 1]
        probabilities = self.nn.members["pnn_predict"].fn([
            [0.05, 0.05], prototypes, labels, 0.3, 2,
        ])
        self.assertEqual(len(probabilities), 2)
        self.assertAlmostEqual(sum(probabilities), 1.0, places=12)
        self.assertGreater(probabilities[0], 0.99)
        self.assertGreater(
            self.nn.members["pnn_predict"].fn([
                [0.95, 0.95], prototypes, labels, 0.3, 2,
            ])[1],
            0.99,
        )
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["pnn_predict"].fn([
                [0.0], prototypes, labels, 0.3, 2,
            ])
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["pnn_predict"].fn([
                [0.0, 0.0], prototypes, labels, 0.0, 2,
            ])
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["pnn_predict"].fn([
                [0.0, 0.0], prototypes, [0, 2, 0, 1], 0.3, 2,
            ])

    def test_gng_step_updates_winners_topology_and_error(self):
        nodes = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
        edges = [[0, 1, 0]]
        errors = [0.0, 0.0, 0.0]
        result = self.nn.members["gng_step"].fn([
            nodes, edges, errors, [0.1, 0.0], 0.5, 0.1, 3,
        ])
        updated_nodes, updated_edges, updated_errors, winners = result
        self.assertEqual(winners, [0, 1])
        self.assertAlmostEqual(updated_nodes[0][0], 0.05)
        self.assertAlmostEqual(updated_nodes[1][0], 0.91)
        self.assertEqual(updated_edges, [[0, 1, 0]])
        self.assertAlmostEqual(updated_errors[0], 0.01)
        self.assertEqual(nodes[0], [0.0, 0.0])
        self.assertEqual(edges, [[0, 1, 0]])
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["gng_step"].fn([
                nodes, edges, errors, [0.1], 0.5, 0.1, 3,
            ])
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["gng_step"].fn([
                nodes, [[0, 1, -1]], errors, [0.1, 0.0], 0.5, 0.1, 3,
            ])

    def test_gng_insert_splits_high_error_edge(self):
        nodes = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
        edges = [[0, 1, 2], [0, 2, 0]]
        errors = [4.0, 2.0, 1.0]
        result = self.nn.members["gng_insert"].fn([
            nodes, edges, errors, 0.5,
        ])
        updated_nodes, updated_edges, updated_errors, inserted = result
        self.assertEqual(inserted, [0, 1, 3])
        self.assertEqual(updated_nodes[3], [0.5, 0.0])
        self.assertEqual(
            updated_edges,
            [[0, 2, 0], [0, 3, 0], [1, 3, 0]],
        )
        self.assertEqual(updated_errors, [2.0, 1.0, 1.0, 2.0])
        self.assertEqual(nodes, [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["gng_insert"].fn([
                nodes, [], errors, 0.5,
            ])

    def test_elm_features_and_ridge_solver(self):
        features = self.nn.members["elm_features"].fn([
            [[0.0, 0.0], [1.0, 1.0]],
            [[1.0, -1.0], [-1.0, 1.0]],
            [0.0, 0.0],
        ])
        self.assertEqual(len(features), 2)
        self.assertEqual(len(features[0]), 2)
        self.assertAlmostEqual(features[0][0], 0.0)
        single = self.nn.members["elm_features"].fn([
            [1.0, 0.0], [[1.0, 1.0]], [0.0],
        ])
        self.assertEqual(len(single), 1)
        self.assertGreater(single[0], 0.7)

        coefficients = self.nn.members["elm_solve"].fn([
            [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
            [[1.0], [2.0], [3.0]],
            1e-8,
        ])
        self.assertAlmostEqual(coefficients[0][0], 1.0, places=6)
        self.assertAlmostEqual(coefficients[1][0], 2.0, places=6)
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["elm_solve"].fn([
                [[1.0, 0.0]], [[1.0]], 0.0,
            ])

    def test_art1_resonance_update_and_new_category(self):
        result = self.nn.members["art1_step"].fn([
            [1, 1, 0], [], 0.5,
        ])
        prototypes, category = result
        self.assertEqual(category, 0)
        self.assertEqual(prototypes, [[1, 1, 0]])

        result = self.nn.members["art1_step"].fn([
            [1, 0, 0], prototypes, 0.5,
        ])
        prototypes, category = result
        self.assertEqual(category, 0)
        self.assertEqual(prototypes, [[1, 0, 0]])

        result = self.nn.members["art1_step"].fn([
            [0, 1, 1], prototypes, 0.5,
        ])
        self.assertEqual(result[1], 1)
        self.assertEqual(result[0], [[1, 0, 0], [0, 1, 1]])
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["art1_step"].fn([[0, 0], [], 0.5])
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["art1_step"].fn([[1, 2], [], 0.5])

    def test_hopfield_store_recall_and_energy(self):
        stored = [1, 1, 1, -1]
        weights = self.nn.members["hopfield_store"].fn([[[1, 1, 1, -1]]])
        self.assertEqual(len(weights), 4)
        self.assertTrue(all(weights[i][i] == 0.0 for i in range(4)))
        self.assertTrue(all(
            weights[i][j] == weights[j][i]
            for i in range(4) for j in range(4)
        ))
        noisy = [1, 1, -1, -1]
        initial_energy = self.nn.members["hopfield_energy"].fn([noisy, weights])
        recalled, final_energy = self.nn.members["hopfield_recall"].fn([
            noisy, weights, 5,
        ])
        self.assertEqual(recalled, stored)
        self.assertLessEqual(final_energy, initial_energy)
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["hopfield_store"].fn([[[1, 0, -1]]])
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["hopfield_recall"].fn([
                [1, -1], [[1.0, 0.0], [0.0, 0.0]], 2,
            ])

    def test_affine_coupling_roundtrip_and_logdet(self):
        values = [0.2, -0.4, 0.7, 1.1]
        shift = [0.0, 0.3, 0.0, -0.2]
        log_scale = [0.0, math.log(2.0), 0.0, math.log(0.5)]
        mask = [1, 0, 1, 0]
        transformed, logdet = self.nn.members["affine_coupling"].fn([
            values, shift, log_scale, mask,
        ])
        self.assertAlmostEqual(transformed[0], values[0])
        self.assertAlmostEqual(transformed[1], values[1] * 2.0 + 0.3)
        self.assertAlmostEqual(transformed[2], values[2])
        self.assertAlmostEqual(transformed[3], values[3] * 0.5 - 0.2)
        self.assertAlmostEqual(logdet, math.log(2.0) + math.log(0.5))
        restored, inverse_logdet = self.nn.members[
            "affine_coupling_inverse"
        ].fn([transformed, shift, log_scale, mask])
        for actual, expected in zip(restored, values):
            self.assertAlmostEqual(actual, expected)
        self.assertAlmostEqual(logdet + inverse_logdet, 0.0)
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["affine_coupling"].fn([
                values, shift, log_scale, [1, 1, 1, 1],
            ])
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["affine_coupling"].fn([
                values, shift, [701.0, 0.0, 0.0, 0.0], mask,
            ])

    def test_affine_coupling_and_gaussian_log_prob_autograd(self):
        values = GradTensor([0.2, -0.4, 0.7, 1.1], True)
        shift = GradTensor([0.0, 0.3, 0.0, -0.2], True)
        log_scale = GradTensor([
            0.0, math.log(2.0), 0.0, math.log(0.5),
        ], True)
        transformed, logdet = self.nn.members["affine_coupling"].fn([
            values, shift, log_scale, [1, 0, 1, 0],
        ])
        objective = transformed.sum_all().add(logdet)
        objective.backward()
        self.assertEqual(values.grad, [1.0, 2.0, 1.0, 0.5])
        self.assertEqual(shift.grad, [0.0, 1.0, 0.0, 1.0])
        self.assertAlmostEqual(log_scale.grad[1], 0.2)
        self.assertAlmostEqual(log_scale.grad[3], 1.55)
        self.assertEqual(log_scale.grad[0], 0.0)
        self.assertEqual(log_scale.grad[2], 0.0)

        gaussian_input = GradTensor([1.0, -2.0], True)
        log_probability = self.nn.members["normal_log_prob"].fn([
            gaussian_input,
        ])
        log_probability.backward()
        self.assertEqual(gaussian_input.grad, [-1.0, 2.0])

    def test_realnvp_conditioned_coupling_roundtrip_and_gradients(self):
        values = GradTensor([0.7, -0.4], True)
        conditioner_weights = GradTensor([
            [0.2, 0.3, -0.1, 0.4],
            [0.1, -0.2, 0.3, 0.1],
        ], True)
        conditioner_bias = GradTensor([0.0, 0.0, 0.0, 0.0], True)
        mask = [1, 0]
        forward, logdet = self.nn.members["realnvp_coupling"].fn([
            values, conditioner_weights, conditioner_bias, mask, 0.5,
        ])
        inverse, inverse_logdet = self.nn.members[
            "realnvp_coupling_inverse"
        ].fn([forward, conditioner_weights, conditioner_bias, mask, 0.5])
        for actual, expected in zip(inverse.data, values.data):
            self.assertAlmostEqual(actual, expected, places=12)
        self.assertAlmostEqual(logdet.item() + inverse_logdet.item(), 0.0)
        objective = forward.sum_all().add(logdet)
        objective.backward()
        self.assertIsNotNone(conditioner_weights.grad)
        self.assertGreater(
            sum(abs(value) for row in conditioner_weights.grad for value in row),
            0.0,
        )
        self.assertGreater(
            sum(abs(value) for value in conditioner_bias.grad),
            0.0,
        )

    def test_maf_forward_inverse_and_causal_gradients(self):
        values = GradTensor([0.4, -0.3], True)
        conditioner_weights = GradTensor([
            [0.7, 0.2, -0.4, 0.3],
            [0.9, 0.8, -0.6, 0.5],
        ], True)
        conditioner_bias = GradTensor([0.1, 0.05, -0.02, 0.03], True)
        forward, logdet = self.nn.members["maf_forward"].fn([
            values, conditioner_weights, conditioner_bias, 0.5,
        ])
        inverse, inverse_logdet = self.nn.members["maf_inverse"].fn([
            forward, conditioner_weights, conditioner_bias, 0.5,
        ])
        for actual, expected in zip(inverse, values.data):
            self.assertAlmostEqual(actual, expected, places=12)
        self.assertAlmostEqual(logdet.item() + inverse_logdet, 0.0, places=12)
        objective = forward.sum_all().add(logdet)
        objective.backward()
        self.assertGreater(
            sum(abs(value) for row in conditioner_weights.grad for value in row),
            0.0,
        )
        # Row 1 cannot influence coordinate 1 in a causal autoregressive layer.
        self.assertEqual(conditioner_weights.grad[1][1], 0.0)
        self.assertEqual(conditioner_weights.grad[1][3], 0.0)

    def test_glow_invertible_mix_logdet_and_gradients(self):
        values = GradTensor([0.4, -0.3], True)
        matrix = GradTensor([[1.2, 0.2], [-0.1, 0.8]], True)
        transformed, logdet = self.nn.members["glow_mix"].fn([
            values, matrix,
        ])
        restored, inverse_logdet = self.nn.members["glow_mix_inverse"].fn([
            transformed, matrix,
        ])
        for actual, expected in zip(restored, values.data):
            self.assertAlmostEqual(actual, expected, places=12)
        self.assertAlmostEqual(logdet.item(), math.log(0.98), places=12)
        self.assertAlmostEqual(logdet.item() + inverse_logdet, 0.0, places=12)
        transformed.sum_all().add(logdet).backward()
        self.assertAlmostEqual(values.grad[0], 1.4)
        self.assertAlmostEqual(values.grad[1], 0.7)
        self.assertIsNotNone(matrix.grad)
        self.assertGreater(
            sum(abs(value) for row in matrix.grad for value in row),
            0.0,
        )
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["glow_mix"].fn([
                values, [[1.0, 2.0], [2.0, 4.0]],
            ])

    def test_actnorm_data_init_roundtrip_and_gradients(self):
        batch = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        shift_values, log_scale_values = self.nn.members["actnorm_init"].fn([
            batch,
        ])
        shift = GradTensor(shift_values, True)
        log_scale = GradTensor(log_scale_values, True)
        normalized = []
        for row in batch:
            values = GradTensor(row, True)
            transformed, logdet = self.nn.members["actnorm_forward"].fn([
                values, shift, log_scale,
            ])
            normalized.append(transformed.data)
            objective = transformed.sum_all().add(logdet)
            objective.backward()
        for column in range(2):
            column_values = [row[column] for row in normalized]
            mean = sum(column_values) / len(column_values)
            variance = sum((value - mean) ** 2 for value in column_values) / len(column_values)
            self.assertAlmostEqual(mean, 0.0, places=12)
            self.assertAlmostEqual(variance, 1.0, places=12)
        restored, inverse_logdet = self.nn.members["actnorm_inverse"].fn([
            normalized[1], shift_values, log_scale_values,
        ])
        for actual, expected in zip(restored, batch[1]):
            self.assertAlmostEqual(actual, expected, places=12)
        self.assertAlmostEqual(
            log_scale_values[0] + log_scale_values[1] + inverse_logdet,
            0.0,
            places=12,
        )
        self.assertIsNotNone(shift.grad)
        self.assertIsNotNone(log_scale.grad)

    def test_glow_squeeze_spatial_mix_and_inverse_gradients(self):
        image = GradTensor([[[1.0], [2.0]], [[3.0], [4.0]]], True)
        squeezed = self.nn.members["glow_squeeze"].fn([image])
        self.assertEqual(squeezed.shape(), [1, 1, 4])
        self.assertEqual(squeezed.data, [[[1.0, 2.0, 3.0, 4.0]]])
        restored = self.nn.members["glow_unsqueeze"].fn([squeezed])
        self.assertEqual(restored.data, image.data)
        restored.sum_all().backward()
        self.assertEqual(image.grad, [[[1.0], [1.0]], [[1.0], [1.0]]])

        packed = GradTensor([[[0.2, -0.1], [0.4, 0.7]]], True)
        matrix = GradTensor([[1.1, 0.2], [-0.1, 0.9]], True)
        mixed, logdet = self.nn.members["glow_mix"].fn([packed, matrix])
        inverse, inverse_logdet = self.nn.members["glow_mix_inverse"].fn([
            mixed, matrix,
        ])
        for actual_batch, expected_batch in zip(inverse, packed.data):
            for actual_row, expected_row in zip(actual_batch, expected_batch):
                for actual, expected in zip(actual_row, expected_row):
                    self.assertAlmostEqual(actual, expected, places=12)
        self.assertAlmostEqual(
            logdet.item() + inverse_logdet,
            0.0,
            places=12,
        )
        mixed.sum_all().add(logdet).backward()
        self.assertIsNotNone(matrix.grad)

    def test_spatial_realnvp_conditioner_roundtrip_and_gradients(self):
        values = GradTensor([[[0.2, 0.3, -0.4, 0.5]]], True)
        weights = GradTensor([
            [0.01, -0.02, 0.03, 0.01, 0.02, -0.01, 0.02, 0.01],
            [-0.02, 0.01, 0.01, 0.02, -0.01, 0.03, 0.01, -0.02],
            [0.03, 0.01, -0.01, 0.02, 0.01, 0.02, -0.02, 0.01],
            [0.01, 0.02, 0.03, -0.02, 0.02, 0.01, 0.01, -0.01],
        ], True)
        bias = GradTensor([0.0] * 8, True)
        forward, logdet = self.nn.members["realnvp_coupling"].fn([
            values, weights, bias, [1, 1, 0, 0], 0.5,
        ])
        inverse, inverse_logdet = self.nn.members[
            "realnvp_coupling_inverse"
        ].fn([forward, weights, bias, [1, 1, 0, 0], 0.5])
        self.assertEqual(inverse.shape(), values.shape())
        for actual, expected in zip(
            [item for row in inverse.data for site in row for item in site],
            [item for row in values.data for site in row for item in site],
        ):
            self.assertAlmostEqual(actual, expected, places=12)
        self.assertAlmostEqual(
            logdet.item() + inverse_logdet.item(),
            0.0,
            places=12,
        )
        forward.sum_all().add(logdet).backward()
        self.assertGreater(
            sum(abs(value) for row in weights.grad for value in row),
            0.0,
        )

    def test_glow_multiscale_split_merge_and_gradients(self):
        values = GradTensor([[[1.0, 2.0, 3.0, 4.0]]], True)
        retained, factored = self.nn.members["glow_split"].fn([
            values, 2,
        ])
        self.assertEqual(retained.shape(), [1, 1, 2])
        self.assertEqual(factored.shape(), [1, 1, 2])
        self.assertEqual(retained.data, [[[1.0, 2.0]]])
        self.assertEqual(factored.data, [[[3.0, 4.0]]])
        merged = self.nn.members["glow_merge"].fn([retained, factored])
        self.assertEqual(merged.data, values.data)
        merged.sum_all().backward()
        self.assertEqual(values.grad, [[[1.0, 1.0, 1.0, 1.0]]])

    def test_spatial_actnorm_shared_channel_parameters(self):
        values = GradTensor([[[0.2, -0.1], [0.4, 0.7]]], True)
        shift = GradTensor([0.1, -0.2], True)
        log_scale = GradTensor([0.05, -0.03], True)
        transformed, logdet = self.nn.members["actnorm_forward"].fn([
            values, shift, log_scale,
        ])
        self.assertEqual(transformed.shape(), [1, 2, 2])
        self.assertAlmostEqual(logdet.item(), 2 * (0.05 - 0.03))
        inverse, inverse_logdet = self.nn.members["actnorm_inverse"].fn([
            transformed, shift, log_scale,
        ])
        for row, expected_row in zip(inverse, values.data):
            for actual, expected in zip(row, expected_row):
                for actual_value, expected_value in zip(actual, expected):
                    self.assertAlmostEqual(actual_value, expected_value, places=12)
        self.assertAlmostEqual(logdet.item() + inverse_logdet, 0.0, places=12)
        transformed.sum_all().add(logdet).backward()
        self.assertEqual(len(shift.grad), 2)
        self.assertEqual(len(log_scale.grad), 2)

    def test_permute_channel_layout_roundtrip_and_gradients(self):
        values = GradTensor([[[1.0, 2.0], [3.0, 4.0]]], True)
        channel_first = self.nn.members["permute"].fn([
            values, [2, 0, 1],
        ])
        self.assertEqual(channel_first.shape(), [2, 1, 2])
        restored = self.nn.members["permute"].fn([
            channel_first, [1, 2, 0],
        ])
        self.assertEqual(restored.data, values.data)
        restored.sum_all().backward()
        self.assertEqual(values.grad, [[[1.0, 1.0], [1.0, 1.0]]])

    def test_content_addressable_memory_read_and_gradients(self):
        memory_data = [[0.8, -0.2], [-0.1, 0.9], [0.4, 0.3]]
        query_data = [0.6, -0.35]
        upstream = [0.4, -0.7]
        memory = GradTensor(memory_data, True)
        query = GradTensor(query_data, True)
        read, weights = self.nn.members["memory_read"].fn([
            memory, query, 0.75,
        ])
        self.assertAlmostEqual(sum(weights.data), 1.0, places=12)
        self.assertEqual(read.shape(), [2])
        read.mul(upstream).sum_all().backward()

        epsilon = 1e-6
        def objective(query_values):
            read_values = GradTensor.memory_read(
                memory_data, query_values, 0.75
            )[0].data
            return sum(
                read_values[index] * upstream[index]
                for index in range(len(upstream))
            )

        for index in range(len(query_data)):
            plus = list(query_data)
            minus = list(query_data)
            plus[index] += epsilon
            minus[index] -= epsilon
            numeric = (objective(plus) - objective(minus)) / (2 * epsilon)
            self.assertAlmostEqual(query.grad[index], numeric, places=6)
        self.assertEqual(len(memory.grad), 3)

    def test_content_addressable_memory_write_and_gradients(self):
        memory_data = [[0.8, -0.2], [-0.1, 0.9], [0.4, 0.3]]
        key_data = [0.6, -0.35]
        value_data = [-0.5, 0.75]
        upstream = [[0.2, -0.4], [0.7, 0.1], [-0.3, 0.6]]
        memory = GradTensor(memory_data, True)
        key = GradTensor(key_data, True)
        value = GradTensor(value_data, True)
        written = self.nn.members["memory_write"].fn([
            memory, key, value, 0.3, 0.75,
        ])
        written.mul(upstream).sum_all().backward()

        epsilon = 1e-6
        def objective(key_values):
            output = GradTensor.memory_write(
                memory_data, key_values, value_data, 0.3, 0.75
            ).data
            return sum(
                output[row][column] * upstream[row][column]
                for row in range(len(output))
                for column in range(len(output[row]))
            )

        for index in range(len(key_data)):
            plus = list(key_data)
            minus = list(key_data)
            plus[index] += epsilon
            minus[index] -= epsilon
            numeric = (objective(plus) - objective(minus)) / (2 * epsilon)
            self.assertAlmostEqual(key.grad[index], numeric, places=6)
        self.assertEqual(len(value.grad), 2)

    def test_memory_erase_add_update_gradients(self):
        memory_data = [[0.8, -0.2], [-0.1, 0.9]]
        attention_data = [0.7, 0.3]
        erase_data = [0.2, 0.5]
        add_data = [0.1, -0.4]
        upstream = [[0.2, -0.4], [0.7, 0.1]]
        memory = GradTensor(memory_data, True)
        attention = GradTensor(attention_data, True)
        erase = GradTensor(erase_data, True)
        add = GradTensor(add_data, True)
        updated = self.nn.members["memory_update"].fn([
            memory, attention, erase, add,
        ])
        updated.mul(upstream).sum_all().backward()

        epsilon = 1e-6
        def objective(erase_values):
            output = GradTensor.memory_update(
                memory_data, attention_data, erase_values, add_data
            ).data
            return sum(
                output[row][column] * upstream[row][column]
                for row in range(len(output))
                for column in range(len(output[row]))
            )

        for index in range(len(erase_data)):
            plus = list(erase_data)
            minus = list(erase_data)
            plus[index] += epsilon
            minus[index] -= epsilon
            numeric = (objective(plus) - objective(minus)) / (2 * epsilon)
            self.assertAlmostEqual(erase.grad[index], numeric, places=6)
        self.assertEqual(len(attention.grad), 2)
        self.assertEqual(len(add.grad), 2)

    def test_lif_step_surrogate_gradients_and_reset(self):
        membrane = GradTensor([0.5], True)
        current = GradTensor([0.2], True)
        next_membrane, spikes = self.nn.members["lif_step"].fn([
            membrane, current, 0.8, 1.0, 0.5,
        ])
        self.assertAlmostEqual(next_membrane.data[0], 0.6)
        self.assertEqual(spikes.data, [0.0])
        next_membrane.sum_all().add(spikes.sum_all()).backward()
        self.assertAlmostEqual(membrane.grad[0], 0.8)
        self.assertAlmostEqual(current.grad[0], 1.0)

        over_threshold = self.nn.members["lif_step"].fn([
            [0.8], [0.4], 0.9, 1.0, 0.5,
        ])
        self.assertEqual(over_threshold[1].data, [1.0])
        self.assertAlmostEqual(over_threshold[0].data[0], 0.12)

        trainable_threshold = GradTensor([1.0], True)
        threshold_outputs = self.nn.members["lif_step"].fn([
            GradTensor([0.5], True),
            GradTensor([0.2], True),
            0.8,
            trainable_threshold,
            0.5,
        ])
        threshold_outputs[1].sum_all().backward()
        self.assertAlmostEqual(trainable_threshold.grad[0], -0.4)

        neuron_thresholds = GradTensor([1.0, 0.55], True)
        multi_neuron = self.nn.members["lif_step"].fn([
            GradTensor([0.5, 0.5], True),
            GradTensor([0.2, 0.2], True),
            1.0,
            neuron_thresholds,
            0.5,
        ])
        self.assertEqual(multi_neuron[1].data, [0.0, 1.0])
        multi_neuron[1].sum_all().backward()
        self.assertEqual(len(neuron_thresholds.grad), 2)
        self.assertLess(neuron_thresholds.grad[0], 0.0)
        self.assertLess(neuron_thresholds.grad[1], 0.0)

    def test_stdp_step_uses_traces_and_clips_weights(self):
        update = self.nn.members["stdp_step"].fn([
            [[0.5, 0.5], [0.5, 0.5]],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 0.0],
            [0.0, 1.0],
            0.1,
            0.4,
            0.5,
            0.8,
        ])
        self.assertAlmostEqual(update[0].data[0][1], 0.54)
        self.assertEqual(update[1].data, [0.8, 0.0])
        self.assertEqual(update[2].data, [0.0, 1.8])

        depression = self.nn.members["stdp_step"].fn([
            update[0],
            [0.0, 0.0],
            update[2],
            [1.0, 0.0],
            [0.0, 0.0],
            0.1,
            0.4,
            0.5,
            0.8,
        ])
        self.assertAlmostEqual(depression[0].data[0][1], 0.45)

        clipped = self.nn.members["stdp_step"].fn([
            [[0.98]],
            [10.0],
            [0.0],
            [0.0],
            [1.0],
            1.0,
            0.5,
            0.5,
            0.9,
        ])
        self.assertEqual(clipped[0].data, [[1.0]])

        rewarded = self.nn.members["stdp_step"].fn([
            [[0.5]],
            [1.0],
            [0.0],
            [0.0],
            [1.0],
            0.2,
            0.5,
            0.5,
            0.9,
            0.0,
            1.0,
            0.0,
        ])
        self.assertEqual(rewarded[0].data, [[0.5]])
        punished = self.nn.members["stdp_step"].fn([
            [[0.5]],
            [1.0],
            [0.0],
            [0.0],
            [1.0],
            0.2,
            0.5,
            0.5,
            0.9,
            0.0,
            1.0,
            -1.0,
        ])
        self.assertAlmostEqual(punished[0].data[0][0], 0.4)

    def test_memory_temporal_link_update_and_directional_read(self):
        link = GradTensor([[0.0, 0.2], [0.3, 0.0]], True)
        precedence = GradTensor([0.5, 0.5], True)
        write_weights = GradTensor([0.2, 0.1], True)
        updated_link, updated_precedence = (
            self.nn.members["memory_link_update"].fn([
                link, precedence, write_weights,
            ])
        )
        self.assertEqual(updated_link.data[0][0], 0.0)
        self.assertAlmostEqual(updated_link.data[0][1], 0.24)
        self.assertAlmostEqual(updated_link.data[1][0], 0.26)
        self.assertAlmostEqual(updated_precedence.data[0], 0.55)
        self.assertAlmostEqual(updated_precedence.data[1], 0.45)
        weighted_loss = (
            updated_link
            .mul([[1.0, 2.0], [3.0, 4.0]])
            .sum_all()
            .add(
                updated_precedence
                .mul([1.0, 2.0])
                .sum_all()
            )
        )
        weighted_loss.backward()
        self.assertAlmostEqual(link.grad[0][1], 1.4)
        self.assertAlmostEqual(link.grad[1][0], 2.1)
        self.assertAlmostEqual(precedence.grad[0], 1.0)
        self.assertAlmostEqual(precedence.grad[1], 1.8)
        self.assertAlmostEqual(write_weights.grad[0], -0.8)
        self.assertAlmostEqual(write_weights.grad[1], 0.7)

        forward_read = GradTensor.memory_link_read(
            updated_link, GradTensor([1.0, 0.0], True), False
        )
        reverse_read = GradTensor.memory_link_read(
            updated_link, GradTensor([1.0, 0.0], True), True
        )
        self.assertAlmostEqual(forward_read.data[1], 0.26)
        self.assertAlmostEqual(reverse_read.data[1], 0.24)

    def test_memory_usage_update_and_least_used_allocation_gradients(self):
        usage = GradTensor([0.2, 0.8], True)
        read_weights = GradTensor([1.0, 0.0], True)
        write_weights = GradTensor([0.0, 0.1], True)
        free_gate = GradTensor([0.5], True)
        updated = self.nn.members["memory_usage_update"].fn([
            usage, read_weights, write_weights, free_gate,
        ])
        self.assertAlmostEqual(updated.data[0], 0.1)
        self.assertAlmostEqual(updated.data[1], 0.82)
        updated.mul([1.0, 2.0]).sum_all().backward()
        self.assertAlmostEqual(usage.grad[0], 0.5)
        self.assertAlmostEqual(usage.grad[1], 1.8)
        self.assertAlmostEqual(read_weights.grad[0], -0.1)
        self.assertAlmostEqual(read_weights.grad[1], -0.82)
        self.assertAlmostEqual(write_weights.grad[0], 0.4)
        self.assertAlmostEqual(write_weights.grad[1], 0.4)
        self.assertAlmostEqual(free_gate.grad[0], -0.2)

        alloc_usage = GradTensor([0.1, 0.5, 0.9], True)
        allocation = self.nn.members["memory_allocation"].fn([
            alloc_usage,
        ])
        self.assertAlmostEqual(allocation.data[0], 0.9)
        self.assertAlmostEqual(allocation.data[1], 0.05)
        self.assertAlmostEqual(allocation.data[2], 0.005)
        allocation.mul([1.0, 2.0, 3.0]).sum_all().backward()
        self.assertAlmostEqual(alloc_usage.grad[0], 0.15)
        self.assertAlmostEqual(alloc_usage.grad[1], -0.17)
        self.assertAlmostEqual(alloc_usage.grad[2], -0.15)

    def test_memory_write_weights_gate_gradients(self):
        content = GradTensor([0.6, 0.4], True)
        allocation = GradTensor([0.1, 0.9], True)
        gate = GradTensor([0.25], True)
        weights = self.nn.members["memory_write_weights"].fn([
            content, allocation, gate,
        ])
        self.assertAlmostEqual(weights.data[0], 0.475)
        self.assertAlmostEqual(weights.data[1], 0.525)
        weights.mul([1.0, 2.0]).sum_all().backward()
        self.assertAlmostEqual(content.grad[0], 0.75)
        self.assertAlmostEqual(content.grad[1], 1.5)
        self.assertAlmostEqual(allocation.grad[0], 0.25)
        self.assertAlmostEqual(allocation.grad[1], 0.5)
        self.assertAlmostEqual(gate.grad[0], 0.5)

    def test_memory_read_mode_mixture_gradients(self):
        content = GradTensor([0.5, 0.5], True)
        forward = GradTensor([1.0, 0.0], True)
        backward = GradTensor([0.0, 1.0], True)
        modes = GradTensor([0.2, 0.5, 0.3], True)
        read_weights = self.nn.members["memory_read_weights"].fn([
            content, forward, backward, modes,
        ])
        self.assertAlmostEqual(read_weights.data[0], 0.6)
        self.assertAlmostEqual(read_weights.data[1], 0.4)
        read_weights.mul([1.0, 2.0]).sum_all().backward()
        self.assertAlmostEqual(content.grad[0], 0.2)
        self.assertAlmostEqual(content.grad[1], 0.4)
        self.assertAlmostEqual(forward.grad[0], 0.5)
        self.assertAlmostEqual(forward.grad[1], 1.0)
        self.assertAlmostEqual(backward.grad[0], 0.3)
        self.assertAlmostEqual(backward.grad[1], 0.6)
        self.assertAlmostEqual(modes.grad[0], 1.5)
        self.assertAlmostEqual(modes.grad[1], 1.0)
        self.assertAlmostEqual(modes.grad[2], 2.0)

    def test_diagonal_ssm_scan_forward_and_bptt_gradients(self):
        inputs = GradTensor([[1.0], [2.0]], True)
        input_kernel = GradTensor([[2.0]], True)
        decay = GradTensor([0.5], True)
        output_kernel = GradTensor([[3.0]], True)
        initial_state = GradTensor([0.0], True)
        outputs = self.nn.members["ssm_scan"].fn([
            inputs,
            input_kernel,
            decay,
            output_kernel,
            initial_state,
        ])
        self.assertEqual(outputs[0].data, [[6.0], [15.0]])
        self.assertEqual(outputs[1].data, [5.0])
        outputs[0].sum_all().add(outputs[1].sum_all()).backward()
        self.assertEqual(inputs.grad, [[10.0], [8.0]])
        self.assertAlmostEqual(input_kernel.grad[0][0], 13.0)
        self.assertAlmostEqual(decay.grad[0], 8.0)
        self.assertAlmostEqual(output_kernel.grad[0][0], 7.0)
        self.assertAlmostEqual(initial_state.grad[0], 2.5)

    def test_associative_ssm_scan_matches_sequential_forward_and_backward(self):
        sequential_inputs = GradTensor([[1.0], [2.0], [0.5]], True)
        sequential_kernel = GradTensor([[0.7]], True)
        sequential_decay = GradTensor([0.8], True)
        sequential_output = GradTensor([[1.2]], True)
        sequential_initial = GradTensor([0.3], True)
        associative_inputs = GradTensor([[1.0], [2.0], [0.5]], True)
        associative_kernel = GradTensor([[0.7]], True)
        associative_decay = GradTensor([0.8], True)
        associative_output = GradTensor([[1.2]], True)
        associative_initial = GradTensor([0.3], True)
        sequential = self.nn.members["ssm_scan"].fn([
            sequential_inputs,
            sequential_kernel,
            sequential_decay,
            sequential_output,
            sequential_initial,
        ])
        associative = self.nn.members["ssm_associative_scan"].fn([
            associative_inputs,
            associative_kernel,
            associative_decay,
            associative_output,
            associative_initial,
        ])
        for sequential_row, associative_row in zip(
            sequential[0].data, associative[0].data
        ):
            self.assertAlmostEqual(
                sequential_row[0], associative_row[0]
            )
        self.assertAlmostEqual(
            sequential[1].data[0], associative[1].data[0]
        )
        sequential[0].sum_all().add(sequential[1].sum_all()).backward()
        associative[0].sum_all().add(associative[1].sum_all()).backward()
        for sequential_gradient, associative_gradient in (
            (sequential_inputs.grad, associative_inputs.grad),
            (sequential_kernel.grad, associative_kernel.grad),
            (sequential_decay.grad, associative_decay.grad),
            (sequential_output.grad, associative_output.grad),
            (sequential_initial.grad, associative_initial.grad),
        ):
            flatten = lambda value: (
                sum((flatten(part) for part in value), [])
                if isinstance(value, list)
                else [value]
            )
            for sequential_value, associative_value in zip(
                flatten(sequential_gradient),
                flatten(associative_gradient),
            ):
                self.assertAlmostEqual(
                    sequential_value, associative_value
                )

    def test_selective_ssm_scan_forward_and_bptt_gradients(self):
        inputs = GradTensor([[1.0], [2.0]], True)
        input_kernel = GradTensor([[0.5]], True)
        decay_kernel = GradTensor([[0.0]], True)
        output_kernel = GradTensor([[2.0]], True)
        initial_state = GradTensor([0.0], True)
        outputs = self.nn.members["selective_ssm_scan"].fn([
            inputs,
            input_kernel,
            decay_kernel,
            output_kernel,
            initial_state,
        ])
        self.assertEqual(outputs[0].data, [[0.5], [1.25]])
        self.assertEqual(outputs[1].data, [0.625])
        outputs[0].sum_all().add(outputs[1].sum_all()).backward()
        self.assertAlmostEqual(inputs.grad[0][0], 0.875)
        self.assertAlmostEqual(inputs.grad[1][0], 0.75)
        self.assertAlmostEqual(input_kernel.grad[0][0], 4.75)
        self.assertAlmostEqual(decay_kernel.grad[0][0], -1.5625)
        self.assertAlmostEqual(output_kernel.grad[0][0], 0.875)
        self.assertAlmostEqual(initial_state.grad[0], 1.75)

    def test_full_transition_ssm_scan_gradients(self):
        inputs = GradTensor([[1.0]], True)
        input_kernel = GradTensor([[1.0, 2.0]], True)
        transition = GradTensor([[0.5, 0.1], [0.2, 0.4]], True)
        output_kernel = GradTensor([[1.0], [2.0]], True)
        initial_state = GradTensor([0.5, 1.0], True)
        outputs = self.nn.members["ssm_linear_scan"].fn([
            inputs,
            input_kernel,
            transition,
            output_kernel,
            initial_state,
        ])
        self.assertAlmostEqual(outputs[0].data[0][0], 6.35)
        self.assertAlmostEqual(outputs[1].data[0], 1.35)
        self.assertAlmostEqual(outputs[1].data[1], 2.5)
        outputs[0].sum_all().add(outputs[1].sum_all()).backward()
        self.assertAlmostEqual(inputs.grad[0][0], 8.0)
        self.assertEqual(input_kernel.grad, [[2.0, 3.0]])
        self.assertEqual(transition.grad, [[1.0, 2.0], [1.5, 3.0]])
        self.assertEqual(output_kernel.grad, [[1.35], [2.5]])
        self.assertAlmostEqual(initial_state.grad[0], 1.6)
        self.assertAlmostEqual(initial_state.grad[1], 1.4)

    def test_neural_ode_rk4_gradients_match_finite_differences(self):
        state_data = [0.2]
        kernel_data = [[0.3]]
        bias_data = [0.1]
        state = GradTensor(state_data, True)
        kernel = GradTensor(kernel_data, True)
        bias = GradTensor(bias_data, True)
        output = self.nn.members["neural_ode_rk4"].fn([
            state,
            kernel,
            bias,
            0.05,
            3,
        ])
        output.sum_all().backward()

        def evaluate(state_values, kernel_values, bias_values):
            result = self.nn.members["neural_ode_rk4"].fn([
                GradTensor(state_values),
                GradTensor(kernel_values),
                GradTensor(bias_values),
                0.05,
                3,
            ])
            return result.data[0]

        state_numeric = _finite_difference(
            lambda value: evaluate(value, kernel_data, bias_data),
            state_data,
            [0],
        )
        kernel_numeric = _finite_difference(
            lambda value: evaluate(state_data, value, bias_data),
            kernel_data,
            [0, 0],
        )
        bias_numeric = _finite_difference(
            lambda value: evaluate(state_data, kernel_data, value),
            bias_data,
            [0],
        )
        self.assertAlmostEqual(state.grad[0], state_numeric, places=6)
        self.assertAlmostEqual(kernel.grad[0][0], kernel_numeric, places=6)
        self.assertAlmostEqual(bias.grad[0], bias_numeric, places=6)

    def test_rotary_embedding_forward_backward_and_batch_shapes(self):
        value = GradTensor([[1.0, 0.0], [0.0, 1.0]], True)
        result = self.nn.members["rotary_embedding"].fn([value, 10000.0])
        self.assertEqual(result.shape(), [2, 2])
        self.assertAlmostEqual(result.data[0][0], 1.0)
        self.assertAlmostEqual(result.data[0][1], 0.0)
        self.assertAlmostEqual(result.data[1][0], -math.sin(1.0))
        self.assertAlmostEqual(result.data[1][1], math.cos(1.0))
        result.sum_all().backward()
        self.assertAlmostEqual(value.grad[0][0], 1.0)
        self.assertAlmostEqual(value.grad[0][1], 1.0)
        self.assertAlmostEqual(
            value.grad[1][0], math.cos(1.0) + math.sin(1.0)
        )
        self.assertAlmostEqual(
            value.grad[1][1], math.cos(1.0) - math.sin(1.0)
        )
        batched = GradTensor([[[0.0, 1.0], [1.0, 0.0]]], True)
        batched_result = self.nn.members["rotary_embedding"].fn([batched])
        self.assertEqual(batched_result.shape(), [1, 2, 2])

    def test_rotary_self_attention_gradients_match_finite_difference(self):
        self.nn.members["rand_seed"].fn([718])
        layer = self.nn.members["self_attention_layer"].fn(
            [4, 2, True, True]
        )
        input_data = [
            [0.2, -0.1, 0.4, 0.3],
            [-0.3, 0.5, 0.1, -0.2],
        ]
        inputs = GradTensor(input_data, True)
        result = self.nn.members["self_attention_forward"].fn(
            [layer, inputs]
        )
        result.sum_all().backward()
        numeric = _finite_difference(
            lambda value: self.nn.members[
                "self_attention_forward"
            ].fn([layer, GradTensor(value)]).sum_all().item(),
            input_data,
            [1, 2],
        )
        self.assertAlmostEqual(inputs.grad[1][2], numeric, places=5)

    def test_rbm_meanfield_cd1_updates_parameters(self):
        visible = [1.0, 0.0, 1.0]
        weights = [[0.1, -0.2], [0.2, 0.3], [-0.1, 0.1]]
        visible_bias = [0.0, 0.0, 0.0]
        hidden_bias = [0.0, 0.0]
        result = self.nn.members["rbm_cd1_meanfield"].fn([
            visible, weights, visible_bias, hidden_bias, 0.1,
        ])
        updated_weights, updated_visible_bias, updated_hidden_bias, reconstruction = result
        self.assertEqual(len(updated_weights), 3)
        self.assertEqual(len(updated_weights[0]), 2)
        self.assertEqual(len(updated_visible_bias), 3)
        self.assertEqual(len(updated_hidden_bias), 2)
        self.assertEqual(len(reconstruction), 3)
        self.assertNotEqual(updated_weights, weights)
        self.assertTrue(all(
            math.isfinite(value)
            for row in updated_weights for value in row
        ))
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["rbm_cd1_meanfield"].fn([
                [1.0, 2.0], [[0.1]], [0.0, 0.0], [0.0], 0.1,
            ])
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["rbm_cd1_meanfield"].fn([
                visible, weights, visible_bias, hidden_bias, 0.0,
            ])

    def test_rbm_cd_is_stochastic_and_seed_reproducible(self):
        visible = [1.0, 0.0, 1.0]
        weights = [[0.1, -0.2], [0.2, 0.3], [-0.1, 0.1]]
        visible_bias = [0.0, 0.0, 0.0]
        hidden_bias = [0.0, 0.0]
        args = [visible, weights, visible_bias, hidden_bias, 0.05, 2, 0]
        first = self.nn.members["rbm_cd"].fn(args)
        second = self.nn.members["rbm_cd"].fn(args)
        self.assertEqual(first, second)
        updated_weights, updated_vbias, updated_hbias, probabilities, sample = first
        self.assertNotEqual(updated_weights, weights)
        self.assertEqual(len(probabilities), len(visible))
        self.assertEqual(len(sample), len(visible))
        self.assertTrue(all(value in (0.0, 1.0) for value in sample))
        self.assertTrue(all(0.0 <= value <= 1.0 for value in probabilities))
        self.assertEqual(len(updated_vbias), len(visible))
        self.assertEqual(len(updated_hbias), len(hidden_bias))
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["rbm_cd"].fn([
                visible, weights, visible_bias, hidden_bias, 0.05, 1, 1.5,
            ])

    def test_probability_losses_preserve_existing_semantics(self):
        probabilities = GradTensor([0.8, 0.2], True)
        loss = probabilities.categorical_cross_entropy([1.0, 0.0])
        self.assertAlmostEqual(loss.item(), -math.log(0.8) / 2.0)
        loss.backward()
        self.assertAlmostEqual(probabilities.grad[0], -1.0 / 1.6)
        self.assertEqual(probabilities.grad[1], 0.0)

        binary = GradTensor([0.8], True)
        binary_loss = binary.binary_cross_entropy_probabilities([1.0])
        binary_loss.backward()
        self.assertAlmostEqual(binary_loss.item(), -math.log(0.8))
        self.assertAlmostEqual(binary.grad[0], -1.0 / 0.8)

    def test_conv2d_gradients_match_finite_difference(self):
        image = [[[[0.2, -0.1, 0.5], [0.4, 0.7, -0.3], [0.9, 0.1, 0.6]]]]
        weights = [[[[0.3, -0.2], [0.1, 0.5]]]]

        def objective(value):
            return GradTensor(image).conv2d(GradTensor(value)).mean().item()

        x = GradTensor(image, requires_grad=True)
        w = GradTensor(weights, requires_grad=True)
        loss = x.conv2d(w).mean()
        loss.backward()
        self.assertAlmostEqual(
            w.grad[0][0][1][0],
            _finite_difference(objective, weights, [0, 0, 1, 0]),
            places=6,
        )
        self.assertEqual(x.grad[0][0][0][0], weights[0][0][0][0] / 4.0)

    def test_grouped_and_depthwise_conv2d_match_python_native(self):
        cases = (
            (2, 4, 6, 2, 5, 6, 2, 3, 2, 1),
            (3, 3, 6, 1, 4, 5, 3, 3, 1, 1),
        )
        backends = ["python", "native"]
        try:
            set_backend("numpy")
            backends.append("numpy")
        except RuntimeErrorUray:
            pass
        results = []
        for groups, in_channels, out_channels, weight_channels, height, width, kh, kw, stride, padding in cases:
            image = [
                [
                    [
                        [
                            (batch + channel * 2 + row - col) / 7.0
                            for col in range(width)
                        ]
                        for row in range(height)
                    ]
                    for channel in range(in_channels)
                ]
                for batch in range(2)
            ]
            weights = [
                [
                    [
                        [
                            (out_channel + channel + row - 2 * col) / 11.0
                            for col in range(kw)
                        ]
                        for row in range(kh)
                    ]
                    for channel in range(weight_channels)
                ]
                for out_channel in range(out_channels)
            ]
            bias_values = [0.1 * (channel - 2) for channel in range(out_channels)]
            case_results = []
            for backend in backends:
                with self.subTest(groups=groups, backend=backend):
                    try:
                        set_backend(backend)
                    except RuntimeErrorUray as error:
                        if backend != "python":
                            continue
                        raise
                    source = GradTensor(image, requires_grad=True)
                    weight = GradTensor(weights, requires_grad=True)
                    bias = GradTensor(bias_values, requires_grad=True)
                    output = source.conv2d(
                        weight, bias, stride, padding, groups
                    )
                    probe = [
                        [
                            [
                                [
                                    (batch + channel + row - col) / 13.0
                                    for col in range(output.shape()[3])
                                ]
                                for row in range(output.shape()[2])
                            ]
                            for channel in range(out_channels)
                        ]
                        for batch in range(2)
                    ]
                    output.mul(probe).sum_all().backward()
                    case_results.append((
                        output.data, source.grad, weight.grad, bias.grad
                    ))
            results.append(case_results)

        for case_results in results:
            for candidate in case_results[1:]:
                for left, right in zip(case_results[0], candidate):
                    for left_value, right_value in zip(
                        _flatten_nested(left), _flatten_nested(right)
                    ):
                        self.assertAlmostEqual(
                            left_value, right_value, places=10
                        )

    def test_grouped_conv2d_gradients_match_finite_difference(self):
        image = [
            [
                [[(channel + row - col) / 9.0 for col in range(4)]
                 for row in range(4)]
                for channel in range(4)
            ]
        ]
        weights = [
            [
                [[(out + channel + row - col) / 7.0 for col in range(2)]
                 for row in range(2)]
                for channel in range(2)
            ]
            for out in range(4)
        ]

        def weight_objective(value):
            return GradTensor(image).conv2d(
                GradTensor(value), groups=2
            ).mean().item()

        def input_objective(value):
            return GradTensor(value).conv2d(
                GradTensor(weights), groups=2
            ).mean().item()

        source = GradTensor(image, requires_grad=True)
        weight = GradTensor(weights, requires_grad=True)
        source.conv2d(weight, groups=2).mean().backward()
        self.assertAlmostEqual(
            weight.grad[2][1][1][0],
            _finite_difference(weight_objective, weights, [2, 1, 1, 0]),
            places=6,
        )
        self.assertAlmostEqual(
            source.grad[0][3][2][1],
            _finite_difference(input_objective, image, [0, 3, 2, 1]),
            places=6,
        )

    def test_grouped_conv2d_rejects_incompatible_groups(self):
        source = GradTensor([[[[1.0]], [[2.0]], [[3.0]]]])
        weights = GradTensor([[[[1.0]]], [[[2.0]]]])
        for groups in (0, -1, True, 2):
            with self.subTest(groups=groups):
                with self.assertRaises(RuntimeErrorUray):
                    source.conv2d(weights, groups=groups)

    def test_conv3d_matches_python_native_and_numpy(self):
        image = [
            [
                [
                    [
                        [(batch + channel + depth + row - col) / 9.0
                         for col in range(4)]
                        for row in range(3)
                    ]
                    for depth in range(3)
                ]
                for channel in range(2)
            ]
            for batch in range(2)
        ]
        weights = [
            [
                [
                    [
                        [(out + channel + depth - row + col) / 11.0
                         for col in range(2)]
                        for row in range(2)
                    ]
                    for depth in range(2)
                ]
                for channel in range(2)
            ]
            for out in range(2)
        ]
        bias_values = [0.2, -0.3]
        backends = ["python", "native"]
        try:
            set_backend("numpy")
            backends.append("numpy")
        except RuntimeErrorUray:
            pass
        results = []
        for backend in backends:
            with self.subTest(backend=backend):
                try:
                    set_backend(backend)
                except RuntimeErrorUray:
                    continue
                source = GradTensor(image, requires_grad=True)
                weight = GradTensor(weights, requires_grad=True)
                bias = GradTensor(bias_values, requires_grad=True)
                output = source.conv3d(weight, bias, stride=2, padding=1)
                self.assertEqual(output.shape(), [2, 2, 2, 2, 3])
                probe = [
                    [
                        [
                            [
                                [(batch + channel + depth + row - col) / 13.0
                                 for col in range(3)]
                                for row in range(2)
                            ]
                            for depth in range(2)
                        ]
                        for channel in range(2)
                    ]
                    for batch in range(2)
                ]
                output.mul(probe).sum_all().backward()
                results.append((
                    output.data, source.grad, weight.grad, bias.grad
                ))
        self.assertGreaterEqual(len(results), 2)
        for candidate in results[1:]:
            for reference_value, candidate_value in zip(results[0], candidate):
                for left, right in zip(
                    _flatten_nested(reference_value),
                    _flatten_nested(candidate_value),
                ):
                    self.assertAlmostEqual(left, right, places=10)

    def test_conv3d_gradients_match_finite_difference(self):
        image = [[[
            [[(depth + row - col) / 7.0 for col in range(3)]
             for row in range(3)]
            for depth in range(3)
        ]]]
        weights = [[[[[
            (depth + row - col + 1) / 9.0
            for col in range(2)
        ] for row in range(2)] for depth in range(2)]]]

        def weight_objective(value):
            return GradTensor(image).conv3d(GradTensor(value)).mean().item()

        def input_objective(value):
            return GradTensor(value).conv3d(GradTensor(weights)).mean().item()

        source = GradTensor(image, requires_grad=True)
        weight = GradTensor(weights, requires_grad=True)
        source.conv3d(weight).mean().backward()
        self.assertAlmostEqual(
            weight.grad[0][0][1][0][1],
            _finite_difference(weight_objective, weights, [0, 0, 1, 0, 1]),
            places=6,
        )
        self.assertAlmostEqual(
            source.grad[0][0][1][1][2],
            _finite_difference(input_objective, image, [0, 0, 1, 1, 2]),
            places=6,
        )

    def test_conv3d_accepts_unbatched_input_and_rejects_bad_shapes(self):
        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))
        source = GradTensor([[[[float(i + j + k) for k in range(3)]
                               for j in range(3)] for i in range(3)]],
                            requires_grad=True)
        weights = GradTensor([[[[[1.0, 0.0], [0.0, -1.0]],
                                [[0.5, 0.5], [0.5, 0.5]]]]],
                             requires_grad=True)
        output = source.conv3d(weights)
        self.assertEqual(output.shape(), [1, 2, 2, 2])
        output.mean().backward()
        self.assertEqual(
            [
                len(source.grad),
                len(source.grad[0]),
                len(source.grad[0][0]),
                len(source.grad[0][0][0]),
            ],
            source.shape(),
        )
        with self.assertRaises(RuntimeErrorUray):
            source.conv3d(weights, stride=0)
        with self.assertRaises(RuntimeErrorUray):
            source.conv3d([[[[[1.0]]], [[[1.0]]]]])

    def test_conv3d_layer_forward_backward_and_checkpoint(self):
        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))
        self.nn.members["rand_seed"].fn([31])
        layer = self.nn.members["conv3d_layer"].fn([1, 2, 2, 1, 0])
        model = self.nn.members["sequential"].fn([[layer]])
        source = GradTensor(
            [[[
                [[float(z + y + x) for x in range(3)]
                 for y in range(3)]
                for z in range(3)
            ]]],
            requires_grad=True,
        )
        output = self.nn.members["forward_layers"].fn([model, source])
        self.assertEqual(output.shape(), [1, 2, 2, 2, 2])
        functional = self.nn.members["conv3d"].fn([
            source, layer["W"], layer["b"], 1, 0,
        ])
        self.assertEqual(functional.shape(), [1, 2, 2, 2, 2])
        output.mean().backward()
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "conv3d.json")
            self.nn.members["save_layers"].fn([model, path])
            restored = self.nn.members["load_layers"].fn([path])
        self.assertEqual(
            self.nn.members["forward_layers"].fn(
                [restored, GradTensor(source.data)]
            ).data,
            output.data,
        )

    def test_pool3d_matches_python_native_and_numpy(self):
        image = [
            [
                [
                    [
                        [float(batch * 100 + channel * 40 + depth * 9 + row * 3 + col)
                         for col in range(3)]
                        for row in range(3)
                    ]
                    for depth in range(3)
                ]
                for channel in range(2)
            ]
            for batch in range(1)
        ]
        probe = [
            [
                [
                    [
                        [
                            (channel + depth + row - col + 1) / 7.0
                            for col in range(2)
                        ]
                        for row in range(2)
                    ]
                    for depth in range(2)
                ]
                for channel in range(2)
            ]
        ]
        backends = ["python", "native"]
        try:
            set_backend("numpy")
            backends.append("numpy")
        except RuntimeErrorUray:
            pass
        for operation in ("max_pool3d", "avg_pool3d"):
            results = []
            for backend in backends:
                with self.subTest(operation=operation, backend=backend):
                    try:
                        set_backend(backend)
                    except RuntimeErrorUray:
                        continue
                    source = GradTensor(image, requires_grad=True)
                    output = getattr(source, operation)(2, 1)
                    self.assertEqual(output.shape(), [1, 2, 2, 2, 2])
                    output.mul(probe).sum_all().backward()
                    results.append((output.data, source.grad))
            self.assertGreaterEqual(len(results), 2)
            for candidate in results[1:]:
                for reference_value, candidate_value in zip(results[0], candidate):
                    for left, right in zip(
                        _flatten_nested(reference_value),
                        _flatten_nested(candidate_value),
                    ):
                        self.assertAlmostEqual(left, right, places=10)

    def test_pool3d_functional_layers_and_checkpoint(self):
        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))
        source_data = [[[
            [[float(z * 16 + y * 4 + x) for x in range(4)]
             for y in range(4)]
            for z in range(4)
        ]]]
        source = GradTensor(source_data, requires_grad=True)
        max_result = self.nn.members["max_pool3d"].fn([source, 2, 1])
        avg_result = self.nn.members["avg_pool3d"].fn([source, 2, 2])
        self.assertEqual(max_result.shape(), [1, 1, 3, 3, 3])
        self.assertEqual(avg_result.shape(), [1, 1, 2, 2, 2])
        max_result.mean().backward()
        self.assertTrue(all(
            value >= 0.0 for value in _flatten_nested(source.grad)
        ))

        max_layer = self.nn.members["max_pool3d_layer"].fn([2, 1])
        avg_layer = self.nn.members["avg_pool3d_layer"].fn([2, 2])
        model = self.nn.members["sequential"].fn([[max_layer, avg_layer]])
        output = self.nn.members["forward_layers"].fn([model, source])
        self.assertEqual(output.shape(), [1, 1, 1, 1, 1])
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "pool3d.json")
            self.nn.members["save_layers"].fn([model, path])
            restored = self.nn.members["load_layers"].fn([path])
        restored_output = self.nn.members["forward_layers"].fn([
            restored, GradTensor(source_data),
        ])
        self.assertEqual(restored_output.data, output.data)
        with self.assertRaises(RuntimeErrorUray):
            source.avg_pool3d(5)

    def test_avg_pool3d_gradient_matches_finite_difference(self):
        set_backend("python")
        image = [[[
            [[float(z * 9 + y * 3 + x) for x in range(3)]
             for y in range(3)]
            for z in range(3)
        ]]]
        probe = [[[[[float(1 + z + y + x) for x in range(2)]
                    for y in range(2)]
                   for z in range(2)]]]

        def objective(value):
            return GradTensor(value).avg_pool3d(2, 1).mul(probe).sum_all().item()

        source = GradTensor(image, requires_grad=True)
        source.avg_pool3d(2, 1).mul(probe).sum_all().backward()
        self.assertAlmostEqual(
            source.grad[0][0][1][1][1],
            _finite_difference(objective, image, [0, 0, 1, 1, 1]),
            places=6,
        )

    def test_conv_transpose2d_matches_python_native_and_numpy(self):
        image = [
            [
                [[(batch + channel + row - col) / 7.0
                  for col in range(3)]
                 for row in range(2)]
                for channel in range(2)
            ]
            for batch in range(2)
        ]
        weights = [
            [
                [
                    [(source + out + row - col + 1) / 11.0
                     for col in range(2)]
                    for row in range(2)
                ]
                for out in range(3)
            ]
            for source in range(2)
        ]
        bias_values = [0.1, -0.2, 0.3]
        probe = [
            [
                [[(batch + channel + row + col + 1) / 13.0
                  for col in range(5)]
                 for row in range(3)]
                for channel in range(3)
            ]
            for batch in range(2)
        ]
        backends = ["python", "native"]
        try:
            set_backend("numpy")
            backends.append("numpy")
        except RuntimeErrorUray:
            pass
        results = []
        for backend in backends:
            with self.subTest(backend=backend):
                try:
                    set_backend(backend)
                except RuntimeErrorUray:
                    continue
                source = GradTensor(image, requires_grad=True)
                weight = GradTensor(weights, requires_grad=True)
                bias = GradTensor(bias_values, requires_grad=True)
                output = source.conv_transpose2d(
                    weight, bias, stride=2, padding=1, output_padding=1
                )
                self.assertEqual(output.shape(), [2, 3, 3, 5])
                output.mul(probe).sum_all().backward()
                results.append((
                    output.data, source.grad, weight.grad, bias.grad
                ))
        self.assertGreaterEqual(len(results), 2)
        for candidate in results[1:]:
            for reference_value, candidate_value in zip(results[0], candidate):
                for left, right in zip(
                    _flatten_nested(reference_value),
                    _flatten_nested(candidate_value),
                ):
                    self.assertAlmostEqual(left, right, places=10)

    def test_conv_transpose2d_gradients_match_finite_difference(self):
        set_backend("python")
        image = [[[[0.2, -0.4], [0.7, 0.1]]]]
        weights = [[[[0.3, -0.2], [0.5, 0.8]]]]
        bias_values = [0.25]

        def input_objective(value):
            return GradTensor(value).conv_transpose2d(
                GradTensor(weights), GradTensor(bias_values), 2, 0, 0
            ).mean().item()

        def weight_objective(value):
            return GradTensor(image).conv_transpose2d(
                GradTensor(value), GradTensor(bias_values), 2, 0, 0
            ).mean().item()

        def bias_objective(value):
            return GradTensor(image).conv_transpose2d(
                GradTensor(weights), GradTensor(value), 2, 0, 0
            ).mean().item()

        source = GradTensor(image, requires_grad=True)
        weight = GradTensor(weights, requires_grad=True)
        bias = GradTensor(bias_values, requires_grad=True)
        source.conv_transpose2d(weight, bias, 2, 0, 0).mean().backward()
        self.assertAlmostEqual(
            source.grad[0][0][1][0],
            _finite_difference(input_objective, image, [0, 0, 1, 0]),
            places=6,
        )
        self.assertAlmostEqual(
            weight.grad[0][0][1][0],
            _finite_difference(weight_objective, weights, [0, 0, 1, 0]),
            places=6,
        )
        self.assertAlmostEqual(
            bias.grad[0],
            _finite_difference(bias_objective, bias_values, [0]),
            places=6,
        )

    def test_conv_transpose2d_layer_functional_and_checkpoint(self):
        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))
        source_data = [
            [[1.0, 0.0], [0.5, -1.0]],
        ]
        source = GradTensor(source_data, requires_grad=True)
        layer = self.nn.members["conv_transpose2d_layer"].fn([
            1, 2, [2, 2], 2, 1, 1,
        ])
        model = self.nn.members["sequential"].fn([[layer]])
        output = self.nn.members["forward_layers"].fn([model, source])
        self.assertEqual(output.shape(), [2, 3, 3])
        functional = self.nn.members["conv_transpose2d"].fn([
            source, layer["W"], layer["b"], 2, 1, 1,
        ])
        self.assertEqual(functional.data, output.data)
        output.mean().backward()
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "conv_transpose2d.json")
            self.nn.members["save_layers"].fn([model, path])
            restored = self.nn.members["load_layers"].fn([path])
        restored_output = self.nn.members["forward_layers"].fn([
            restored, GradTensor(source_data),
        ])
        self.assertEqual(restored_output.data, output.data)
        with self.assertRaises(RuntimeErrorUray):
            source.conv_transpose2d(layer["W"], stride=2, output_padding=2)

    def test_conv_transpose1d_matches_python_native_and_numpy(self):
        image = [
            [
                [(batch + channel + position - 1) / 7.0
                 for position in range(3)]
                for channel in range(2)
            ]
            for batch in range(2)
        ]
        weights = [
            [
                [(source + out + offset + 1) / 9.0 for offset in range(3)]
                for out in range(3)
            ]
            for source in range(2)
        ]
        bias_values = [0.1, -0.2, 0.3]
        probe = [
            [
                [(batch + channel + position + 1) / 13.0
                 for position in range(6)]
                for channel in range(3)
            ]
            for batch in range(2)
        ]
        backends = ["python", "native"]
        try:
            set_backend("numpy")
            backends.append("numpy")
        except RuntimeErrorUray:
            pass
        results = []
        for backend in backends:
            with self.subTest(backend=backend):
                try:
                    set_backend(backend)
                except RuntimeErrorUray:
                    continue
                source = GradTensor(image, requires_grad=True)
                weight = GradTensor(weights, requires_grad=True)
                bias = GradTensor(bias_values, requires_grad=True)
                output = source.conv_transpose1d(
                    weight, bias, stride=2, padding=1, output_padding=1
                )
                self.assertEqual(output.shape(), [2, 3, 6])
                output.mul(probe).sum_all().backward()
                results.append((
                    output.data, source.grad, weight.grad, bias.grad
                ))
        self.assertGreaterEqual(len(results), 2)
        for candidate in results[1:]:
            for reference_value, candidate_value in zip(results[0], candidate):
                for left, right in zip(
                    _flatten_nested(reference_value),
                    _flatten_nested(candidate_value),
                ):
                    self.assertAlmostEqual(left, right, places=10)

    def test_conv_transpose1d_gradients_match_finite_difference(self):
        set_backend("python")
        image = [[[0.2, -0.4, 0.7]]]
        weights = [[[0.3, -0.2, 0.5]]]
        bias_values = [0.25]

        def input_objective(value):
            return GradTensor(value).conv_transpose1d(
                GradTensor(weights), GradTensor(bias_values), 2, 1, 1
            ).mean().item()

        def weight_objective(value):
            return GradTensor(image).conv_transpose1d(
                GradTensor(value), GradTensor(bias_values), 2, 1, 1
            ).mean().item()

        def bias_objective(value):
            return GradTensor(image).conv_transpose1d(
                GradTensor(weights), GradTensor(value), 2, 1, 1
            ).mean().item()

        source = GradTensor(image, requires_grad=True)
        weight = GradTensor(weights, requires_grad=True)
        bias = GradTensor(bias_values, requires_grad=True)
        source.conv_transpose1d(weight, bias, 2, 1, 1).mean().backward()
        self.assertAlmostEqual(
            source.grad[0][0][1],
            _finite_difference(input_objective, image, [0, 0, 1]),
            places=6,
        )
        self.assertAlmostEqual(
            weight.grad[0][0][1],
            _finite_difference(weight_objective, weights, [0, 0, 1]),
            places=6,
        )
        self.assertAlmostEqual(
            bias.grad[0],
            _finite_difference(bias_objective, bias_values, [0]),
            places=6,
        )

    def test_conv_transpose1d_layer_functional_and_checkpoint(self):
        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))
        source_data = [[0.0, 1.0, -1.0]]
        source = GradTensor(source_data, requires_grad=True)
        layer = self.nn.members["conv_transpose1d_layer"].fn([
            1, 2, 3, 2, 1, 1,
        ])
        model = self.nn.members["sequential"].fn([[layer]])
        output = self.nn.members["forward_layers"].fn([model, source])
        self.assertEqual(output.shape(), [2, 6])
        functional = self.nn.members["conv_transpose1d"].fn([
            source, layer["W"], layer["b"], 2, 1, 1,
        ])
        self.assertEqual(functional.data, output.data)
        output.mean().backward()
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "conv_transpose1d.json")
            self.nn.members["save_layers"].fn([model, path])
            restored = self.nn.members["load_layers"].fn([path])
        restored_output = self.nn.members["forward_layers"].fn([
            restored, GradTensor(source_data),
        ])
        self.assertEqual(restored_output.data, output.data)
        with self.assertRaises(RuntimeErrorUray):
            source.conv_transpose1d(layer["W"], stride=2, output_padding=2)

    def test_conv_transpose3d_matches_python_native_and_numpy(self):
        image = [
            [
                [
                    [[(batch + depth + 1) / 7.0]]
                    for depth in range(2)
                ]
            ]
            for batch in range(2)
        ]
        weights = [
            [
                [
                    [[(source + out + depth + 1) / 9.0]]
                    for depth in range(2)
                ]
                for out in range(2)
            ]
            for source in range(1)
        ]
        bias_values = [0.1, -0.2]
        probe = [
            [
                [
                    [[(batch + out + depth + row + col + 1) / 13.0
                      for col in range(2)]
                     for row in range(2)]
                    for depth in range(5)
                ]
                for out in range(2)
            ]
            for batch in range(2)
        ]
        backends = ["python", "native"]
        try:
            set_backend("numpy")
            backends.append("numpy")
        except RuntimeErrorUray:
            pass
        results = []
        for backend in backends:
            with self.subTest(backend=backend):
                try:
                    set_backend(backend)
                except RuntimeErrorUray:
                    continue
                source = GradTensor(image, requires_grad=True)
                weight = GradTensor(weights, requires_grad=True)
                bias = GradTensor(bias_values, requires_grad=True)
                output = source.conv_transpose3d(
                    weight, bias, stride=2, padding=0, output_padding=1
                )
                self.assertEqual(output.shape(), [2, 2, 5, 2, 2])
                output.mul(probe).sum_all().backward()
                results.append((
                    output.data, source.grad, weight.grad, bias.grad
                ))
        self.assertGreaterEqual(len(results), 2)
        for candidate in results[1:]:
            for reference_value, candidate_value in zip(results[0], candidate):
                for left, right in zip(
                    _flatten_nested(reference_value),
                    _flatten_nested(candidate_value),
                ):
                    self.assertAlmostEqual(left, right, places=10)

    def test_conv_transpose3d_gradients_match_finite_difference(self):
        set_backend("python")
        image = [[[[0.2]], [[-0.4]]]]
        weights = [[[[[0.3]], [[-0.2]]]]]
        bias_values = [0.25]

        def input_objective(value):
            return GradTensor(value).conv_transpose3d(
                GradTensor(weights), GradTensor(bias_values), 2, 0, 1
            ).mean().item()

        def weight_objective(value):
            return GradTensor(image).conv_transpose3d(
                GradTensor(value), GradTensor(bias_values), 2, 0, 1
            ).mean().item()

        def bias_objective(value):
            return GradTensor(image).conv_transpose3d(
                GradTensor(weights), GradTensor(value), 2, 0, 1
            ).mean().item()

        source = GradTensor(image, requires_grad=True)
        weight = GradTensor(weights, requires_grad=True)
        bias = GradTensor(bias_values, requires_grad=True)
        source.conv_transpose3d(weight, bias, 2, 0, 1).mean().backward()
        self.assertAlmostEqual(
            source.grad[0][1][0][0],
            _finite_difference(input_objective, image, [0, 1, 0, 0]),
            places=6,
        )
        self.assertAlmostEqual(
            weight.grad[0][0][1][0][0],
            _finite_difference(weight_objective, weights, [0, 0, 1, 0, 0]),
            places=6,
        )
        self.assertAlmostEqual(
            bias.grad[0],
            _finite_difference(bias_objective, bias_values, [0]),
            places=6,
        )

    def test_conv_transpose3d_layer_functional_and_checkpoint(self):
        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))
        source_data = [[[[1.0]], [[-0.5]]]]
        source = GradTensor(source_data, requires_grad=True)
        layer = self.nn.members["conv_transpose3d_layer"].fn([
            1, 2, [2, 1, 1], 2, 0, 1,
        ])
        model = self.nn.members["sequential"].fn([[layer]])
        output = self.nn.members["forward_layers"].fn([model, source])
        self.assertEqual(output.shape(), [2, 5, 2, 2])
        functional = self.nn.members["conv_transpose3d"].fn([
            source, layer["W"], layer["b"], 2, 0, 1,
        ])
        self.assertEqual(functional.data, output.data)
        output.mean().backward()
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "conv_transpose3d.json")
            self.nn.members["save_layers"].fn([model, path])
            restored = self.nn.members["load_layers"].fn([path])
        restored_output = self.nn.members["forward_layers"].fn([
            restored, GradTensor(source_data),
        ])
        self.assertEqual(restored_output.data, output.data)
        with self.assertRaises(RuntimeErrorUray):
            source.conv_transpose3d(layer["W"], stride=2, output_padding=2)

    def test_upsample_nearest2d_matches_python_native_and_numpy(self):
        image = [[[[1.0, 2.0], [3.0, 4.0]]]]
        probe = [
            [
                [[(row * 6 + col + 1) / 7.0 for col in range(6)]
                 for row in range(4)]
            ]
        ]
        backends = ["python", "native"]
        try:
            set_backend("numpy")
            backends.append("numpy")
        except RuntimeErrorUray:
            pass
        results = []
        for backend in backends:
            with self.subTest(backend=backend):
                try:
                    set_backend(backend)
                except RuntimeErrorUray:
                    continue
                source = GradTensor(image, requires_grad=True)
                output = source.upsample_nearest2d([2, 3])
                self.assertEqual(output.shape(), [1, 1, 4, 6])
                self.assertEqual(output.data[0][0][0], [1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
                output.mul(probe).sum_all().backward()
                results.append((output.data, source.grad))
        self.assertGreaterEqual(len(results), 2)
        for candidate in results[1:]:
            for reference_value, candidate_value in zip(results[0], candidate):
                for left, right in zip(
                    _flatten_nested(reference_value),
                    _flatten_nested(candidate_value),
                ):
                    self.assertAlmostEqual(left, right, places=10)

    def test_upsample_nearest2d_gradient_matches_finite_difference(self):
        set_backend("python")
        image = [[[[0.2, -0.4], [0.7, 0.1]]]]
        probe = [
            [
                [[(row * 6 + col + 1) / 11.0 for col in range(6)]
                 for row in range(4)]
            ]
        ]

        def objective(value):
            return GradTensor(value).upsample_nearest2d([2, 3]).mul(
                probe
            ).sum_all().item()

        source = GradTensor(image, requires_grad=True)
        source.upsample_nearest2d([2, 3]).mul(probe).sum_all().backward()
        self.assertAlmostEqual(
            source.grad[0][0][1][0],
            _finite_difference(objective, image, [0, 0, 1, 0]),
            places=6,
        )

    def test_upsample_nearest2d_layer_functional_and_checkpoint(self):
        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))
        source_data = [[[1.0, 2.0], [3.0, 4.0]]]
        source = GradTensor(source_data, requires_grad=True)
        layer = self.nn.members["upsample_nearest2d_layer"].fn([[2, 3]])
        model = self.nn.members["sequential"].fn([[layer]])
        output = self.nn.members["forward_layers"].fn([model, source])
        self.assertEqual(output.shape(), [1, 4, 6])
        functional = self.nn.members["upsample_nearest2d"].fn([
            source, [2, 3],
        ])
        self.assertEqual(functional.data, output.data)
        output.sum_all().backward()
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "upsample_nearest2d.json")
            self.nn.members["save_layers"].fn([model, path])
            restored = self.nn.members["load_layers"].fn([path])
        restored_output = self.nn.members["forward_layers"].fn([
            restored, GradTensor(source_data),
        ])
        self.assertEqual(restored_output.data, output.data)
        with self.assertRaises(RuntimeErrorUray):
            source.upsample_nearest2d(0)

    def test_upsample_nearest1d_matches_backends_and_gradients(self):
        image = [[[1.0, 2.0]]]
        probe = [[[1.0, 2.0, 3.0, 4.0]]]
        backends = ["python", "native"]
        try:
            set_backend("numpy")
            backends.append("numpy")
        except RuntimeErrorUray:
            pass
        results = []
        for backend in backends:
            with self.subTest(backend=backend):
                try:
                    set_backend(backend)
                except RuntimeErrorUray:
                    continue
                source = GradTensor(image, requires_grad=True)
                output = source.upsample_nearest1d(2)
                self.assertEqual(output.shape(), [1, 1, 4])
                self.assertEqual(output.data, [[[1.0, 1.0, 2.0, 2.0]]])
                output.mul(probe).sum_all().backward()
                results.append((output.data, source.grad))
        self.assertGreaterEqual(len(results), 2)
        self.assertAlmostEqual(results[0][1][0][0][0], 3.0)
        self.assertAlmostEqual(results[0][1][0][0][1], 7.0)
        for candidate in results[1:]:
            for reference_value, candidate_value in zip(results[0], candidate):
                for left, right in zip(
                    _flatten_nested(reference_value),
                    _flatten_nested(candidate_value),
                ):
                    self.assertAlmostEqual(left, right, places=10)

    def test_upsample_nearest1d_layer_checkpoint_and_bad_scale(self):
        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))
        source_data = [[1.0, -2.0]]
        source = GradTensor(source_data, requires_grad=True)
        layer = self.nn.members["upsample_nearest1d_layer"].fn([3])
        model = self.nn.members["sequential"].fn([[layer]])
        output = self.nn.members["forward_layers"].fn([model, source])
        self.assertEqual(output.shape(), [1, 6])
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "upsample_nearest1d.json")
            self.nn.members["save_layers"].fn([model, path])
            restored = self.nn.members["load_layers"].fn([path])
        restored_output = self.nn.members["forward_layers"].fn([
            restored, GradTensor(source_data),
        ])
        self.assertEqual(restored_output.data, output.data)
        with self.assertRaises(RuntimeErrorUray):
            source.upsample_nearest1d(0)

    def test_upsample_nearest3d_matches_backends_and_gradients(self):
        image = [[[[[1.0, 2.0]]]]]
        probe = [[[[[0.1, 0.2, 0.3, 0.4]], [[0.5, 0.6, 0.7, 0.8]]]]]
        backends = ["python", "native"]
        try:
            set_backend("numpy")
            backends.append("numpy")
        except RuntimeErrorUray:
            pass
        results = []
        for backend in backends:
            with self.subTest(backend=backend):
                try:
                    set_backend(backend)
                except RuntimeErrorUray:
                    continue
                source = GradTensor(image, requires_grad=True)
                output = source.upsample_nearest3d([2, 1, 2])
                self.assertEqual(output.shape(), [1, 1, 2, 1, 4])
                output.mul(probe).sum_all().backward()
                results.append((output.data, source.grad))
        self.assertGreaterEqual(len(results), 2)
        self.assertAlmostEqual(results[0][1][0][0][0][0][0], 1.4)
        self.assertAlmostEqual(results[0][1][0][0][0][0][1], 2.2)
        for candidate in results[1:]:
            for reference_value, candidate_value in zip(results[0], candidate):
                for left, right in zip(
                    _flatten_nested(reference_value),
                    _flatten_nested(candidate_value),
                ):
                    self.assertAlmostEqual(left, right, places=10)

    def test_upsample_nearest3d_layer_checkpoint_and_bad_scale(self):
        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))
        source_data = [[[[1.0, -2.0]]]]
        source = GradTensor(source_data, requires_grad=True)
        layer = self.nn.members["upsample_nearest3d_layer"].fn([[2, 1, 2]])
        model = self.nn.members["sequential"].fn([[layer]])
        output = self.nn.members["forward_layers"].fn([model, source])
        self.assertEqual(output.shape(), [1, 2, 1, 4])
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "upsample_nearest3d.json")
            self.nn.members["save_layers"].fn([model, path])
            restored = self.nn.members["load_layers"].fn([path])
        restored_output = self.nn.members["forward_layers"].fn([
            restored, GradTensor(source_data),
        ])
        self.assertEqual(restored_output.data, output.data)
        with self.assertRaises(RuntimeErrorUray):
            source.upsample_nearest3d([2, 0, 1])

    def test_upsample_bilinear2d_matches_backends_and_alignment_modes(self):
        image = [[[[0.2, -0.4], [0.7, 0.1]]]]
        probe = [
            [
                [[(row * 4 + col + 1) / 11.0 for col in range(4)]
                 for row in range(4)]
            ]
        ]
        backends = ["python", "native"]
        try:
            set_backend("numpy")
            backends.append("numpy")
        except RuntimeErrorUray:
            pass
        for align_corners in (False, True):
            results = []
            for backend in backends:
                with self.subTest(backend=backend, align_corners=align_corners):
                    try:
                        set_backend(backend)
                    except RuntimeErrorUray:
                        continue
                    source = GradTensor(image, requires_grad=True)
                    output = source.upsample_bilinear2d(
                        [2, 2], align_corners=align_corners
                    )
                    self.assertEqual(output.shape(), [1, 1, 4, 4])
                    self.assertAlmostEqual(output.data[0][0][0][0], image[0][0][0][0])
                    self.assertAlmostEqual(output.data[0][0][-1][-1], image[0][0][-1][-1])
                    output.mul(probe).sum_all().backward()
                    results.append((output.data, source.grad))
            self.assertGreaterEqual(len(results), 2)
            for candidate in results[1:]:
                for reference_value, candidate_value in zip(results[0], candidate):
                    for left, right in zip(
                        _flatten_nested(reference_value),
                        _flatten_nested(candidate_value),
                    ):
                        self.assertAlmostEqual(left, right, places=10)

    def test_upsample_bilinear2d_gradient_matches_finite_difference(self):
        set_backend("python")
        image = [[[[0.2, -0.4], [0.7, 0.1]]]]
        probe = [
            [
                [[(row * 4 + col + 1) / 11.0 for col in range(4)]
                 for row in range(4)]
            ]
        ]

        for align_corners in (False, True):
            def objective(value):
                return GradTensor(value).upsample_bilinear2d(
                    [2, 2], align_corners
                ).mul(probe).sum_all().item()

            source = GradTensor(image, requires_grad=True)
            source.upsample_bilinear2d(
                [2, 2], align_corners
            ).mul(probe).sum_all().backward()
            self.assertAlmostEqual(
                source.grad[0][0][1][0],
                _finite_difference(objective, image, [0, 0, 1, 0]),
                places=6,
            )

    def test_upsample_bilinear2d_layer_checkpoint_and_validation(self):
        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))
        source_data = [[[1.0, 2.0], [3.0, 4.0]]]
        source = GradTensor(source_data, requires_grad=True)
        layer = self.nn.members["upsample_bilinear2d_layer"].fn([[2, 2], True])
        model = self.nn.members["sequential"].fn([[layer]])
        output = self.nn.members["forward_layers"].fn([model, source])
        self.assertEqual(output.shape(), [1, 4, 4])
        functional = self.nn.members["upsample_bilinear2d"].fn([
            source, [2, 2], True,
        ])
        self.assertEqual(functional.data, output.data)
        output.sum_all().backward()
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "upsample_bilinear2d.json")
            self.nn.members["save_layers"].fn([model, path])
            restored = self.nn.members["load_layers"].fn([path])
        restored_output = self.nn.members["forward_layers"].fn([
            restored, GradTensor(source_data),
        ])
        self.assertEqual(restored_output.data, output.data)
        with self.assertRaises(RuntimeErrorUray):
            source.upsample_bilinear2d(0)
        with self.assertRaises(RuntimeErrorUray):
            source.upsample_bilinear2d(2, align_corners=1)

    def test_upsample_trilinear3d_matches_backends_and_alignment_modes(self):
        image = [
            [
                [
                    [[(depth + row + col + 1) / 9.0 for col in range(2)]
                     for row in range(2)]
                    for depth in range(2)
                ]
            ]
        ]
        probe = [
            [
                [
                    [[(depth + row + col + 1) / 17.0 for col in range(4)]
                     for row in range(4)]
                    for depth in range(4)
                ]
            ]
        ]
        backends = ["python", "native"]
        try:
            set_backend("numpy")
            backends.append("numpy")
        except RuntimeErrorUray:
            pass
        for align_corners in (False, True):
            results = []
            for backend in backends:
                with self.subTest(backend=backend, align_corners=align_corners):
                    try:
                        set_backend(backend)
                    except RuntimeErrorUray:
                        continue
                    source = GradTensor(image, requires_grad=True)
                    output = source.upsample_trilinear3d(
                        [2, 2, 2], align_corners=align_corners
                    )
                    self.assertEqual(output.shape(), [1, 1, 4, 4, 4])
                    self.assertAlmostEqual(
                        output.data[0][0][0][0][0], image[0][0][0][0][0]
                    )
                    self.assertAlmostEqual(
                        output.data[0][0][-1][-1][-1], image[0][0][-1][-1][-1]
                    )
                    output.mul(probe).sum_all().backward()
                    results.append((output.data, source.grad))
            self.assertGreaterEqual(len(results), 2)
            for candidate in results[1:]:
                for reference_value, candidate_value in zip(results[0], candidate):
                    for left, right in zip(
                        _flatten_nested(reference_value),
                        _flatten_nested(candidate_value),
                    ):
                        self.assertAlmostEqual(left, right, places=10)

    def test_upsample_trilinear3d_gradient_matches_finite_difference(self):
        set_backend("python")
        image = [[[[[0.2, -0.4], [0.7, 0.1]],
                   [[-0.3, 0.6], [0.8, -0.5]]]]]
        probe = [
            [
                [
                    [[(depth + row + col + 1) / 13.0 for col in range(4)]
                     for row in range(4)]
                    for depth in range(4)
                ]
            ]
        ]

        for align_corners in (False, True):
            def objective(value):
                return GradTensor(value).upsample_trilinear3d(
                    [2, 2, 2], align_corners
                ).mul(probe).sum_all().item()

            source = GradTensor(image, requires_grad=True)
            source.upsample_trilinear3d(
                [2, 2, 2], align_corners
            ).mul(probe).sum_all().backward()
            self.assertAlmostEqual(
                source.grad[0][0][1][0][0],
                _finite_difference(objective, image, [0, 0, 1, 0, 0]),
                places=6,
            )

    def test_upsample_trilinear3d_layer_checkpoint_and_validation(self):
        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))
        source_data = [[[[1.0, 2.0], [3.0, 4.0]],
                        [[5.0, 6.0], [7.0, 8.0]]]]
        source = GradTensor(source_data, requires_grad=True)
        layer = self.nn.members["upsample_trilinear3d_layer"].fn([
            [2, 2, 2], True,
        ])
        model = self.nn.members["sequential"].fn([[layer]])
        output = self.nn.members["forward_layers"].fn([model, source])
        self.assertEqual(output.shape(), [1, 4, 4, 4])
        functional = self.nn.members["upsample_trilinear3d"].fn([
            source, [2, 2, 2], True,
        ])
        self.assertEqual(functional.data, output.data)
        output.sum_all().backward()
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "upsample_trilinear3d.json")
            self.nn.members["save_layers"].fn([model, path])
            restored = self.nn.members["load_layers"].fn([path])
        restored_output = self.nn.members["forward_layers"].fn([
            restored, GradTensor(source_data),
        ])
        self.assertEqual(restored_output.data, output.data)
        with self.assertRaises(RuntimeErrorUray):
            source.upsample_trilinear3d([2, 0, 1])
        with self.assertRaises(RuntimeErrorUray):
            source.upsample_trilinear3d(2, align_corners=1)

    def test_max_pool_routes_gradient_to_maximum(self):
        x = GradTensor([[[[1.0, 2.0], [3.0, 4.0]]]], True)
        y = x.max_pool2d(2)
        y.sum_all().backward()
        self.assertEqual(y.data, [[[[4.0]]]])
        self.assertEqual(x.grad, [[[[0.0, 0.0], [0.0, 1.0]]]])

    def test_avg_pool2d_accumulates_overlapping_gradients_on_both_backends(self):
        expected_output = [[[[3.0, 4.0], [6.0, 7.0]]]]
        expected_gradient = [[[
            [0.25, 0.5, 0.25],
            [0.5, 1.0, 0.5],
            [0.25, 0.5, 0.25],
        ]]]
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                set_backend(backend)
                source = GradTensor(
                    [[[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0],
                       [7.0, 8.0, 9.0]]]],
                    requires_grad=True,
                )
                output = source.avg_pool2d(2, 1)
                self.assertEqual(output.data, expected_output)
                output.sum_all().backward()
                self.assertEqual(source.grad, expected_gradient)

    def test_avg_pool2d_layer_roundtrips(self):
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                set_backend(backend)
                layer = self.nn.members["avg_pool2d_layer"].fn([2, 2])
                model = self.nn.members["sequential"].fn([[layer]])
                source = GradTensor(
                    [[[[1.0, 2.0], [3.0, 4.0]]]], requires_grad=True
                )
                output = self.nn.members["forward_layers"].fn(
                    [model, source, True]
                )
                output.sum_all().backward()
                self.assertEqual(source.grad, [[[[0.25, 0.25], [0.25, 0.25]]]])
                with tempfile.TemporaryDirectory() as directory:
                    path = str(Path(directory) / "avg_pool2d.json")
                    self.nn.members["save_layers"].fn([model, path])
                    restored = self.nn.members["load_layers"].fn([path])
                    prediction = self.nn.members["forward_layers"].fn(
                        [restored, GradTensor([[[[1.0, 2.0], [3.0, 4.0]]]])]
                    )
                    self.assertEqual(prediction.shape(), [1, 1, 1, 1])
                    self.assertEqual(prediction.sum_all().item(), 2.5)

    def test_avg_pool2d_rejects_invalid_inputs(self):
        with self.assertRaises(RuntimeErrorUray):
            GradTensor([[[1.0, 2.0], [3.0, 4.0]]]).avg_pool2d(0)
        with self.assertRaises(RuntimeErrorUray):
            GradTensor([[[1.0, 2.0], [3.0, 4.0]]]).avg_pool2d(3)
        with self.assertRaises(RuntimeErrorUray):
            GradTensor([[[[1.0, 2.0], [3.0, 4.0]]]]).avg_pool2d(2, 0)
        with self.assertRaises(RuntimeErrorUray):
            GradTensor([[[]]]).avg_pool2d(1)

    def test_max_pool1d_routes_gradient_on_both_backends(self):
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                set_backend(backend)
                source = GradTensor(
                    [[[2.0, 2.0, 1.0, 4.0, 0.0]]],
                    requires_grad=True,
                )
                output = source.max_pool1d(2, 1)
                self.assertEqual(output.shape(), [1, 1, 4])
                self.assertEqual(output.data, [[[2.0, 2.0, 4.0, 4.0]]])
                output.sum_all().backward()
                self.assertEqual(source.grad, [[[1.0, 1.0, 0.0, 2.0, 0.0]]])
                unbatched = GradTensor(
                    [[1.0, 4.0, 2.0, 3.0]],
                    requires_grad=True,
                )
                unbatched_output = unbatched.max_pool1d(2, 2)
                self.assertEqual(unbatched_output.shape(), [1, 2])
                self.assertEqual(unbatched_output.data, [[4.0, 3.0]])
                unbatched_output.sum_all().backward()
                self.assertEqual(unbatched.grad, [[0.0, 1.0, 0.0, 1.0]])

    def test_max_pool1d_layer_serializes_and_trains(self):
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                set_backend(backend)
                layer = self.nn.members["max_pool1d_layer"].fn([2, 2])
                model = self.nn.members["sequential"].fn([[layer]])
                source = GradTensor(
                    [[[1.0, 3.0, 2.0, 4.0]]],
                    requires_grad=True,
                )
                output = self.nn.members["forward_layers"].fn(
                    [model, source, True]
                )
                self.assertEqual(output.shape(), [1, 1, 2])
                output.sum_all().backward()
                self.assertEqual(source.grad, [[[0.0, 1.0, 0.0, 1.0]]])

                with tempfile.TemporaryDirectory() as directory:
                    path = str(Path(directory) / "pool1d.json")
                    self.nn.members["save_layers"].fn([model, path])
                    restored = self.nn.members["load_layers"].fn([path])
                    result = self.nn.members["forward_layers"].fn(
                        [restored, GradTensor([[[1.0, 3.0, 2.0, 4.0]]])]
                    )
                    self.assertEqual(result.shape(), [1, 1, 2])
                    self.assertEqual(result.sum_all().item(), 7.0)

    def test_max_pool1d_rejects_invalid_inputs(self):
        source = GradTensor([[1.0, 2.0, 3.0]])
        with self.assertRaises(RuntimeErrorUray):
            source.max_pool1d(0)
        with self.assertRaises(RuntimeErrorUray):
            source.max_pool1d(4)
        with self.assertRaises(RuntimeErrorUray):
            source.max_pool1d(2, stride=0)
        with self.assertRaises(RuntimeErrorUray):
            GradTensor([[[[1.0, 2.0]]]]).max_pool1d(2)

    def test_avg_pool1d_routes_overlapping_gradients_on_both_backends(self):
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                set_backend(backend)
                source = GradTensor(
                    [[[1.0, 2.0, 3.0, 4.0, 5.0]]],
                    requires_grad=True,
                )
                output = source.avg_pool1d(3, 1)
                self.assertEqual(output.shape(), [1, 1, 3])
                for actual, expected in zip(
                    _flatten_nested(output.data), [2.0, 3.0, 4.0]
                ):
                    self.assertAlmostEqual(actual, expected, places=12)
                output.sum_all().backward()
                expected_gradient = [
                    1.0 / 3.0,
                    2.0 / 3.0,
                    1.0,
                    2.0 / 3.0,
                    1.0 / 3.0,
                ]
                for actual, expected in zip(
                    source.grad[0][0], expected_gradient
                ):
                    self.assertAlmostEqual(actual, expected, places=12)

    def test_avg_pool1d_layer_roundtrips(self):
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                set_backend(backend)
                layer = self.nn.members["avg_pool1d_layer"].fn([2, 2])
                model = self.nn.members["sequential"].fn([[layer]])
                source = GradTensor([[[1.0, 2.0, 3.0, 4.0]]], True)
                output = self.nn.members["forward_layers"].fn(
                    [model, source, True]
                )
                output.sum_all().backward()
                self.assertEqual(source.grad, [[[0.5, 0.5, 0.5, 0.5]]])
                with tempfile.TemporaryDirectory() as directory:
                    path = str(Path(directory) / "avg_pool1d.json")
                    self.nn.members["save_layers"].fn([model, path])
                    restored = self.nn.members["load_layers"].fn([path])
                    prediction = self.nn.members["forward_layers"].fn(
                        [restored, GradTensor([[[1.0, 2.0, 3.0, 4.0]]])]
                    )
                    self.assertEqual(prediction.shape(), [1, 1, 2])
                    self.assertEqual(prediction.sum_all().item(), 5.0)

    def test_avg_pool1d_rejects_invalid_inputs(self):
        with self.assertRaises(RuntimeErrorUray):
            GradTensor([[1.0, 2.0, 3.0]]).avg_pool1d(0)
        with self.assertRaises(RuntimeErrorUray):
            GradTensor([[1.0, 2.0, 3.0]]).avg_pool1d(4)
        with self.assertRaises(RuntimeErrorUray):
            GradTensor([[[1.0, 2.0]]]).avg_pool1d(2, 0)
        with self.assertRaises(RuntimeErrorUray):
            GradTensor([[]]).avg_pool1d(1)

    def test_sequential_layers_train_with_generic_autograd(self):
        self.nn.members["rand_seed"].fn([7])
        first = self.nn.members["linear_layer"].fn([2, 4])
        activation = self.nn.members["activation_layer"].fn(["tanh"])
        last = self.nn.members["linear_layer"].fn([4, 1])
        model = self.nn.members["sequential"].fn([[first, activation, last]])
        params = self.nn.members["parameters"].fn([model])
        x = self.nn.members["tensor"].fn([[1.0, -1.0]])
        target = self.nn.members["tensor"].fn([[1.0]])
        prediction = self.nn.members["forward_layers"].fn([model, x])
        before = prediction.mse_loss(target).item()

        self.nn.members["backward"].fn([prediction.mse_loss(target)])
        self.nn.members["sgd_update"].fn([params, 0.05])
        self.nn.members["zero_grad"].fn([params])

        after_prediction = self.nn.members["forward_layers"].fn([model, x])
        after = after_prediction.mse_loss(target).item()
        self.assertTrue(math.isfinite(before))
        self.assertTrue(math.isfinite(after))
        self.assertNotEqual(before, after)

    def test_embedding_lookup_accumulates_duplicate_token_gradients(self):
        table_values = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        token_ids = [[2, 1], [2, 0]]
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                set_backend(backend)
                table = GradTensor(table_values, requires_grad=True)
                output = table.embedding(token_ids)
                self.assertEqual(output.shape(), [2, 2, 2])
                self.assertEqual(
                    output.data,
                    [
                        [[5.0, 6.0], [3.0, 4.0]],
                        [[5.0, 6.0], [1.0, 2.0]],
                    ],
                )
                output.sum_all().backward()
                self.assertEqual(
                    table.grad,
                    [[1.0, 1.0], [1.0, 1.0], [2.0, 2.0]],
                )

    def test_index_select_gathers_and_accumulates_duplicate_gradients(self):
        values = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        weights = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        expected_gradient = [[3.0, 4.0], [0.0, 0.0], [6.0, 8.0]]
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                set_backend(backend)
                source = GradTensor(values, requires_grad=True)
                selected = source.index_select([2, 0, 2], axis=0)
                self.assertEqual(
                    selected.data,
                    [[5.0, 6.0], [1.0, 2.0], [5.0, 6.0]],
                )
                (selected.mul(weights).sum_all()).backward()
                self.assertEqual(source.grad, expected_gradient)

    def test_conv1d_padding_stride_and_gradients_on_both_backends(self):
        input_values = [[[1.0, 2.0, 3.0, 4.0], [0.5, -1.0, 2.0, 1.0]]]
        weight_values = [
            [[0.2, -0.3, 0.4], [0.1, 0.5, -0.2]]
        ]
        bias_values = [0.1]
        probe = [[[1.0, -2.0, 0.5, 3.0]]]

        def input_objective(candidate):
            return GradTensor(candidate).conv1d(
                weight_values, bias_values, padding=1
            ).mul(probe).sum_all().item()

        def weight_objective(candidate):
            return GradTensor(input_values).conv1d(
                candidate, bias_values, padding=1
            ).mul(probe).sum_all().item()

        expected_input_gradient = _finite_difference(
            input_objective, input_values, [0, 1, 2]
        )
        expected_weight_gradient = _finite_difference(
            weight_objective, weight_values, [0, 0, 1]
        )
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                set_backend(backend)
                source = GradTensor(input_values, requires_grad=True)
                weights = GradTensor(weight_values, requires_grad=True)
                bias = GradTensor(bias_values, requires_grad=True)
                output = source.conv1d(weights, bias, padding=1)
                self.assertEqual(output.shape(), [1, 1, 4])
                (output.mul(probe).sum_all()).backward()
                self.assertAlmostEqual(
                    source.grad[0][1][2], expected_input_gradient, places=6
                )
                self.assertAlmostEqual(
                    weights.grad[0][0][1],
                    expected_weight_gradient,
                    places=6,
                )
                self.assertAlmostEqual(
                    bias.grad[0], sum(probe[0][0]), places=6
                )

                stride_output = GradTensor([[1.0, 2.0, 3.0, 4.0]]).conv1d(
                    [[[1.0, 1.0]]], stride=2, padding=1
                )
                self.assertEqual(stride_output.shape(), [1, 3])
                self.assertEqual(stride_output.data, [[1.0, 5.0, 4.0]])

    def test_conv1d_dilation_forward_and_backward_on_both_backends(self):
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                set_backend(backend)
                source = GradTensor(
                    [[1.0, 2.0, 3.0, 4.0, 5.0]], requires_grad=True
                )
                weights = GradTensor([[[1.0, 1.0]]], requires_grad=True)
                output = source.conv1d(weights, dilation=2)
                self.assertEqual(output.shape(), [1, 3])
                self.assertEqual(output.data, [[4.0, 6.0, 8.0]])
                output.sum_all().backward()
                self.assertEqual(source.grad, [[1.0, 1.0, 2.0, 1.0, 1.0]])
                self.assertEqual(weights.grad, [[[6.0, 12.0]]])

                padded_source = GradTensor(
                    [[1.0, 2.0, 3.0, 4.0, 5.0]],
                    requires_grad=True,
                )
                padded_weights = GradTensor(
                    [[[1.0, 1.0]]], requires_grad=True
                )
                padded_output = padded_source.conv1d(
                    padded_weights, padding=2, dilation=2
                )
                self.assertEqual(
                    padded_output.data, [[1.0, 2.0, 4.0, 6.0, 8.0, 4.0, 5.0]]
                )
                padded_output.sum_all().backward()
                self.assertEqual(padded_source.grad, [[2.0] * 5])
                self.assertEqual(padded_weights.grad, [[[15.0, 15.0]]])

    def test_conv1d_dilation_im2col_matches_python(self):
        input_values = [[[float(index + 1) for index in range(100)]]]
        kernel = [0.01 * (index + 1) for index in range(9)]
        weight_values = [[kernel[:] for _ in range(1)] for _ in range(64)]
        results = []
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                set_backend(backend)
                source = GradTensor(input_values, requires_grad=True)
                weights = GradTensor(weight_values, requires_grad=True)
                output = source.conv1d(weights, dilation=2)
                output.sum_all().backward()
                results.append(
                    (output.data, source.grad, weights.grad)
                )
        for python_result, native_result in zip(*results):
            python_values = _flatten_nested(python_result)
            native_values = _flatten_nested(native_result)
            self.assertEqual(len(python_values), len(native_values))
            for actual, expected in zip(native_values, python_values):
                self.assertAlmostEqual(actual, expected, places=8)

    def test_conv1d_dilation_layer_roundtrips_without_dependencies(self):
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                set_backend(backend)
                layer = self.nn.members["conv1d_layer"].fn(
                    [1, 1, 2, 1, 0, 2]
                )
                model = self.nn.members["sequential"].fn([[layer]])
                source = GradTensor([[[1.0, 2.0, 3.0, 4.0, 5.0]]])
                expected = self.nn.members["forward_layers"].fn(
                    [model, source]
                )
                with tempfile.TemporaryDirectory() as directory:
                    path = str(Path(directory) / "dilated_conv1d.json")
                    self.nn.members["save_layers"].fn([model, path])
                    restored = self.nn.members["load_layers"].fn([path])
                    self.assertEqual(restored["layers"][0]["dilation"], 2)
                    actual = self.nn.members["forward_layers"].fn(
                        [restored, source]
                    )
                    self.assertEqual(actual.data, expected.data)

    def test_conv1d_rejects_invalid_dimensions_and_options(self):
        source = GradTensor([[1.0, 2.0, 3.0]])
        weights = [[[1.0, 1.0]]]
        with self.assertRaises(RuntimeErrorUray):
            GradTensor([1.0, 2.0]).conv1d(weights)
        with self.assertRaises(RuntimeErrorUray):
            source.conv1d([[[1.0], [2.0]]])
        with self.assertRaises(RuntimeErrorUray):
            source.conv1d(weights, stride=0)
        with self.assertRaises(RuntimeErrorUray):
            source.conv1d(weights, padding=-1)
        with self.assertRaises(RuntimeErrorUray):
            source.conv1d(weights, dilation=0)
        with self.assertRaises(RuntimeErrorUray):
            source.conv1d(weights, dilation=True)
        with self.assertRaises(RuntimeErrorUray):
            source.conv1d([[[1.0, 1.0, 1.0, 1.0]]])

    def test_conv1d_im2col_native_gradients(self):
        input_values = [
            [[float(index + 1) for index in range(100)]]
        ]
        kernel = [0.01 * (index + 1) for index in range(9)]
        weight_values = [[kernel[:] for _ in range(1)] for _ in range(64)]
        set_backend("native")
        source = GradTensor(input_values, requires_grad=True)
        weights = GradTensor(weight_values, requires_grad=True)

        source.conv1d(weights, padding=4).sum_all().backward()

        for kernel_index in range(9):
            expected_weight_gradient = 0.0
            for output_index in range(100):
                input_index = output_index + kernel_index - 4
                if 0 <= input_index < 100:
                    expected_weight_gradient += input_index + 1
            self.assertAlmostEqual(
                weights.grad[0][0][kernel_index],
                expected_weight_gradient,
                places=9,
            )
            self.assertAlmostEqual(
                weights.grad[63][0][kernel_index],
                expected_weight_gradient,
                places=9,
            )

        for input_index in range(100):
            expected_input_gradient = sum(
                64 * kernel[kernel_index]
                for kernel_index in range(9)
                if 0 <= input_index - kernel_index + 4 < 100
            )
            self.assertAlmostEqual(
                source.grad[0][0][input_index],
                expected_input_gradient,
                places=9,
            )

    def test_conv1d_large_profile_matches_python(self):
        input_values = [
            [
                [((batch * 3 + channel * 5 + position) % 17 - 8) / 19.0
                 for position in range(80)]
                for channel in range(4)
            ]
            for batch in range(2)
        ]
        weight_values = [
            [
                [((out + channel * 2 + kernel) % 11 - 5) / 31.0
                 for kernel in range(3)]
                for channel in range(4)
            ]
            for out in range(8)
        ]
        bias_values = [(index - 3) / 23.0 for index in range(8)]
        results = []
        for backend in ("python", "native"):
            set_backend(backend)
            source = GradTensor(input_values, requires_grad=True)
            weights = GradTensor(weight_values, requires_grad=True)
            bias = GradTensor(bias_values, requires_grad=True)
            output = source.conv1d(weights, bias)
            loss = output.mul(output).mean()
            loss.backward()
            results.append((
                output.data,
                loss.item(),
                source.grad,
                weights.grad,
                bias.grad,
            ))
        for python_values, native_values in zip(
            _flatten_nested(list(results[0])),
            _flatten_nested(list(results[1])),
        ):
            self.assertAlmostEqual(python_values, native_values, places=8)

    def test_conv1d_operator_is_exposed_in_nn_module(self):
        source_data = [[[1.0, 2.0, 3.0, 4.0]]]
        weight_data = [[[1.0, -1.0]]]
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                set_backend(backend)
                source = self.nn.members["tensor"].fn(
                    [source_data, True]
                )
                weights = self.nn.members["tensor"].fn(
                    [weight_data, True]
                )
                output = self.nn.members["conv1d"].fn(
                    [source, weights, None, 1, 0]
                )
                self.assertEqual(output.shape(), [1, 1, 3])
                self.assertEqual(output.data, [[[-1.0, -1.0, -1.0]]])
                output.sum_all().backward()
                self.assertEqual(source.grad, [[[1.0, 0.0, 0.0, -1.0]]])

    def test_conv1d_layer_trains_and_roundtrips_without_dependencies(self):
        input_values = [[[0.2, -0.4, 0.7, 0.1]]]
        targets = [[[0.0, 0.0, 0.0, 0.0]]]
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                set_backend(backend)
                self.nn.members["rand_seed"].fn([43])
                layer = self.nn.members["conv1d_layer"].fn(
                    [1, 1, 3, 1, 1]
                )
                model = self.nn.members["sequential"].fn([[layer]])
                inputs = self.nn.members["tensor"].fn([input_values])
                target = self.nn.members["tensor"].fn([targets])

                def current_loss(training=False):
                    prediction = self.nn.members["forward_layers"].fn(
                        [model, inputs, training]
                    )
                    delta = prediction.sub(target)
                    return delta.mul(delta).mean()

                initial_loss = current_loss().item()
                parameters = self.nn.members["parameters"].fn([model])
                for _ in range(20):
                    self.nn.members["zero_grad"].fn([model])
                    loss = current_loss(training=True)
                    self.nn.members["backward"].fn([loss])
                    self.nn.members["sgd_update"].fn([parameters, 0.05])
                final_loss = current_loss().item()
                self.assertLess(final_loss, initial_loss)

                with tempfile.TemporaryDirectory() as directory:
                    checkpoint = str(Path(directory) / "conv1d.json")
                    self.nn.members["save_layers"].fn([model, checkpoint])
                    restored = self.nn.members["load_layers"].fn([checkpoint])
                actual = self.nn.members["forward_layers"].fn(
                    [model, inputs, False]
                ).data
                restored_output = self.nn.members["forward_layers"].fn(
                    [restored, inputs, False]
                ).data
                self.assertEqual(restored_output, actual)

    def test_index_select_supports_nonleading_axis(self):
        values = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                set_backend(backend)
                source = GradTensor(values, requires_grad=True)
                selected = source.index_select([2, 0], axis=1)
                self.assertEqual(selected.data, [[3.0, 1.0], [6.0, 4.0]])
                selected.sum_all().backward()
                self.assertEqual(
                    source.grad, [[1.0, 0.0, 1.0], [1.0, 0.0, 1.0]]
                )

    def test_index_add_scatter_adds_and_routes_gradients(self):
        base_values = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        update_values = [[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]]
        weights = [[2.0, 3.0], [4.0, 5.0], [6.0, 7.0]]
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                set_backend(backend)
                base = GradTensor(base_values, requires_grad=True)
                updates = GradTensor(update_values, requires_grad=True)
                output = base.index_add([2, 1, 2], updates, axis=0)
                self.assertEqual(
                    output.data, [[1.0, 2.0], [33.0, 44.0], [65.0, 86.0]]
                )
                (output.mul(weights).sum_all()).backward()
                self.assertEqual(base.grad, weights)
                self.assertEqual(
                    updates.grad, [[6.0, 7.0], [4.0, 5.0], [6.0, 7.0]]
                )

    def test_index_add_supports_nonleading_axis(self):
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                set_backend(backend)
                base = GradTensor(
                    [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
                    requires_grad=True,
                )
                updates = GradTensor(
                    [[10.0, 20.0], [30.0, 40.0]],
                    requires_grad=True,
                )
                output = base.index_add([2, 0], updates, axis=1)
                self.assertEqual(
                    output.data,
                    [[21.0, 2.0, 13.0], [44.0, 5.0, 36.0]],
                )
                output.sum_all().backward()
                self.assertEqual(
                    base.grad, [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
                )
                self.assertEqual(
                    updates.grad, [[1.0, 1.0], [1.0, 1.0]]
                )

    def test_index_operations_reject_invalid_shapes_and_indices(self):
        source = GradTensor([[1.0, 2.0], [3.0, 4.0]])
        for indices in ([], [-1], [2], [True], [0.5], "0"):
            with self.subTest(indices=indices):
                with self.assertRaises(RuntimeErrorUray):
                    source.index_select(indices)
        with self.assertRaises(RuntimeErrorUray):
            source.index_select([0], axis=2)
        with self.assertRaises(RuntimeErrorUray):
            source.index_add([0, 1], [[1.0, 2.0]], axis=0)

    def test_index_operations_are_exposed_in_nn_module(self):
        source = self.nn.members["tensor"].fn([[[1.0], [2.0], [3.0]]])
        selected = self.nn.members["index_select"].fn([source, [2, 0], 0])
        self.assertEqual(selected.data, [[3.0], [1.0]])
        base = self.nn.members["tensor"].fn([[[0.0], [0.0], [0.0]]])
        updates = self.nn.members["tensor"].fn([[[2.0], [5.0], [7.0]]])
        added = self.nn.members["index_add"].fn([base, [1, 1, 2], updates])
        self.assertEqual(added.data, [[0.0], [7.0], [7.0]])

    def test_graph_conv_layer_trains_and_roundtrips_without_dependencies(self):
        features_data = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
        targets_data = [[0.4, 0.2], [0.2, 0.4], [0.4, 0.4]]
        sources = [0, 1, 2, 0, 1, 2]
        targets = [0, 1, 2, 1, 2, 0]
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                set_backend(backend)
                self.nn.members["rand_seed"].fn([71])
                graph_layer = self.nn.members["graph_conv_layer"].fn(
                    [2, 2, sources, targets]
                )
                model = self.nn.members["sequential"].fn([[graph_layer]])
                features = self.nn.members["tensor"].fn([features_data])
                target = self.nn.members["tensor"].fn([targets_data])

                def current_loss(training=False):
                    prediction = self.nn.members["forward_layers"].fn(
                        [model, features, training]
                    )
                    difference = prediction.sub(target)
                    return difference.mul(difference).mean()

                initial_loss = current_loss().item()
                parameters = self.nn.members["parameters"].fn([model])
                for _ in range(20):
                    self.nn.members["zero_grad"].fn([model])
                    loss = current_loss(training=True)
                    self.nn.members["backward"].fn([loss])
                    self.nn.members["sgd_update"].fn([parameters, 0.05])
                final_loss = current_loss().item()
                self.assertLess(final_loss, initial_loss)

                with tempfile.TemporaryDirectory() as directory:
                    checkpoint = str(Path(directory) / "graph.json")
                    self.nn.members["save_layers"].fn([model, checkpoint])
                    restored = self.nn.members["load_layers"].fn([checkpoint])
                before = self.nn.members["forward_layers"].fn(
                    [model, features, False]
                ).data
                after = self.nn.members["forward_layers"].fn(
                    [restored, features, False]
                ).data
                self.assertEqual(after, before)

    def test_embedding_rejects_invalid_indices_and_preserves_model_roundtrip(self):
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                set_backend(backend)
                self.nn.members["rand_seed"].fn([13])
                layer = self.nn.members["embedding_layer"].fn([5, 3])
                model = self.nn.members["sequential"].fn([[layer]])
                token_ids = [1, 4, 1]
                before = self.nn.members["forward_layers"].fn(
                    [model, token_ids]
                ).data
                with tempfile.TemporaryDirectory() as directory:
                    checkpoint = str(Path(directory) / "embedding.json")
                    self.nn.members["save_layers"].fn([model, checkpoint])
                    restored = self.nn.members["load_layers"].fn([checkpoint])
                after = self.nn.members["forward_layers"].fn(
                    [restored, token_ids]
                ).data
                self.assertEqual(before, after)

        set_backend("python")
        table = GradTensor([[1.0], [2.0]], requires_grad=True)
        for invalid in ([0.5], [-1], [2], []):
            with self.subTest(invalid=invalid):
                with self.assertRaises(RuntimeErrorUray):
                    table.embedding(invalid)

    def test_positional_encoding_broadcasts_and_preserves_input_gradients(self):
        input_values = [
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
            [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
        ]
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                set_backend(backend)
                layer = self.nn.members["positional_encoding_layer"].fn([4, 3])
                self.assertFalse(layer["W"].requires_grad)
                model = self.nn.members["sequential"].fn([[layer]])
                inputs = GradTensor(input_values, requires_grad=True)
                output = self.nn.members["forward_layers"].fn(
                    [model, inputs]
                )
                self.assertEqual(output.shape(), [2, 2, 3])
                self.assertEqual(
                    output.data[0][0], [1.0, 3.0, 3.0]
                )
                output.sum_all().backward()
                self.assertEqual(
                    inputs.grad,
                    [
                        [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]],
                        [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]],
                    ],
                )
                self.assertEqual(
                    self.nn.members["parameters"].fn([model]), []
                )
                with tempfile.TemporaryDirectory() as directory:
                    checkpoint = str(Path(directory) / "positional.json")
                    self.nn.members["save_layers"].fn([model, checkpoint])
                    restored = self.nn.members["load_layers"].fn([checkpoint])
                restored_output = self.nn.members["forward_layers"].fn(
                    [restored, input_values]
                )
                self.assertEqual(restored_output.data, output.data)

        set_backend("python")
        model = self.nn.members["sequential"].fn([[
            self.nn.members["positional_encoding_layer"].fn([2, 3])
        ]])
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["forward_layers"].fn(
                [model, [[1.0, 2.0, 3.0]] * 3]
            )
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["forward_layers"].fn(
                [model, [[1.0, 2.0]]]
            )

    def test_recurrent_layers_backpropagate_through_batched_sequences(self):
        input_values = [
            [[0.2, -0.1], [0.3, 0.4], [-0.2, 0.5]],
            [[-0.3, 0.6], [0.1, -0.4], [0.7, 0.2]],
        ]
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                set_backend(backend)
                outputs = {}
                configurations = [
                    (kind, 1, False) for kind in ("rnn", "lstm", "gru")
                ] + [
                    ("rnn", 2, False),
                    ("rnn", 1, True),
                    ("lstm", 2, True),
                    ("gru", 2, True),
                ]
                for kind, num_layers, bidirectional in configurations:
                    with self.subTest(
                        kind=kind,
                        num_layers=num_layers,
                        bidirectional=bidirectional,
                    ):
                        self.nn.members["rand_seed"].fn([71])
                        layer = self.nn.members[f"{kind}_layer"].fn(
                            [2, 3, num_layers, bidirectional]
                        )
                        model = self.nn.members["sequential"].fn([[layer]])
                        inputs = GradTensor(input_values, requires_grad=True)
                        output = self.nn.members["forward_layers"].fn(
                            [model, inputs]
                        )
                        output_features = 3 * (2 if bidirectional else 1)
                        self.assertEqual(
                            output.shape(), [2, 3, output_features]
                        )
                        output_data = output.data
                        loss = output.mul(output).mean()
                        loss.backward()
                        parameters = self.nn.members["parameters"].fn([model])
                        self.assertTrue(parameters)
                        self.assertTrue(
                            all(parameter.grad is not None for parameter in parameters)
                        )
                        self.assertTrue(
                            all(
                                math.isfinite(value)
                                for value in _flatten_nested(inputs.grad)
                            )
                        )

                        def objective(candidate):
                            prediction = self.nn.members["forward_layers"].fn(
                                [model, candidate]
                            )
                            return prediction.mul(prediction).mean().item()

                        numeric = _finite_difference(
                            objective, input_values, [0, 0, 0]
                        )
                        self.assertAlmostEqual(
                            inputs.grad[0][0][0], numeric, places=5
                        )
                        with tempfile.TemporaryDirectory() as directory:
                            checkpoint = str(
                                Path(directory)
                                / f"{kind}-{num_layers}-{bidirectional}.json"
                            )
                            self.nn.members["save_layers"].fn(
                                [model, checkpoint]
                            )
                            restored = self.nn.members["load_layers"].fn(
                                [checkpoint]
                            )
                        restored_output = self.nn.members[
                            "forward_layers"
                        ].fn([restored, input_values])
                        self.assertEqual(restored_output.data, output_data)
                        single_sequence = self.nn.members[
                            "forward_layers"
                        ].fn([model, input_values[0]])
                        self.assertEqual(
                            single_sequence.shape(),
                            [3, output_features],
                        )

    def test_recurrent_forward_carries_initial_states_between_chunks(self):
        sequence = [[0.2, 0.1], [-0.3, 0.6], [0.7, -0.2]]
        for backend in ("python", "native"):
            for kind in ("rnn", "lstm", "gru"):
                with self.subTest(backend=backend, kind=kind):
                    set_backend(backend)
                    self.nn.members["rand_seed"].fn([97])
                    layer = self.nn.members[f"{kind}_layer"].fn([2, 3, 2])
                    first_input = GradTensor(sequence[:2], requires_grad=True)
                    first = self.nn.members["recurrent_forward"].fn(
                        [layer, first_input]
                    )
                    second_input = GradTensor(sequence[2:], requires_grad=True)
                    second = self.nn.members["recurrent_forward"].fn(
                        [layer, second_input, first["states"]]
                    )
                    full = self.nn.members["recurrent_forward"].fn(
                        [layer, sequence]
                    )
                    joined = (
                        first["output"].data + second["output"].data
                    )
                    self.assertEqual(joined, full["output"].data)
                    self.assertEqual(len(first["states"]), 2)
                    second["output"].sum_all().backward()
                    self.assertIsNotNone(first_input.grad)
                    self.assertIsNotNone(second_input.grad)

        set_backend("python")
        layer = self.nn.members["rnn_layer"].fn([2, 3])
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["recurrent_forward"].fn(
                [layer, sequence, [[0.0, 0.0]]]
            )

    def test_recurrent_variable_lengths_mask_padding_and_gradients(self):
        batch = [
            [[0.2, -0.1], [0.3, 0.4], [-0.2, 0.5]],
            [[-0.3, 0.6], [0.0, 0.0], [0.0, 0.0]],
        ]
        lengths = [3, 1]
        for backend in ("python", "native"):
            for kind, bidirectional in (
                ("rnn", False),
                ("lstm", True),
                ("gru", True),
            ):
                with self.subTest(
                    backend=backend, kind=kind, bidirectional=bidirectional
                ):
                    set_backend(backend)
                    self.nn.members["rand_seed"].fn([121])
                    layer = self.nn.members[f"{kind}_layer"].fn(
                        [2, 3, 2, bidirectional]
                    )
                    model = self.nn.members["sequential"].fn([[layer]])
                    inputs = GradTensor(batch, requires_grad=True)
                    output = self.nn.members["forward_layers"].fn(
                        [model, inputs, False, lengths]
                    )
                    output_features = 3 * (2 if bidirectional else 1)
                    self.assertEqual(output.shape(), [2, 3, output_features])
                    self.assertEqual(
                        output.data[1][1:],
                        [[0.0] * output_features, [0.0] * output_features],
                    )
                    unpadded = self.nn.members["forward_layers"].fn(
                        [model, batch[1][:1]]
                    )
                    self.assertEqual(output.data[1][0], unpadded.data[0])
                    output.sum_all().backward()
                    self.assertEqual(inputs.grad[1][1:], [[0.0, 0.0], [0.0, 0.0]])

                    result = self.nn.members["recurrent_forward"].fn(
                        [layer, batch, lengths]
                    )
                    self.assertEqual(result["output"].data, output.data)
                    self.assertEqual(
                        len(result["states"]), 2 * (2 if bidirectional else 1)
                    )

        set_backend("python")
        layer = self.nn.members["gru_layer"].fn([2, 3])
        sequence_model = self.nn.members["sequential"].fn([[layer]])
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["forward_layers"].fn(
                [sequence_model, batch, False, [3.0, 1]]
            )
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["recurrent_forward"].fn([layer, batch, [3]])
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["recurrent_forward"].fn([layer, batch, [3, 0]])
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["recurrent_forward"].fn([layer, batch, [3, 4]])

    def test_recurrent_dropout_only_runs_between_stacked_training_layers(self):
        input_values = [
            [[0.2, -0.1], [0.3, 0.4], [-0.2, 0.5]],
            [[-0.3, 0.6], [0.1, -0.4], [0.7, 0.2]],
        ]
        for invalid_dropout in (-0.1, 1.0, float("nan")):
            with self.assertRaises(RuntimeErrorUray):
                self.nn.members["gru_layer"].fn(
                    [2, 3, 2, False, invalid_dropout]
                )
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                set_backend(backend)
                layer = self.nn.members["gru_layer"].fn(
                    [2, 3, 2, False, 0.5]
                )
                model = self.nn.members["sequential"].fn([[layer]])
                self.nn.members["rand_seed"].fn([321])
                training_a = self.nn.members["forward_layers"].fn(
                    [model, input_values, True]
                ).data
                self.nn.members["rand_seed"].fn([321])
                training_b = self.nn.members["forward_layers"].fn(
                    [model, input_values, True]
                ).data
                self.assertEqual(training_a, training_b)
                with tempfile.TemporaryDirectory() as directory:
                    checkpoint = str(Path(directory) / "dropout-rnn.json")
                    self.nn.members["save_layers"].fn([model, checkpoint])
                    restored = self.nn.members["load_layers"].fn([checkpoint])
                self.nn.members["rand_seed"].fn([321])
                restored_training = self.nn.members["forward_layers"].fn(
                    [restored, input_values, True]
                ).data
                self.assertEqual(training_a, restored_training)
                self.nn.members["rand_seed"].fn([321])
                eval_a = self.nn.members["forward_layers"].fn(
                    [model, input_values, False]
                ).data
                self.nn.members["rand_seed"].fn([19])
                eval_b = self.nn.members["forward_layers"].fn(
                    [model, input_values, False]
                ).data
                self.assertEqual(eval_a, eval_b)
                self.assertNotEqual(training_a, eval_a)

                single_layer = self.nn.members["gru_layer"].fn(
                    [2, 3, 1, False, 0.5]
                )
                single_model = self.nn.members["sequential"].fn(
                    [[single_layer]]
                )
                self.nn.members["rand_seed"].fn([321])
                single_training = self.nn.members["forward_layers"].fn(
                    [single_model, input_values, True]
                ).data
                self.nn.members["rand_seed"].fn([19])
                single_eval = self.nn.members["forward_layers"].fn(
                    [single_model, input_values, False]
                ).data
                self.assertEqual(single_training, single_eval)

    def test_recurrent_variable_lengths_train_and_evaluate_masked_steps(self):
        set_backend("python")
        self.nn.members["rand_seed"].fn([411])
        model = self.nn.members["sequential"].fn([[
            self.nn.members["gru_layer"].fn([2, 1]),
        ]])
        inputs = [
            [[0.2, -0.1], [0.3, 0.4], [-0.2, 0.5]],
            [[-0.3, 0.6], [0.0, 0.0], [0.0, 0.0]],
        ]
        targets = [
            [[0.1], [0.2], [0.3]],
            [[0.4], [0.0], [0.0]],
        ]
        lengths = [3, 1]
        history = self.nn.members["train_sequence_layers"].fn([
            model, inputs, targets, lengths, 1, 0.01, 2,
            "mse", "sgd", False,
        ])
        self.assertEqual(len(history), 1)
        self.assertTrue(math.isfinite(history[0]))
        loss, accuracy = self.nn.members["evaluate_sequence_layers"].fn(
            [model, inputs, targets, lengths, "mse"]
        )
        self.assertTrue(math.isfinite(loss))
        self.assertGreaterEqual(accuracy, 0.0)
        self.assertLessEqual(accuracy, 1.0)
        predictions = self.nn.members["predict_sequence_layers"].fn(
            [model, inputs, lengths]
        )
        self.assertEqual(predictions[1][1:], [[0.0], [0.0]])

    def test_cnn_layers_compose_and_backpropagate(self):
        self.nn.members["rand_seed"].fn([11])
        model = self.nn.members["sequential"].fn([[
            self.nn.members["conv2d_layer"].fn([1, 2, 3, 1, 1]),
            self.nn.members["activation_layer"].fn(["relu"]),
            self.nn.members["max_pool2d_layer"].fn([2, 2]),
            self.nn.members["flatten_layer"].fn([]),
            self.nn.members["linear_layer"].fn([8, 3]),
        ]])
        image = [[[[float(row * 4 + col) for col in range(4)] for row in range(4)]]]
        logits = self.nn.members["forward_layers"].fn(
            [model, GradTensor(image)]
        )
        self.assertEqual(logits.shape(), [1, 3])
        loss = logits.cross_entropy([[0.0, 1.0, 0.0]])
        loss.backward()
        params = self.nn.members["parameters"].fn([model])
        self.assertEqual(len(params), 4)
        self.assertTrue(all(param.grad is not None for param in params))

    def test_grouped_conv2d_layer_forward_backward_and_checkpoint(self):
        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))
        self.nn.members["rand_seed"].fn([23])
        layer = self.nn.members["conv2d_layer"].fn(
            [4, 4, 3, 1, 1, 2]
        )
        self.assertEqual(layer["groups"], 2)
        self.assertEqual(layer["W"].shape(), [4, 2, 3, 3])
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["conv2d_layer"].fn([3, 4, 3, 1, 1, 2])
        model = self.nn.members["sequential"].fn([[
            layer,
            self.nn.members["activation_layer"].fn(["relu"]),
            self.nn.members["max_pool2d_layer"].fn([2, 2]),
        ]])
        image = GradTensor(
            [[
                [[(channel + row - col) / 9.0 for col in range(5)]
                 for row in range(5)]
                for channel in range(4)
            ]],
            requires_grad=True,
        )
        output = self.nn.members["forward_layers"].fn([model, image])
        self.assertEqual(output.shape(), [1, 4, 2, 2])
        functional_output = self.nn.members["conv2d"].fn([
            image, layer["W"], layer["b"], 1, 1, 2,
        ])
        self.assertEqual(functional_output.shape(), [1, 4, 5, 5])
        output.mean().backward()
        self.assertIsNotNone(layer["W"].grad)
        self.assertIsNotNone(layer["b"].grad)
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "grouped-cnn.json")
            self.nn.members["save_layers"].fn([model, path])
            loaded = self.nn.members["load_layers"].fn([path])
        loaded_layer = loaded["layers"][0]
        self.assertEqual(loaded_layer["groups"], 2)
        reloaded = self.nn.members["forward_layers"].fn(
            [loaded, GradTensor(image.data)]
        )
        self.assertEqual(reloaded.data, output.data)

    def test_batched_image_reshape_fast_paths_preserve_gradients(self):
        image_batch = [
            [
                [[0.0, 1.0], [2.0, 3.0]],
                [[4.0, 5.0], [6.0, 7.0]],
            ],
            [
                [[8.0, 9.0], [10.0, 11.0]],
                [[12.0, 13.0], [14.0, 15.0]],
            ],
        ]
        for backend in ("python", "native"):
            try:
                set_backend(backend)
            except RuntimeErrorUray as error:
                if backend == "native":
                    self.skipTest(str(error))
                raise

            images = GradTensor(copy.deepcopy(image_batch), True)
            rows = images.reshape([2, -1])
            self.assertEqual(rows.data, [list(range(8)), list(range(8, 16))])
            rows.data[0][0] = -100.0
            self.assertEqual(images.data[0][0][0][0], 0.0)
            rows.sum_all().backward()
            self.assertEqual(
                images.grad,
                [[[[1.0, 1.0], [1.0, 1.0]], [[1.0, 1.0], [1.0, 1.0]]]] * 2,
            )

            flat = GradTensor(
                [list(range(8)), list(range(8, 16))], requires_grad=True
            )
            restored = flat.reshape([2, 2, 2, 2])
            self.assertEqual(restored.data, image_batch)
            restored.sum_all().backward()
            self.assertEqual(flat.grad, [[1.0] * 8, [1.0] * 8])

    def test_sequential_model_save_load_preserves_output(self):
        self.nn.members["rand_seed"].fn([13])
        model = self.nn.members["sequential"].fn([[
            self.nn.members["conv2d_layer"].fn([1, 2, 3, 1, 1]),
            self.nn.members["activation_layer"].fn(["relu"]),
            self.nn.members["max_pool2d_layer"].fn([2, 2]),
            self.nn.members["flatten_layer"].fn([]),
            self.nn.members["linear_layer"].fn([8, 3]),
        ]])
        image = GradTensor([[[[float(i + j) for j in range(4)] for i in range(4)]]])
        before = self.nn.members["forward_layers"].fn([model, image]).data
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "cnn.json")
            self.nn.members["save_layers"].fn([model, path])
            loaded = self.nn.members["load_layers"].fn([path])
        after = self.nn.members["forward_layers"].fn([loaded, image]).data
        self.assertEqual(before, after)
        self.assertEqual(len(self.nn.members["parameters"].fn([loaded])), 4)

    def test_batch_norm_gradients_and_running_statistics(self):
        values = [[0.2, 1.0], [1.4, -0.5], [2.2, 3.0]]
        probe = [[0.3, -0.2], [1.1, 0.7], [-0.4, 0.8]]

        def objective(data, gamma):
            layer = self.nn.members["batch_norm_layer"].fn([2, 0.2, 1e-5])
            layer["gamma"]._data = gamma
            output = GradTensor(data).batch_norm(
                layer["gamma"], layer["beta"], layer["running_mean"],
                layer["running_var"], True, layer["momentum"],
                layer["epsilon"], layer["axis"],
            )
            return output.mul(probe).sum_all().item()

        layer = self.nn.members["batch_norm_layer"].fn([2, 0.2, 1e-5])
        x = GradTensor(values, requires_grad=True)
        output = x.batch_norm(
            layer["gamma"], layer["beta"], layer["running_mean"],
            layer["running_var"], True, layer["momentum"],
            layer["epsilon"], layer["axis"],
        )
        output.mul(probe).sum_all().backward()
        self.assertAlmostEqual(
            x.grad[1][0],
            _finite_difference(
                lambda data: objective(data, [1.0, 1.0]), values, [1, 0]
            ),
            places=5,
        )
        gamma = [1.0, 1.0]
        numeric_gamma = _finite_difference(
            lambda value: objective(values, value), gamma, [1]
        )
        self.assertAlmostEqual(layer["gamma"].grad[1], numeric_gamma, places=5)
        self.assertAlmostEqual(layer["running_mean"][0], 0.2 * (3.8 / 3.0))
        self.assertAlmostEqual(layer["running_mean"][1], 0.2 * (3.5 / 3.0))
        self.assertNotEqual(layer["running_var"], [1.0, 1.0])
        self.assertEqual(layer["beta"].grad, [
            sum(row[0] for row in probe),
            sum(row[1] for row in probe),
        ])

    def test_batch_norm_numpy_matches_python_for_channel_axis(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("NumPy is optional")
        data = [
            [[[1.0, 2.0]], [[3.0, 4.0]]],
            [[[5.0, 6.0]], [[7.0, 8.0]]],
        ]
        results = []
        for backend in ("python", "numpy"):
            set_backend(backend)
            layer = self.nn.members["batch_norm_layer"].fn([2])
            x = GradTensor(data, requires_grad=True)
            output = x.batch_norm(
                layer["gamma"], layer["beta"], layer["running_mean"],
                layer["running_var"], True, layer["momentum"],
                layer["epsilon"], 1,
            )
            output.mean().backward()
            results.append((output.data, x.grad, layer["gamma"].grad))
        for left, right in zip(
            _flatten_nested(results[0]), _flatten_nested(results[1])
        ):
            self.assertAlmostEqual(left, right, places=12)

    def test_dropout_and_residual_layer_modes_and_serialization(self):
        self.nn.members["rand_seed"].fn([31])
        model = self.nn.members["sequential"].fn([[
            self.nn.members["batch_norm_layer"].fn([2]),
            self.nn.members["dropout_layer"].fn([0.5]),
            self.nn.members["residual_layer"].fn([[
                self.nn.members["linear_layer"].fn([2, 2]),
                self.nn.members["activation_layer"].fn(["tanh"]),
                self.nn.members["linear_layer"].fn([2, 2]),
            ]]),
            self.nn.members["linear_layer"].fn([2, 2]),
        ]])
        x = GradTensor([[1.0, 0.0], [0.0, 1.0]])
        before_stats = list(model["layers"][0]["running_mean"])
        training_output = self.nn.members["forward_layers"].fn([model, x, True])
        self.assertEqual(training_output.shape(), [2, 2])
        self.assertNotEqual(model["layers"][0]["running_mean"], before_stats)
        self.nn.members["rand_seed"].fn([31])
        dropout_model = self.nn.members["sequential"].fn([[
            self.nn.members["dropout_layer"].fn([0.5])
        ]])
        dropped = self.nn.members["forward_layers"].fn([
            dropout_model, x, True,
        ])
        flat_dropped = _flatten_nested(dropped.data)
        self.assertIn(0.0, flat_dropped)
        self.assertIn(2.0, flat_dropped)

        output_before = self.nn.members["forward_layers"].fn([model, x]).data
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "regularized.json")
            self.nn.members["save_layers"].fn([model, path])
            loaded = self.nn.members["load_layers"].fn([path])
        output_after = self.nn.members["forward_layers"].fn([loaded, x]).data
        self.assertEqual(output_after, output_before)
        self.assertEqual(len(self.nn.members["parameters"].fn([model])), 8)

    def test_training_updates_batch_norm_and_uses_regularization(self):
        self.nn.members["rand_seed"].fn([17])
        model = self.nn.members["sequential"].fn([[
            self.nn.members["batch_norm_layer"].fn([2]),
            self.nn.members["dropout_layer"].fn([0.1]),
            self.nn.members["residual_layer"].fn([[
                self.nn.members["linear_layer"].fn([2, 2]),
                self.nn.members["activation_layer"].fn(["relu"]),
                self.nn.members["linear_layer"].fn([2, 2]),
            ]]),
        ]])
        x = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, -1.0]]
        y = [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]
        history = self.nn.members["train_layers"].fn([
            model, x, y, 2, 0.01, 2, "cce", "adam", False,
        ])
        self.assertEqual(len(history), 2)
        self.assertTrue(all(math.isfinite(value) for value in history))
        self.assertNotEqual(model["layers"][0]["running_mean"], [0.0, 0.0])
        running_mean = list(model["layers"][0]["running_mean"])
        metrics = self.nn.members["evaluate_layers"].fn([
            model, x, y, "cce",
        ])
        self.assertEqual(len(metrics), 2)
        self.assertEqual(model["layers"][0]["running_mean"], running_mean)

    def test_fresh_adam_state_allows_lazy_mixed_precision_moments(self):
        class Moment:
            def __init__(self, dtype):
                self.dtype = dtype

        parameter_state = DictValue()
        parameter_state["step"] = 0
        optimizer_state = DictValue()
        optimizer_state["states"] = [parameter_state]

        self.assertTrue(
            _adam_moments_match_dtype(optimizer_state, "float32")
        )

        parameter_state["first"] = Moment("float32")
        parameter_state["second"] = Moment("float32")
        self.assertTrue(
            _adam_moments_match_dtype(optimizer_state, "float32")
        )

        parameter_state["second"] = Moment("float64")
        self.assertFalse(
            _adam_moments_match_dtype(optimizer_state, "float32")
        )

    def test_accumulated_training_matches_large_batch_and_adam_checkpoint_resumes(self):
        set_backend("python")
        samples = [
            [0.2, 0.8], [0.9, -0.3], [-0.7, 0.4], [0.1, -0.5],
        ]
        targets = [
            [0.0, 1.0], [1.0, 0.0], [0.2, -0.1], [-0.3, 0.7],
        ]

        def make_model():
            self.nn.members["rand_seed"].fn([912])
            return self.nn.members["sequential"].fn([[
                self.nn.members["linear_layer"].fn([2, 2]),
            ]])

        full_batch_model = make_model()
        accumulated_model = make_model()
        full_state = self.nn.members["adam_state_init"].fn([
            full_batch_model,
        ])
        accumulated_state = self.nn.members["adam_state_init"].fn([
            accumulated_model,
        ])
        full_options = DictValue()
        full_options["adam_state"] = full_state
        accumulated_options = DictValue()
        accumulated_options["adam_state"] = accumulated_state
        accumulated_options["accumulation_steps"] = 2
        accumulated_options["max_grad_norm"] = 1e6
        self.nn.members["train_layers"].fn([
            full_batch_model, samples, targets, 1, 0.01, 4, "mse", "adam",
            False, None, full_options,
        ])
        self.nn.members["train_layers"].fn([
            accumulated_model, samples, targets, 1, 0.01, 2, "mse", "adam",
            False, None, accumulated_options,
        ])
        self.assertEqual(full_state["step"], 1)
        self.assertEqual(accumulated_state["step"], 1)
        for model_a, model_b in (
            (full_batch_model, accumulated_model),
        ):
            for row_a, row_b in zip(
                model_a["layers"][0]["W"].to_list(),
                model_b["layers"][0]["W"].to_list(),
            ):
                for value_a, value_b in zip(row_a, row_b):
                    self.assertAlmostEqual(value_a, value_b, places=7)

        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = str(Path(directory) / "adam.json")
            self.nn.members["adam_checkpoint_save"].fn([
                accumulated_model, accumulated_state, checkpoint_path,
            ])
            restored = self.nn.members["adam_checkpoint_load"].fn([
                checkpoint_path,
            ])
        restored_model = restored["model"]
        restored_state = restored["optimizer_state"]
        self.assertEqual(restored_state["step"], 1)
        self.assertEqual(
            self.nn.members["forward_layers"].fn([
                restored_model, samples[0],
            ]).to_list(),
            self.nn.members["forward_layers"].fn([
                accumulated_model, samples[0],
            ]).to_list(),
        )
        resumed_options_a = DictValue()
        resumed_options_a["adam_state"] = accumulated_state
        resumed_options_b = DictValue()
        resumed_options_b["adam_state"] = restored_state
        self.nn.members["train_layers"].fn([
            accumulated_model, samples, targets, 1, 0.01, 4, "mse", "adam",
            False, None, resumed_options_a,
        ])
        self.nn.members["train_layers"].fn([
            restored_model, samples, targets, 1, 0.01, 4, "mse", "adam",
            False, None, resumed_options_b,
        ])
        self.assertEqual(accumulated_state["step"], 2)
        self.assertEqual(restored_state["step"], 2)
        for row_a, row_b in zip(
            accumulated_model["layers"][0]["W"].to_list(),
            restored_model["layers"][0]["W"].to_list(),
        ):
            for value_a, value_b in zip(row_a, row_b):
                self.assertAlmostEqual(value_a, value_b, places=7)

    def test_binary_adam_checkpoint_restores_model_state_and_metadata(self):
        set_backend("python")
        samples = [[0.2, 0.8], [0.9, -0.3]]
        targets = [[0.0, 1.0], [1.0, 0.0]]

        def make_model(seed):
            self.nn.members["rand_seed"].fn([seed])
            return self.nn.members["sequential"].fn([[
                self.nn.members["linear_layer"].fn([2, 2]),
            ]])

        model = make_model(712)
        optimizer_state = self.nn.members["adam_state_init"].fn([
            model, "adamw", 0.01,
        ])
        options = DictValue()
        options["adam_state"] = optimizer_state
        self.nn.members["train_layers"].fn([
            model, samples, targets, 1, 0.01, 2, "mse", "adamw",
            False, None, options,
        ])

        metadata = DictValue()
        metadata["next_shard"] = 7
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "adam.npz")
            self.nn.members["adam_checkpoint_save_binary"].fn([
                model, optimizer_state, path, metadata,
            ])
            restored_model = make_model(99)
            restored = self.nn.members[
                "adam_checkpoint_load_binary"
            ].fn([restored_model, path])

        restored_state = restored["optimizer_state"]
        self.assertEqual(restored_state["step"], 1)
        self.assertEqual(restored["metadata"]["next_shard"], 7)
        self.assertEqual(
            self.nn.members["forward_layers"].fn([
                restored_model, samples[0],
            ]).to_list(),
            self.nn.members["forward_layers"].fn([
                model, samples[0],
            ]).to_list(),
        )
        resumed_options = DictValue()
        resumed_options["adam_state"] = restored_state
        self.nn.members["train_layers"].fn([
            restored_model, samples, targets, 1, 0.01, 2, "mse", "adamw",
            False, None, resumed_options,
        ])
        self.assertEqual(restored_state["step"], 2)

    def test_adam_checkpoint_resume_preserves_native_moments(self):
        set_backend("native")
        self.nn.members["rand_seed"].fn([71])
        model = self.nn.members["sequential"].fn([[
            self.nn.members["linear_layer"].fn([2, 2]),
        ]])
        optimizer_state = self.nn.members["adam_state_init"].fn([model])
        options = DictValue()
        options["adam_state"] = optimizer_state
        samples = [[0.1, 0.9], [0.7, -0.4]]
        targets = [[1.0, 0.0], [0.0, 1.0]]
        self.nn.members["train_layers"].fn([
            model, samples, targets, 1, 0.02, 2, "mse", "adam", False,
            None, options,
        ])
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "native-adam.json")
            self.nn.members["adam_checkpoint_save"].fn([
                model, optimizer_state, path,
            ])
            restored = self.nn.members["adam_checkpoint_load"].fn([path])
        original_options = DictValue()
        original_options["adam_state"] = optimizer_state
        restored_options = DictValue()
        restored_options["adam_state"] = restored["optimizer_state"]
        self.nn.members["train_layers"].fn([
            model, samples, targets, 1, 0.02, 2, "mse", "adam", False,
            None, original_options,
        ])
        self.nn.members["train_layers"].fn([
            restored["model"], samples, targets, 1, 0.02, 2, "mse", "adam",
            False, None, restored_options,
        ])
        self.assertEqual(restored["optimizer_state"]["step"], 2)
        for row_a, row_b in zip(
            model["layers"][0]["W"].to_list(),
            restored["model"]["layers"][0]["W"].to_list(),
        ):
            for value_a, value_b in zip(row_a, row_b):
                self.assertAlmostEqual(value_a, value_b, places=7)
        self.assertTrue(
            all(
                math.isfinite(value)
                for row in restored["model"]["layers"][0]["W"].to_list()
                for value in row
            )
        )

    def test_adamw_decouples_weight_decay_and_checkpoint_resume(self):
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                set_backend(backend)
                parameter = GradTensor([1.0, -2.0], requires_grad=True)
                parameter.mul([0.5, -0.25]).sum_all().backward()
                parameter.apply_adam(
                    0.1, {}, weight_decay=0.2,
                )
                self.assertAlmostEqual(parameter.to_list()[0], 0.88, places=7)
                self.assertAlmostEqual(parameter.to_list()[1], -1.86, places=7)

        set_backend("python")
        samples = [[0.2, 0.8], [0.9, -0.3], [-0.7, 0.4]]
        targets = [[0.0, 1.0], [1.0, 0.0], [0.2, -0.1]]
        self.nn.members["rand_seed"].fn([193])
        model = self.nn.members["sequential"].fn([[
            self.nn.members["linear_layer"].fn([2, 2]),
        ]])
        state = self.nn.members["adam_state_init"].fn([
            model, "adamw", 0.05,
        ])
        options = DictValue()
        options["adam_state"] = state
        options["weight_decay"] = 0.05
        self.nn.members["train_layers"].fn([
            model, samples, targets, 1, 0.01, 3, "mse", "adamw", False,
            None, options,
        ])
        self.assertEqual(state["kind"], "adamw")
        self.assertEqual(state["step"], 1)
        self.assertEqual(state["weight_decay"], 0.05)

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = str(Path(directory) / "adamw.json")
            self.nn.members["adam_checkpoint_save"].fn([
                model, state, checkpoint,
            ])
            restored = self.nn.members["adam_checkpoint_load"].fn([
                checkpoint,
            ])
        restored_model = restored["model"]
        restored_state = restored["optimizer_state"]
        self.assertEqual(restored_state["kind"], "adamw")
        self.assertEqual(restored_state["weight_decay"], 0.05)

        original_options = DictValue()
        original_options["adam_state"] = state
        restored_options = DictValue()
        restored_options["adam_state"] = restored_state
        self.nn.members["train_layers"].fn([
            model, samples, targets, 1, 0.01, 3, "mse", "adamw", False,
            None, original_options,
        ])
        self.nn.members["train_layers"].fn([
            restored_model, samples, targets, 1, 0.01, 3, "mse", "adamw",
            False, None, restored_options,
        ])
        self.assertEqual(state["step"], 2)
        self.assertEqual(restored_state["step"], 2)
        for layer_name in ("W", "b"):
            original = model["layers"][0][layer_name].to_list()
            reloaded = restored_model["layers"][0][layer_name].to_list()
            for value_a, value_b in zip(
                _flatten_nested(original), _flatten_nested(reloaded)
            ):
                self.assertAlmostEqual(value_a, value_b, places=7)

    def test_layer_norm_gradient_matches_finite_difference(self):
        values = [[0.2, -0.3, 0.7], [1.1, 0.4, -0.2]]
        probe = [[0.3, -0.5, 0.8], [-0.1, 0.6, 0.2]]
        layer = self.nn.members["layer_norm_layer"].fn([3])
        x = GradTensor(values, requires_grad=True)
        output = x.layer_norm(layer["gamma"], layer["beta"], layer["epsilon"])
        output.mul(probe).sum_all().backward()
        numeric = _finite_difference(
            lambda data: GradTensor(data).layer_norm(
                GradTensor([1.0, 1.0, 1.0]),
                GradTensor([0.0, 0.0, 0.0]),
            ).mul(probe).sum_all().item(),
            values,
            [0, 1],
        )
        self.assertAlmostEqual(x.grad[0][1], numeric, places=5)

    def test_multihead_attention_gradient_and_causal_mask(self):
        values = [
            [0.1, 0.2, -0.1, 0.4],
            [0.5, -0.2, 0.3, 0.7],
            [-0.3, 0.6, 0.8, -0.4],
        ]
        probe = [
            [0.2, -0.4, 0.7, 0.1],
            [-0.3, 0.5, 0.2, -0.8],
            [0.4, 0.1, -0.2, 0.6],
        ]
        matrices = [
            [[0.3, -0.2, 0.1, 0.4], [0.2, 0.5, -0.3, 0.1],
             [-0.4, 0.2, 0.6, -0.1], [0.1, -0.5, 0.2, 0.3]],
            [[-0.2, 0.4, 0.1, 0.3], [0.5, -0.1, 0.2, -0.4],
             [0.3, 0.2, -0.5, 0.1], [-0.1, 0.6, 0.4, 0.2]],
            [[0.4, 0.1, -0.3, 0.2], [-0.2, 0.3, 0.5, 0.1],
             [0.1, -0.4, 0.2, 0.6], [0.3, 0.2, -0.1, -0.5]],
            [[0.2, -0.1, 0.3, 0.4], [0.1, 0.5, -0.2, 0.3],
             [-0.4, 0.2, 0.6, -0.1], [0.3, 0.1, -0.5, 0.2]],
        ]

        def make_attention(data, matrix_values=matrices):
            weights = [GradTensor(value) for value in matrix_values]
            biases = [GradTensor([0.0] * 4) for _ in range(4)]
            return GradTensor(data).multihead_attention(
                weights, biases, 2, True
            )

        x = GradTensor(values, requires_grad=True)
        weights = [GradTensor(value, requires_grad=True) for value in matrices]
        biases = [GradTensor([0.0] * 4, requires_grad=True) for _ in range(4)]
        output = x.multihead_attention(weights, biases, 2, True)
        output.mul(probe).sum_all().backward()
        numeric = _finite_difference(
            lambda data: make_attention(data).mul(probe).sum_all().item(),
            values,
            [1, 2],
        )
        self.assertAlmostEqual(x.grad[1][2], numeric, places=5)
        numeric_weight = _finite_difference(
            lambda value: make_attention(
                values, [value] + matrices[1:]
            ).mul(probe).sum_all().item(),
            matrices[0],
            [0, 1],
        )
        self.assertAlmostEqual(weights[0].grad[0][1], numeric_weight, places=5)
        changed_future = [row[:] for row in values]
        changed_future[2] = [9.0, -8.0, 7.0, -6.0]
        causal_output = make_attention(values).data
        changed_output = make_attention(changed_future).data
        self.assertEqual(causal_output[0], changed_output[0])

    def test_cross_attention_and_padding_masks_backpropagate(self):
        query_values = [
            [0.1, 0.2, -0.1, 0.4],
            [0.5, -0.2, 0.3, 0.7],
        ]
        context_values = [
            [0.2, -0.1, 0.3],
            [0.5, 0.6, -0.2],
            [0.7, -0.3, 0.1],
        ]
        key_mask = [False, False, True]
        query_mask = [False, True]
        probe = [
            [0.2, -0.4, 0.7, 0.1],
            [-0.3, 0.5, 0.2, -0.8],
        ]
        results = []
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                set_backend(backend)
                self.nn.members["rand_seed"].fn([211])
                layer = self.nn.members["cross_attention_layer"].fn(
                    [4, 3, 2]
                )
                model = self.nn.members["sequential"].fn([[layer]])
                query = GradTensor(query_values, requires_grad=True)
                context = GradTensor(context_values, requires_grad=True)
                output = self.nn.members["forward_layers"].fn([
                    model, query, False, context, key_mask, query_mask,
                ])
                direct_output = self.nn.members["cross_attention_forward"].fn([
                    layer, query_values, context_values,
                    key_mask, query_mask,
                ])
                self.assertEqual(output.shape(), [2, 4])
                self.assertEqual(direct_output.data, output.data)
                self.assertEqual(output.data[1], [0.0] * 4)
                with self.assertRaises(RuntimeErrorUray):
                    self.nn.members["forward_layers"].fn([
                        model, query_values, False, context_values,
                        [True, True, True], query_mask,
                    ])
                with self.assertRaises(RuntimeErrorUray):
                    self.nn.members["cross_attention_forward"].fn([
                        layer, query_values, context_values,
                        [False, 0, False], query_mask,
                    ])
                output.mul(probe).sum_all().backward()
                self.assertEqual(query.grad[1], [0.0] * 4)
                self.assertEqual(context.grad[2], [0.0] * 3)
                parameters = self.nn.members["parameters"].fn([model])
                self.assertEqual(len(parameters), 8)
                self.assertTrue(all(parameter.grad is not None for parameter in parameters))

                def query_objective(candidate):
                    result = self.nn.members["forward_layers"].fn([
                        model, candidate, False, context_values,
                        key_mask, query_mask,
                    ])
                    return result.mul(probe).sum_all().item()

                numeric_query = _finite_difference(
                    query_objective, query_values, [0, 1]
                )
                self.assertAlmostEqual(query.grad[0][1], numeric_query, places=5)

                def context_objective(candidate):
                    result = self.nn.members["forward_layers"].fn([
                        model, query_values, False, candidate,
                        key_mask, query_mask,
                    ])
                    return result.mul(probe).sum_all().item()

                numeric_context = _finite_difference(
                    context_objective, context_values, [1, 2]
                )
                self.assertAlmostEqual(
                    context.grad[1][2], numeric_context, places=5
                )

                changed_context = [row[:] for row in context_values]
                changed_context[2] = [100.0, -80.0, 70.0]
                changed_output = self.nn.members["forward_layers"].fn([
                    model, query_values, False, changed_context,
                    key_mask, query_mask,
                ])
                self.assertEqual(changed_output.data[0], output.data[0])
                results.append(output.data)
                with tempfile.TemporaryDirectory() as directory:
                    checkpoint = str(Path(directory) / "cross-attention.json")
                    self.nn.members["save_layers"].fn([model, checkpoint])
                    restored = self.nn.members["load_layers"].fn([checkpoint])
                restored_output = self.nn.members["forward_layers"].fn([
                    restored, query_values, False, context_values,
                    key_mask, query_mask,
                ])
                self.assertEqual(restored_output.data, output.data)
                batched_output = self.nn.members["forward_layers"].fn([
                    model,
                    [query_values, query_values],
                    False,
                    [context_values, context_values],
                    [key_mask, [False, True, True]],
                    [query_mask, query_mask],
                ])
                self.assertEqual(batched_output.shape(), [2, 2, 4])
                self.assertEqual(batched_output.data[1][1], [0.0] * 4)
        for expected, actual in zip(
            _flatten_nested(results[0]), _flatten_nested(results[1])
        ):
            self.assertAlmostEqual(expected, actual, places=12)

    def test_cross_attention_multi_input_train_evaluate_predict(self):
        queries = [
            [[0.1 + index * 0.03, 0.2, -0.1, 0.4],
             [0.5, -0.2, 0.3, 0.7]]
            for index in range(4)
        ]
        contexts = [
            [[0.2, -0.1, 0.3], [0.5, 0.6, -0.2], [9.0, 9.0, 9.0]]
            for _ in range(4)
        ]
        targets = [
            [[1.0, 0.0], [0.0, 1.0]]
            for _ in range(4)
        ]
        key_masks = [[False, False, True] for _ in range(4)]
        query_masks = [[False, True] for _ in range(4)]
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                set_backend(backend)
                self.nn.members["rand_seed"].fn([41])
                model = self.nn.members["sequential"].fn([[
                    self.nn.members["transformer_decoder_block"].fn(
                        [4, 3, 2, 8, 0.0, True]
                    ),
                    self.nn.members["linear_layer"].fn([4, 2]),
                ]])
                parameters = self.nn.members["parameters"].fn([model])
                before = [copy.deepcopy(parameter.data) for parameter in parameters]
                history = self.nn.members[
                    "train_cross_attention_layers"
                ].fn([
                    model, queries, contexts, targets, 2, 0.01, 2,
                    "cce", "sgd", False, key_masks, query_masks,
                ])
                self.assertEqual(len(history), 2)
                self.assertTrue(all(math.isfinite(value) for value in history))
                self.assertTrue(
                    any(
                        old != parameter.data
                        for old, parameter in zip(before, parameters)
                    )
                )
                loss, accuracy = self.nn.members[
                    "evaluate_cross_attention_layers"
                ].fn([model, queries, contexts, targets, "cce", key_masks, query_masks])
                self.assertTrue(math.isfinite(loss))
                self.assertGreaterEqual(accuracy, 0.0)
                self.assertLessEqual(accuracy, 1.0)
                predictions = self.nn.members[
                    "predict_cross_attention_layers"
                ].fn([model, queries, contexts, None, key_masks, query_masks])
                self.assertEqual(len(predictions), 4)
                self.assertEqual(predictions[0][1], [0.0, 0.0])
                with self.assertRaises(RuntimeErrorUray):
                    self.nn.members["evaluate_cross_attention_layers"].fn([
                        model, queries, contexts, targets, "cce",
                        [[False, 0, True] for _ in range(4)], query_masks,
                    ])
                with self.assertRaises(RuntimeErrorUray):
                    self.nn.members["train_cross_attention_layers"].fn([
                        model, queries, contexts, targets, 1, 0.01, 2,
                        "cce", "sgd", False, key_masks,
                        [[True, True] for _ in range(4)],
                    ])

    def test_transformer_decoder_block_masks_gradients_and_checkpoint(self):
        queries = [
            [0.1, 0.2, -0.1, 0.4],
            [0.5, -0.2, 0.3, 0.7],
        ]
        contexts = [
            [0.2, -0.1, 0.3],
            [0.5, 0.6, -0.2],
            [0.7, -0.3, 0.1],
        ]
        key_mask = [False, False, True]
        query_mask = [False, True]
        probe = [[0.2, -0.4, 0.7, 0.1], [-0.3, 0.5, 0.2, -0.8]]
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                set_backend(backend)
                self.nn.members["rand_seed"].fn([821])
                model = self.nn.members["sequential"].fn([[
                    self.nn.members["transformer_decoder_block"].fn(
                        [4, 3, 2, 8, 0.0, True]
                    ),
                ]])
                output = self.nn.members["forward_layers"].fn([
                    model, queries, False, contexts, key_mask, query_mask,
                ])
                self.assertEqual(output.shape(), [2, 4])
                self.assertEqual(output.data[1], [0.0] * 4)
                output.mul(probe).sum_all().backward()
                parameters = self.nn.members["parameters"].fn([model])
                self.assertTrue(parameters)
                self.assertTrue(all(parameter.grad is not None for parameter in parameters))

                changed_context = copy.deepcopy(contexts)
                changed_context[2] = [100.0, -80.0, 70.0]
                changed = self.nn.members["forward_layers"].fn([
                    model, queries, False, changed_context,
                    key_mask, query_mask,
                ])
                self.assertEqual(changed.data, output.data)

                with tempfile.TemporaryDirectory() as directory:
                    checkpoint = str(Path(directory) / "decoder-block.json")
                    self.nn.members["save_layers"].fn([model, checkpoint])
                    restored = self.nn.members["load_layers"].fn([checkpoint])
                restored_output = self.nn.members["forward_layers"].fn([
                    restored, queries, False, contexts, key_mask, query_mask,
                ])
                self.assertEqual(restored_output.data, output.data)

        for backend in ("python", "native"):
            set_backend(backend)
            self.nn.members["rand_seed"].fn([219])
            layer = self.nn.members["self_attention_layer"].fn([4, 2])
            model = self.nn.members["sequential"].fn([[layer]])
            padded_batch = [
                [
                    [0.1, 0.2, 0.3, 0.4],
                    [0.5, -0.1, 0.2, 0.7],
                    [9.0, 9.0, 9.0, 9.0],
                ],
                [
                    [-0.2, 0.4, 0.1, 0.6],
                    [8.0, 8.0, 8.0, 8.0],
                    [7.0, 7.0, 7.0, 7.0],
                ],
            ]
            padding_mask = [
                [False, False, True],
                [False, True, True],
            ]
            values = GradTensor(padded_batch, requires_grad=True)
            masked = self.nn.members["forward_layers"].fn(
                [model, values, False, padding_mask]
            )
            direct_masked = self.nn.members["self_attention_forward"].fn(
                [layer, padded_batch, padding_mask]
            )
            self.assertEqual(direct_masked.data, masked.data)
            self.assertEqual(masked.data[0][2], [0.0] * 4)
            self.assertEqual(masked.data[1][1:], [[0.0] * 4, [0.0] * 4])
            changed = copy.deepcopy(padded_batch)
            changed[0][2] = [-50.0, 40.0, -30.0, 20.0]
            changed[1][1] = [90.0, -80.0, 70.0, -60.0]
            changed[1][2] = [-100.0, 80.0, -70.0, 60.0]
            changed_output = self.nn.members["forward_layers"].fn(
                [model, changed, False, padding_mask]
            )
            self.assertEqual(changed_output.data[0][:2], masked.data[0][:2])
            self.assertEqual(changed_output.data[1][0], masked.data[1][0])
            masked.sum_all().backward()
            self.assertEqual(values.grad[0][2], [0.0] * 4)
            self.assertEqual(values.grad[1][1:], [[0.0] * 4, [0.0] * 4])

    def test_attention_numpy_matches_python_and_batched_shape(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("NumPy is optional")
        data = [
            [[0.1, 0.2, 0.3, 0.4], [0.5, -0.1, 0.2, 0.7]],
            [[-0.2, 0.4, 0.1, 0.6], [0.3, 0.8, -0.5, 0.2]],
        ]
        matrix = [[0.2, -0.1, 0.3, 0.4], [0.1, 0.5, -0.2, 0.3],
                  [-0.4, 0.2, 0.6, -0.1], [0.3, 0.1, -0.5, 0.2]]
        results = []
        for backend in ("python", "numpy"):
            set_backend(backend)
            x = GradTensor(data, requires_grad=True)
            weights = [
                GradTensor(matrix, requires_grad=True) for _ in range(4)
            ]
            biases = [
                GradTensor([0.0] * 4, requires_grad=True) for _ in range(4)
            ]
            output = x.multihead_attention(weights, biases, 2, True)
            output.pow(2).mean().backward()
            results.append([
                output.data, x.grad,
                [weight.grad for weight in weights],
                [bias.grad for bias in biases],
            ])
        for left, right in zip(
            _flatten_nested(results[0]), _flatten_nested(results[1])
        ):
            self.assertAlmostEqual(left, right, places=10)

    def test_native_attention_matches_python_forward_and_backward(self):
        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))
        self.assertIsNone(get_numpy())
        data = [
            [[0.1, 0.2, 0.3, 0.4], [0.5, -0.1, 0.2, 0.7],
             [-0.2, 0.4, 0.1, 0.6]],
            [[0.3, 0.8, -0.5, 0.2], [0.7, -0.3, 0.2, 0.1],
             [0.1, 0.2, 0.6, -0.4]],
        ]
        matrix = [
            [0.2, -0.1, 0.3, 0.4],
            [0.1, 0.5, -0.2, 0.3],
            [-0.4, 0.2, 0.6, -0.1],
            [0.3, 0.1, -0.5, 0.2],
        ]
        biases = [[index * 0.01 for index in range(4)] for _ in range(4)]
        cases = [
            (data, False, [
                [[(batch + row + column) / 9 for column in range(4)]
                 for row in range(3)]
                for batch in range(2)
            ]),
            (data, True, [
                [[(batch + row + column) / 9 for column in range(4)]
                 for row in range(3)]
                for batch in range(2)
            ]),
            (data[0], True, [
                [(row + column) / 7 for column in range(4)]
                for row in range(3)
            ]),
        ]
        for values, causal, probe in cases:
            results = []
            for backend, specialized in (
                ("python", False),
                ("native", False),
                ("native", True),
            ):
                set_backend(backend)
                if backend == "native":
                    get_native().use_specialized_attention_head_gemm = (
                        specialized
                    )
                x = GradTensor(values, requires_grad=True)
                weights = [
                    GradTensor(matrix, requires_grad=True) for _ in range(4)
                ]
                layer_biases = [
                    GradTensor(value, requires_grad=True) for value in biases
                ]
                output = x.multihead_attention(
                    weights, layer_biases, heads=2, causal=causal
                )
                output.mul(probe).sum_all().backward()
                if backend == "native":
                    self.assertIsInstance(x._grad, NativeTensorBuffer)
                    self.assertTrue(
                        all(
                            isinstance(parameter._grad, NativeTensorBuffer)
                            for parameter in (*weights, *layer_biases)
                        )
                    )
                results.append((
                    output.data,
                    x.grad,
                    [weight.grad for weight in weights],
                    [bias.grad for bias in layer_biases],
                ))
            for result in results[1:]:
                for expected, actual in zip(results[0], result):
                    for left, right in zip(
                        _flatten_nested(expected), _flatten_nested(actual)
                    ):
                        self.assertAlmostEqual(left, right, places=10)
        get_native().use_specialized_attention_head_gemm = False

    def test_causal_attention_triangular_backward_matches_python(self):
        data = [
            [
                [
                    float((batch * 17 + row * 7 + feature * 3) % 19 - 9) / 20
                    for feature in range(16)
                ]
                for row in range(16)
            ]
            for batch in range(2)
        ]
        weights_data = [
            [
                [
                    float((projection * 11 + row * 5 - column * 2) % 17 - 8)
                    / 30
                    for column in range(16)
                ]
                for row in range(16)
            ]
            for projection in range(4)
        ]
        bias_data = [
            [float((projection + feature) % 7 - 3) / 40 for feature in range(16)]
            for projection in range(4)
        ]
        probe = [
            [
                [
                    float((batch + row * 2 + feature * 3) % 13 - 6) / 10
                    for feature in range(16)
                ]
                for row in range(16)
            ]
            for batch in range(2)
        ]
        results = []
        for backend, specialized in (("python", False), ("native", True)):
            try:
                set_backend(backend)
            except RuntimeErrorUray as error:
                self.skipTest(str(error))
            if backend == "native":
                get_native().use_specialized_attention_head_gemm = specialized
            x = GradTensor(data, requires_grad=True)
            weights = [
                GradTensor(value, requires_grad=True) for value in weights_data
            ]
            biases = [
                GradTensor(value, requires_grad=True) for value in bias_data
            ]
            output = x.multihead_attention(weights, biases, heads=2, causal=True)
            output.mul(probe).sum_all().backward()
            results.append((
                output.data,
                x.grad,
                [weight.grad for weight in weights],
                [bias.grad for bias in biases],
            ))
        for expected, actual in zip(results[0], results[1]):
            for left, right in zip(
                _flatten_nested(expected), _flatten_nested(actual)
            ):
                self.assertAlmostEqual(left, right, places=9)
        get_native().use_specialized_attention_head_gemm = False

    def test_specialized_attention_microkernel_handles_tail_rows(self):
        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))
        data = [
            [
                [
                    0.01 * ((batch + 1) * (row + 2) - feature)
                    for feature in range(16)
                ]
                for row in range(10)
            ]
            for batch in range(2)
        ]
        matrix = [
            [
                0.02 * (((row * 3 + column) % 7) - 3)
                for column in range(16)
            ]
            for row in range(16)
        ]
        biases = [
            [0.01 * (projection + 1) * (feature - 5) for feature in range(16)]
            for projection in range(4)
        ]
        probe = [
            [
                [((batch + row + feature) % 9) / 9 for feature in range(16)]
                for row in range(10)
            ]
            for batch in range(2)
        ]
        for causal in (False, True):
            results = []
            for backend, specialized in (
                ("python", False),
                ("native", False),
                ("native", True),
            ):
                set_backend(backend)
                if backend == "native":
                    get_native().use_specialized_attention_head_gemm = (
                        specialized
                    )
                x = GradTensor(data, requires_grad=True)
                weights = [
                    GradTensor(matrix, requires_grad=True) for _ in range(4)
                ]
                layer_biases = [
                    GradTensor(value, requires_grad=True) for value in biases
                ]
                output = x.multihead_attention(
                    weights, layer_biases, heads=1, causal=causal
                )
                output.mul(probe).sum_all().backward()
                results.append((
                    output.data,
                    x.grad,
                    [weight.grad for weight in weights],
                    [bias.grad for bias in layer_biases],
                ))
            for actual in results[1:]:
                for expected_group, actual_group in zip(results[0], actual):
                    for expected, value in zip(
                        _flatten_nested(expected_group),
                        _flatten_nested(actual_group),
                    ):
                        self.assertAlmostEqual(expected, value, places=10)
        get_native().use_specialized_attention_head_gemm = False

    def test_transformer_block_trains_and_roundtrips(self):
        self.nn.members["rand_seed"].fn([41])
        block = self.nn.members["transformer_block"].fn([4, 2, 8, 0.1, True])
        model = self.nn.members["sequential"].fn([[
            block,
            self.nn.members["linear_layer"].fn([4, 3]),
        ]])
        x = [
            [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]],
            [[0.0, 1.0, 1.0, 0.0], [1.0, 0.0, 1.0, 0.0]],
            [[0.5, 0.5, 0.0, 1.0], [0.0, 0.5, 0.5, 1.0]],
            [[1.0, 0.0, 0.5, 0.5], [0.5, 1.0, 0.0, 0.5]],
        ]
        y = [
            [[0.2, 0.4, 0.1], [0.3, 0.1, 0.5]],
            [[0.1, 0.6, 0.2], [0.7, 0.1, 0.2]],
            [[0.3, 0.2, 0.1], [0.2, 0.3, 0.4]],
            [[0.5, 0.2, 0.1], [0.1, 0.5, 0.2]],
        ]
        history = self.nn.members["train_layers"].fn([
            model, x, y, 2, 0.01, 2, "mse", "adam", False,
        ])
        self.assertEqual(len(history), 2)
        self.assertTrue(all(math.isfinite(value) for value in history))
        params = self.nn.members["parameters"].fn([model])
        self.assertEqual(len(params), 18)
        self.assertTrue(all(param.grad is None for param in params))
        input_batch = GradTensor(x[:2])
        output_before = self.nn.members["forward_layers"].fn(
            [model, input_batch]
        ).data
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "transformer.json")
            self.nn.members["save_layers"].fn([model, path])
            loaded = self.nn.members["load_layers"].fn([path])
        output_after = self.nn.members["forward_layers"].fn(
            [loaded, input_batch]
        ).data
        self.assertEqual(output_after, output_before)

    def test_causal_attention_and_transformer_block_kv_cache_match_full_forward(self):
        sequence = [
            [0.1, 0.2, -0.1, 0.4],
            [0.5, -0.2, 0.3, 0.7],
            [-0.3, 0.6, 0.8, -0.4],
        ]
        batch = [
            sequence,
            [[-value for value in row] for row in sequence],
        ]
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                set_backend(backend)
                self.nn.members["rand_seed"].fn([617])
                attention = self.nn.members["self_attention_layer"].fn(
                    [4, 2, True]
                )
                full_attention = self.nn.members[
                    "self_attention_forward"
                ].fn([attention, sequence])
                cache = None
                streamed = []
                for token in sequence:
                    result = self.nn.members["self_attention_step"].fn(
                        [attention, token, cache]
                        if cache is not None else [attention, token]
                    )
                    cache = result["cache"]
                    streamed.append(result["output"].to_list())
                for expected, actual in zip(full_attention.data, streamed):
                    for left, right in zip(expected, actual):
                        self.assertAlmostEqual(left, right, places=12)
                self.assertEqual(len(cache["keys"][0]), len(sequence))

                full_batch = self.nn.members["self_attention_forward"].fn(
                    [attention, batch]
                )
                batch_cache = None
                batch_streamed = [[] for _ in batch]
                for time_index in range(len(sequence)):
                    token_batch = [
                        sample[time_index] for sample in batch
                    ]
                    result = self.nn.members["self_attention_step"].fn(
                        [attention, token_batch, batch_cache]
                        if batch_cache is not None
                        else [attention, token_batch]
                    )
                    batch_cache = result["cache"]
                    for batch_index, row in enumerate(result["output"].to_list()):
                        batch_streamed[batch_index].append(row)
                for sample_expected, sample_actual in zip(
                    full_batch.data, batch_streamed
                ):
                    for expected, actual in zip(sample_expected, sample_actual):
                        for left, right in zip(expected, actual):
                            self.assertAlmostEqual(left, right, places=12)

                block = self.nn.members["transformer_block"].fn(
                    [4, 2, 8, 0.0, True]
                )
                block_model = self.nn.members["sequential"].fn([[block]])
                full_block = self.nn.members["forward_layers"].fn(
                    [block_model, sequence]
                )
                block_cache = None
                block_streamed = []
                for token in sequence:
                    result = self.nn.members["transformer_block_step"].fn(
                        [block, token, block_cache]
                        if block_cache is not None
                        else [block, token]
                    )
                    block_cache = result["cache"]
                    block_streamed.append(result["output"].to_list())
                for expected, actual in zip(full_block.data, block_streamed):
                    for left, right in zip(expected, actual):
                        self.assertAlmostEqual(left, right, places=10)

                noncausal = self.nn.members["self_attention_layer"].fn(
                    [4, 2, False]
                )
                with self.assertRaises(RuntimeErrorUray):
                    self.nn.members["self_attention_step"].fn(
                        [noncausal, sequence[0]]
                    )

                rotary_attention = self.nn.members[
                    "self_attention_layer"
                ].fn([4, 2, True, True])
                full_rotary = self.nn.members[
                    "self_attention_forward"
                ].fn([rotary_attention, sequence])
                masked_rotary = self.nn.members[
                    "self_attention_forward"
                ].fn([rotary_attention, sequence, [False, False, True]])
                self.assertEqual(masked_rotary.data[-1], [0.0] * 4)
                rotary_cache = None
                rotary_streamed = []
                for token in sequence:
                    result = self.nn.members["self_attention_step"].fn(
                        [rotary_attention, token, rotary_cache]
                        if rotary_cache is not None
                        else [rotary_attention, token]
                    )
                    rotary_cache = result["cache"]
                    rotary_streamed.append(result["output"].to_list())
                for expected, actual in zip(
                    full_rotary.data, rotary_streamed
                ):
                    for left, right in zip(expected, actual):
                        self.assertAlmostEqual(left, right, places=11)

                full_rotary_batch = self.nn.members[
                    "self_attention_forward"
                ].fn([rotary_attention, batch])
                rotary_batch_cache = None
                rotary_batch_streamed = [[] for _ in batch]
                for time_index in range(len(sequence)):
                    token_batch = [
                        sample[time_index] for sample in batch
                    ]
                    result = self.nn.members["self_attention_step"].fn(
                        [
                            rotary_attention,
                            token_batch,
                            rotary_batch_cache,
                        ]
                        if rotary_batch_cache is not None
                        else [rotary_attention, token_batch]
                    )
                    rotary_batch_cache = result["cache"]
                    for batch_index, row in enumerate(
                        result["output"].to_list()
                    ):
                        rotary_batch_streamed[batch_index].append(row)
                for sample_expected, sample_actual in zip(
                    full_rotary_batch.data, rotary_batch_streamed
                ):
                    for expected, actual in zip(
                        sample_expected, sample_actual
                    ):
                        for left, right in zip(expected, actual):
                            self.assertAlmostEqual(left, right, places=11)

                rotary_block = self.nn.members["transformer_block"].fn(
                    [4, 2, 8, 0.0, True, True]
                )
                full_rotary_block = self.nn.members[
                    "forward_layers"
                ].fn([self.nn.members["sequential"].fn([[rotary_block]]), sequence])
                rotary_block_cache = None
                rotary_block_streamed = []
                for token in sequence:
                    result = self.nn.members[
                        "transformer_block_step"
                    ].fn(
                        [rotary_block, token, rotary_block_cache]
                        if rotary_block_cache is not None
                        else [rotary_block, token]
                    )
                    rotary_block_cache = result["cache"]
                    rotary_block_streamed.append(
                        result["output"].to_list()
                    )
                for expected, actual in zip(
                    full_rotary_block.data, rotary_block_streamed
                ):
                    for left, right in zip(expected, actual):
                        self.assertAlmostEqual(left, right, places=10)

    def test_variable_length_batched_attention_cache_matches_masked_forward(self):
        batch = [
            [
                [0.1, 0.2, -0.1, 0.4],
                [0.5, -0.2, 0.3, 0.7],
                [-0.3, 0.6, 0.8, -0.4],
            ],
            [
                [-0.3, 0.2, 0.6, 0.4],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ],
        ]
        mask = [[False, False, False], [False, True, True]]
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                set_backend(backend)
                self.nn.members["rand_seed"].fn([728])
                layer = self.nn.members["self_attention_layer"].fn(
                    [4, 2, True, True]
                )
                full = self.nn.members["self_attention_forward"].fn(
                    [layer, batch, mask]
                )
                cache = None
                streamed = [[], []]
                active_steps = (
                    [True, True],
                    [True, False],
                    [True, False],
                )
                for time_index, active in enumerate(active_steps):
                    tokens = [
                        batch[batch_index][time_index]
                        for batch_index in range(2)
                    ]
                    result = self.nn.members["self_attention_step"].fn(
                        [layer, tokens, active]
                        if cache is None
                        else [layer, tokens, cache, active]
                    )
                    cache = result["cache"]
                    rows = result["output"].to_list()
                    for batch_index in range(2):
                        if active[batch_index]:
                            streamed[batch_index].append(rows[batch_index])
                        else:
                            self.assertEqual(rows[batch_index], [0.0] * 4)
                self.assertEqual(cache["lengths"], [3, 1])
                self.assertEqual(len(cache["keys"][0]), 3)
                self.assertEqual(len(cache["keys"][1]), 1)
                for batch_index, valid_length in enumerate((3, 1)):
                    for expected, actual in zip(
                        full.data[batch_index][:valid_length],
                        streamed[batch_index],
                    ):
                        for left, right in zip(expected, actual):
                            self.assertAlmostEqual(left, right, places=11)

    def test_stacked_transformer_decoder_step_tracks_position_and_per_block_cache(self):
        token_batches = [
            [1, 3, 4, 0],
            [2, 0, 5, 6],
        ]
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                set_backend(backend)
                self.nn.members["rand_seed"].fn([719])
                model = self.nn.members["sequential"].fn([[
                    self.nn.members["embedding_layer"].fn([8, 4]),
                    self.nn.members["positional_encoding_layer"].fn([8, 4]),
                    self.nn.members["transformer_block"].fn(
                        [4, 2, 8, 0.0, True]
                    ),
                    self.nn.members["transformer_block"].fn(
                        [4, 2, 8, 0.0, True]
                    ),
                    self.nn.members["linear_layer"].fn([4, 5]),
                ]])
                full = self.nn.members["forward_layers"].fn(
                    [model, token_batches]
                )
                cache = None
                streamed = [[], []]
                first_cache = None
                for time_index in range(len(token_batches[0])):
                    token_batch = [
                        sample[time_index] for sample in token_batches
                    ]
                    result = self.nn.members["transformer_decoder_step"].fn(
                        [model, token_batch, cache]
                        if cache is not None else [model, token_batch]
                    )
                    cache = result["cache"]
                    if first_cache is None:
                        first_cache = cache
                    for batch_index, row in enumerate(
                        result["output"].to_list()
                    ):
                        streamed[batch_index].append(row)
                self.assertEqual(cache["position"], 4)
                self.assertEqual(len(cache["attention_caches"]), 2)
                self.assertEqual(
                    [item["length"] for item in cache["attention_caches"]],
                    [4, 4],
                )
                self.assertEqual(first_cache["position"], 1)
                self.assertEqual(
                    [item["length"] for item in first_cache["attention_caches"]],
                    [1, 1],
                )
                for batch_index in range(2):
                    for time_index in range(4):
                        for expected, actual in zip(
                            full.data[batch_index][time_index],
                            streamed[batch_index][time_index],
                        ):
                            self.assertAlmostEqual(expected, actual, places=12)

    def test_transformer_decoder_step_tracks_per_example_lengths(self):
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                set_backend(backend)
                self.nn.members["rand_seed"].fn([729])
                model = self.nn.members["sequential"].fn([[
                    self.nn.members["embedding_layer"].fn([10, 4]),
                    self.nn.members["positional_encoding_layer"].fn([6, 4]),
                    self.nn.members["transformer_block"].fn(
                        [4, 2, 8, 0.0, True, True]
                    ),
                    self.nn.members["linear_layer"].fn([4, 5]),
                ]])
                batch_tokens = [[1, 4], [2, 0], [3, 5]]
                active_steps = [
                    [True, True],
                    [True, False],
                    [True, True],
                ]
                cache = None
                batch_outputs = [[], []]
                for tokens, active in zip(batch_tokens, active_steps):
                    result = self.nn.members[
                        "transformer_decoder_step"
                    ].fn(
                        [model, tokens, active]
                        if cache is None
                        else [model, tokens, cache, active]
                    )
                    cache = result["cache"]
                    rows = result["output"].to_list()
                    for batch_index in range(2):
                        if active[batch_index]:
                            batch_outputs[batch_index].append(
                                rows[batch_index]
                            )
                self.assertEqual(cache["positions"], [3, 2])
                self.assertEqual(
                    [
                        attention_cache["lengths"]
                        for attention_cache in cache["attention_caches"]
                    ],
                    [[3, 2]],
                )
                for batch_index, tokens in enumerate(([1, 2, 3], [4, 5])):
                    individual_cache = None
                    individual_outputs = []
                    for token in tokens:
                        result = self.nn.members[
                            "transformer_decoder_step"
                        ].fn(
                            [model, token, individual_cache]
                            if individual_cache is not None
                            else [model, token]
                        )
                        individual_cache = result["cache"]
                        individual_outputs.append(
                            result["output"].to_list()
                        )
                    for batch_row, individual_row in zip(
                        batch_outputs[batch_index], individual_outputs
                    ):
                        for left, right in zip(batch_row, individual_row):
                            self.assertAlmostEqual(left, right, places=11)

    def test_greedy_token_generation_stops_per_example_at_eos(self):
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                set_backend(backend)
                self.nn.members["rand_seed"].fn([730])
                output_layer = self.nn.members["linear_layer"].fn([4, 6])
                output_layer["W"]._data = [
                    [0.0] * 4 for _ in range(6)
                ]
                output_layer["b"]._data = [
                    10.0, 0.0, 0.0, 0.0, 0.0, 0.0
                ]
                model = self.nn.members["sequential"].fn([[
                    self.nn.members["embedding_layer"].fn([8, 4]),
                    self.nn.members["positional_encoding_layer"].fn([8, 4]),
                    self.nn.members["transformer_block"].fn(
                        [4, 2, 8, 0.0, True, True]
                    ),
                    output_layer,
                ]])
                result = self.nn.members["generate_tokens"].fn([
                    model, [[1, 2, 3], [4]], 5, 0,
                ])
                self.assertEqual(result["tokens"], [[0], [0]])
                self.assertEqual(result["finished"], [True, True])
                self.assertEqual(result["cache"]["positions"], [4, 2])
                self.assertEqual(
                    [
                        cache["lengths"]
                        for cache in result["cache"]["attention_caches"]
                    ],
                    [[4, 2]],
                )
                self.nn.members["rand_seed"].fn([701])
                staggered_model = self.nn.members["sequential"].fn([[
                    self.nn.members["embedding_layer"].fn([10, 4]),
                    self.nn.members["positional_encoding_layer"].fn([8, 4]),
                    self.nn.members["transformer_block"].fn(
                        [4, 2, 8, 0.0, True, True]
                    ),
                    self.nn.members["linear_layer"].fn([4, 6]),
                ]])
                staggered = self.nn.members["generate_tokens"].fn([
                    staggered_model, [[1, 2], [4]], 5, 5,
                ])
                self.assertEqual(
                    staggered["tokens"],
                    [[2, 5], [2, 2, 3, 5]],
                )
                self.assertEqual(staggered["finished"], [True, True])
                self.assertEqual(
                    staggered["cache"]["positions"], [4, 5]
                )

    def test_greedy_generation_handles_zero_budget_and_rejects_bad_ids(self):
        self.nn.members["rand_seed"].fn([731])
        model = self.nn.members["sequential"].fn([[
            self.nn.members["embedding_layer"].fn([8, 4]),
            self.nn.members["positional_encoding_layer"].fn([8, 4]),
            self.nn.members["transformer_block"].fn(
                [4, 2, 8, 0.0, True, True]
            ),
            self.nn.members["linear_layer"].fn([4, 6]),
        ]])
        result = self.nn.members["generate_tokens"].fn([
            model, [[1, 2], [3]], 0,
        ])
        self.assertEqual(result["tokens"], [[], []])
        self.assertEqual(result["finished"], [False, False])
        self.assertEqual(result["cache"]["positions"], [2, 1])
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["generate_tokens"].fn([
                model, [[1], [2]], 1, 6,
            ])
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["generate_tokens"].fn([model, [[1]], -1])

    def test_token_sampling_supports_top_k_top_p_and_seeded_runs(self):
        self.nn.members["rand_seed"].fn([732])
        output_layer = self.nn.members["linear_layer"].fn([4, 6])
        output_layer["W"]._data = [[0.0] * 4 for _ in range(6)]
        output_layer["b"]._data = [
            0.0, 1.0, 2.0, 3.0, 4.0, 5.0
        ]
        model = self.nn.members["sequential"].fn([[
            self.nn.members["embedding_layer"].fn([8, 4]),
            self.nn.members["positional_encoding_layer"].fn([8, 4]),
            self.nn.members["transformer_block"].fn(
                [4, 2, 8, 0.0, True, True]
            ),
            output_layer,
        ]])

        def generate(seed, top_k, top_p):
            self.nn.members["rand_seed"].fn([seed])
            return self.nn.members["generate_tokens"].fn([
                model, [[1, 2]], 6, None, 1.0, top_k, top_p,
            ])

        first = generate(733, 2, 1.0)
        second = generate(733, 2, 1.0)
        self.assertEqual(first["tokens"], second["tokens"])
        self.assertEqual(len(first["tokens"][0]), 6)
        self.assertTrue(
            all(token in (4, 5) for token in first["tokens"][0])
        )
        top_k_one = self.nn.members["generate_tokens"].fn([
            model, [[1]], 3, None, 0.8, 1, 1.0,
        ])
        self.assertEqual(top_k_one["tokens"], [[5, 5, 5]])
        top_p_narrow = self.nn.members["generate_tokens"].fn([
            model, [[1]], 3, None, 1.0, 0, 0.5,
        ])
        self.assertEqual(top_p_narrow["tokens"], [[5, 5, 5]])
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["generate_tokens"].fn([
                model, [[1]], 1, None, 1.0, -1, 1.0,
            ])
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["generate_tokens"].fn([
                model, [[1]], 1, None, 1.0, 0, 0.0,
            ])

    def test_beam_generation_branches_cached_state_and_stops_on_eos(self):
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                set_backend(backend)
                self.nn.members["rand_seed"].fn([735])
                output_layer = self.nn.members["linear_layer"].fn([4, 6])
                output_layer["W"]._data = [[0.0] * 4 for _ in range(6)]
                output_layer["b"]._data = [
                    0.0, 1.0, 2.0, 3.0, 4.0, 5.0
                ]
                model = self.nn.members["sequential"].fn([[
                    self.nn.members["embedding_layer"].fn([8, 4]),
                    self.nn.members["positional_encoding_layer"].fn([8, 4]),
                    self.nn.members["transformer_block"].fn(
                        [4, 2, 8, 0.0, True, True]
                    ),
                    output_layer,
                ]])
                result = self.nn.members["generate_beam_tokens"].fn([
                    model, [1, 2], 3, 3,
                ])
                self.assertEqual(result["tokens"], [5, 5, 5])
                self.assertEqual(result["sequence"], [1, 2, 5, 5, 5])
                self.assertEqual(result["finished"], False)
                self.assertEqual(len(result["beams"]), 3)
                self.assertEqual(result["cache"]["position"], 5)
                self.assertEqual(
                    result["cache"]["attention_caches"][0]["lengths"],
                    [5],
                )
                stopped = self.nn.members["generate_beam_tokens"].fn([
                    model, [1, 2], 5, 2, 5,
                ])
                self.assertEqual(stopped["tokens"], [5])
                self.assertEqual(stopped["finished"], True)
                self.assertEqual(stopped["cache"]["position"], 3)
                with self.assertRaises(RuntimeErrorUray):
                    self.nn.members["generate_beam_tokens"].fn([
                        model, [1], 2, 0,
                    ])
                with self.assertRaises(RuntimeErrorUray):
                    self.nn.members["generate_beam_tokens"].fn([
                        model, [1], 2, 2, 6,
                    ])

    def test_byte_bpe_round_trips_unicode_and_serializes_merges(self):
        tokenizer = self.nn.members["bpe_train"].fn([
            ["ababab", "abab", "héllo world", "héllo again"],
            280,
            1,
            ["<bos>", "<eos>"],
        ])
        self.assertGreaterEqual(tokenizer["vocab_size"], 256)
        text = "<bos>héllo world — привет<eos>"
        encoded = self.nn.members["bpe_encode"].fn([tokenizer, text])
        self.assertTrue(all(0 <= token < tokenizer["vocab_size"] for token in encoded))
        special_offset = 256 + len(tokenizer["merges"])
        self.assertEqual(encoded[0], special_offset)
        self.assertEqual(encoded[-1], special_offset + 1)
        self.assertEqual(
            self.nn.members["bpe_decode"].fn([tokenizer, encoded]),
            text,
        )
        self.assertEqual(
            self.nn.members["bpe_decode"].fn([
                tokenizer,
                self.nn.members["bpe_encode"].fn([tokenizer, ""]),
            ]),
            "",
        )
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "tokenizer.json")
            self.nn.members["bpe_save"].fn([tokenizer, path])
            restored = self.nn.members["bpe_load"].fn([path])
        self.assertEqual(restored["merges"], tokenizer["merges"])
        self.assertEqual(
            self.nn.members["bpe_encode"].fn([restored, text]), encoded
        )
        self.assertEqual(restored["special_tokens"], ["<bos>", "<eos>"])
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["bpe_decode"].fn([tokenizer, [255]])

    def test_byte_bpe_training_is_deterministic_and_validates_merges(self):
        corpus = ["abababab", "abab", "baab", "héllo"]
        first = self.nn.members["bpe_train"].fn([corpus, 270, 1])
        second = self.nn.members["bpe_train"].fn([corpus, 270, 1])
        self.assertEqual(first["merges"], second["merges"])
        text = "abab — héllo"
        self.assertEqual(
            self.nn.members["bpe_encode"].fn([first, text]),
            self.nn.members["bpe_encode"].fn([second, text]),
        )
        first["merges"][0] = [first["vocab_size"], 0]
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["bpe_encode"].fn([first, text])

    def test_causal_lm_dataset_splits_before_windowing_and_evaluates_tokens(self):
        dataset = self.nn.members["causal_lm_dataset"].fn([
            list(range(12)), 4, 0.25, 4,
        ])
        self.assertEqual(dataset["split_index"], 9)
        self.assertEqual(dataset["train"], [
            [0, 1, 2, 3, 4],
            [4, 5, 6, 7, 8],
        ])
        self.assertEqual(dataset["validation"], [[9, 10, 11]])
        train_batch = self.nn.members["causal_lm_batch"].fn([
            dataset["train"], 12,
        ])
        validation_batch = self.nn.members["causal_lm_batch"].fn([
            dataset["validation"], 12,
        ])
        self.nn.members["rand_seed"].fn([275])
        model = self.nn.members["sequential"].fn([[
            self.nn.members["embedding_layer"].fn([12, 4]),
            self.nn.members["positional_encoding_layer"].fn([4, 4]),
            self.nn.members["transformer_block"].fn([
                4, 2, 8, 0.0, True, True,
            ]),
            self.nn.members["linear_layer"].fn([4, 12]),
        ]])
        metrics = self.nn.members["evaluate_layers"].fn([
            model,
            validation_batch["input_ids"],
            validation_batch["target_ids"],
            "token_cce",
            None,
            validation_batch["sequence_lengths"],
        ])
        self.assertEqual(len(metrics), 2)
        self.assertTrue(math.isfinite(metrics[0]))
        self.assertGreaterEqual(metrics[1], 0.0)
        self.assertLessEqual(metrics[1], 1.0)
        with self.assertRaises(RuntimeErrorUray):
            self.nn.members["causal_lm_dataset"].fn([
                [1, 2, 3], 4, 0.2,
            ])

    def test_load_text_reads_utf8_without_changing_contents(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.txt"
            path.write_text("Привет, GPT!\nsecond line\n", encoding="utf-8")
            self.assertEqual(
                self.nn.members["load_text"].fn([str(path)]),
                "Привет, GPT!\nsecond line\n",
            )

    def test_streaming_causal_lm_dataset_trains_and_evaluates_in_chunks(self):
        set_backend("python")
        corpus_lines = [
            "alpha one\n",
            "beta two\n",
            "gamma three\n",
            "delta four\n",
            "epsilon five\n",
            "zeta six\n",
            "eta seven\n",
            "theta eight\n",
        ]
        corpus = "".join(corpus_lines)
        tokenizer = self.nn.members["bpe_train"].fn([
            [corpus], 280, 1, ["<bos>", "<eos>"],
        ])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.txt"
            path.write_text(corpus, encoding="utf-8")
            train_data = self.nn.members["streaming_causal_lm_dataset"].fn([
                str(path), tokenizer, 32, 0.25, "train", 32,
            ])
            validation_data = self.nn.members[
                "streaming_causal_lm_dataset"
            ].fn([
                str(path), tokenizer, 32, 0.25, "validation", 32,
            ])
            self.assertEqual(train_data.line_count, 8)
            self.assertEqual(train_data.split_index, 6)
            self.assertFalse(hasattr(train_data, "windows"))
            train_windows = list(train_data)
            validation_windows = list(validation_data)
            self.assertTrue(train_windows)
            self.assertTrue(validation_windows)
            self.assertTrue(
                all(2 <= len(window) <= 33 for window in train_windows)
            )
            decoded_train = self.nn.members["bpe_decode"].fn([
                tokenizer,
                [token for window in train_windows for token in window],
            ])
            decoded_validation = self.nn.members["bpe_decode"].fn([
                tokenizer,
                [token for window in validation_windows for token in window],
            ])
            self.assertNotIn("theta eight", decoded_train)
            self.assertIn("theta eight", decoded_validation)

            self.nn.members["rand_seed"].fn([993])
            model = self.nn.members["sequential"].fn([[
                self.nn.members["embedding_layer"].fn([
                    tokenizer["vocab_size"], 4,
                ]),
                self.nn.members["positional_encoding_layer"].fn([32, 4]),
                self.nn.members["transformer_block"].fn([
                    4, 2, 8, 0.0, True, True,
                ]),
                self.nn.members["linear_layer"].fn([
                    4, tokenizer["vocab_size"],
                ]),
            ]])
            optimizer_state = self.nn.members["adam_state_init"].fn([
                model, "adamw", 0.01,
            ])
            options = DictValue()
            options["adam_state"] = optimizer_state
            options["weight_decay"] = 0.01
            options["accumulation_steps"] = 2
            options["gradient_checkpointing"] = True
            history = self.nn.members[
                "train_streaming_causal_lm"
            ].fn([
                model, train_data, 1, 0.003, 2, "adamw", False, options,
            ])
            self.assertEqual(len(history), 1)
            self.assertTrue(math.isfinite(history[0]))
            self.assertGreater(optimizer_state["step"], 0)
            metrics = self.nn.members[
                "evaluate_streaming_causal_lm"
            ].fn([model, validation_data, 2])
            self.assertTrue(math.isfinite(metrics[0]))
            self.assertGreaterEqual(metrics[1], 0.0)
            self.assertLessEqual(metrics[1], 1.0)

    def test_gradient_checkpointing_matches_standard_training(self):
        def train(checkpointing, backend):
            set_backend(backend)
            self.nn.members["rand_seed"].fn([991])
            model = self.nn.members["sequential"].fn([[
                self.nn.members["linear_layer"].fn([2, 3]),
                self.nn.members["activation_layer"].fn(["tanh"]),
                self.nn.members["linear_layer"].fn([3, 1]),
            ]])
            options = DictValue()
            options["gradient_checkpointing"] = checkpointing
            self.nn.members["train_layers"].fn([
                model,
                [[0.2, 0.8], [-0.1, 0.4], [0.7, -0.3]],
                [[0.5], [-0.2], [0.9]],
                1,
                0.01,
                3,
                "mse",
                "adam",
                False,
                None,
                options,
            ])
            return [
                copy.deepcopy(parameter.data)
                for parameter in self.nn.members["parameters"].fn([model])
            ]

        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                standard = train(False, backend)
                checkpointed = train(True, backend)
                for expected, actual in zip(standard, checkpointed):
                    expected_values = _flatten_nested(expected)
                    actual_values = _flatten_nested(actual)
                    self.assertEqual(len(expected_values), len(actual_values))
                    for expected_value, actual_value in zip(
                        expected_values, actual_values
                    ):
                        self.assertAlmostEqual(
                            expected_value, actual_value, places=12
                        )

    def test_transformer_gradient_checkpointing_matches_standard_training(self):
        def train(checkpointing):
            set_backend("python")
            self.nn.members["rand_seed"].fn([992])
            model = self.nn.members["sequential"].fn([[
                self.nn.members["transformer_block"].fn([
                    4, 2, 8, 0.0, True, True,
                ]),
                self.nn.members["linear_layer"].fn([4, 4]),
            ]])
            options = DictValue()
            options["gradient_checkpointing"] = checkpointing
            self.nn.members["train_layers"].fn([
                model,
                [
                    [[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]],
                    [[-0.2, 0.1, 0.6, 0.3], [0.3, 0.2, -0.1, 0.4]],
                    [[0.5, -0.3, 0.2, 0.1], [0.2, 0.1, 0.0, -0.2]],
                ],
                [
                    [[0.0, 0.1, 0.2, 0.3], [0.3, 0.2, 0.1, 0.0]],
                    [[0.1, -0.2, 0.3, 0.4], [0.2, 0.1, -0.1, 0.3]],
                    [[0.2, 0.1, 0.0, -0.1], [0.0, 0.0, 0.0, 0.0]],
                ],
                1,
                0.005,
                3,
                "mse",
                "adam",
                False,
                None,
                options,
                [2, 2, 1],
            ])
            return [
                copy.deepcopy(parameter.data)
                for parameter in self.nn.members["parameters"].fn([model])
            ]

        standard = train(False)
        checkpointed = train(True)
        for expected, actual in zip(standard, checkpointed):
            for expected_value, actual_value in zip(
                _flatten_nested(expected), _flatten_nested(actual)
            ):
                self.assertAlmostEqual(
                    expected_value, actual_value, places=12
                )

        set_backend("python")
        model = self.nn.members["sequential"].fn([[
            self.nn.members["linear_layer"].fn([2, 2]),
            self.nn.members["dropout_layer"].fn([0.2]),
        ]])
        options = DictValue()
        options["gradient_checkpointing"] = True
        with self.assertRaisesRegex(RuntimeErrorUray, "dropout rate 0"):
            self.nn.members["train_layers"].fn([
                model,
                [[0.1, 0.2]],
                [[0.0, 1.0]],
                1,
                0.01,
                1,
                "mse",
                "adam",
                False,
                None,
                options,
            ])

    def test_mixed_precision_requires_cuda_backend(self):
        set_backend("python")
        model = self.nn.members["sequential"].fn([[
            self.nn.members["linear_layer"].fn([2, 1]),
        ]])
        options = DictValue()
        options["mixed_precision"] = "float16"
        with self.assertRaisesRegex(RuntimeErrorUray, "CUDA backend"):
            self.nn.members["train_layers"].fn([
                model,
                [[0.1, 0.2]],
                [[0.3]],
                1,
                0.01,
                1,
                "mse",
                "adam",
                False,
                None,
                options,
            ])

    def test_causal_lm_batch_shifts_tokens_and_token_cce_masks_padding(self):
        batch = self.nn.members["causal_lm_batch"].fn([
            [[1, 2, 3, 4], [2, 5, 3]],
            7,
            0,
        ])
        self.assertEqual(batch["input_ids"], [[1, 2, 3], [2, 5, 0]])
        self.assertEqual(batch["target_ids"], [[2, 3, 4], [5, 3, 0]])
        self.assertEqual(batch["sequence_lengths"], [3, 2])
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                set_backend(backend)
                self.nn.members["rand_seed"].fn([732])
                model = self.nn.members["sequential"].fn([[
                    self.nn.members["embedding_layer"].fn([7, 4]),
                    self.nn.members["positional_encoding_layer"].fn([3, 4]),
                    self.nn.members["transformer_block"].fn(
                        [4, 2, 8, 0.0, True, True]
                    ),
                    self.nn.members["linear_layer"].fn([4, 7]),
                ]])
                state = self.nn.members["adam_state_init"].fn([model])
                options = DictValue()
                options["adam_state"] = state
                options["accumulation_steps"] = 2
                options["max_grad_norm"] = 1.0
                targets = copy.deepcopy(batch["target_ids"])
                targets[1][-1] = 999
                history = self.nn.members["train_layers"].fn([
                    model,
                    batch["input_ids"],
                    targets,
                    1,
                    0.005,
                    1,
                    "token_cce",
                    "adam",
                    False,
                    [3],
                    options,
                    batch["sequence_lengths"],
                ])
                self.assertEqual(state["step"], 1)
                self.assertEqual(len(history), 1)
                self.assertTrue(math.isfinite(history[0]))
                with self.assertRaises(RuntimeErrorUray):
                    self.nn.members["train_layers"].fn([
                        model,
                        batch["input_ids"],
                        batch["target_ids"],
                        1,
                        0.005,
                        1,
                        "token_cce",
                        "adam",
                        False,
                    ])

    def test_encoder_decoder_incremental_cache_matches_masked_full_forward(self):
        token_batches = [[1, 3, 4], [2, 0, 5]]
        contexts = [
            [[0.2, -0.1, 0.3], [0.5, 0.6, -0.2], [9.0, 9.0, 9.0]],
            [[0.4, 0.2, -0.3], [-0.1, 0.5, 0.6], [8.0, 8.0, 8.0]],
        ]
        context_masks = [
            [False, False, True],
            [False, False, True],
        ]
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                set_backend(backend)
                self.nn.members["rand_seed"].fn([813])
                model = self.nn.members["sequential"].fn([[
                    self.nn.members["embedding_layer"].fn([9, 4]),
                    self.nn.members["positional_encoding_layer"].fn([6, 4]),
                    self.nn.members["transformer_decoder_block"].fn(
                        [4, 3, 2, 8, 0.0, True]
                    ),
                    self.nn.members["transformer_decoder_block"].fn(
                        [4, 3, 2, 8, 0.0, True]
                    ),
                    self.nn.members["linear_layer"].fn([4, 5]),
                ]])
                full = self.nn.members["forward_layers"].fn([
                    model, token_batches, False, contexts, context_masks,
                ])
                cache = None
                first_cache = None
                streamed = [[], []]
                for time_index in range(len(token_batches[0])):
                    token_batch = [
                        sample[time_index] for sample in token_batches
                    ]
                    result = self.nn.members["encoder_decoder_step"].fn(
                        [model, token_batch, contexts, context_masks, cache]
                        if cache is not None
                        else [model, token_batch, contexts, context_masks]
                    )
                    cache = result["cache"]
                    if first_cache is None:
                        first_cache = cache
                    for batch_index, row in enumerate(
                        result["output"].to_list()
                    ):
                        streamed[batch_index].append(row)
                self.assertEqual(cache["position"], 3)
                self.assertEqual(len(cache["block_caches"]), 2)
                self.assertEqual(
                    [item["length"] for item in cache["block_caches"]],
                    [3, 3],
                )
                self.assertEqual(first_cache["position"], 1)
                self.assertEqual(
                    [item["length"] for item in first_cache["block_caches"]],
                    [1, 1],
                )
                self.assertIs(
                    first_cache["block_caches"][0]["cross_cache"]["keys"],
                    cache["block_caches"][0]["cross_cache"]["keys"],
                )
                if backend == "native":
                    final_block_cache = cache["block_caches"][0]
                    initial_block_cache = first_cache["block_caches"][0]
                    self.assertEqual(
                        final_block_cache["self_cache"]["native_keys"].shape,
                        (2, 3, 4),
                    )
                    self.assertEqual(
                        initial_block_cache["self_cache"]["native_keys"].shape,
                        (2, 1, 4),
                    )
                    self.assertEqual(
                        final_block_cache["cross_cache"]["native_keys"].shape,
                        (2, 3, 4),
                    )
                with self.assertRaises(RuntimeErrorUray):
                    self.nn.members["encoder_decoder_step"].fn([
                        model,
                        [sample[-1] for sample in token_batches],
                        copy.deepcopy(contexts),
                        context_masks,
                        cache,
                    ])
                with self.assertRaises(RuntimeErrorUray):
                    self.nn.members["encoder_decoder_step"].fn([
                        model,
                        [sample[-1] for sample in token_batches],
                        contexts,
                        [[True, True, True], [True, True, True]],
                        cache,
                    ])
                for batch_index in range(2):
                    for time_index in range(3):
                        for expected, actual in zip(
                            full.data[batch_index][time_index],
                            streamed[batch_index][time_index],
                        ):
                            self.assertAlmostEqual(expected, actual, places=11)

    def test_encoder_decoder_step_tracks_per_example_active_lengths(self):
        contexts = [
            [[0.2, -0.1, 0.3], [0.5, 0.6, -0.2]],
            [[0.4, 0.2, -0.3], [-0.1, 0.5, 0.6]],
        ]
        context_masks = [[False, False], [False, True]]
        token_steps = [[1, 4], [2, 0], [3, 5]]
        active_steps = [[True, True], [True, False], [True, True]]
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                set_backend(backend)
                self.nn.members["rand_seed"].fn([734])
                model = self.nn.members["sequential"].fn([[
                    self.nn.members["embedding_layer"].fn([10, 4]),
                    self.nn.members["positional_encoding_layer"].fn([8, 4]),
                    self.nn.members["transformer_decoder_block"].fn(
                        [4, 3, 2, 8, 0.0, True, True]
                    ),
                    self.nn.members["linear_layer"].fn([4, 5]),
                ]])
                cache = None
                batch_outputs = [[], []]
                for tokens, active in zip(token_steps, active_steps):
                    result = self.nn.members["encoder_decoder_step"].fn([
                        model,
                        tokens,
                        contexts,
                        context_masks,
                        cache,
                        active,
                    ])
                    cache = result["cache"]
                    for index, row in enumerate(result["output"].to_list()):
                        if active[index]:
                            batch_outputs[index].append(row)
                self.assertEqual(cache["positions"], [3, 2])
                self.assertEqual(
                    [
                        block_cache["self_cache"]["lengths"]
                        for block_cache in cache["block_caches"]
                    ],
                    [[3, 2]],
                )
                for index, tokens in enumerate(([1, 2, 3], [4, 5])):
                    individual_cache = None
                    individual_outputs = []
                    context = [contexts[index]]
                    context_mask = [context_masks[index]]
                    for token in tokens:
                        result = self.nn.members["encoder_decoder_step"].fn([
                            model,
                            [token],
                            context,
                            context_mask,
                            individual_cache,
                        ])
                        individual_cache = result["cache"]
                        individual_outputs.append(
                            result["output"].to_list()[0]
                        )
                    for batch_row, individual_row in zip(
                        batch_outputs[index], individual_outputs
                    ):
                        for left, right in zip(batch_row, individual_row):
                            self.assertAlmostEqual(left, right, places=10)
                longer_contexts = [
                    context + [[0.1, 0.2, -0.1]]
                    for context in contexts
                ]
                shorthand = self.nn.members["encoder_decoder_step"].fn([
                    model, [1, 4], longer_contexts, [True, False],
                ])
                self.assertEqual(shorthand["cache"]["positions"], [1, 0])
                self.assertEqual(
                    shorthand["cache"]["block_caches"][0]
                    ["self_cache"]["lengths"],
                    [1, 0],
                )
                block = self.nn.members["transformer_decoder_block"].fn(
                    [4, 3, 2, 8, 0.0, True, True]
                )
                block_tokens = [
                    [0.1, 0.2, -0.1, 0.4],
                    [-0.3, 0.6, 0.8, -0.4],
                ]
                block_first = self.nn.members[
                    "transformer_decoder_block_step"
                ].fn([
                    block,
                    block_tokens,
                    longer_contexts,
                    [True, False],
                ])
                self.assertEqual(
                    block_first["cache"]["self_cache"]["lengths"],
                    [1, 0],
                )
                block_next = self.nn.members[
                    "transformer_decoder_block_step"
                ].fn([
                    block,
                    block_tokens,
                    longer_contexts,
                    block_first["cache"],
                    [True, True],
                ])
                self.assertEqual(
                    block_next["cache"]["self_cache"]["lengths"],
                    [2, 1],
                )

    def test_numpy_conv2d_matches_python_when_available(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("NumPy is optional")
        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))
        image = [[[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]]]
        weight = [[[[0.5, -0.25], [0.75, 0.1]]]]
        outputs = []
        gradients = []
        for backend in ("python", "numpy", "native"):
            set_backend(backend)
            x = GradTensor(image, True)
            w = GradTensor(weight, True)
            bias = GradTensor([0.2], True)
            y = x.conv2d(w, bias, stride=1, padding=1)
            outputs.append(y.data)
            y.mean().backward()
            gradients.append((x.grad, w.grad, bias.grad))
        for candidate in (1, 2):
            for left, right in zip(
                _flatten_nested(outputs[0]),
                _flatten_nested(outputs[candidate]),
            ):
                self.assertAlmostEqual(left, right, places=12)
            for left_group, right_group in zip(
                gradients[0], gradients[candidate]
            ):
                for left, right in zip(
                    _flatten_nested(left_group), _flatten_nested(right_group)
                ):
                    self.assertAlmostEqual(left, right, places=12)

    def test_native_conv2d_matches_python_for_stride_and_multiple_channels(self):
        image = [
            [
                [[((n + 1) * (y + 2) - x) / 7.0 for x in range(4)] for y in range(5)],
                [[(n - y + 2 * x) / 9.0 for x in range(4)] for y in range(5)],
            ]
            for n in range(2)
        ]
        weights = [
            [
                [[(out + channel + y - x) / 11.0 for x in range(3)] for y in range(2)]
                for channel in range(2)
            ]
            for out in range(3)
        ]
        bias_values = [0.1, -0.2, 0.3]
        results = []
        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))
        for backend in ("python", "native"):
            set_backend(backend)
            x = GradTensor(image, True)
            w = GradTensor(weights, True)
            bias = GradTensor(bias_values, True)
            output = x.conv2d(w, bias, stride=2, padding=1)
            probe = [
                [
                    [
                        [((n + channel + y + x) % 5 - 2) / 7.0
                         for x in range(output.shape()[3])]
                        for y in range(output.shape()[2])
                    ]
                    for channel in range(output.shape()[1])
                ]
                for n in range(output.shape()[0])
            ]
            output.mul(probe).sum_all().backward()
            results.append((output.data, x.grad, w.grad, bias.grad))
        for left_group, right_group in zip(results[0], results[1]):
            for left, right in zip(
                _flatten_nested(left_group), _flatten_nested(right_group)
            ):
                self.assertAlmostEqual(left, right, places=10)

    def test_native_conv2d_3x3_interior_and_borders_match_python(self):
        image = [
            [
                [[(n + channel + y - 2 * x) / 13.0 for x in range(6)]
                 for y in range(5)]
                for channel in range(2)
            ]
            for n in range(2)
        ]
        weights = [
            [
                [[(out + channel + 2 * y - x) / 17.0 for x in range(3)]
                 for y in range(3)]
                for channel in range(2)
            ]
            for out in range(3)
        ]
        bias_values = [0.05, -0.1, 0.15]
        results = []
        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))

        for backend in ("python", "native"):
            set_backend(backend)
            x = GradTensor(image, True)
            w = GradTensor(weights, True)
            bias = GradTensor(bias_values, True)
            output = x.conv2d(w, bias, stride=1, padding=1)
            probe = [
                [
                    [
                        [((n + channel + y + x) % 7 - 3) / 11.0
                         for x in range(output.shape()[3])]
                        for y in range(output.shape()[2])
                    ]
                    for channel in range(output.shape()[1])
                ]
                for n in range(output.shape()[0])
            ]
            output.mul(probe).sum_all().backward()
            results.append((output.data, x.grad, w.grad, bias.grad))

        for left_group, right_group in zip(results[0], results[1]):
            for left, right in zip(
                _flatten_nested(left_group), _flatten_nested(right_group)
            ):
                self.assertAlmostEqual(left, right, places=10)

    def test_native_fused_conv_relu_pool_matches_separate_operations(self):
        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))

        source = [
            [
                [
                    [-1.0, 0.5, 2.0, -0.5],
                    [1.5, -2.0, 0.25, 3.0],
                    [0.0, 1.0, -1.5, 0.75],
                    [2.5, -0.25, 1.25, -3.0],
                ]
            ],
            [
                [
                    [0.5, -1.0, 1.5, 2.0],
                    [-0.5, 2.5, -2.0, 1.0],
                    [3.0, -1.5, 0.25, -0.75],
                    [1.25, 0.0, -0.25, 2.0],
                ]
            ],
        ]
        weights = [[[[0.25, -0.5, 0.75], [1.0, -1.25, 0.5], [-0.75, 0.25, 1.5]]]]
        biases = [0.1]

        fused_input = GradTensor(copy.deepcopy(source), requires_grad=True)
        fused_weights = GradTensor(copy.deepcopy(weights), requires_grad=True)
        fused_bias = GradTensor(list(biases), requires_grad=True)
        fused = fused_input.conv2d_relu_max_pool2d(
            fused_weights, fused_bias, 1, 1, 2, 2
        )
        fused.sum_all().backward()

        plain_input = GradTensor(copy.deepcopy(source), requires_grad=True)
        plain_weights = GradTensor(copy.deepcopy(weights), requires_grad=True)
        plain_bias = GradTensor(list(biases), requires_grad=True)
        plain = (
            plain_input.conv2d(plain_weights, plain_bias, 1, 1)
            .relu()
            .max_pool2d(2, 2)
        )
        plain.sum_all().backward()

        self.assertEqual(fused.data, plain.data)
        self.assertEqual(fused_input.grad, plain_input.grad)
        self.assertEqual(fused_weights.grad, plain_weights.grad)
        self.assertEqual(fused_bias.grad, plain_bias.grad)

    def test_native_max_pool_matches_python_with_overlapping_windows(self):
        values = [[[[1.0, 9.0, 3.0], [4.0, 9.0, 6.0], [7.0, 8.0, 5.0]]]]
        outputs = []
        gradients = []
        for backend in ("python", "native"):
            try:
                set_backend(backend)
            except RuntimeErrorUray as error:
                if backend == "native":
                    self.skipTest(str(error))
                raise
            value = GradTensor(values, True)
            pooled = value.max_pool2d(2, 1)
            outputs.append(pooled.data)
            pooled.sum_all().backward()
            gradients.append(value.grad)
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(gradients[0], gradients[1])

    def test_native_relu_matches_python_for_forward_and_backward(self):
        values = [
            2.0, -1.0, -3.0, 4.0, 0.0, 8.0, -9.0, 1.0, 3.0, -2.0,
            5.0, -7.0, 6.0, -4.0, 11.0, 12.0, -13.0, 0.5, -0.5,
        ]
        outputs = []
        gradients = []
        for backend in ("python", "native"):
            try:
                set_backend(backend)
            except RuntimeErrorUray as error:
                if backend == "native":
                    self.skipTest(str(error))
                raise
            value = GradTensor(values, True)
            output = value.relu()
            outputs.append(output.data)
            output.sum_all().backward()
            gradients.append(value.grad)
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(gradients[0], gradients[1])

    def test_native_cnn_training_does_not_select_numpy(self):
        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))
        self.assertIsNone(get_numpy())
        self.nn.members["rand_seed"].fn([19])
        model = self.nn.members["sequential"].fn([[
            self.nn.members["conv2d_layer"].fn([1, 2, 3, 1, 1]),
            self.nn.members["activation_layer"].fn(["relu"]),
            self.nn.members["max_pool2d_layer"].fn([2, 2]),
            self.nn.members["flatten_layer"].fn([]),
            self.nn.members["linear_layer"].fn([8, 2]),
        ]])
        X = [
            [float(index) / 16.0 for index in range(16)],
            [float(15 - index) / 16.0 for index in range(16)],
        ]
        Y = [[1.0, 0.0], [0.0, 1.0]]
        history = self.nn.members["train_layers"].fn([
            model, X, Y, 1, 0.001, 2, "cce", "adam", False, [1, 4, 4]
        ])
        self.assertEqual(len(history), 1)
        self.assertTrue(math.isfinite(history[0]))
        self.assertIsNone(get_numpy())

    def test_native_cnn_training_accepts_owned_mnist_batches(self):
        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))
        storage = _MNISTStorage(
            bytes(index % 256 for index in range(2 * 28 * 28)),
            bytes([0, 1]),
            2,
            28,
            28,
        )
        images = MNISTView(storage, "images")
        labels = MNISTView(storage, "labels")
        model = self.nn.members["sequential"].fn([[
            self.nn.members["conv2d_layer"].fn([1, 2, 3, 1, 1]),
            self.nn.members["activation_layer"].fn(["relu"]),
            self.nn.members["max_pool2d_layer"].fn([2, 2]),
            self.nn.members["flatten_layer"].fn([]),
            self.nn.members["linear_layer"].fn([2 * 14 * 14, 10]),
        ]])
        history = self.nn.members["train_layers"].fn([
            model, images, labels, 1, 0.001, 2, "cce", "adam", False, [1, 28, 28]
        ])
        metrics = self.nn.members["evaluate_layers"].fn([
            model, images, labels, "cce", [1, 28, 28]
        ])
        self.assertEqual(len(history), 1)
        self.assertTrue(math.isfinite(history[0]))
        self.assertTrue(math.isfinite(metrics[0]))
        self.assertIsNone(get_numpy())

    def test_numpy_matmul_graph_matches_python_when_available(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("NumPy is optional")
        left = [[0.2, -0.4, 0.7], [0.5, 0.1, -0.3]]
        weight = [[0.1, 0.2, 0.3], [-0.5, 0.4, 0.8]]
        results = []
        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))
        for backend in ("python", "numpy", "native"):
            set_backend(backend)
            x = GradTensor(left, True)
            w = GradTensor(weight, True)
            loss = x.matmul(w.transpose()).mean()
            loss.backward()
            results.append((loss.item(), x.grad, w.grad))
        for candidate in (1, 2):
            self.assertAlmostEqual(results[0][0], results[candidate][0], places=12)
            for left_group, right_group in zip(
                results[0][1:], results[candidate][1:]
            ):
                for left_value, right_value in zip(
                    _flatten_nested(left_group), _flatten_nested(right_group)
                ):
                    self.assertAlmostEqual(left_value, right_value, places=12)


if __name__ == "__main__":
    unittest.main()
