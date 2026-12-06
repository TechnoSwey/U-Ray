import copy
import math
import tempfile
import unittest
import weakref
from pathlib import Path

from autograd import GradTensor
from errors import RuntimeErrorUray
from modules import ModuleRegistry
from mnist import MNISTView, _MNISTStorage
from tensor import NativeTensorBuffer, get_native, get_numpy, set_backend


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
        set_backend("python")

    def test_broadcast_graph_accumulates_gradients(self):
        x = GradTensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
        bias = GradTensor([0.5, -1.0], requires_grad=True)
        loss = x.add(bias).mul(x).mean()
        loss.backward()
        self.assertAlmostEqual(loss.item(), 6.5)
        self.assertEqual(x.grad, [[0.625, 0.75], [1.625, 1.75]])
        self.assertEqual(bias.grad, [1.0, 1.5])

    def test_tensor_arithmetic_operators_track_gradients(self):
        x = GradTensor([2.0, -1.0], requires_grad=True)
        loss = x.pow(2).sub(x.scalar_mul(3.0)).div(2.0).mean()
        loss.backward()
        self.assertAlmostEqual(loss.item(), 0.5)
        self.assertEqual(x.grad, [0.25, -1.25])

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

    def test_max_pool_routes_gradient_to_maximum(self):
        x = GradTensor([[[[1.0, 2.0], [3.0, 4.0]]]], True)
        y = x.max_pool2d(2)
        y.sum_all().backward()
        self.assertEqual(y.data, [[[[4.0]]]])
        self.assertEqual(x.grad, [[[[0.0, 0.0], [0.0, 1.0]]]])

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
            for backend in ("python", "native"):
                set_backend(backend)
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
            for expected, actual in zip(results[0], results[1]):
                for left, right in zip(
                    _flatten_nested(expected), _flatten_nested(actual)
                ):
                    self.assertAlmostEqual(left, right, places=10)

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
        values = [[[[2.0, -1.0], [-3.0, 4.0]]]]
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
