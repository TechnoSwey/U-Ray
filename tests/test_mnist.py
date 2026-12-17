import contextlib
import gzip
import io
import math
import os
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from pathlib import Path

from errors import RuntimeErrorUray
from main import main
from modules import ModuleRegistry
from tensor import get_backend, get_numpy, set_backend, set_gpu_float_dtype


def _write_split(directory, prefix, images, labels):
    image_data = b"".join(images)
    image_header = struct.pack(">IIII", 2051, len(images), 28, 28)
    label_header = struct.pack(">II", 2049, len(labels))
    with gzip.open(
        directory / f"{prefix}-images-idx3-ubyte.gz", "wb"
    ) as output:
        output.write(image_header + image_data)
    with gzip.open(
        directory / f"{prefix}-labels-idx1-ubyte.gz", "wb"
    ) as output:
        output.write(label_header + bytes(labels))


class _NumpyCudaTestAdapter:
    """Exercise the CuPy-compatible training path without a physical GPU."""

    def __init__(self, numpy):
        self._numpy = numpy
        self.cuda = SimpleNamespace(
            runtime=SimpleNamespace(getDeviceCount=lambda: 1)
        )

    @staticmethod
    def vectorize(*args, **kwargs):
        raise NotImplementedError(
            "CuPy does not implement numpy.vectorize"
        )

    def ElementwiseKernel(self, inputs, outputs, operation, name):
        if name == "uray_adam_update":
            def run(
                value,
                gradient,
                first_previous,
                second_previous,
                learning_rate,
                beta1,
                beta2,
                first_correction,
                second_correction,
                epsilon,
            ):
                first = (
                    beta1 * first_previous + (1.0 - beta1) * gradient
                )
                second = (
                    beta2 * second_previous
                    + (1.0 - beta2) * gradient * gradient
                )
                updated = value - learning_rate * (
                    first / first_correction
                ) / (self._numpy.sqrt(
                    second / second_correction
                ) + epsilon)
                return updated, first, second

            return run
        if name == "uray_layer_norm_forward":
            def run(value, mean, variance, weight, bias, features, epsilon):
                inverse_std = 1.0 / self._numpy.sqrt(variance + epsilon)
                normalized = (value - mean) * inverse_std
                output = normalized * weight + bias
                inverse_std = self._numpy.broadcast_to(
                    inverse_std, value.shape
                )
                return output, normalized, inverse_std

            return run
        if name == "uray_layer_norm_backward":
            def run(
                gradient,
                normalized,
                inverse_std,
                weight,
                grad_sum,
                normalized_grad_sum,
                features,
            ):
                return weight * inverse_std / features * (
                    features * gradient
                    - grad_sum
                    - normalized * normalized_grad_sum
                )

            return run
        if name == "uray_cross_entropy_forward":
            def run(value, logits, targets, classes, epsilon):
                rows = logits.reshape(-1, classes)
                shifted = rows - self._numpy.max(
                    rows, axis=1, keepdims=True
                )
                exponentials = self._numpy.exp(shifted)
                probabilities = exponentials / self._numpy.sum(
                    exponentials, axis=1, keepdims=True
                )
                contributions = self._numpy.zeros_like(probabilities)
                for row, target in enumerate(targets):
                    target_probability = probabilities[row, target]
                    contributions[row, target] = -self._numpy.log(
                        max(target_probability, epsilon)
                    )
                return probabilities.reshape(value.shape), contributions.reshape(
                    value.shape
                )

            return run
        if name == "uray_cross_entropy_backward":
            def run(probability, targets, gradient, rows, classes):
                gradients = probability.copy().reshape(-1, classes)
                for row, target in enumerate(targets):
                    gradients[row, target] -= 1.0
                gradients *= gradient / rows
                return gradients.reshape(probability.shape)

            return run
        if name == "uray_softmax_forward":
            def run(value, logits, features):
                rows = logits.reshape(-1, features)
                shifted = rows - self._numpy.max(
                    rows, axis=1, keepdims=True
                )
                exponentials = self._numpy.exp(shifted)
                probabilities = exponentials / self._numpy.sum(
                    exponentials, axis=1, keepdims=True
                )
                return probabilities.reshape(value.shape)

            return run
        if name == "uray_attention_scaled_causal_softmax_forward":
            def run(value, scores, sequence, scale, causal):
                scaled = scores * scale
                if causal:
                    future_mask = self._numpy.triu(
                        self._numpy.ones((sequence, sequence), dtype=bool),
                        k=1,
                    )
                    scaled = self._numpy.where(
                        future_mask[None, None, :, :],
                        -1e30,
                        scaled,
                    )
                shifted = scaled - self._numpy.max(
                    scaled, axis=-1, keepdims=True
                )
                exponentials = self._numpy.exp(shifted)
                return exponentials / self._numpy.sum(
                    exponentials, axis=-1, keepdims=True
                )

            return run
        if name == "uray_attention_softmax_scaled_backward":
            def run(gradient, gradient_row, probabilities, features, scale):
                grad_rows = gradient_row.reshape(-1, features)
                probability_rows = probabilities.reshape(-1, features)
                dot = self._numpy.sum(
                    grad_rows * probability_rows,
                    axis=1,
                    keepdims=True,
                )
                return (
                    probability_rows * (grad_rows - dot) * scale
                ).reshape(gradient.shape)

            return run
        if name == "uray_softmax_backward":
            def run(gradient, gradient_row, probabilities, features):
                grad_rows = gradient_row.reshape(-1, features)
                probability_rows = probabilities.reshape(-1, features)
                dot = self._numpy.sum(
                    grad_rows * probability_rows,
                    axis=1,
                    keepdims=True,
                )
                return (
                    probability_rows * (grad_rows - dot)
                ).reshape(gradient.shape)

            return run
        if name == "uray_linear_bias_relu_forward":
            def run(value, bias, features):
                return self._numpy.maximum(value + bias, 0.0)

            return run
        if name == "uray_linear_bias_add_forward":
            def run(value, bias, addend, features):
                return value + bias + addend

            return run
        if name == "uray_linear_bias_relu_backward":
            def run(gradient, output):
                return gradient * (output > 0.0)

            return run
        raise AssertionError(f"unknown test ElementwiseKernel {name}")

    def __getattr__(self, name):
        return getattr(self._numpy, name)


class MNISTTests(unittest.TestCase):
    def setUp(self):
        set_backend("python")
        self.temp_dir = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp_dir.name)
        image_size = 28 * 28
        images = [
            bytes(image_size),
            bytes([255]) * image_size,
            bytes([128]) * image_size,
            bytes([64]) * image_size,
        ]
        _write_split(self.directory, "train", images, [0, 1, 7, 9])
        _write_split(
            self.directory,
            "t10k",
            [bytes(image_size), bytes([255]) * image_size],
            [3, 8],
        )
        self.nn = ModuleRegistry().get("nn")

    def tearDown(self):
        set_backend("python")
        self.temp_dir.cleanup()

    def _load(self):
        return self.nn.members["load_mnist"].fn([str(self.directory)])

    def _model(self):
        self.nn.members["rand_seed"].fn([17])
        return self.nn.members["mlp"].fn([[784, 5, 10], "relu", "softmax"])

    def test_loads_compressed_idx_and_normalizes_images(self):
        data = self._load()
        train = data["train"]
        self.assertEqual(train["count"], 4)
        self.assertEqual(train["rows"], 28)
        self.assertEqual(train["columns"], 28)
        self.assertEqual(train["X"].sample(0), [0.0] * 784)
        self.assertEqual(train["X"].sample(1), [1.0] * 784)
        self.assertEqual(train["X"].sample(2)[0], 128 / 255.0)
        self.assertEqual(train["Y"].sample(2), [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
        self.assertEqual(data["test"]["count"], 2)

    def test_loads_uncompressed_idx_files(self):
        for archive in self.directory.glob("*.gz"):
            with gzip.open(archive, "rb") as source:
                archive.with_suffix("").write_bytes(source.read())
            archive.unlink()

        data = self._load()
        self.assertEqual(data["train"]["count"], 4)
        self.assertEqual(data["test"]["count"], 2)
        self.assertEqual(data["test"]["Y"].sample(1)[8], 1.0)

    def test_training_and_evaluation_accept_lazy_mnist_views(self):
        data = self._load()
        model = self._model()
        history = self.nn.members["train"].fn([
            model,
            data["train"]["X"],
            data["train"]["Y"],
            1,
            0.01,
            2,
            "cce",
            "adam",
        ])
        metrics = self.nn.members["evaluate"].fn([
            model,
            data["test"]["X"],
            data["test"]["Y"],
            "cce",
        ])
        predictions = self.nn.members["predict"].fn([
            model, data["test"]["X"]
        ])
        first_prediction = self.nn.members["predict"].fn([
            model, data["test"]["X"], 1
        ])
        first_image = self.nn.members["sample"].fn([
            data["test"]["X"], 0
        ])

        self.assertEqual(len(history), 1)
        self.assertTrue(math.isfinite(history[0]))
        self.assertTrue(math.isfinite(metrics[0]))
        self.assertGreaterEqual(metrics[1], 0.0)
        self.assertLessEqual(metrics[1], 1.0)
        self.assertEqual(len(predictions), 2)
        self.assertEqual(len(predictions[0]), 10)
        self.assertEqual(len(first_prediction), 1)
        self.assertEqual(first_image, [0.0] * 784)

    def test_rejects_corrupt_idx_header(self):
        with gzip.open(
            self.directory / "train-images-idx3-ubyte.gz", "wb"
        ) as output:
            output.write(struct.pack(">IIII", 123, 4, 28, 28))
        with self.assertRaisesRegex(RuntimeErrorUray, "сигнатура IDX"):
            self._load()

    def test_numpy_batches_match_python_training(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("NumPy is optional")

        data = self._load()
        for optimizer in ("sgd", "momentum", "adam"):
            set_backend("python")
            python_model = self._model()
            self.nn.members["train"].fn([
                python_model,
                data["train"]["X"],
                data["train"]["Y"],
                1,
                0.01,
                4,
                "cce",
                optimizer,
            ])
            python_metrics = self.nn.members["evaluate"].fn([
                python_model,
                data["test"]["X"],
                data["test"]["Y"],
                "cce",
            ])

            set_backend("numpy")
            numpy_model = self._model()
            self.nn.members["train"].fn([
                numpy_model,
                data["train"]["X"],
                data["train"]["Y"],
                1,
                0.01,
                4,
                "cce",
                optimizer,
            ])
            numpy_metrics = self.nn.members["evaluate"].fn([
                numpy_model,
                data["test"]["X"],
                data["test"]["Y"],
                "cce",
            ])

            self.assertAlmostEqual(
                python_metrics[0],
                numpy_metrics[0],
                places=6,
                msg=f"CCE differs for {optimizer}",
            )
            self.assertEqual(python_metrics[1], numpy_metrics[1])

    def test_numpy_trainer_matches_other_loss_activations(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("NumPy is optional")
        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))

        examples = [
            (
                [2, 4, 1], "relu", "sigmoid", "bce",
                [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
                [[0.0], [1.0], [1.0], [0.0]],
            ),
            (
                [2, 4, 1], "relu", "linear", "mse",
                [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
                [[0.0], [1.0], [1.0], [2.0]],
            ),
            (
                [2, 4, 3], "relu", "softmax", "mse",
                [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
                 [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
            ),
        ]

        for sizes, act, out_act, loss, X, Y in examples:
            metrics = []
            for backend in ("python", "numpy", "native"):
                set_backend(backend)
                self.nn.members["rand_seed"].fn([23])
                model = self.nn.members["mlp"].fn([sizes, act, out_act])
                self.nn.members["train"].fn([
                    model, X, Y, 2, 0.01, 2, loss, "adam"
                ])
                metrics.append(self.nn.members["evaluate"].fn([
                    model, X, Y, loss
                ]))
            for candidate in metrics[1:]:
                self.assertAlmostEqual(metrics[0][0], candidate[0], places=6)
                self.assertEqual(metrics[0][1], candidate[1])

    def test_gpu_backend_trainer_uses_cupy_compatible_array_api(self):
        try:
            import numpy
        except ImportError:
            self.skipTest("NumPy is optional for the CPU-only test adapter")

        data = self._load()
        set_backend("python")
        python_model = self._model()
        self.nn.members["train"].fn([
            python_model, data["train"]["X"], data["train"]["Y"],
            1, 0.01, 2, "cce", "adam",
        ])
        python_metrics = self.nn.members["evaluate"].fn([
            python_model, data["test"]["X"], data["test"]["Y"], "cce",
        ])

        adapter = _NumpyCudaTestAdapter(numpy)
        with patch("tensor.importlib.import_module", return_value=adapter):
            self.assertEqual(set_backend("gpu"), "gpu")
        self.assertEqual(get_backend(), "gpu")

        gpu_model = self._model()
        self.nn.members["train"].fn([
            gpu_model, data["train"]["X"], data["train"]["Y"],
            1, 0.01, 2, "cce", "adam",
        ])
        gpu_metrics = self.nn.members["evaluate"].fn([
            gpu_model, data["test"]["X"], data["test"]["Y"], "cce",
        ])

        self.assertAlmostEqual(python_metrics[0], gpu_metrics[0], places=6)
        self.assertEqual(python_metrics[1], gpu_metrics[1])

    def test_gpu_backend_runs_autodiff_cnn_through_array_api(self):
        try:
            import numpy
        except ImportError:
            self.skipTest("NumPy is optional for the CPU-only test adapter")

        script_path = Path(__file__).resolve().parent / "autograd_cnn_trainer.ur"
        output = io.StringIO()
        adapter = _NumpyCudaTestAdapter(numpy)
        with patch("tensor.importlib.import_module", return_value=adapter):
            with contextlib.redirect_stdout(output):
                status = main([str(script_path), "--backend=gpu"])

        self.assertEqual(status, 0)
        self.assertIn("CNN training history: true", output.getvalue())
        self.assertIn("CNN evaluation: true", output.getvalue())
        self.assertIn("CNN predictions: true", output.getvalue())

    def test_gpu_backend_supports_multiple_autodiff_architectures(self):
        try:
            import numpy
        except ImportError:
            self.skipTest("NumPy is optional for the CPU-only test adapter")

        root = Path(__file__).resolve().parent.parent
        cases = (
            ("embedding_transformer.ur", "Training epochs: 2"),
            ("transformer_sequence.ur", "Evaluation loss:"),
            ("cross_attention_training.ur", "Training loss:"),
            ("transformer_generate_greedy.ur", "Greedy generated token IDs:"),
            ("transformer_generate_sampling.ur", "Sampled token IDs:"),
            ("transformer_generate_beam.ur", "Beam token IDs:"),
            ("encoder_decoder_variable_decode.ur", "Encoder-decoder output shape:"),
            ("recurrent_sequence.ur", "Masked sequence loss:"),
            ("diffusion_train.ur", "Diffusion noise loss decreased: true"),
            ("llm_training_primitives.ur", "Adam step after restore: 1"),
        )
        adapter = _NumpyCudaTestAdapter(numpy)
        previous_directory = os.getcwd()
        try:
            os.chdir(self.directory)
            for example, expected_output in cases:
                with self.subTest(example=example):
                    output = io.StringIO()
                    errors = io.StringIO()
                    with patch(
                        "tensor.importlib.import_module",
                        return_value=adapter,
                    ):
                        with contextlib.redirect_stdout(output):
                            with contextlib.redirect_stderr(errors):
                                status = main([
                                    str(root / "examples" / example),
                                    "--backend=gpu",
                                ])
                    self.assertEqual(
                        status,
                        0,
                        msg=f"{errors.getvalue()}\n{output.getvalue()}",
                    )
                    self.assertIn(expected_output, output.getvalue())
                set_backend("python")
        finally:
            os.chdir(previous_directory)
            set_backend("python")

    def test_gpu_float32_runs_transformer_training_and_keeps_fp32_arrays(self):
        try:
            import numpy
        except ImportError:
            self.skipTest("NumPy is optional for the CPU-only test adapter")

        adapter = _NumpyCudaTestAdapter(numpy)
        example = (
            Path(__file__).resolve().parent.parent
            / "examples"
            / "embedding_transformer.ur"
        )
        previous_directory = os.getcwd()
        try:
            with patch("tensor.importlib.import_module", return_value=adapter):
                self.assertEqual(set_backend("gpu"), "gpu")
            set_gpu_float_dtype("float32")
            array_module = get_numpy()
            arrays = (
                array_module.asarray([1.0, 2.0], dtype=float),
                array_module.zeros((2,), dtype=float),
                array_module.full((2,), 1.0, dtype=float),
                array_module.arange(2, dtype=float),
                array_module.eye(2, dtype=float),
            )
            self.assertTrue(
                all(array.dtype == numpy.float32 for array in arrays)
            )
            output = io.StringIO()
            with patch("tensor.importlib.import_module", return_value=adapter):
                with contextlib.redirect_stdout(output):
                    status = main([
                        str(example),
                        "--backend=gpu",
                        "--gpu-dtype=float32",
                    ])
            self.assertEqual(status, 0)
            self.assertIn("Training epochs: 2", output.getvalue())
        finally:
            os.chdir(previous_directory)
            set_backend("python")

    def test_gpu_layer_norm_kernel_matches_python_forward_and_backward(self):
        try:
            import numpy
        except ImportError:
            self.skipTest("NumPy is optional for the CPU-only test adapter")

        from autograd import GradTensor

        values = [[0.2, -0.5, 0.7], [1.1, 0.3, -0.4]]
        weights = [0.8, 1.2, -0.6]
        biases = [0.1, -0.2, 0.3]
        probe = [[0.4, -0.7, 0.2], [-0.3, 0.9, 0.5]]
        adapter = _NumpyCudaTestAdapter(numpy)

        def run(backend):
            if backend == "gpu":
                with patch(
                    "tensor.importlib.import_module",
                    return_value=adapter,
                ):
                    self.assertEqual(set_backend("gpu"), "gpu")
            else:
                set_backend(backend)
            source = GradTensor(values, requires_grad=True)
            scale = GradTensor(weights, requires_grad=True)
            offset = GradTensor(biases, requires_grad=True)
            output = source.layer_norm(scale, offset).mul(probe)
            output.sum_all().backward()
            return tuple(
                numpy.asarray(value)
                for value in (
                    output._data,
                    source.grad,
                    scale.grad,
                    offset.grad,
                )
            )

        try:
            expected = run("python")
            actual = run("gpu")
            for actual_value, expected_value in zip(actual, expected):
                numpy.testing.assert_allclose(
                    actual_value,
                    expected_value,
                    rtol=1e-12,
                    atol=1e-12,
                )
        finally:
            set_backend("python")

    def test_gpu_cross_attention_forward_backward_stays_on_array_backend(self):
        try:
            import numpy
        except ImportError:
            self.skipTest("NumPy is optional for the CPU-only test adapter")

        from autograd import GradTensor

        query_values = [
            [0.1, -0.2, 0.3, 0.4],
            [0.5, 0.1, -0.4, 0.2],
        ]
        context_values = [
            [0.2, 0.3, -0.1],
            [-0.4, 0.5, 0.6],
            [0.7, -0.2, 0.1],
        ]
        weights_values = [
            [[(row + 2 * col - index) / 17.0 for col in range(4)]
             for row in range(size)]
            for index, size in enumerate((4, 3, 3, 4))
        ]
        biases_values = [
            [(index - col) / 23.0 for col in range(4)]
            for index in range(4)
        ]
        probe = [[0.2, -0.4, 0.7, 0.1], [0.9, 0.5, -0.3, 0.8]]
        key_mask = [False, False, True]
        query_mask = [False, False]

        def run_backend(backend, adapter=None):
            if adapter is None:
                set_backend(backend)
            else:
                with patch(
                    "tensor.importlib.import_module",
                    return_value=adapter,
                ):
                    self.assertEqual(set_backend(backend), "gpu")
            query = GradTensor(query_values, requires_grad=True)
            context = GradTensor(context_values, requires_grad=True)
            weights = [
                GradTensor(values, requires_grad=True)
                for values in weights_values
            ]
            biases = [
                GradTensor(values, requires_grad=True)
                for values in biases_values
            ]
            output = query.multihead_cross_attention(
                context,
                weights,
                biases,
                heads=2,
                key_padding_mask=key_mask,
                query_padding_mask=query_mask,
                causal=True,
                rotary=True,
            )
            output.mul(probe).sum_all().backward()
            return (
                output._data,
                query.grad,
                context.grad,
                [weight.grad for weight in weights],
                [bias.grad for bias in biases],
            )

        try:
            reference = run_backend("python")
            adapter = _NumpyCudaTestAdapter(numpy)
            actual = run_backend("gpu", adapter)
            for value in actual:
                arrays = value if isinstance(value, list) else [value]
                for array in arrays:
                    if isinstance(array, list):
                        continue
                    self.assertIsInstance(array, numpy.ndarray)
            for reference_value, actual_value in zip(reference, actual):
                if isinstance(reference_value, list):
                    for expected, observed in zip(
                        reference_value, actual_value
                    ):
                        numpy.testing.assert_allclose(
                            observed, expected, rtol=1e-11, atol=1e-11
                        )
                else:
                    numpy.testing.assert_allclose(
                        actual_value, reference_value,
                        rtol=1e-11, atol=1e-11,
                    )
        finally:
            set_backend("python")

    def test_gpu_transformer_dropout_is_elementwise_and_seeded(self):
        try:
            import numpy
        except ImportError:
            self.skipTest("NumPy is optional for the CPU-only test adapter")

        from autograd import GradTensor

        adapter = _NumpyCudaTestAdapter(numpy)
        try:
            with patch(
                "tensor.importlib.import_module",
                return_value=adapter,
            ):
                self.assertEqual(set_backend("gpu"), "gpu")
                self.nn.members["rand_seed"].fn([912])
                model = self.nn.members["sequential"].fn([[
                    self.nn.members["dropout_layer"].fn([0.5]),
                ]])
                inputs = GradTensor([[1.0] * 64 for _ in range(32)])
                first = self.nn.members["forward_layers"].fn([
                    model, inputs, True,
                ])
                first_values = first._data.copy()
                self.assertEqual(first_values.shape, (32, 64))
                self.assertEqual(set(numpy.unique(first_values).tolist()), {0.0, 2.0})

                self.nn.members["rand_seed"].fn([912])
                repeated = self.nn.members["forward_layers"].fn([
                    model, inputs, True,
                ])
                numpy.testing.assert_array_equal(
                    repeated._data, first_values
                )
        finally:
            set_backend("python")

    def test_gpu_kv_cache_decode_matches_full_rotary_attention(self):
        try:
            import numpy
        except ImportError:
            self.skipTest("NumPy is optional for the CPU-only test adapter")

        adapter = _NumpyCudaTestAdapter(numpy)
        try:
            with patch(
                "tensor.importlib.import_module",
                return_value=adapter,
            ):
                self.assertEqual(set_backend("gpu"), "gpu")
                self.nn.members["rand_seed"].fn([193])
                layer = self.nn.members["self_attention_layer"].fn([
                    4, 2, True, True,
                ])
                batch = [
                    [
                        [0.1, 0.2, -0.1, 0.4],
                        [0.5, -0.2, 0.3, 0.7],
                        [-0.3, 0.6, 0.8, -0.4],
                    ],
                    [
                        [-0.2, 0.4, 0.3, -0.1],
                        [0.6, 0.1, -0.5, 0.2],
                        [0.2, -0.7, 0.5, 0.3],
                    ],
                ]
                full = self.nn.members["self_attention_forward"].fn([
                    layer, batch,
                ])
                cache = None
                for time_index in range(3):
                    tokens = [
                        sequence[time_index] for sequence in batch
                    ]
                    arguments = [layer, tokens]
                    if cache is not None:
                        arguments.append(cache)
                    result = self.nn.members["self_attention_step"].fn(
                        arguments
                    )
                    cache = result["cache"]
                    self.assertIsInstance(result["output"]._data, numpy.ndarray)
                    numpy.testing.assert_allclose(
                        result["output"]._data,
                        full._data[:, time_index, :],
                        rtol=1e-11,
                        atol=1e-11,
                    )
                self.assertEqual(cache["length"], 3)
                self.assertIsInstance(cache["keys"][0], numpy.ndarray)
                self.assertIsInstance(cache["values"][1], numpy.ndarray)

                staggered_cache = None
                first = self.nn.members["self_attention_step"].fn([
                    layer,
                    [batch[0][0], batch[1][0]],
                    [True, False],
                ])
                staggered_cache = first["cache"]
                self.assertEqual(staggered_cache["lengths"], [1, 0])
                numpy.testing.assert_array_equal(
                    first["output"]._data[1], numpy.zeros(4)
                )
                second = self.nn.members["self_attention_step"].fn([
                    layer,
                    [batch[0][1], batch[1][0]],
                    staggered_cache,
                    [True, True],
                ])
                self.assertEqual(second["cache"]["lengths"], [2, 1])
                numpy.testing.assert_allclose(
                    second["output"]._data[0],
                    full._data[0, 1, :],
                    rtol=1e-11,
                    atol=1e-11,
                )
                numpy.testing.assert_allclose(
                    second["output"]._data[1],
                    full._data[1, 0, :],
                    rtol=1e-11,
                    atol=1e-11,
                )

                block = self.nn.members["transformer_block"].fn([
                    4, 2, 8, 0.0, True,
                ])
                model = self.nn.members["sequential"].fn([[block]])
                full_block = self.nn.members["forward_layers"].fn([
                    model, batch, False,
                ])
                block_cache = None
                for time_index in range(3):
                    tokens = [
                        sequence[time_index] for sequence in batch
                    ]
                    arguments = [block, tokens]
                    if block_cache is not None:
                        arguments.append(block_cache)
                    step = self.nn.members["transformer_block_step"].fn(
                        arguments
                    )
                    block_cache = step["cache"]
                    numpy.testing.assert_allclose(
                        step["output"]._data,
                        full_block._data[:, time_index, :],
                        rtol=1e-10,
                        atol=1e-10,
                    )
        finally:
            set_backend("python")

    def test_gpu_token_sampling_stays_seeded_and_returns_language_lists(self):
        try:
            import numpy
        except ImportError:
            self.skipTest("NumPy is optional for the CPU-only test adapter")

        adapter = _NumpyCudaTestAdapter(numpy)
        try:
            with patch(
                "tensor.importlib.import_module",
                return_value=adapter,
            ):
                self.assertEqual(set_backend("gpu"), "gpu")
                self.nn.members["rand_seed"].fn([904])
                decoder = self.nn.members["sequential"].fn([[
                    self.nn.members["embedding_layer"].fn([12, 8]),
                    self.nn.members["positional_encoding_layer"].fn([12, 8]),
                    self.nn.members["transformer_block"].fn([
                        8, 2, 16, 0.0, True, True,
                    ]),
                    self.nn.members["linear_layer"].fn([8, 12]),
                ]])
                prompt = [[1, 3, 4], [2, 5]]
                options = [decoder, prompt, 4, 0, 0.8, 6, 0.9]
                self.nn.members["rand_seed"].fn([715])
                first = self.nn.members["generate_tokens"].fn(options)
                self.nn.members["rand_seed"].fn([715])
                second = self.nn.members["generate_tokens"].fn(options)
                self.assertEqual(first["tokens"], second["tokens"])
                self.assertEqual(len(first["tokens"]), 2)
                self.assertTrue(
                    all(
                        len(sequence) <= 4
                        and all(0 <= token < 12 for token in sequence)
                        for sequence in first["tokens"]
                    )
                )
        finally:
            set_backend("python")

    def test_gpu_beam_search_matches_python_token_ranking(self):
        try:
            import numpy
        except ImportError:
            self.skipTest("NumPy is optional for the CPU-only test adapter")

        self.addCleanup(set_backend, "python")
        script_path = (
            Path(__file__).resolve().parent.parent
            / "examples" / "transformer_generate_beam.ur"
        )
        cpu_output = io.StringIO()
        with contextlib.redirect_stdout(cpu_output):
            self.assertEqual(main([str(script_path)]), 0)

        gpu_output = io.StringIO()
        adapter = _NumpyCudaTestAdapter(numpy)
        with patch(
            "tensor.importlib.import_module",
            return_value=adapter,
        ):
            with contextlib.redirect_stdout(gpu_output):
                self.assertEqual(
                    main([str(script_path), "--backend=gpu"]), 0
                )
        cpu_tokens = next(
            line for line in cpu_output.getvalue().splitlines()
            if line.startswith("Beam token IDs:")
        )
        gpu_tokens = next(
            line for line in gpu_output.getvalue().splitlines()
            if line.startswith("Beam token IDs:")
        )
        self.assertEqual(gpu_tokens, cpu_tokens)
        self.assertIn("Beam candidates: 4", gpu_output.getvalue())

    def test_gpu_encoder_decoder_step_matches_full_cross_attention(self):
        try:
            import numpy
        except ImportError:
            self.skipTest("NumPy is optional for the CPU-only test adapter")

        adapter = _NumpyCudaTestAdapter(numpy)
        try:
            with patch(
                "tensor.importlib.import_module",
                return_value=adapter,
            ):
                self.assertEqual(set_backend("gpu"), "gpu")
                self.nn.members["rand_seed"].fn([811])
                model = self.nn.members["sequential"].fn([[
                    self.nn.members["embedding_layer"].fn([10, 4]),
                    self.nn.members["positional_encoding_layer"].fn([8, 4]),
                    self.nn.members["transformer_decoder_block"].fn([
                        4, 3, 2, 8, 0.0, True, True,
                    ]),
                    self.nn.members["linear_layer"].fn([4, 5]),
                ]])
                tokens = [[1, 2, 3], [4, 5, 0]]
                contexts = [
                    [
                        [0.2, -0.1, 0.3],
                        [0.5, 0.6, -0.2],
                        [0.0, 0.0, 0.0],
                    ],
                    [
                        [0.4, 0.2, -0.3],
                        [-0.1, 0.5, 0.6],
                        [0.0, 0.0, 0.0],
                    ],
                ]
                context_mask = [
                    [False, False, True],
                    [False, False, True],
                ]
                query_mask = [
                    [False, False, False],
                    [False, False, True],
                ]
                full = self.nn.members["forward_layers"].fn([
                    model, tokens, False, contexts, context_mask, query_mask,
                ])
                cache = None
                for position in range(3):
                    active = [True, position < 2]
                    current_tokens = [
                        tokens[index][position]
                        if active[index] else 0
                        for index in range(2)
                    ]
                    step = self.nn.members["encoder_decoder_step"].fn([
                        model, current_tokens, contexts, context_mask,
                        cache, active,
                    ])
                    cache = step["cache"]
                    for batch_index, is_active in enumerate(active):
                        if is_active:
                            numpy.testing.assert_allclose(
                                step["output"]._data[batch_index],
                                full._data[batch_index, position],
                                rtol=1e-10,
                                atol=1e-10,
                            )
                cross_cache = cache["block_caches"][0]["cross_cache"]
                self.assertIsInstance(
                    cross_cache["keys"][0], numpy.ndarray
                )
                self.assertIsInstance(
                    cross_cache["values"][1], numpy.ndarray
                )
        finally:
            set_backend("python")

    def test_gpu_softmax_fused_forward_and_backward_match_python(self):
        try:
            import numpy
        except ImportError:
            self.skipTest("NumPy is optional for the CPU-only test adapter")

        from autograd import GradTensor

        values = [
            [[1000.0, 999.0, -1000.0], [0.2, -0.4, 1.1]],
            [[-2.0, 0.5, 1.0], [4.0, 3.0, 2.0]],
        ]
        probe = [
            [[0.2, -0.5, 0.7], [0.8, -0.1, 0.4]],
            [[-0.3, 0.6, 0.9], [0.5, 0.2, -0.7]],
        ]
        adapter = _NumpyCudaTestAdapter(numpy)

        def run(backend):
            if backend == "gpu":
                with patch(
                    "tensor.importlib.import_module",
                    return_value=adapter,
                ):
                    self.assertEqual(set_backend("gpu"), "gpu")
            else:
                set_backend(backend)
            source = GradTensor(values, requires_grad=True)
            output = source.softmax().mul(probe)
            output.sum_all().backward()
            return (
                numpy.asarray(output._data),
                numpy.asarray(source.grad),
            )

        try:
            expected = run("python")
            actual = run("gpu")
            for actual_value, expected_value in zip(actual, expected):
                numpy.testing.assert_allclose(
                    actual_value,
                    expected_value,
                    rtol=1e-12,
                    atol=1e-12,
                )
        finally:
            set_backend("python")

    def test_gpu_attention_fused_softmax_matches_python_gradients(self):
        try:
            import numpy
        except ImportError:
            self.skipTest("NumPy is optional for the CPU-only test adapter")

        from autograd import GradTensor

        values = [
            [0.2, -0.1, 0.7, 0.3],
            [0.5, 0.4, -0.2, 0.1],
            [-0.3, 0.8, 0.2, -0.5],
        ]
        weight_values = (
            (numpy.arange(64, dtype=float).reshape(4, 4, 4) - 31.5) / 100.0
        )
        bias_values = (
            numpy.arange(16, dtype=float).reshape(4, 4) / 100.0 - 0.05
        )
        probe = [
            [0.4, -0.3, 0.7, 0.2],
            [-0.6, 0.1, 0.5, -0.2],
            [0.8, -0.4, 0.3, 0.6],
        ]
        adapter = _NumpyCudaTestAdapter(numpy)

        def run(backend):
            if backend == "gpu":
                with patch(
                    "tensor.importlib.import_module",
                    return_value=adapter,
                ):
                    self.assertEqual(set_backend("gpu"), "gpu")
            else:
                set_backend(backend)
            source = GradTensor(values, requires_grad=True)
            weights = [
                GradTensor(value.tolist(), requires_grad=True)
                for value in weight_values
            ]
            biases = [
                GradTensor(value.tolist(), requires_grad=True)
                for value in bias_values
            ]
            output = source.multihead_attention(
                weights,
                biases,
                heads=2,
                causal=True,
            ).mul(probe)
            output.sum_all().backward()
            return tuple(
                numpy.asarray(value)
                for value in (
                    output._data,
                    source.grad,
                    *(weight.grad for weight in weights),
                    *(bias.grad for bias in biases),
                )
            )

        try:
            expected = run("python")
            actual = run("gpu")
            for actual_value, expected_value in zip(actual, expected):
                numpy.testing.assert_allclose(
                    actual_value,
                    expected_value,
                    rtol=1e-11,
                    atol=1e-11,
                )
        finally:
            set_backend("python")

    def test_gpu_attention_long_sequence_backward_scale_matches_python(self):
        try:
            import numpy
        except ImportError:
            self.skipTest("NumPy is optional for the CPU-only test adapter")

        from autograd import GradTensor

        sequence = 257
        values = [
            [(index % 11 - 5) / 10.0, (index % 7 - 3) / 8.0]
            for index in range(sequence)
        ]
        probe = [
            [(index % 5 - 2) / 7.0, (index % 9 - 4) / 9.0]
            for index in range(sequence)
        ]
        weight_values = (
            numpy.asarray(
                [
                    [[0.9, 0.1], [-0.2, 0.8]],
                    [[0.7, -0.1], [0.2, 0.6]],
                    [[0.5, 0.3], [-0.4, 0.9]],
                    [[0.8, -0.2], [0.1, 0.7]],
                ],
                dtype=float,
            )
        )
        bias_values = numpy.zeros((4, 2), dtype=float)
        adapter = _NumpyCudaTestAdapter(numpy)

        def run(backend):
            if backend == "gpu":
                with patch(
                    "tensor.importlib.import_module",
                    return_value=adapter,
                ):
                    self.assertEqual(set_backend("gpu"), "gpu")
            else:
                set_backend(backend)
            source = GradTensor(values, requires_grad=True)
            weights = [
                GradTensor(value.tolist(), requires_grad=True)
                for value in weight_values
            ]
            biases = [
                GradTensor(value.tolist(), requires_grad=True)
                for value in bias_values
            ]
            output = source.multihead_attention(
                weights,
                biases,
                heads=1,
                causal=False,
            ).mul(probe)
            output.sum_all().backward()
            return tuple(
                numpy.asarray(value)
                for value in (
                    output._data,
                    source.grad,
                    *(weight.grad for weight in weights),
                    *(bias.grad for bias in biases),
                )
            )

        try:
            expected = run("python")
            actual = run("gpu")
            for actual_value, expected_value in zip(actual, expected):
                numpy.testing.assert_allclose(
                    actual_value,
                    expected_value,
                    rtol=1e-10,
                    atol=1e-10,
                )
        finally:
            set_backend("python")

    def test_gpu_linear_bias_relu_fusion_matches_separate_operations(self):
        try:
            import numpy
        except ImportError:
            self.skipTest("NumPy is optional for the CPU-only test adapter")

        from autograd import GradTensor

        values = [[1.0, -2.0, 0.5], [-1.0, 0.5, 2.0]]
        weights = [[0.5, -1.0, 0.2], [1.0, 0.4, -0.2]]
        biases = [-0.1, 0.2]
        probe = [[0.4, -0.8], [0.7, 0.3]]
        adapter = _NumpyCudaTestAdapter(numpy)

        def run(backend):
            if backend == "gpu":
                with patch(
                    "tensor.importlib.import_module",
                    return_value=adapter,
                ):
                    self.assertEqual(set_backend("gpu"), "gpu")
            else:
                set_backend(backend)
            source = GradTensor(values, requires_grad=True)
            weight = GradTensor(weights, requires_grad=True)
            bias = GradTensor(biases, requires_grad=True)
            affine = source.linear(
                weight,
                bias,
                fused_relu=(backend == "gpu"),
            )
            output = affine if backend == "gpu" else affine.relu()
            result = output.mul(probe)
            result.sum_all().backward()
            return tuple(
                numpy.asarray(value)
                for value in (
                    result._data,
                    source.grad,
                    weight.grad,
                    bias.grad,
                )
            )

        try:
            expected = run("python")
            actual = run("gpu")
            for actual_value, expected_value in zip(actual, expected):
                numpy.testing.assert_allclose(
                    actual_value,
                    expected_value,
                    rtol=1e-12,
                    atol=1e-12,
                )
        finally:
            set_backend("python")

    def test_gpu_linear_bias_residual_fusion_matches_separate_operations(self):
        try:
            import numpy
        except ImportError:
            self.skipTest("NumPy is optional for the CPU-only test adapter")

        from autograd import GradTensor

        values = [[1.0, -2.0, 0.5], [-1.0, 0.5, 2.0]]
        weights = [[0.5, -1.0, 0.2], [1.0, 0.4, -0.2]]
        biases = [-0.1, 0.2]
        addend_values = [[0.3, -0.5], [0.2, 0.7]]
        probe = [[0.4, -0.8], [0.7, 0.3]]
        adapter = _NumpyCudaTestAdapter(numpy)

        def run(backend):
            if backend == "gpu":
                with patch(
                    "tensor.importlib.import_module",
                    return_value=adapter,
                ):
                    self.assertEqual(set_backend("gpu"), "gpu")
            else:
                set_backend(backend)
            source = GradTensor(values, requires_grad=True)
            weight = GradTensor(weights, requires_grad=True)
            bias = GradTensor(biases, requires_grad=True)
            addend = GradTensor(addend_values, requires_grad=True)
            if backend == "gpu":
                output = source.linear_add(weight, bias, addend)
            else:
                output = source.linear(weight, bias).add(addend)
            result = output.mul(probe)
            result.sum_all().backward()
            return tuple(
                numpy.asarray(value)
                for value in (
                    result._data,
                    source.grad,
                    weight.grad,
                    bias.grad,
                    addend.grad,
                )
            )

        try:
            expected = run("python")
            actual = run("gpu")
            for actual_value, expected_value in zip(actual, expected):
                numpy.testing.assert_allclose(
                    actual_value,
                    expected_value,
                    rtol=1e-12,
                    atol=1e-12,
                )
        finally:
            set_backend("python")

    def test_gpu_transformer_zero_dropout_residual_epilogue_matches_python(self):
        try:
            import numpy
        except ImportError:
            self.skipTest("NumPy is optional for the CPU-only test adapter")

        from autograd import GradTensor

        adapter = _NumpyCudaTestAdapter(numpy)
        block = self.nn.members["transformer_block"].fn(
            [4, 2, 8, 0.0, True]
        )
        model = self.nn.members["sequential"].fn([[block]])
        parameters = self.nn.members["parameters"].fn([model])
        values = [
            [
                [0.2, -0.1, 0.4, 0.7],
                [0.5, 0.3, -0.2, 0.1],
                [-0.4, 0.8, 0.2, -0.3],
            ],
            [
                [-0.3, 0.6, 0.1, 0.5],
                [0.7, -0.2, 0.3, -0.1],
                [0.4, 0.2, -0.5, 0.9],
            ],
        ]
        probe = numpy.arange(24, dtype=float).reshape(2, 3, 4) / 17.0 - 0.4

        def run(backend):
            if backend == "gpu":
                with patch(
                    "tensor.importlib.import_module",
                    return_value=adapter,
                ):
                    self.assertEqual(set_backend("gpu"), "gpu")
            else:
                set_backend(backend)
            for parameter in parameters:
                parameter.zero_grad()
            source = GradTensor(values, requires_grad=True)
            output = self.nn.members["forward_layers"].fn(
                [model, source, True]
            )
            loss = output.mul(probe.tolist()).sum_all()
            loss.backward()
            return tuple(
                numpy.asarray(value)
                for value in (
                    output._data,
                    source.grad,
                    *(parameter.grad for parameter in parameters),
                )
            )

        try:
            expected = run("python")
            actual = run("gpu")
            for actual_value, expected_value in zip(actual, expected):
                numpy.testing.assert_allclose(
                    actual_value,
                    expected_value,
                    rtol=1e-10,
                    atol=1e-10,
                )
        finally:
            set_backend("python")

    def test_gpu_cross_entropy_losses_and_gradients_stay_on_array_backend(self):
        try:
            import numpy
        except ImportError:
            self.skipTest("NumPy is optional for the CPU-only test adapter")

        from autograd import GradTensor

        cases = (
            (
                [2.0, 0.0, -1.0],
                [0.0, 1.0, 0.0],
                1,
            ),
            (
                [[2.0, 0.0, -1.0], [0.0, 1.0, 2.0]],
                [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
                [0, 2],
            ),
            (
                [1000.0, -1000.0],
                [0.0, 1.0],
                1,
            ),
        )
        adapter = _NumpyCudaTestAdapter(numpy)
        with patch("tensor.importlib.import_module", return_value=adapter):
            try:
                for values, dense_targets, sparse_targets in cases:
                    set_backend("python")
                    dense_reference = GradTensor(values, requires_grad=True)
                    dense_reference_loss = dense_reference.cross_entropy(
                        dense_targets
                    )
                    dense_reference_value = dense_reference_loss.item()
                    dense_reference_loss.backward()
                    dense_reference_gradient = dense_reference.grad

                    sparse_reference = GradTensor(values, requires_grad=True)
                    sparse_reference_loss = (
                        sparse_reference.cross_entropy_indices(sparse_targets)
                    )
                    sparse_reference_value = sparse_reference_loss.item()
                    sparse_reference_loss.backward()
                    sparse_reference_gradient = sparse_reference.grad

                    set_backend("gpu")
                    dense = GradTensor(values, requires_grad=True)
                    dense_loss = dense.cross_entropy(dense_targets)
                    self.assertIsInstance(dense_loss._data, numpy.ndarray)
                    self.assertEqual(dense_loss._data.shape, ())
                    dense_loss.backward()
                    self.assertIsInstance(dense.grad, numpy.ndarray)

                    sparse = GradTensor(values, requires_grad=True)
                    sparse_loss = sparse.cross_entropy_indices(sparse_targets)
                    self.assertIsInstance(sparse_loss._data, numpy.ndarray)
                    self.assertEqual(sparse_loss._data.shape, ())
                    sparse_loss.backward()
                    self.assertIsInstance(sparse.grad, numpy.ndarray)

                    self.assertAlmostEqual(
                        dense_loss.item(), dense_reference_value, places=12
                    )
                    self.assertAlmostEqual(
                        sparse_loss.item(), sparse_reference_value, places=12
                    )
                    numpy.testing.assert_allclose(
                        dense.grad,
                        dense_reference_gradient,
                        rtol=1e-12,
                        atol=1e-12,
                    )
                    numpy.testing.assert_allclose(
                        sparse.grad,
                        sparse_reference_gradient,
                        rtol=1e-12,
                        atol=1e-12,
                    )
                    self.assertAlmostEqual(
                        dense_loss.item(), sparse_loss.item(), places=12
                    )
            finally:
                set_backend("python")

    def test_gpu_tensor_math_keeps_results_and_adam_state_on_array_backend(self):
        try:
            import numpy
        except ImportError:
            self.skipTest("NumPy is optional for the CPU-only test adapter")

        from autograd import GradTensor
        from tensor import Tensor

        adapter = _NumpyCudaTestAdapter(numpy)
        with patch("tensor.importlib.import_module", return_value=adapter):
            self.assertEqual(set_backend("gpu"), "gpu")
            try:
                plain = Tensor([[1.0, 2.0]]).matmul(Tensor([[3.0], [4.0]]))
                self.assertIsInstance(plain._data, numpy.ndarray)
                self.assertEqual(plain.to_list(), [[11.0]])
                zeros = Tensor.zeros([1, 2])
                ones = Tensor.ones([1, 2])
                self.assertIsInstance(zeros._data, numpy.ndarray)
                added = zeros.add(ones)
                self.assertIsInstance(added._data, numpy.ndarray)
                self.assertEqual(added.to_list(), [[1.0, 1.0]])
                added.set((0, 1), 3.0)
                self.assertEqual(float(added.get((0, 1))), 3.0)

                inputs = GradTensor([[1.0, 2.0]], requires_grad=True)
                weights = GradTensor(
                    [[3.0], [4.0]], requires_grad=True
                )
                prediction = inputs.matmul(weights).relu()
                loss = prediction.mse_loss([[0.0]])
                self.assertIsInstance(inputs.matmul(weights)._data, numpy.ndarray)
                loss.backward()
                self.assertIsInstance(weights.grad, numpy.ndarray)

                state = {}
                initial_value = weights._data.copy()
                initial_gradient = weights.grad.copy()
                weights.apply_adam(0.01, state)
                self.assertIsInstance(weights._data, numpy.ndarray)
                self.assertIsInstance(state["first"], numpy.ndarray)
                self.assertIsInstance(state["second"], numpy.ndarray)
                expected_first = 0.1 * initial_gradient
                expected_second = (
                    0.001 * initial_gradient * initial_gradient
                )
                expected_value = initial_value - 0.01 * expected_first / (
                    0.1 * (numpy.sqrt(expected_second / 0.001) + 1e-8)
                )
                numpy.testing.assert_allclose(
                    state["first"], expected_first, rtol=1e-12, atol=1e-12
                )
                numpy.testing.assert_allclose(
                    state["second"],
                    expected_second,
                    rtol=1e-12,
                    atol=1e-12,
                )
                numpy.testing.assert_allclose(
                    weights._data,
                    expected_value,
                    rtol=1e-12,
                    atol=1e-12,
                )

                resumed = GradTensor([[2.0], [3.0]], requires_grad=True)
                resumed.grad = numpy.ones((2, 1), dtype=float)
                loaded_state = {
                    "step": 1,
                    "first": [[0.1], [0.1]],
                    "second": [[0.2], [0.2]],
                }
                resumed.apply_adam(0.01, loaded_state)
                self.assertIsInstance(loaded_state["first"], numpy.ndarray)
                self.assertEqual(loaded_state["step"], 2)

                table = GradTensor(
                    [[0.0, 0.0], [1.0, 2.0], [3.0, 4.0]],
                    requires_grad=True,
                )
                embedded = table.embedding([1, 1, 2])
                embedded.backward([[1.0, 1.0]] * 3)
                self.assertEqual(
                    table.grad.tolist(),
                    [[0.0, 0.0], [2.0, 2.0], [1.0, 1.0]],
                )

                selected_source = GradTensor(
                    [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
                    requires_grad=True,
                )
                selected_source.select(1, axis=1).sum_all().backward()
                self.assertIsInstance(selected_source.grad, numpy.ndarray)
                self.assertEqual(
                    selected_source.grad.tolist(),
                    [[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
                )

                gathered_source = GradTensor(
                    [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
                    requires_grad=True,
                )
                gathered = gathered_source.index_select([2, 0, 2])
                self.assertIsInstance(gathered._data, numpy.ndarray)
                (gathered.mul([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
                 .sum_all().backward())
                self.assertIsInstance(gathered_source.grad, numpy.ndarray)
                self.assertEqual(
                    gathered_source.grad.tolist(),
                    [[3.0, 4.0], [0.0, 0.0], [6.0, 8.0]],
                )

                left = GradTensor([1.0, 2.0], requires_grad=True)
                right = GradTensor([3.0, 4.0], requires_grad=True)
                stacked = GradTensor.stack([left, right], axis=0)
                self.assertIsInstance(stacked._data, numpy.ndarray)
                self.assertEqual(stacked.data.tolist(), [[1.0, 2.0], [3.0, 4.0]])
                stacked.sum_all().backward()
                self.assertIsInstance(left.grad, numpy.ndarray)
                self.assertIsInstance(right.grad, numpy.ndarray)
                self.assertEqual(left.grad.tolist(), [1.0, 1.0])
                self.assertEqual(right.grad.tolist(), [1.0, 1.0])

                reduction_source = GradTensor(
                    [1.0, 3.0], requires_grad=True
                )
                reduction = reduction_source.sum_all()
                self.assertIsInstance(reduction._data, numpy.ndarray)
                self.assertEqual(reduction._data.shape, ())
                self.assertEqual(reduction.item(), 4.0)
                reduction.backward()
                self.assertEqual(
                    reduction_source.grad.tolist(), [1.0, 1.0]
                )

                mse_source = GradTensor([1.0, 3.0], requires_grad=True)
                mse = mse_source.mse_loss([0.0, 1.0])
                self.assertIsInstance(mse._data, numpy.ndarray)
                self.assertEqual(mse._data.shape, ())
                self.assertEqual(mse.item(), 2.5)
                mse.backward()
                self.assertEqual(
                    mse_source.grad.tolist(), [1.0, 2.0]
                )

                mean_source = GradTensor([2.0, 4.0], requires_grad=True)
                mean = mean_source.mean()
                self.assertIsInstance(mean._data, numpy.ndarray)
                self.assertEqual(mean._data.shape, ())
                self.assertEqual(mean.item(), 3.0)
                mean.backward()
                self.assertEqual(
                    mean_source.grad.tolist(), [0.5, 0.5]
                )

                bce_source = GradTensor([0.0, 0.0], requires_grad=True)
                bce = bce_source.binary_cross_entropy([0.0, 1.0])
                self.assertIsInstance(bce._data, numpy.ndarray)
                self.assertEqual(bce._data.shape, ())
                self.assertAlmostEqual(bce.item(), math.log(2.0))
                bce.backward()
                self.assertEqual(
                    bce_source.grad.tolist(), [0.25, -0.25]
                )

                scalar_source = GradTensor(2.0, requires_grad=True)
                scalar_source.add([1.0, 2.0]).sum_all().backward()
                self.assertIsInstance(scalar_source.grad, numpy.ndarray)
                self.assertEqual(scalar_source.grad.shape, ())
                self.assertEqual(float(scalar_source.grad), 2.0)
            finally:
                set_backend("python")

    def test_native_backend_trains_and_evaluates_lazy_mnist(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("NumPy is needed only as the comparison backend")
        try:
            set_backend("native")
        except RuntimeErrorUray as error:
            self.skipTest(str(error))

        data = self._load()
        results = []
        for backend in ("numpy", "native"):
            set_backend(backend)
            self.nn.members["rand_seed"].fn([17])
            model = self.nn.members["mlp"].fn([
                [784, 64, 10], "relu", "softmax"
            ])
            self.nn.members["rand_seed"].fn([29])
            history = self.nn.members["train"].fn([
                model,
                data["train"]["X"],
                data["train"]["Y"],
                2,
                0.01,
                2,
                "cce",
                "adam",
                False,
            ])
            metrics = self.nn.members["evaluate"].fn([
                model,
                data["test"]["X"],
                data["test"]["Y"],
                "cce",
            ])
            predictions = self.nn.members["predict"].fn([
                model, data["test"]["X"], 1
            ])
            results.append((history, metrics, predictions))

        for native_value, numpy_value in zip(results[1][0], results[0][0]):
            self.assertAlmostEqual(native_value, numpy_value, places=5)
        self.assertAlmostEqual(results[1][1][0], results[0][1][0], places=5)
        self.assertEqual(results[1][1][1], results[0][1][1])
        self.assertEqual(len(results[1][2]), 1)
        self.assertEqual(len(results[1][2][0]), 10)


if __name__ == "__main__":
    unittest.main()
