import contextlib
import importlib
import io
import math
import os
from pathlib import Path
import tempfile
import unittest

from main import main
from tensor import get_backend, set_backend, set_gpu_float_dtype
from values import DictValue


class OptionalGpuSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.cupy = importlib.import_module("cupy")
            if cls.cupy.cuda.runtime.getDeviceCount() < 1:
                raise RuntimeError("CUDA-устройство не найдено")
        except Exception as error:
            raise unittest.SkipTest(f"реальный GPU недоступен: {error}")

    def tearDown(self):
        set_backend("python")

    def test_small_mlp_train_evaluate_on_real_gpu(self):
        source = (
            "import nn\n"
            "nn.rand_seed(17)\n"
            'model = nn.mlp([2, 4, 1], "relu", "sigmoid")\n'
            "X = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]\n"
            "Y = [[0.0], [1.0], [1.0], [0.0]]\n"
            'nn.train(model, X, Y, 2, 0.01, 4, "bce", "adam")\n'
            'metrics = nn.evaluate(model, X, Y, "bce")\n'
            'print("GPU smoke completed:", metrics[1] >= 0.0)\n'
        )
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "gpu_smoke.ur"
            script.write_text(source, encoding="utf-8")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                status = main([str(script), "--backend=gpu"])

        self.assertEqual(status, 0)
        self.assertIn("GPU smoke completed: true", output.getvalue())

    def test_autograd_and_adam_keep_arrays_on_cuda_device(self):
        from autograd import GradTensor

        self.assertEqual(set_backend("gpu"), "gpu")
        inputs = GradTensor([[1.0, 2.0]], requires_grad=True)
        weights = GradTensor([[3.0], [4.0]], requires_grad=True)
        prediction = inputs.matmul(weights).relu()
        self.assertIsInstance(prediction._data, self.cupy.ndarray)
        prediction.mse_loss([[0.0]]).backward()
        self.assertIsInstance(weights.grad, self.cupy.ndarray)

        state = {}
        weights.apply_adam(0.01, state)
        self.assertIsInstance(weights._data, self.cupy.ndarray)
        self.assertIsInstance(state["first"], self.cupy.ndarray)
        self.assertIsInstance(state["second"], self.cupy.ndarray)

    def test_embedding_and_linear_initializers_create_cuda_arrays(self):
        from modules import ModuleRegistry

        self.assertEqual(set_backend("gpu"), "gpu")
        set_gpu_float_dtype("float32")
        nn = ModuleRegistry().get("nn")
        nn.members["rand_seed"].fn([205])

        embedding = nn.members["embedding_layer"].fn([256, 64])
        linear = nn.members["linear_layer"].fn([64, 128])

        self.assertIsInstance(embedding["W"]._data, self.cupy.ndarray)
        self.assertIsInstance(linear["W"]._data, self.cupy.ndarray)
        self.assertEqual(embedding["W"]._data.dtype, self.cupy.float32)
        self.assertEqual(linear["W"]._data.dtype, self.cupy.float32)

    def test_binary_adamw_checkpoint_round_trips_cuda_arrays(self):
        from modules import ModuleRegistry

        self.assertEqual(set_backend("gpu"), "gpu")
        set_gpu_float_dtype("float32")
        nn = ModuleRegistry().get("nn")

        def make_model(seed):
            nn.members["rand_seed"].fn([seed])
            return nn.members["sequential"].fn([[
                nn.members["linear_layer"].fn([2, 2]),
            ]])

        model = make_model(206)
        state = nn.members["adam_state_init"].fn([model, "adamw", 0.01])
        options = DictValue()
        options["adam_state"] = state
        options["mixed_precision"] = "float16"
        nn.members["train_layers"].fn([
            model,
            [[0.2, -0.4], [0.7, 0.1]],
            [[0.0, 1.0], [1.0, 0.0]],
            1,
            0.01,
            2,
            "mse",
            "adamw",
            False,
            None,
            options,
        ])
        metadata = DictValue()
        metadata["next_shard"] = 3

        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "adamw.npz")
            nn.members["adam_checkpoint_save_binary"].fn([
                model, state, path, metadata,
            ])
            restored_model = make_model(207)
            restored = nn.members["adam_checkpoint_load_binary"].fn([
                restored_model, path,
            ])

        restored_state = restored["optimizer_state"]
        self.assertEqual(restored["metadata"]["next_shard"], 3)
        self.assertIsInstance(
            restored_model["layers"][0]["W"]._data,
            self.cupy.ndarray,
        )
        self.assertIsInstance(
            restored_state["states"][0]["first"],
            self.cupy.ndarray,
        )
        self.assertEqual(restored_state["step"], state["step"])

    def test_adamw_weight_decay_uses_cuda_arrays(self):
        from autograd import GradTensor

        self.assertEqual(set_backend("gpu"), "gpu")
        parameter = GradTensor([1.0, -2.0], requires_grad=True)
        parameter.mul([0.5, -0.25]).sum_all().backward()
        state = {}
        parameter.apply_adam(0.1, state, weight_decay=0.2)

        self.assertIsInstance(parameter._data, self.cupy.ndarray)
        self.assertIsInstance(state["first"], self.cupy.ndarray)
        self.assertIsInstance(state["second"], self.cupy.ndarray)
        self.cupy.testing.assert_allclose(
            parameter._data,
            self.cupy.asarray([0.88, -1.86], dtype=self.cupy.float64),
            rtol=1e-6,
            atol=1e-6,
        )

    def test_float16_mixed_precision_keeps_fp32_master_state(self):
        import autograd
        from modules import ModuleRegistry

        self.assertEqual(set_backend("gpu"), "gpu")
        set_gpu_float_dtype("float32")
        nn = ModuleRegistry().get("nn")
        nn.members["rand_seed"].fn([204])
        model = nn.members["sequential"].fn([[
            nn.members["linear_layer"].fn([2, 2]),
        ]])
        state = nn.members["adam_state_init"].fn([model])
        options = DictValue()
        options["adam_state"] = state
        options["mixed_precision"] = "float16"
        options["loss_scale"] = 128.0
        history = nn.members["train_layers"].fn([
            model,
            [[0.2, -0.4], [0.7, 0.1]],
            [[0.0, 1.0], [1.0, 0.0]],
            1,
            0.01,
            2,
            "mse",
            "adam",
            False,
            None,
            options,
        ])
        self.assertTrue(all(math.isfinite(value) for value in history))
        self.assertEqual(model["layers"][0]["W"]._data.dtype, self.cupy.float32)
        self.assertEqual(state["states"][0]["first"].dtype, self.cupy.float32)
        self.assertIsNone(autograd._MIXED_PRECISION_NAME)

    def test_bfloat16_mixed_precision_on_supported_gpu(self):
        from autograd import set_mixed_precision_dtype

        capability = int(
            str(self.cupy.cuda.Device().compute_capability).replace(".", "")
        )
        if capability < 80:
            self.skipTest("BF16 требует compute capability 8.0+")
        self.assertEqual(set_backend("gpu"), "gpu")
        previous_dtype = set_mixed_precision_dtype("bfloat16")
        set_mixed_precision_dtype(previous_dtype)

    def test_gpu_backend_runs_multiple_architectures_on_real_gpu(self):
        root = Path(__file__).resolve().parent.parent
        cases = (
            (
                root / "tests" / "autograd_cnn_trainer.ur",
                "CNN predictions: true",
            ),
            (
                root / "examples" / "embedding_transformer.ur",
                "Training epochs: 2",
            ),
            (
                root / "examples" / "transformer_sequence.ur",
                "Evaluation loss:",
            ),
            (
                root / "examples" / "transformer_generate_greedy.ur",
                "Greedy generated token IDs:",
            ),
            (
                root / "examples" / "transformer_generate_sampling.ur",
                "Sampled token IDs:",
            ),
            (
                root / "examples" / "transformer_generate_beam.ur",
                "Beam token IDs:",
            ),
            (
                root / "examples" / "encoder_decoder_variable_decode.ur",
                "Encoder-decoder output shape:",
            ),
            (
                root / "examples" / "recurrent_sequence.ur",
                "Masked sequence loss:",
            ),
            (
                root / "examples" / "diffusion_train.ur",
                "Diffusion noise loss decreased: true",
            ),
            (
                root / "examples" / "llm_training_primitives.ur",
                "Adam step after restore: 1",
            ),
        )
        previous_directory = os.getcwd()
        try:
            with tempfile.TemporaryDirectory() as directory:
                os.chdir(directory)
                for script, expected_output in cases:
                    with self.subTest(script=script.name):
                        output = io.StringIO()
                        errors = io.StringIO()
                        with contextlib.redirect_stdout(output):
                            with contextlib.redirect_stderr(errors):
                                status = main([
                                    str(script), "--backend=gpu",
                                ])
                        self.assertEqual(
                            status,
                            0,
                            msg=f"{errors.getvalue()}\n{output.getvalue()}",
                        )
                        self.assertEqual(get_backend(), "gpu")
                        self.assertIn(expected_output, output.getvalue())
                        set_backend("python")
        finally:
            os.chdir(previous_directory)
            set_backend("python")


if __name__ == "__main__":
    unittest.main()
