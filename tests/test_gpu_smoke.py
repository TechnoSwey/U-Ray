import contextlib
import importlib
import io
import os
from pathlib import Path
import tempfile
import unittest

from main import main
from tensor import get_backend, set_backend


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
