import contextlib
import importlib
import io
from pathlib import Path
import tempfile
import unittest

from main import main
from tensor import set_backend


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


if __name__ == "__main__":
    unittest.main()
