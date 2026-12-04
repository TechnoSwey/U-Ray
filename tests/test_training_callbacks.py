import importlib.util
import contextlib
import io
import os
import tempfile
import unittest

from errors import RuntimeErrorUray
from main import main
from modules import ModuleRegistry
from tensor import set_backend
from values import DictValue


class TrainingCallbackTests(unittest.TestCase):
    def tearDown(self):
        set_backend("python")

    @staticmethod
    def _options(X, Y, checkpoint):
        options = DictValue()
        options["validation_X"] = X
        options["validation_Y"] = Y
        options["patience"] = 2
        options["min_delta"] = 1_000_000.0
        options["lr_patience"] = 1
        options["lr_factor"] = 0.5
        options["min_lr"] = 0.0025
        options["checkpoint"] = checkpoint
        return options

    def _run_backend(self, backend):
        set_backend(backend)
        nn = ModuleRegistry().get("nn").members
        X = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
        Y = [[0.0], [1.0], [1.0], [0.0]]
        nn["rand_seed"].fn([5])
        model = nn["mlp"].fn([[2, 4, 1], "relu", "sigmoid"])

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = os.path.join(directory, "best-model.json")
            result = nn["train"].fn([
                model, X, Y, 8, 0.01, 2, "bce", "adam", False,
                self._options(X, Y, checkpoint),
            ])

            self.assertIsInstance(result, DictValue)
            self.assertTrue(os.path.isfile(checkpoint))
            self.assertEqual(result["epochs_run"], 3)
            self.assertEqual(result["best_epoch"], 1)
            self.assertTrue(result["stopped_early"])
            self.assertEqual(len(result["train_loss"]), 3)
            self.assertEqual(len(result["validation_loss"]), 3)
            self.assertEqual(result["learning_rates"], [0.01, 0.01, 0.005])

            restored = nn["load"].fn([checkpoint])
            current_metrics = nn["evaluate"].fn([model, X, Y, "bce"])
            checkpoint_metrics = nn["evaluate"].fn([restored, X, Y, "bce"])
            self.assertEqual(current_metrics, checkpoint_metrics)
            self.assertAlmostEqual(
                current_metrics[0], result["best_validation_loss"]
            )
            self.assertEqual(os.listdir(directory), ["best-model.json"])

    def test_early_stopping_scheduler_and_best_checkpoint_all_cpu_backends(self):
        tested = ["python"]
        self._run_backend("python")

        for backend in ("native", "numpy"):
            if backend == "numpy" and importlib.util.find_spec("numpy") is None:
                continue
            try:
                set_backend(backend)
            except (ImportError, OSError, RuntimeErrorUray):
                # Optional backends may be unavailable on a developer machine.
                continue
            self._run_backend(backend)
            tested.append(backend)

        self.assertIn("python", tested)

    def test_sequential_training_uses_same_callbacks_and_layer_checkpoint(self):
        tested = ["python"]
        for backend in ("python", "native", "numpy"):
            if backend == "numpy" and importlib.util.find_spec("numpy") is None:
                continue
            try:
                set_backend(backend)
            except (ImportError, OSError, RuntimeErrorUray):
                continue

            nn = ModuleRegistry().get("nn").members
            X = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
            Y = [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]]
            model = nn["sequential"].fn([[
                nn["linear_layer"].fn([2, 4]),
                nn["batch_norm_layer"].fn([4]),
                nn["activation_layer"].fn(["tanh"]),
                nn["linear_layer"].fn([4, 2]),
            ]])

            with tempfile.TemporaryDirectory() as directory:
                checkpoint = os.path.join(directory, "best-layers.json")
                options = self._options(X, Y, checkpoint)
                result = nn["train_layers"].fn([
                    model, X, Y, 8, 0.1, 4, "cce", "adam", False,
                    None, options,
                ])
                restored = nn["load_layers"].fn([checkpoint])
                current_metrics = nn["evaluate_layers"].fn([
                    model, X, Y, "cce",
                ])
                checkpoint_metrics = nn["evaluate_layers"].fn([
                    restored, X, Y, "cce",
                ])

            self.assertEqual(result["epochs_run"], 3)
            self.assertEqual(result["best_epoch"], 1)
            self.assertTrue(result["stopped_early"])
            self.assertEqual(result["learning_rates"], [0.1, 0.1, 0.05])
            self.assertEqual(current_metrics, checkpoint_metrics)
            tested.append(backend)

        self.assertIn("python", tested)

    def test_training_options_validate_validation_pair_and_scheduler(self):
        set_backend("python")
        nn = ModuleRegistry().get("nn").members
        X = [[0.0], [1.0]]
        Y = [[0.0], [1.0]]
        model = nn["mlp"].fn([[1, 1], "sigmoid"])

        missing_validation = DictValue()
        missing_validation["patience"] = 2
        with self.assertRaisesRegex(RuntimeErrorUray, "validation_X"):
            nn["train"].fn([
                model, X, Y, 1, 0.01, 1, "bce", "sgd", False,
                missing_validation,
            ])

        invalid_factor = DictValue()
        invalid_factor["validation_X"] = X
        invalid_factor["validation_Y"] = Y
        invalid_factor["lr_patience"] = 1
        invalid_factor["lr_factor"] = 1.0
        with self.assertRaisesRegex(RuntimeErrorUray, "lr_factor"):
            nn["train"].fn([
                model, X, Y, 1, 0.01, 1, "bce", "sgd", False,
                invalid_factor,
            ])

        bad_shapes = DictValue()
        bad_shapes["validation_X"] = [[0.0, 1.0], [1.0, 0.0]]
        bad_shapes["validation_Y"] = Y
        with self.assertRaisesRegex(RuntimeErrorUray, "ширина X"):
            nn["train"].fn([
                model, X, Y, 1, 0.01, 1, "bce", "sgd", False,
                bad_shapes,
            ])

    def test_validation_only_run_keeps_legacy_history_when_options_omitted(self):
        set_backend("python")
        nn = ModuleRegistry().get("nn").members
        X = [[0.0], [1.0]]
        Y = [[0.0], [1.0]]
        model = nn["mlp"].fn([[1, 1], "sigmoid"])
        legacy = nn["train"].fn([
            model, X, Y, 1, 0.01, 2, "bce", "sgd", False,
        ])
        self.assertIsInstance(legacy, list)

    def test_options_work_through_uray_parser_and_static_checker(self):
        source = (
            "import nn\n"
            "X = [[0.0], [1.0]]\n"
            "Y = [[0.0], [1.0]]\n"
            'model = nn.mlp([1, 1], "sigmoid")\n'
            "loader = nn.dataloader(X, Y, 1, false)\n"
            "options = {\n"
            '  "validation_X": X,\n'
            '  "validation_Y": Y,\n'
            '  "patience": 1,\n'
            '  "min_delta": 1000000.0\n'
            "}\n"
            'history = nn.train(model, loader, 4, 0.01, "bce", "sgd", false, options)\n'
            'sequential = nn.sequential([nn.linear_layer(1, 1), nn.activation_layer("sigmoid")])\n'
            'layer_history = nn.train_layers(sequential, X, Y, 4, 0.01, 1, "bce", "sgd", false, [1], options)\n'
            'print(history["epochs_run"], history["best_epoch"], history["stopped_early"], layer_history["epochs_run"], layer_history["best_epoch"], layer_history["stopped_early"])\n'
        )
        with tempfile.TemporaryDirectory() as directory:
            script = os.path.join(directory, "callbacks.ur")
            with open(script, "w", encoding="utf-8") as source_file:
                source_file.write(source)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                status = main([script])

        self.assertEqual(status, 0)
        self.assertEqual(output.getvalue(), "2 1 true 2 1 true\n")


if __name__ == "__main__":
    unittest.main()
