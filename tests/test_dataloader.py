import contextlib
import io
from pathlib import Path
import tempfile
import unittest

from errors import RuntimeErrorUray
from main import main
from modules import ModuleRegistry
from mnist import MNISTView, _MNISTStorage
from native_backend import _dataset_buffers
from tensor import set_backend


class DataLoaderTests(unittest.TestCase):
    def setUp(self):
        set_backend("python")

    def tearDown(self):
        set_backend("python")

    def test_batches_are_lazy_paired_and_keep_final_partial_batch(self):
        X = [[float(index)] for index in range(5)]
        Y = [[float(index * 10)] for index in range(5)]
        loader = ModuleRegistry().get("nn").members["dataloader"].fn([
            X, Y, 2, False,
        ])

        batches = iter(loader)
        first = next(batches)
        self.assertEqual(first["X"], [[0.0], [1.0]])
        self.assertEqual(first["Y"], [[0.0], [10.0]])
        self.assertEqual(first["indices"], [0, 1])
        self.assertEqual(len(loader), 3)
        remaining = list(batches)
        self.assertEqual([len(batch["X"]) for batch in remaining], [2, 1])

    def test_shuffle_is_seeded_and_drop_last_drops_only_tail(self):
        X = [[index] for index in range(20)]
        Y = [[index] for index in range(20)]
        first = ModuleRegistry().get("nn").members["dataloader"].fn([
            X, Y, 4, True, 91, True,
        ])
        second = ModuleRegistry().get("nn").members["dataloader"].fn([
            X, Y, 4, True, 91, True,
        ])

        first_order = [index for batch in first for index in batch["indices"]]
        second_order = [index for batch in second for index in batch["indices"]]
        self.assertEqual(first_order, second_order)
        self.assertEqual(len(first_order), 20)

        tail_loader = ModuleRegistry().get("nn").members["dataloader"].fn([
            X[:5], Y[:5], 2, False, 91, True,
        ])
        self.assertEqual(len(tail_loader), 2)
        self.assertEqual(
            sum(len(batch["X"]) for batch in tail_loader), 4
        )

    def test_language_for_loop_and_train_evaluate_accept_loader(self):
        source = (
            "import nn\n"
            "X = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]\n"
            "Y = [[0.0], [1.0], [1.0], [0.0]]\n"
            "loader = nn.dataloader(X, Y, 3, false, 19)\n"
            "batches = 0\n"
            "samples = 0\n"
            "for batch in loader {\n"
            "    batches = batches + 1\n"
            "    samples = samples + len(batch.X)\n"
            "}\n"
            "nn.rand_seed(13)\n"
            'model = nn.mlp([2, 4, 1], "relu", "sigmoid")\n'
            'history = nn.train(model, loader, 2, 0.01, "bce", "adam")\n'
            'metrics = nn.evaluate(model, loader, "bce")\n'
            'print(batches, samples, len(history), metrics[1] >= 0.0)\n'
        )
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "dataloader.ur"
            script.write_text(source, encoding="utf-8")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                status = main([str(script)])

        self.assertEqual(status, 0)
        self.assertEqual(output.getvalue(), "2 4 2 true\n")

    def test_dataloader_rejects_mismatched_data_and_bad_batch_size(self):
        builtin = ModuleRegistry().get("nn").members["dataloader"].fn
        with self.assertRaisesRegex(RuntimeErrorUray, "разной длины"):
            builtin([[[1.0]], [], 2])
        with self.assertRaisesRegex(RuntimeErrorUray, "batch_size"):
            builtin([[[1.0]], [[1.0]], 0])

    def test_split_is_reproducible_disjoint_and_keeps_pairs_aligned(self):
        X = [[float(index)] for index in range(10)]
        Y = [[float(index * 10)] for index in range(10)]
        split = ModuleRegistry().get("nn").members["split"].fn([
            X, Y, 0.2, 0.2, 19,
        ])
        again = ModuleRegistry().get("nn").members["split"].fn([
            X, Y, 0.2, 0.2, 19,
        ])

        self.assertEqual(
            [split[name]["indices"] for name in ("train", "validation", "test")],
            [again[name]["indices"] for name in ("train", "validation", "test")],
        )
        self.assertEqual(
            [split[name]["count"] for name in ("train", "validation", "test")],
            [6, 2, 2],
        )
        all_indices = []
        for name in ("train", "validation", "test"):
            part = split[name]
            all_indices.extend(part["indices"])
            self.assertEqual(
                part["X"],
                [[float(index)] for index in part["indices"]],
            )
            self.assertEqual(
                part["Y"],
                [[float(index * 10)] for index in part["indices"]],
            )
        self.assertEqual(sorted(all_indices), list(range(10)))

    def test_split_can_preserve_order_and_keeps_mnist_views_lazy(self):
        X = [[index] for index in range(5)]
        Y = [[index] for index in range(5)]
        ordered = ModuleRegistry().get("nn").members["split"].fn([
            X, Y, 0.2, 0.2, 42, False,
        ])
        self.assertEqual(ordered["test"]["indices"], [0])
        self.assertEqual(ordered["validation"]["indices"], [1])
        self.assertEqual(ordered["train"]["indices"], [2, 3, 4])

        storage = _MNISTStorage(
            bytes(range(20)), bytes(range(5)), 5, 2, 2,
        )
        images = MNISTView(storage, "images")
        labels = MNISTView(storage, "labels")
        views = ModuleRegistry().get("nn").members["split"].fn([
            images, labels, 0.2, 0.2, 42, False,
        ])
        train = views["train"]
        self.assertIsInstance(train["X"], MNISTView)
        self.assertIs(train["X"].storage, storage)
        self.assertEqual(train["X"].indices, [2, 3, 4])
        self.assertEqual(train["Y"].indices, [2, 3, 4])
        self.assertEqual(train["X"].sample(0), [8 / 255, 9 / 255, 10 / 255, 11 / 255])
        self.assertEqual(train["Y"].sample(0)[2], 1.0)
        buffers = _dataset_buffers(train["X"], train["Y"], train["count"])
        self.assertEqual(buffers["references"][0], bytes(range(8, 20)))
        self.assertEqual(buffers["references"][1], bytes([2, 3, 4]))

    def test_transforms_run_lazily_for_features_and_labels(self):
        X = [
            [[-1.0, 0.5], [1.5, 3.0]],
            [[0.0, 1.0], [2.0, 4.0]],
        ]
        Y = [[0], [2]]
        transforms = {
            "X": [
                {"kind": "scale", "factor": 2.0},
                {"kind": "clip", "min": 0.0, "max": 2.0},
                {"kind": "flatten"},
            ],
            "Y": [{"kind": "one_hot", "classes": 3}],
        }
        loader = ModuleRegistry().get("nn").members["dataloader"].fn([
            X, Y, 2, False, 42, False, transforms,
        ])

        batch = next(iter(loader))
        self.assertEqual(batch["X"], [[0.0, 1.0, 2.0, 2.0], [0.0, 2.0, 2.0, 2.0]])
        self.assertEqual(batch["Y"], [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        self.assertEqual(X[0], [[-1.0, 0.5], [1.5, 3.0]])
        self.assertEqual(len(loader.X), 2)

    def test_normalize_transform_uses_feature_statistics(self):
        X = [[1.0, 5.0], [3.0, 9.0]]
        Y = [[0.0], [1.0]]
        loader = ModuleRegistry().get("nn").members["dataloader"].fn([
            X, Y, 2, False, 42, False,
            {"X": [{"kind": "normalize", "mean": [2.0, 7.0], "std": [1.0, 2.0]}]},
        ])
        self.assertEqual(next(iter(loader))["X"], [[-1.0, -1.0], [1.0, 1.0]])

    def test_transformed_loader_views_work_with_sequential_training(self):
        nn = ModuleRegistry().get("nn").members
        X = [[0.0], [1.0], [0.25], [0.75]]
        Y = [[0], [1], [0], [1]]
        loader = nn["dataloader"].fn([
            X, Y, 2, False, 42, False,
            {"Y": [{"kind": "one_hot", "classes": 2}]},
        ])
        model = nn["sequential"].fn([[
            nn["linear_layer"].fn([1, 2]),
        ]])
        history = nn["train_layers"].fn([
            model, loader.X, loader.Y, 1, 0.01, 2, "cce", "sgd", False,
        ])
        metrics = nn["evaluate_layers"].fn([
            model, loader.X, loader.Y, "cce",
        ])
        self.assertEqual(len(history), 1)
        self.assertGreaterEqual(metrics[0], 0.0)
        self.assertGreaterEqual(metrics[1], 0.0)

    def test_transform_errors_are_reported_clearly(self):
        builtin = ModuleRegistry().get("nn").members["dataloader"].fn
        with self.assertRaisesRegex(RuntimeErrorUray, "неизвестное преобразование"):
            builtin([
                [[1.0]], [[0.0]], 1, False, 42, False,
                {"X": [{"kind": "unknown"}]},
            ])
        loader = builtin([
            [[1.0]], [[3.0]], 1, False, 42, False,
            {"Y": [{"kind": "one_hot", "classes": 2}]},
        ])
        with self.assertRaisesRegex(RuntimeErrorUray, "вне диапазона"):
            next(iter(loader))

    def test_language_split_transform_and_loader_training_integration(self):
        source = (
            "import nn\n"
            "X = [[0.0], [0.25], [0.75], [1.0]]\n"
            "Y = [[0], [1], [1], [0]]\n"
            "parts = nn.split(X, Y, 0.25, 0.25, 11, false)\n"
            "transforms = {\n"
            '  "X": [{"kind": "scale", "factor": 2.0}, '
            '{"kind": "clip", "min": 0.0, "max": 1.0}],\n'
            '  "Y": [{"kind": "one_hot", "classes": 2}]\n'
            "}\n"
            'train = nn.dataloader(parts["train"]["X"], parts["train"]["Y"], 2, false, 11, false, transforms)\n'
            "batch_size = 0\n"
            "for batch in train {\n"
            "    batch_size = len(batch.X)\n"
            "    break\n"
            "}\n"
            'model = nn.mlp([1, 2], "relu", "softmax")\n'
            'history = nn.train(model, train, 1, 0.01, "cce", "sgd")\n'
            'metrics = nn.evaluate(model, train, "cce")\n'
            'print(parts["train"]["count"], batch_size, len(history), metrics[1] >= 0.0)\n'
        )
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "split_transforms.ur"
            script.write_text(source, encoding="utf-8")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                status = main([str(script)])
        self.assertEqual(status, 0)
        self.assertEqual(output.getvalue(), "2 2 1 true\n")

    def test_split_rejects_invalid_ratios_and_empty_train(self):
        builtin = ModuleRegistry().get("nn").members["split"].fn
        X = [[0.0], [1.0], [2.0]]
        Y = [[0.0], [1.0], [2.0]]
        with self.assertRaisesRegex(RuntimeErrorUray, "сумма"):
            builtin([X, Y, 0.6, 0.5])
        with self.assertRaisesRegex(RuntimeErrorUray, "пустую train"):
            builtin([X[:2], Y[:2], 0.1, 0.1])


if __name__ == "__main__":
    unittest.main()
