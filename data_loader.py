"""Lazy mini-batch iteration for U-Ray datasets."""

import math
import random

from errors import RuntimeErrorUray
from mnist import MNISTView
from values import DictValue


def _sample(dataset, index):
    sample = getattr(dataset, "sample", None)
    if callable(sample):
        return sample(index)
    return dataset[index]


def _as_mapping(value, name):
    if isinstance(value, DictValue):
        return dict(value.items())
    if isinstance(value, dict):
        return value
    raise ValueError(f"{name} должен быть словарём")


def _number(value, name):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} должен быть числом")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} должен быть конечным числом")
    return value


def _normalize_specifications(transforms):
    if transforms is None:
        return {"X": (), "Y": ()}
    by_target = _as_mapping(transforms, "transforms")
    unknown_targets = set(by_target) - {"X", "Y"}
    if unknown_targets:
        raise ValueError(
            "transforms поддерживает только ключи 'X' и 'Y'"
        )

    result = {"X": (), "Y": ()}
    for target, entries in by_target.items():
        if not isinstance(entries, list):
            raise ValueError(f"transforms.{target} должен быть списком")
        normalized = []
        for position, raw_spec in enumerate(entries):
            spec = _as_mapping(
                raw_spec, f"transforms.{target}[{position}]"
            )
            kind = spec.get("kind")
            if not isinstance(kind, str):
                raise ValueError(
                    f"transforms.{target}[{position}].kind должен быть строкой"
                )

            if kind == "flatten":
                allowed = {"kind"}
                normalized.append((kind,))
            elif kind == "scale":
                allowed = {"kind", "factor"}
                if "factor" not in spec:
                    raise ValueError("transform scale требует factor")
                normalized.append((kind, _number(spec["factor"], "factor")))
            elif kind == "clip":
                allowed = {"kind", "min", "max"}
                if "min" not in spec or "max" not in spec:
                    raise ValueError("transform clip требует min и max")
                lower = _number(spec["min"], "clip.min")
                upper = _number(spec["max"], "clip.max")
                if lower > upper:
                    raise ValueError("clip.min не может быть больше clip.max")
                normalized.append((kind, lower, upper))
            elif kind == "normalize":
                allowed = {"kind", "mean", "std"}
                if "mean" not in spec or "std" not in spec:
                    raise ValueError("transform normalize требует mean и std")
                mean = spec["mean"]
                std = spec["std"]
                if isinstance(mean, list):
                    mean = tuple(
                        _number(value, "normalize.mean") for value in mean
                    )
                    if not mean:
                        raise ValueError("normalize.mean не должен быть пустым")
                else:
                    mean = _number(mean, "normalize.mean")
                if isinstance(std, list):
                    std = tuple(
                        _number(value, "normalize.std") for value in std
                    )
                    if not std:
                        raise ValueError("normalize.std не должен быть пустым")
                else:
                    std = _number(std, "normalize.std")
                if isinstance(std, tuple):
                    if any(value <= 0 for value in std):
                        raise ValueError("normalize.std должен быть > 0")
                elif std <= 0:
                    raise ValueError("normalize.std должен быть > 0")
                normalized.append((kind, mean, std))
            elif kind == "one_hot":
                allowed = {"kind", "classes"}
                if target != "Y":
                    raise ValueError("transform one_hot допустим только для Y")
                classes = spec.get("classes")
                if (
                    not isinstance(classes, int)
                    or isinstance(classes, bool)
                    or classes <= 0
                ):
                    raise ValueError("one_hot.classes должен быть целым числом > 0")
                normalized.append((kind, classes))
            else:
                raise ValueError(
                    f"неизвестное преобразование {kind!r}; доступны "
                    "flatten, scale, clip, normalize, one_hot"
                )

            unknown = set(spec) - allowed
            if unknown:
                raise ValueError(
                    f"неизвестные параметры transform {kind!r}: "
                    f"{', '.join(sorted(unknown))}"
                )
        result[target] = tuple(normalized)
    return result


def _flatten(sample):
    result = []

    def visit(value):
        if isinstance(value, list):
            for item in value:
                visit(item)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            result.append(value)
        else:
            raise ValueError("flatten ожидает вложенные списки чисел")

    visit(sample)
    return result


def _map_numbers(value, function):
    if isinstance(value, list):
        return [_map_numbers(item, function) for item in value]
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError("преобразование ожидает вложенные списки чисел")
    return float(function(float(value)))


def _normalize_sample(sample, mean, std):
    if not isinstance(mean, tuple) and not isinstance(std, tuple):
        return _map_numbers(
            sample, lambda value: (value - mean) / std
        )
    if isinstance(mean, tuple) != isinstance(std, tuple):
        raise ValueError("normalize.mean и normalize.std должны иметь одну форму")
    if len(mean) != len(std):
        raise ValueError("normalize.mean и normalize.std разной длины")

    def visit(value):
        if not isinstance(value, list) or not value:
            raise ValueError("normalize ожидает список признаков")
        if all(
            isinstance(item, (int, float)) and not isinstance(item, bool)
            for item in value
        ):
            if len(value) != len(mean):
                raise ValueError(
                    f"normalize: ожидалось {len(mean)} признаков, "
                    f"получено {len(value)}"
                )
            return [
                (float(item) - average) / deviation
                for item, average, deviation in zip(value, mean, std)
            ]
        return [visit(item) for item in value]

    return visit(sample)


def _one_hot(sample, classes):
    if isinstance(sample, list):
        if len(sample) != 1:
            raise ValueError(
                "one_hot ожидает скалярную метку или список из одного числа"
            )
        sample = sample[0]
    if (
        not isinstance(sample, (int, float))
        or isinstance(sample, bool)
        or not math.isfinite(sample)
        or int(sample) != sample
    ):
        raise ValueError("one_hot ожидает целую числовую метку")
    label = int(sample)
    if label < 0 or label >= classes:
        raise ValueError(
            f"one_hot: метка {label} вне диапазона 0..{classes - 1}"
        )
    encoded = [0.0] * classes
    encoded[label] = 1.0
    return encoded


def _apply_transforms(sample, specifications):
    for specification in specifications:
        kind = specification[0]
        if kind == "flatten":
            sample = _flatten(sample)
        elif kind == "scale":
            factor = specification[1]
            sample = _map_numbers(sample, lambda value: value * factor)
        elif kind == "clip":
            lower, upper = specification[1:]
            sample = _map_numbers(
                sample, lambda value: min(upper, max(lower, value))
            )
        elif kind == "normalize":
            sample = _normalize_sample(sample, *specification[1:])
        elif kind == "one_hot":
            sample = _one_hot(sample, specification[1])
    return sample


class TransformedView:
    """Lazy, indexable dataset view that applies transforms on sample access."""

    __slots__ = ("base", "specifications")

    def __init__(self, base, specifications):
        self.base = base
        self.specifications = specifications

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        return self.sample(index)

    def sample(self, index):
        return _apply_transforms(_sample(self.base, index), self.specifications)

    def batch(self, indices, numpy):
        return numpy.asarray(
            [self.sample(int(index)) for index in indices],
            dtype=numpy.float64,
        )

    @property
    def uses_mnist_storage(self):
        return isinstance(self.base, MNISTView) or bool(
            getattr(self.base, "uses_mnist_storage", False)
        )


class DataLoader:
    """Stream paired X/Y batches without materializing the full dataset."""

    __slots__ = (
        "X", "Y", "batch_size", "shuffle", "seed", "drop_last",
        "transforms", "_epoch",
    )
    _uray_iterable = True

    def __init__(
        self, X, Y, batch_size, shuffle=True, seed=42, drop_last=False,
        transforms=None,
    ):
        self.X = X
        self.Y = Y
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.drop_last = drop_last
        try:
            self.transforms = _normalize_specifications(transforms)
        except ValueError as error:
            raise RuntimeErrorUray(f"nn.dataloader: {error}") from error
        if self.transforms["X"]:
            self.X = TransformedView(self.X, self.transforms["X"])
        if self.transforms["Y"]:
            self.Y = TransformedView(self.Y, self.transforms["Y"])
        self._epoch = 0

    def __len__(self):
        if self.drop_last:
            return len(self.X) // self.batch_size
        return (len(self.X) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        indices = list(range(len(self.X)))
        if self.shuffle:
            random.Random(self.seed + self._epoch).shuffle(indices)
        self._epoch += 1
        stop = len(indices)
        if self.drop_last:
            stop -= stop % self.batch_size
        for start in range(0, stop, self.batch_size):
            batch_indices = indices[start:start + self.batch_size]
            batch = DictValue()
            try:
                batch["X"] = [_sample(self.X, index) for index in batch_indices]
                batch["Y"] = [_sample(self.Y, index) for index in batch_indices]
            except (IndexError, TypeError, ValueError) as error:
                raise RuntimeErrorUray(
                    f"nn.dataloader: ошибка преобразования пакета: {error}"
                ) from error
            batch["indices"] = batch_indices
            yield batch

    def __repr__(self):
        return (
            f"<DataLoader samples={len(self.X)} batch_size={self.batch_size} "
            f"shuffle={self.shuffle}>"
        )


class StreamingCausalLMDataset:
    """Re-open a UTF-8 corpus and yield causal token windows lazily."""

    __slots__ = (
        "path", "encode_text", "context_length", "stride",
        "validation_ratio", "split", "bos_token", "eos_token",
        "line_count", "split_index", "vocab_size",
    )
    _uray_iterable = True

    def __init__(
        self, path, encode_text, context_length, stride, validation_ratio,
        split, bos_token, eos_token, vocab_size,
    ):
        if not isinstance(path, str) or not path:
            raise ValueError("path должен быть непустой строкой")
        if not callable(encode_text):
            raise ValueError("encode_text должен быть функцией")
        if (
            not isinstance(context_length, int)
            or isinstance(context_length, bool)
            or context_length <= 0
        ):
            raise ValueError("context_length должен быть целым числом > 0")
        if (
            not isinstance(stride, int)
            or isinstance(stride, bool)
            or stride <= 0
            or stride > context_length
        ):
            raise ValueError("stride должен быть в диапазоне 1..context_length")
        if (
            not isinstance(validation_ratio, (int, float))
            or isinstance(validation_ratio, bool)
            or not math.isfinite(validation_ratio)
            or not 0.0 <= validation_ratio < 1.0
        ):
            raise ValueError("validation_ratio должен быть в диапазоне [0, 1)")
        if split not in ("train", "validation"):
            raise ValueError("split должен быть 'train' или 'validation'")
        if (
            not isinstance(vocab_size, int)
            or isinstance(vocab_size, bool)
            or vocab_size <= 0
        ):
            raise ValueError("vocab_size должен быть целым числом > 0")
        self.path = path
        self.encode_text = encode_text
        self.context_length = context_length
        self.stride = stride
        self.validation_ratio = float(validation_ratio)
        self.split = split
        self.bos_token = bos_token
        self.eos_token = eos_token
        self.vocab_size = vocab_size
        try:
            with open(path, "r", encoding="utf-8") as source:
                self.line_count = sum(1 for _ in source)
        except (OSError, UnicodeDecodeError) as error:
            raise ValueError(f"не удалось прочитать UTF-8 corpus: {error}") from error
        if self.line_count <= 0:
            raise ValueError("corpus пуст")
        if self.validation_ratio:
            self.split_index = int(
                self.line_count * (1.0 - self.validation_ratio)
            )
            if self.split_index <= 0 or self.split_index >= self.line_count:
                raise ValueError(
                    "corpus должен содержать train и validation строки"
                )
        else:
            self.split_index = self.line_count
            if split == "validation":
                raise ValueError(
                    "validation split требует validation_ratio > 0"
                )

    def __iter__(self):
        token_buffer = []
        first_line = True

        def emit_tokens(tokens):
            for token_id in tokens:
                if (
                    not isinstance(token_id, int)
                    or isinstance(token_id, bool)
                    or token_id < 0
                    or token_id >= self.vocab_size
                ):
                    raise ValueError(
                        f"token ID {token_id!r} вне vocabulary"
                    )
                token_buffer.append(token_id)
                while len(token_buffer) >= self.context_length + 1:
                    yield token_buffer[:self.context_length + 1]
                    del token_buffer[:self.stride]

        try:
            with open(self.path, "r", encoding="utf-8") as source:
                for line_index, line in enumerate(source):
                    belongs_to_split = (
                        line_index < self.split_index
                        if self.split == "train"
                        else line_index >= self.split_index
                    )
                    if not belongs_to_split:
                        continue
                    if first_line:
                        first_line = False
                        if self.bos_token is not None:
                            yield from emit_tokens(
                                self.encode_text(self.bos_token)
                            )
                    yield from emit_tokens(self.encode_text(line))
        except (OSError, UnicodeDecodeError) as error:
            raise ValueError(f"ошибка чтения UTF-8 corpus: {error}") from error

        if first_line:
            raise ValueError(f"corpus split {self.split!r} пуст")
        if self.eos_token is not None:
            yield from emit_tokens(self.encode_text(self.eos_token))
        if len(token_buffer) > 1:
            yield list(token_buffer)

    def __repr__(self):
        return (
            f"<StreamingCausalLMDataset split={self.split} "
            f"lines={self.line_count} context={self.context_length}>"
        )
