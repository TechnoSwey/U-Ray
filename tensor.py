# tensor.py

import array
import importlib
import math

from errors import RuntimeErrorUray

_backend = "python"
_numpy = None
_numpy_backend_raw = None
_native = None
_backend_fallback_reason = None
_gpu_float_dtype = "float64"


class _Float32ArrayModule:
    """CuPy-compatible module view that maps explicit Python float casts to FP32."""

    _dtype_functions = {
        "array": 1,
        "asarray": 1,
        "asanyarray": 1,
        "zeros": 1,
        "ones": 1,
        "empty": 1,
        "full": 2,
        "zeros_like": 1,
        "ones_like": 1,
        "empty_like": 1,
        "full_like": 2,
        "arange": 3,
        "linspace": 5,
        "eye": 3,
        "identity": 1,
    }

    def __init__(self, module):
        self._module = module

    def __getattr__(self, name):
        attribute = getattr(self._module, name)
        if name not in self._dtype_functions or not callable(attribute):
            return attribute

        dtype_position = self._dtype_functions[name]

        def convert_dtype(*args, **kwargs):
            if kwargs.get("dtype") is float:
                kwargs = dict(kwargs)
                kwargs["dtype"] = self._module.float32
            elif (
                len(args) > dtype_position
                and args[dtype_position] is float
            ):
                args = list(args)
                args[dtype_position] = self._module.float32
            return attribute(*args, **kwargs)

        return convert_dtype


def get_numpy():
    """Return the configured NumPy/CuPy-compatible array module, if any."""
    return _numpy


def get_backend():
    """Return the active tensor backend."""
    return _backend


def get_backend_fallback_reason():
    """Return why an optional backend fell back to CPU, if applicable."""
    return _backend_fallback_reason


def set_gpu_float_dtype(name):
    """Choose the floating-point precision used by GPU array conversions."""
    global _gpu_float_dtype, _numpy
    if name not in ("float32", "float64"):
        raise RuntimeErrorUray(
            "GPU dtype должен быть 'float32' или 'float64'"
        )
    _gpu_float_dtype = name
    if _backend == "gpu" and _numpy_backend_raw is not None:
        _numpy = (
            _Float32ArrayModule(_numpy_backend_raw)
            if name == "float32" else _numpy_backend_raw
        )
    return _gpu_float_dtype


def get_native():
    """Return the loaded U-Ray native engine, or None for another backend."""
    return _native


def _fallback_to_cpu(reason):
    global _backend, _numpy, _numpy_backend_raw, _native, _gpu_float_dtype
    global _backend_fallback_reason
    _numpy = None
    _numpy_backend_raw = None
    _gpu_float_dtype = "float64"
    try:
        from native_backend import load_native
        _native = load_native()
        _backend = "native"
    except Exception:
        _native = None
        _backend = "python"
    _backend_fallback_reason = reason
    return _backend


def set_backend(name):
    """Select the implementation used for tensor math operations."""
    global _backend, _numpy, _numpy_backend_raw, _native
    global _backend_fallback_reason, _gpu_float_dtype
    _backend_fallback_reason = None
    if name == "python":
        _backend = "python"
        _numpy = None
        _numpy_backend_raw = None
        _native = None
        _gpu_float_dtype = "float64"
        return _backend
    if name == "native":
        from native_backend import load_native
        _native = load_native()
        _numpy = None
        _numpy_backend_raw = None
        _backend = "native"
        _gpu_float_dtype = "float64"
        return _backend
    if name == "gpu":
        try:
            array_module = importlib.import_module("cupy")
        except Exception:
            return _fallback_to_cpu(
                "CuPy не установлен; GPU остаётся необязательным"
            )
        try:
            device_count = int(array_module.cuda.runtime.getDeviceCount())
            if device_count < 1:
                raise RuntimeError("CUDA-устройство не найдено")
            array_module.zeros(
                (1,), dtype=array_module.float32
            ).sum().item()
        except Exception as error:
            detail = str(error).strip().splitlines()[0][:180]
            reason = "CUDA недоступна"
            if detail:
                reason += f" ({detail})"
            return _fallback_to_cpu(reason)
        _backend = "gpu"
        _numpy_backend_raw = array_module
        _numpy = (
            _Float32ArrayModule(array_module)
            if _gpu_float_dtype == "float32" else array_module
        )
        _native = None
        return _backend
    if name != "numpy":
        raise RuntimeErrorUray(f"Неизвестный backend тензоров {name!r}")
    try:
        _numpy = importlib.import_module("numpy")
    except ImportError as e:
        raise RuntimeErrorUray(
            "Backend numpy требует NumPy. Установите его командой: "
            "python3 -m pip install numpy"
        ) from e
    _native = None
    _numpy_backend_raw = None
    _backend = "numpy"
    _gpu_float_dtype = "float64"
    return _backend
class NativeTensorBuffer:
    """Contiguous native values with an explicit row-major shape."""

    __slots__ = ("values", "shape")

    def __init__(self, values, shape):
        if not isinstance(values, array.array) or values.typecode != "d":
            values = array.array("d", values)
        self.values = values
        self.shape = tuple(shape)
        if any(
            not isinstance(dimension, int)
            or isinstance(dimension, bool)
            or dimension < 0
            for dimension in self.shape
        ):
            raise RuntimeErrorUray("Неверная форма native tensor buffer")
        if math.prod(self.shape) != len(self.values):
            raise RuntimeErrorUray(
                "Число native значений не совпадает с формой тензора"
            )

    @classmethod
    def from_nested(cls, data, shape):
        """Flatten nested input directly into native storage without a copy."""
        shape = tuple(shape)
        values = array.array("d")

        def append(value, axis):
            if axis == len(shape):
                try:
                    values.append(float(value))
                except (TypeError, ValueError, OverflowError) as error:
                    raise RuntimeErrorUray(
                        "Данные тензора должны быть числовыми"
                    ) from error
                return
            if not isinstance(value, list) or len(value) != shape[axis]:
                raise RuntimeErrorUray(
                    "Строки тензора должны иметь одинаковую форму"
                )
            if axis == len(shape) - 1:
                try:
                    values.extend(value)
                except (TypeError, ValueError, OverflowError) as error:
                    raise RuntimeErrorUray(
                        "Данные тензора должны быть числовыми"
                    ) from error
                return
            for child in value:
                append(child, axis + 1)

        append(data, 0)
        return cls(values, shape)

    @classmethod
    def zeros(cls, shape):
        """Allocate a zero-filled native buffer without an intermediate list."""
        shape = tuple(shape)
        values = array.array("d", [0.0]) * math.prod(shape)
        return cls(values, shape)

    def reshape(self, shape):
        return NativeTensorBuffer(self.values, shape)

    def to_nested(self):
        if not self.shape:
            return float(self.values[0])

        def build(offset, axis):
            dimension = self.shape[axis]
            if axis == len(self.shape) - 1:
                return self.values[offset:offset + dimension].tolist()
            stride = math.prod(self.shape[axis + 1:])
            return [
                build(offset + index * stride, axis + 1)
                for index in range(dimension)
            ]

        return build(0, 0)

class Tensor:
    """Тензор без зависимостей. Внутри — вложенные списки float.
    Оптимизирован через встроенные zip/sum."""

    def __init__(self, data):
        self._data = (
            data
            if isinstance(data, NativeTensorBuffer)
            else self._to_float_list(data)
        )

    @classmethod
    def _from_backend_data(cls, data):
        """Wrap an array result without converting it to host-side lists."""
        tensor = cls.__new__(cls)
        tensor._data = data
        return tensor

    @classmethod
    def _from_native_data(cls, data):
        """Wrap a result produced by U-Ray's native kernels without recasting it."""
        tensor = cls.__new__(cls)
        tensor._data = data
        return tensor

    @staticmethod
    def _to_float_list(data):
        if _backend == "gpu" and _numpy is not None and hasattr(data, "shape"):
            try:
                return _numpy.asarray(data, dtype=float)
            except (TypeError, ValueError, OverflowError) as e:
                raise RuntimeErrorUray(
                    "Данные тензора должны быть прямоугольными числами"
                ) from e
        if isinstance(data, list):
            converted = [Tensor._to_float_list(x) for x in data]
            if converted:
                child_shape = Tensor._shape_list(converted[0])
                if any(Tensor._shape_list(x) != child_shape for x in converted[1:]):
                    raise RuntimeErrorUray("Тензор должен быть прямоугольным")
            return converted
        try:
            return float(data)
        except (TypeError, ValueError, OverflowError) as e:
            raise RuntimeErrorUray("Элементы тензора должны быть числами") from e

    @property
    def data(self):
        if isinstance(self._data, NativeTensorBuffer):
            self.__dict__["_data"] = self._data.to_nested()
        return self._data

    def to_list(self):
        data = self.data
        if hasattr(data, "ndim") and data.ndim > 0:
            return data.tolist()
        if hasattr(data, "ndim") and data.ndim == 0:
            return float(data.item())
        return data

    def shape(self):
        return self._shape_list(self._data)

    @staticmethod
    def _shape_list(data):
        if isinstance(data, NativeTensorBuffer):
            return list(data.shape)
        shape = getattr(data, "shape", None)
        if shape is not None:
            return [int(dimension) for dimension in shape]
        if not isinstance(data, list):
            return []
        if not data:
            return [0]
        return [len(data)] + Tensor._shape_list(data[0])

    @staticmethod
    def zeros(shape):
        Tensor._validate_shape(shape)
        if _backend in ("numpy", "gpu"):
            result = _numpy.zeros(shape, dtype=float)
            return (
                Tensor._from_backend_data(result)
                if _backend == "gpu" else Tensor(result.tolist())
            )
        return Tensor(Tensor._fill(shape, 0.0))

    @staticmethod
    def ones(shape):
        Tensor._validate_shape(shape)
        if _backend in ("numpy", "gpu"):
            result = _numpy.ones(shape, dtype=float)
            return (
                Tensor._from_backend_data(result)
                if _backend == "gpu" else Tensor(result.tolist())
            )
        return Tensor(Tensor._fill(shape, 1.0))

    @staticmethod
    def _validate_shape(shape):
        if not isinstance(shape, list) or any(
            not isinstance(dim, int) or isinstance(dim, bool) or dim < 0
            for dim in shape
        ):
            raise RuntimeErrorUray(
                "Размерности тензора должны быть неотрицательными целыми числами"
            )

    @staticmethod
    def _fill(shape, val):
        if len(shape) == 0:
            return val
        return [Tensor._fill(shape[1:], val) for _ in range(shape[0])]

    def get(self, idx):
        indices = idx if isinstance(idx, tuple) else (idx,)
        cur = self._data
        for axis, index in enumerate(indices):
            if not isinstance(cur, list) and not (
                hasattr(cur, "shape") and len(cur.shape) > 0
            ):
                raise RuntimeErrorUray("Слишком много индексов для тензора")
            self._check_index(index, len(cur), axis)
            cur = cur[index]
        return cur

    def set(self, idx, value):
        indices = idx if isinstance(idx, tuple) else (idx,)
        if not indices:
            raise RuntimeErrorUray("Для присваивания тензору нужен индекс")
        cur = self._data
        for axis, index in enumerate(indices):
            if not isinstance(cur, list) and not (
                hasattr(cur, "shape") and len(cur.shape) > 0
            ):
                raise RuntimeErrorUray("Слишком много индексов для тензора")
            self._check_index(index, len(cur), axis)
            if axis == len(indices) - 1:
                child = cur[index]
                if isinstance(child, list) or (
                    hasattr(child, "shape") and len(child.shape) > 0
                ):
                    raise RuntimeErrorUray(
                        "Для присваивания укажите индекс каждого измерения тензора"
                    )
                try:
                    cur[index] = float(value)
                except (TypeError, ValueError, OverflowError) as e:
                    raise RuntimeErrorUray("Значение тензора должно быть числом") from e
                return
            cur = cur[index]

    @staticmethod
    def _check_index(index, length, axis):
        if not isinstance(index, int) or isinstance(index, bool):
            raise RuntimeErrorUray("Индекс тензора должен быть целым числом")
        if index < 0 or index >= length:
            raise RuntimeErrorUray(
                f"Тензорный индекс {index} вне диапазона измерения {axis} "
                f"(размер {length})"
            )

    def slice(self, start, end):
        if _backend == "gpu" and hasattr(self._data, "shape"):
            return Tensor._from_backend_data(self._data[start:end])
        return Tensor(self._data[start:end])

    def add(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        self._require_same_shape(other, "сложения")
        if _backend in ("numpy", "gpu"):
            return self._numpy_binary(other, _numpy.add, "сложения")
        return Tensor(Tensor._add(self._data, other._data))

    def _numpy_binary(self, other, operation, label):
        try:
            result = operation(
                _numpy.asarray(self._data, dtype=float),
                _numpy.asarray(other._data, dtype=float),
            )
        except ValueError as e:
            raise RuntimeErrorUray(
                f"Несовместимые размерности тензоров для {label}"
            ) from e
        return (
            Tensor._from_backend_data(result)
            if _backend == "gpu" else Tensor(result.tolist())
        )

    def _require_same_shape(self, other, label):
        if self.shape() != other.shape():
            raise RuntimeErrorUray(
                f"Несовместимые размерности тензоров для {label}: "
                f"{self.shape()} и {other.shape()}"
            )

    @staticmethod
    def _add(a, b):
        if isinstance(a, list):
            return [Tensor._add(x, y) for x, y in zip(a, b)]
        return a + b

    def sub(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        self._require_same_shape(other, "вычитания")
        if _backend in ("numpy", "gpu"):
            return self._numpy_binary(other, _numpy.subtract, "вычитания")
        return Tensor(Tensor._sub(self._data, other._data))

    @staticmethod
    def _sub(a, b):
        if isinstance(a, list):
            return [Tensor._sub(x, y) for x, y in zip(a, b)]
        return a - b

    def mul(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        self._require_same_shape(other, "умножения")
        if _backend in ("numpy", "gpu"):
            return self._numpy_binary(other, _numpy.multiply, "умножения")
        return Tensor(Tensor._mul(self._data, other._data))

    @staticmethod
    def _mul(a, b):
        if isinstance(a, list):
            return [Tensor._mul(x, y) for x, y in zip(a, b)]
        return a * b

    def matmul(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        left_shape = self.shape()
        right_shape = other.shape()
        if len(left_shape) != 2 or len(right_shape) != 2:
            raise RuntimeErrorUray("matmul ожидает два двумерных тензора")
        if left_shape[1] != right_shape[0]:
            raise RuntimeErrorUray(
                f"Несовместимые размерности для matmul: "
                f"{left_shape} и {right_shape}"
            )
        if _backend in ("numpy", "gpu"):
            try:
                result = _numpy.matmul(
                    _numpy.asarray(self._data, dtype=float),
                    _numpy.asarray(other._data, dtype=float),
                )
            except ValueError as e:
                raise RuntimeErrorUray(
                    f"Несовместимые размерности тензоров для matmul: {e}"
                ) from e
            return (
                Tensor._from_backend_data(result)
                if _backend == "gpu" else Tensor(result.tolist())
            )
        if _backend == "native":
            # Tensor has already enforced rectangular numeric inputs and
            # matmul has checked the inner dimensions, so avoid rebuilding
            # nested lists just to validate them a second time.
            return Tensor._from_native_data(_native.matmul(
                self._data, other._data, validated=True
            ))
        return Tensor(Tensor._matmul(self._data, other._data))

    @staticmethod
    def _matmul(A, B):
        B_T = list(zip(*B))
        result = []
        for row in A:
            result_row = []
            for col in B_T:
                result_row.append(sum(x * y for x, y in zip(row, col)))
            result.append(result_row)
        return result

    def T(self):
        if len(self.shape()) != 2:
            raise RuntimeErrorUray("Транспонирование ожидает матрицу")
        if _backend in ("numpy", "gpu"):
            result = _numpy.transpose(
                _numpy.asarray(self._data, dtype=float)
            )
            return (
                Tensor._from_backend_data(result)
                if _backend == "gpu" else Tensor(result.tolist())
            )
        return Tensor(list(map(list, zip(*self._data))))

    def scalar_mul(self, s):
        if _backend in ("numpy", "gpu"):
            result = _numpy.asarray(self._data, dtype=float) * s
            return (
                Tensor._from_backend_data(result)
                if _backend == "gpu" else Tensor(result.tolist())
            )
        return Tensor(Tensor._scalar_mul(self._data, s))

    @staticmethod
    def _scalar_mul(a, s):
        if isinstance(a, list):
            return [Tensor._scalar_mul(x, s) for x in a]
        return a * s

    def scalar_add(self, s):
        if _backend in ("numpy", "gpu"):
            result = _numpy.asarray(self._data, dtype=float) + s
            return (
                Tensor._from_backend_data(result)
                if _backend == "gpu" else Tensor(result.tolist())
            )
        return Tensor(Tensor._scalar_add(self._data, s))

    @staticmethod
    def _scalar_add(a, s):
        if isinstance(a, list):
            return [Tensor._scalar_add(x, s) for x in a]
        return a + s

    def map(self, fn):
        if _backend == "gpu" and hasattr(self._data, "shape"):
            return Tensor(Tensor._map(self.to_list(), fn))
        return Tensor(Tensor._map(self._data, fn))

    @staticmethod
    def _map(a, fn):
        if isinstance(a, list):
            return [Tensor._map(x, fn) for x in a]
        return fn(a)

    def outer(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        if len(self.shape()) != 1 or len(other.shape()) != 1:
            raise RuntimeErrorUray("outer ожидает два вектора")
        if _backend in ("numpy", "gpu"):
            result = _numpy.outer(
                _numpy.asarray(self._data, dtype=float),
                _numpy.asarray(other._data, dtype=float),
            )
            return (
                Tensor._from_backend_data(result)
                if _backend == "gpu" else Tensor(result.tolist())
            )
        return Tensor([[x * y for y in other._data] for x in self._data])

    def sum(self):
        if _backend in ("numpy", "gpu"):
            return float(_numpy.sum(_numpy.asarray(self._data, dtype=float)))
        return Tensor._sum(self._data)

    @staticmethod
    def _sum(a):
        if isinstance(a, list):
            return sum(Tensor._sum(x) for x in a)
        return a

    def max(self):
        if any(dim == 0 for dim in self.shape()):
            raise RuntimeErrorUray("max от пустого тензора")
        if _backend in ("numpy", "gpu"):
            try:
                return float(_numpy.max(_numpy.asarray(self._data, dtype=float)))
            except ValueError as e:
                raise RuntimeErrorUray("max от пустого тензора") from e
        return Tensor._max(self._data)

    @staticmethod
    def _max(a):
        if isinstance(a, list):
            return max(Tensor._max(x) for x in a)
        return a

    def __repr__(self):
        return f"<Tensor shape={self.shape()}>"
