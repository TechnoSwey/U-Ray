"""Built-in native CPU backend for U-Ray (standard library only)."""

import array
import ctypes
import hashlib
from itertools import chain
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from errors import RuntimeErrorUray


_ENGINE = None
_SIZE_T = ctypes.c_size_t
_VOID_P = ctypes.c_void_p
_DOUBLE_P = ctypes.POINTER(ctypes.c_double)
_SIZE_T_P = ctypes.POINTER(_SIZE_T)
_INT_P = ctypes.POINTER(ctypes.c_int)


def _find_compiler():
    requested = os.environ.get("CC")
    candidates = [requested] if requested else []
    candidates.extend(("cc", "clang", "gcc"))
    for candidate in candidates:
        if candidate and shutil.which(candidate):
            return candidate
    return None


def _compile_library():
    if sys.platform == "win32":
        raise RuntimeErrorUray(
            "Нативный backend пока не собирается в Windows-среде. "
            "Используйте --backend=python или Linux/Termux с C-компилятором."
        )

    source = Path(__file__).with_name("native_backend.c")
    try:
        source_bytes = source.read_bytes()
    except OSError as error:
        raise RuntimeErrorUray(
            f"Не удалось прочитать исходник нативного ядра: {error}"
        ) from error
    digest = hashlib.sha256(source_bytes).hexdigest()[:20]

    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    cache_dir = Path(tempfile.gettempdir()) / "uray-native" / digest
    library = cache_dir / f"liburay_native{suffix}"
    if library.is_file():
        return library

    compiler = _find_compiler()
    if compiler is None:
        raise RuntimeErrorUray(
            "Для --backend=native нужен C-компилятор (cc, clang или gcc). "
            "NumPy и сторонние ML-библиотеки не требуются."
        )
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise RuntimeErrorUray(
            f"Не удалось создать кэш нативного ядра: {error}"
        ) from error

    temporary = cache_dir / f"liburay_native-{os.getpid()}{suffix}"
    if sys.platform == "darwin":
        command = [
            compiler, "-O3", "-std=c11", "-fPIC", "-dynamiclib",
            str(source), "-lm", "-o", str(temporary),
        ]
    else:
        command = [
            compiler, "-O3", "-std=c11", "-fPIC", "-shared",
            str(source), "-lm", "-o", str(temporary),
        ]
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeErrorUray(
            f"Не удалось собрать нативное ядро U-Ray: {error}"
        ) from error
    if result.returncode != 0:
        diagnostic = (result.stderr or result.stdout or "").strip()
        raise RuntimeErrorUray(
            "Не удалось собрать нативное ядро U-Ray"
            + (f": {diagnostic[-1200:]}" if diagnostic else "")
        )
    try:
        os.replace(temporary, library)
    except OSError as error:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        if not library.is_file():
            raise RuntimeErrorUray(
                f"Не удалось сохранить библиотеку U-Ray: {error}"
            ) from error
    return library


def _array_pointer(values, c_type):
    if not values:
        return _VOID_P()
    if (
        isinstance(values, array.array)
        and values.itemsize == ctypes.sizeof(c_type)
    ):
        address, length = values.buffer_info()
        if length == len(values):
            return _VOID_P(address), values
    view = (c_type * len(values)).from_buffer(values)
    return ctypes.cast(view, _VOID_P), view


def _as_matrix(data, name):
    if hasattr(data, "to_list"):
        data = data.to_list()
    if not isinstance(data, (list, tuple)) or not data:
        raise RuntimeErrorUray(f"{name}: ожидается непустая матрица")
    rows = []
    width = None
    for row in data:
        if hasattr(row, "to_list"):
            row = row.to_list()
        if not isinstance(row, (list, tuple)):
            row = [row]
        if width is None:
            width = len(row)
            if width == 0:
                raise RuntimeErrorUray(f"{name}: строки матрицы пусты")
        elif len(row) != width:
            raise RuntimeErrorUray(f"{name}: строки имеют разную длину")
        converted = []
        for value in row:
            try:
                number = float(value)
            except (TypeError, ValueError, OverflowError) as error:
                raise RuntimeErrorUray(
                    f"{name}: элементы должны быть числами"
                ) from error
            if not math.isfinite(number):
                raise RuntimeErrorUray(
                    f"{name}: элементы должны быть конечными числами"
                )
            converted.append(number)
        rows.append(converted)
    return rows


def _flat_array(data, name, finite_check=None):
    result = array.array("d")

    def append_values(value):
        if isinstance(value, (list, tuple)):
            if not value:
                return
            if not isinstance(value[0], (list, tuple)):
                try:
                    if isinstance(value, list):
                        result.fromlist(value)
                    else:
                        packed = array.array("d", value)
                        result.extend(packed)
                except (TypeError, ValueError, OverflowError):
                    for item in value:
                        append_values(item)
                return
            for item in value:
                append_values(item)
            return
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as error:
            raise RuntimeErrorUray(f"{name}: элементы должны быть числами") from error
        if not math.isfinite(number):
            raise RuntimeErrorUray(f"{name}: элементы должны быть конечными")
        result.append(number)

    append_values(data)
    if finite_check is None:
        is_finite = all(math.isfinite(number) for number in result)
    else:
        is_finite = finite_check(result)
    if not is_finite:
        raise RuntimeErrorUray(
            f"{name}: элементы должны быть конечными числами"
        )
    return result


def _nested_from_flat(values, shape):
    if len(shape) == 4:
        flat_values = values.tolist()
        offset = 0
        batches, channels, height, width = shape
        result = []
        for _ in range(batches):
            batch = []
            for _ in range(channels):
                channel = []
                for _ in range(height):
                    channel.append(flat_values[offset:offset + width])
                    offset += width
                batch.append(channel)
            result.append(batch)
        return result

    def build(offset, dimensions):
        if not dimensions:
            return values[offset]
        if len(dimensions) == 1:
            return list(values[offset:offset + dimensions[0]])
        width = math.prod(dimensions[1:]) if len(dimensions) > 1 else 1
        return [
            build(offset + index * width, dimensions[1:])
            for index in range(dimensions[0])
        ]

    return build(0, shape)


def _flat_4d_array(data):
    from tensor import NativeTensorBuffer

    if isinstance(data, NativeTensorBuffer):
        if len(data.shape) != 4:
            raise RuntimeErrorUray("Ожидался четырёхмерный тензор")
        return data.values
    result = array.array("d")
    for sample in data:
        for channel in sample:
            for row in channel:
                result.fromlist(row)
    return result


def _flat_3d_array(data):
    from tensor import NativeTensorBuffer

    if isinstance(data, NativeTensorBuffer):
        if len(data.shape) != 3:
            raise RuntimeErrorUray("Ожидался трёхмерный тензор")
        return data.values
    result = array.array("d")
    for sample in data:
        for channel in sample:
            result.fromlist(channel)
    return result


def _flat_5d_array(data):
    from tensor import NativeTensorBuffer

    if isinstance(data, NativeTensorBuffer):
        if len(data.shape) != 5:
            raise RuntimeErrorUray("Ожидался пятимерный тензор")
        return data.values
    result = array.array("d")
    for sample in data:
        for channel in sample:
            for plane in channel:
                for row in plane:
                    result.fromlist(row)
    return result


def _dataset_buffers(x_data, y_data, sample_count):
    """Return C pointers for either lazy MNIST bytes or generic numeric rows."""
    from mnist import MNISTView

    if isinstance(x_data, MNISTView):
        if x_data.kind != "images":
            raise RuntimeErrorUray("Нативный MLP backend ожидает изображения")
        if y_data is not None and (
            not isinstance(y_data, MNISTView)
            or y_data.kind != "labels"
            or y_data.storage is not x_data.storage
            or y_data.indices != x_data.indices
        ):
            raise RuntimeErrorUray(
                "Нативный MLP backend ожидает соответствующие MNIST-метки"
            )
        if x_data.indices is None:
            images = x_data.storage.images
            labels = y_data.storage.labels if y_data is not None else None
        else:
            image_size = x_data.storage.rows * x_data.storage.columns
            images = b"".join(
                x_data.storage.images[
                    index * image_size:(index + 1) * image_size
                ]
                for index in x_data.indices
            )
            labels = (
                bytes(x_data.storage.labels[index] for index in x_data.indices)
                if y_data is not None else None
            )
        image_ref = ctypes.c_char_p(images)
        label_ref = ctypes.c_char_p(labels) if labels is not None else None
        image_pointer = ctypes.cast(image_ref, _VOID_P)
        label_pointer = (
            ctypes.cast(label_ref, _VOID_P) if label_ref is not None else _VOID_P()
        )
        return {
            "mnist_mode": 1,
            "x_pointer": _VOID_P(),
            "y_pointer": _VOID_P(),
            "image_pointer": image_pointer,
            "label_pointer": label_pointer,
            "references": (images, labels, image_ref, label_ref),
            "input_dim": x_data.storage.rows * x_data.storage.columns,
            "output_dim": 10 if y_data is not None else None,
        }

    if not isinstance(x_data, list) or (y_data is not None and not isinstance(y_data, list)):
        raise RuntimeErrorUray(
            "Нативный MLP backend ожидает списки или MNIST dataset"
        )
    if len(x_data) < sample_count or (
        y_data is not None and len(y_data) < sample_count
    ):
        raise RuntimeErrorUray("Набор данных короче указанного размера")

    x_rows = _as_matrix(x_data[:sample_count], "X")
    input_dim = len(x_rows[0])
    if any(len(row) != input_dim for row in x_rows):
        raise RuntimeErrorUray("X: строки матрицы имеют разную длину")
    x_values = array.array("d", (value for row in x_rows for value in row))
    x_pointer, x_reference = _array_pointer(x_values, ctypes.c_double)

    y_values = None
    y_pointer = _VOID_P()
    output_dim = None
    y_reference = None
    if y_data is not None:
        y_rows = _as_matrix(y_data[:sample_count], "Y")
        output_dim = len(y_rows[0])
        if any(len(row) != output_dim for row in y_rows):
            raise RuntimeErrorUray("Y: строки матрицы имеют разную длину")
        y_values = array.array("d", (value for row in y_rows for value in row))
        y_pointer, y_reference = _array_pointer(y_values, ctypes.c_double)

    return {
        "mnist_mode": 0,
        "x_pointer": x_pointer,
        "y_pointer": y_pointer,
        "image_pointer": _VOID_P(),
        "label_pointer": _VOID_P(),
        "references": (x_values, x_reference, y_values, y_reference),
        "input_dim": input_dim,
        "output_dim": output_dim,
    }


def _model_arrays(model):
    from tensor import Tensor

    layers = model["layers"]
    if not isinstance(layers, list) or not layers:
        raise RuntimeErrorUray("Нативный backend ожидает MLP-модель")
    dims = []
    weights = array.array("d")
    biases = array.array("d")
    for index, layer in enumerate(layers):
        weight_data = layer["W"].to_list() if isinstance(layer["W"], Tensor) else layer["W"]
        bias_data = layer["b"].to_list() if isinstance(layer["b"], Tensor) else layer["b"]
        matrix = _as_matrix(weight_data, f"слой {index}, W")
        bias = [float(value) for value in bias_data]
        if len(bias) != len(matrix):
            raise RuntimeErrorUray(
                f"слой {index}: число смещений не совпадает с выходами"
            )
        if index == 0:
            dims.append(len(matrix[0]))
        elif len(matrix[0]) != dims[-1]:
            raise RuntimeErrorUray(
                f"слой {index}: размер входа не совпадает с предыдущим слоем"
            )
        dims.append(len(matrix))
        weights.extend(value for row in matrix for value in row)
        biases.extend(bias)

    if dims[0] <= 0 or any(dim <= 0 for dim in dims):
        raise RuntimeErrorUray("Размеры MLP должны быть положительными")
    if "act" not in model or "out_act" not in model:
        raise RuntimeErrorUray("Модель не содержит параметры активации")
    return dims, weights, biases


def _restore_weights(model, dims, weights, biases):
    from tensor import Tensor

    weight_offset = 0
    bias_offset = 0
    for index, layer in enumerate(model["layers"]):
        input_dim = dims[index]
        output_dim = dims[index + 1]
        matrix = []
        for _ in range(output_dim):
            matrix.append(list(weights[weight_offset:weight_offset + input_dim]))
            weight_offset += input_dim
        vector = list(biases[bias_offset:bias_offset + output_dim])
        bias_offset += output_dim
        layer["W"] = Tensor(matrix)
        layer["b"] = Tensor(vector)


class NativeMLPTrainer:
    """Keep model and optimizer state in flat native-compatible buffers."""

    def __init__(self, engine, model, x_data, y_data, sample_count, optimizer):
        self.engine = engine
        self.model = model
        self.sample_count = sample_count
        self.dims, self.weights, self.biases = _model_arrays(model)
        self.data = _dataset_buffers(x_data, y_data, sample_count)
        if self.dims[0] != self.data["input_dim"]:
            raise RuntimeErrorUray(
                f"Модель ожидает {self.dims[0]} входов, "
                f"получено {self.data['input_dim']}"
            )
        if self.data["output_dim"] is not None and (
            self.dims[-1] != self.data["output_dim"]
        ):
            raise RuntimeErrorUray(
                f"Модель ожидает {self.dims[-1]} выходов, "
                f"получено {self.data['output_dim']}"
            )
        self.optimizer = {"sgd": 0, "momentum": 1, "adam": 2}[optimizer]
        self.state_mw = array.array("d", [0.0]) * len(self.weights)
        self.state_vw = array.array("d", [0.0]) * len(self.weights)
        self.state_mb = array.array("d", [0.0]) * len(self.biases)
        self.state_vb = array.array("d", [0.0]) * len(self.biases)
        self.step = ctypes.c_int(0)
        self._dims = (ctypes.c_int * len(self.dims))(*self.dims)
        self._weight_pointer, self._weight_ref = _array_pointer(
            self.weights, ctypes.c_double
        )
        self._bias_pointer, self._bias_ref = _array_pointer(
            self.biases, ctypes.c_double
        )
        self._mw_pointer, self._mw_ref = _array_pointer(
            self.state_mw, ctypes.c_double
        )
        self._vw_pointer, self._vw_ref = _array_pointer(
            self.state_vw, ctypes.c_double
        )
        self._mb_pointer, self._mb_ref = _array_pointer(
            self.state_mb, ctypes.c_double
        )
        self._vb_pointer, self._vb_ref = _array_pointer(
            self.state_vb, ctypes.c_double
        )
        self.activation = {
            "relu": 0, "leaky_relu": 1, "sigmoid": 2
        }[model["act"]]
        self.output_activation = {
            "linear": 0, "sigmoid": 1, "softmax": 2
        }[model["out_act"]]

    def train_epoch(self, indices, batch_size, learning_rate, loss_name):
        native_indices = (ctypes.c_size_t * len(indices))(*indices)
        loss_value = ctypes.c_double(0.0)
        status = self.engine.library.uray_mlp_train_epoch(
            self.sample_count,
            self.data["x_pointer"],
            self.data["y_pointer"],
            self.data["image_pointer"],
            self.data["label_pointer"],
            self.data["mnist_mode"],
            self._dims,
            len(self.dims) - 1,
            self._weight_pointer,
            self._bias_pointer,
            self._mw_pointer,
            self._vw_pointer,
            self._mb_pointer,
            self._vb_pointer,
            ctypes.byref(self.step),
            self.optimizer,
            self.activation,
            self.output_activation,
            {"mse": 0, "cce": 1, "bce": 2}[loss_name],
            float(learning_rate),
            native_indices,
            batch_size,
            ctypes.byref(loss_value),
        )
        if status:
            raise RuntimeErrorUray(
                f"Нативное обучение завершилось с кодом ошибки {status}"
            )
        return loss_value.value

    def sync_model(self):
        _restore_weights(self.model, self.dims, self.weights, self.biases)


class NativeBackend:
    def __init__(self, library):
        self.library = library
        self.use_float32_matmul = False
        self.use_fused_attention = True
        self.use_scaled_adam = True
        self.use_specialized_attention_head_gemm = True
        self.library.uray_matmul.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _VOID_P, _VOID_P, _VOID_P,
        ]
        self.library.uray_matmul.restype = None
        self.library.uray_matmul_ex.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _VOID_P, _VOID_P,
            ctypes.c_int, ctypes.c_int, _VOID_P,
        ]
        self.library.uray_matmul_ex.restype = ctypes.c_int
        self.library.uray_matmul_f32_ex.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _VOID_P, _VOID_P,
            ctypes.c_int, ctypes.c_int, _VOID_P,
        ]
        self.library.uray_matmul_f32_ex.restype = ctypes.c_int
        self.library.uray_reduce_sum_rows.argtypes = [
            _SIZE_T, _SIZE_T, _VOID_P, _VOID_P,
        ]
        self.library.uray_reduce_sum_rows.restype = ctypes.c_int
        self.library.uray_matmul_bias.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T,
            _VOID_P, _VOID_P, _VOID_P, ctypes.c_int, _VOID_P,
        ]
        self.library.uray_matmul_bias.restype = ctypes.c_int
        self.library.uray_matmul_bias_f32.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T,
            _VOID_P, _VOID_P, _VOID_P, ctypes.c_int, _VOID_P,
        ]
        self.library.uray_matmul_bias_f32.restype = ctypes.c_int
        self.library.uray_embedding_lookup.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _VOID_P, _VOID_P, _VOID_P,
        ]
        self.library.uray_embedding_lookup.restype = ctypes.c_int
        self.library.uray_embedding_backward.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _VOID_P, _VOID_P, _VOID_P,
        ]
        self.library.uray_embedding_backward.restype = ctypes.c_int
        self.library.uray_index_select.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _VOID_P, _VOID_P, _VOID_P,
        ]
        self.library.uray_index_select.restype = ctypes.c_int
        self.library.uray_index_add.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _VOID_P, _VOID_P, _VOID_P, _VOID_P,
        ]
        self.library.uray_index_add.restype = ctypes.c_int
        self.library.uray_add.argtypes = [
            _SIZE_T, _VOID_P, _VOID_P, _VOID_P,
        ]
        self.library.uray_add.restype = ctypes.c_int
        self.library.uray_multiply.argtypes = [
            _SIZE_T, _VOID_P, _VOID_P, _VOID_P,
        ]
        self.library.uray_multiply.restype = ctypes.c_int
        self.library.uray_scale.argtypes = [
            _SIZE_T, _VOID_P, ctypes.c_double, _VOID_P,
        ]
        self.library.uray_scale.restype = ctypes.c_int
        self.library.uray_adam_update.argtypes = [
            _SIZE_T, _VOID_P, _VOID_P, _VOID_P, _VOID_P,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, _SIZE_T,
        ]
        self.library.uray_adam_update.restype = ctypes.c_int
        self.library.uray_adam_update_scaled.argtypes = [
            _SIZE_T, _VOID_P, _VOID_P, _VOID_P, _VOID_P,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, _SIZE_T,
        ]
        self.library.uray_adam_update_scaled.restype = ctypes.c_int
        self.library.uray_all_finite.argtypes = [_SIZE_T, _VOID_P]
        self.library.uray_all_finite.restype = ctypes.c_int
        self.library.uray_sum_all.argtypes = [
            _SIZE_T, _VOID_P, _DOUBLE_P,
        ]
        self.library.uray_sum_all.restype = ctypes.c_int
        self.library.uray_softmax_cross_entropy_forward.argtypes = [
            _SIZE_T, _SIZE_T, _VOID_P, _VOID_P, _VOID_P, _DOUBLE_P,
        ]
        self.library.uray_softmax_cross_entropy_forward.restype = ctypes.c_int
        self.library.uray_softmax_cross_entropy_backward.argtypes = [
            _SIZE_T, _SIZE_T, _VOID_P, _VOID_P, ctypes.c_double, _VOID_P,
        ]
        self.library.uray_softmax_cross_entropy_backward.restype = ctypes.c_int
        self.library.uray_softmax_cross_entropy_indices_forward.argtypes = [
            _SIZE_T, _SIZE_T, _VOID_P, _SIZE_T_P, _VOID_P, _DOUBLE_P,
        ]
        self.library.uray_softmax_cross_entropy_indices_forward.restype = (
            ctypes.c_int
        )
        self.library.uray_softmax_cross_entropy_indices_backward.argtypes = [
            _SIZE_T, _SIZE_T, _VOID_P, _SIZE_T_P,
            ctypes.c_double, _VOID_P,
        ]
        self.library.uray_softmax_cross_entropy_indices_backward.restype = (
            ctypes.c_int
        )
        self.library.uray_mlp_train_epoch.argtypes = [
            _SIZE_T, _VOID_P, _VOID_P, _VOID_P, _VOID_P, ctypes.c_int,
            _INT_P, _SIZE_T, _VOID_P, _VOID_P, _VOID_P, _VOID_P,
            _VOID_P, _VOID_P, _INT_P, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_double, _SIZE_T_P,
            _SIZE_T, _DOUBLE_P,
        ]
        self.library.uray_mlp_train_epoch.restype = ctypes.c_int
        self.library.uray_mlp_evaluate.argtypes = [
            _SIZE_T, _VOID_P, _VOID_P, _VOID_P, _VOID_P, ctypes.c_int,
            _INT_P, _SIZE_T, _VOID_P, _VOID_P, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, _SIZE_T, _VOID_P, _DOUBLE_P,
        ]
        self.library.uray_mlp_evaluate.restype = ctypes.c_int
        self.library.uray_conv2d_forward.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _VOID_P, _VOID_P, _VOID_P, _VOID_P, _VOID_P, _VOID_P,
        ]
        self.library.uray_conv2d_forward.restype = ctypes.c_int
        self.library.uray_conv2d_backward.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _VOID_P, _VOID_P, _VOID_P, _VOID_P, _VOID_P, _VOID_P,
        ]
        self.library.uray_conv2d_backward.restype = ctypes.c_int
        self.library.uray_conv_transpose2d_forward.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _VOID_P, _VOID_P, _VOID_P, _VOID_P,
        ]
        self.library.uray_conv_transpose2d_forward.restype = ctypes.c_int
        self.library.uray_conv_transpose2d_backward.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _VOID_P, _VOID_P, _VOID_P, _VOID_P, _VOID_P, _VOID_P,
        ]
        self.library.uray_conv_transpose2d_backward.restype = ctypes.c_int
        self.library.uray_conv_transpose1d_forward.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _VOID_P, _VOID_P, _VOID_P, _VOID_P,
        ]
        self.library.uray_conv_transpose1d_forward.restype = ctypes.c_int
        self.library.uray_conv_transpose1d_backward.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _VOID_P, _VOID_P, _VOID_P, _VOID_P, _VOID_P, _VOID_P,
        ]
        self.library.uray_conv_transpose1d_backward.restype = ctypes.c_int
        self.library.uray_conv_transpose3d_forward.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _VOID_P, _VOID_P, _VOID_P, _VOID_P,
        ]
        self.library.uray_conv_transpose3d_forward.restype = ctypes.c_int
        self.library.uray_conv_transpose3d_backward.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _VOID_P, _VOID_P, _VOID_P, _VOID_P, _VOID_P, _VOID_P,
        ]
        self.library.uray_conv_transpose3d_backward.restype = ctypes.c_int
        self.library.uray_grouped_conv2d_forward.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _VOID_P, _VOID_P, _VOID_P, _VOID_P,
        ]
        self.library.uray_grouped_conv2d_forward.restype = ctypes.c_int
        self.library.uray_grouped_conv2d_backward.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _VOID_P, _VOID_P, _VOID_P, _VOID_P, _VOID_P, _VOID_P,
        ]
        self.library.uray_grouped_conv2d_backward.restype = ctypes.c_int
        self.library.uray_conv3d_forward.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _VOID_P, _VOID_P, _VOID_P, _VOID_P,
        ]
        self.library.uray_conv3d_forward.restype = ctypes.c_int
        self.library.uray_conv3d_backward.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _VOID_P, _VOID_P, _VOID_P, _VOID_P, _VOID_P, _VOID_P,
        ]
        self.library.uray_conv3d_backward.restype = ctypes.c_int
        self.library.uray_conv1d_forward.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _SIZE_T,
            _VOID_P, _VOID_P, _VOID_P, _VOID_P, _VOID_P, _VOID_P,
        ]
        self.library.uray_conv1d_forward.restype = ctypes.c_int
        self.library.uray_conv1d_backward.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _SIZE_T,
            _VOID_P, _VOID_P, _VOID_P, _VOID_P, _VOID_P, _VOID_P,
            _VOID_P, _VOID_P,
        ]
        self.library.uray_conv1d_backward.restype = ctypes.c_int
        self.library.uray_max_pool2d_forward.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _VOID_P, _VOID_P, _SIZE_T_P,
        ]
        self.library.uray_max_pool2d_forward.restype = ctypes.c_int
        self.library.uray_max_pool2d_backward.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _VOID_P, _SIZE_T_P, _VOID_P,
        ]
        self.library.uray_max_pool2d_backward.restype = ctypes.c_int
        self.library.uray_avg_pool2d_forward.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _VOID_P, _VOID_P,
        ]
        self.library.uray_avg_pool2d_forward.restype = ctypes.c_int
        self.library.uray_avg_pool2d_backward.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _VOID_P, _VOID_P,
        ]
        self.library.uray_avg_pool2d_backward.restype = ctypes.c_int
        self.library.uray_upsample_nearest2d_forward.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _VOID_P, _VOID_P,
        ]
        self.library.uray_upsample_nearest2d_forward.restype = ctypes.c_int
        self.library.uray_upsample_nearest2d_backward.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _VOID_P, _VOID_P,
        ]
        self.library.uray_upsample_nearest2d_backward.restype = ctypes.c_int
        self.library.uray_upsample_bilinear2d_forward.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            ctypes.c_int, _VOID_P, _VOID_P,
        ]
        self.library.uray_upsample_bilinear2d_forward.restype = ctypes.c_int
        self.library.uray_upsample_bilinear2d_backward.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            ctypes.c_int, _VOID_P, _VOID_P,
        ]
        self.library.uray_upsample_bilinear2d_backward.restype = ctypes.c_int
        self.library.uray_upsample_trilinear3d_forward.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _SIZE_T, ctypes.c_int, _VOID_P, _VOID_P,
        ]
        self.library.uray_upsample_trilinear3d_forward.restype = ctypes.c_int
        self.library.uray_upsample_trilinear3d_backward.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _SIZE_T, ctypes.c_int, _VOID_P, _VOID_P,
        ]
        self.library.uray_upsample_trilinear3d_backward.restype = ctypes.c_int
        self.library.uray_upsample_nearest1d_forward.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _VOID_P, _VOID_P,
        ]
        self.library.uray_upsample_nearest1d_forward.restype = ctypes.c_int
        self.library.uray_upsample_nearest1d_backward.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _VOID_P, _VOID_P,
        ]
        self.library.uray_upsample_nearest1d_backward.restype = ctypes.c_int
        self.library.uray_upsample_nearest3d_forward.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _SIZE_T, _VOID_P, _VOID_P,
        ]
        self.library.uray_upsample_nearest3d_forward.restype = ctypes.c_int
        self.library.uray_upsample_nearest3d_backward.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _SIZE_T, _VOID_P, _VOID_P,
        ]
        self.library.uray_upsample_nearest3d_backward.restype = ctypes.c_int
        self.library.uray_max_pool3d_forward.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _VOID_P, _VOID_P, _SIZE_T_P,
        ]
        self.library.uray_max_pool3d_forward.restype = ctypes.c_int
        self.library.uray_max_pool3d_backward.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _VOID_P, _SIZE_T_P, _VOID_P,
        ]
        self.library.uray_max_pool3d_backward.restype = ctypes.c_int
        self.library.uray_avg_pool3d_forward.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _VOID_P, _VOID_P,
        ]
        self.library.uray_avg_pool3d_forward.restype = ctypes.c_int
        self.library.uray_avg_pool3d_backward.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _VOID_P, _VOID_P,
        ]
        self.library.uray_avg_pool3d_backward.restype = ctypes.c_int
        self.library.uray_max_pool1d_forward.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _VOID_P, _VOID_P, _SIZE_T_P,
        ]
        self.library.uray_max_pool1d_forward.restype = ctypes.c_int
        self.library.uray_max_pool1d_backward.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _VOID_P, _SIZE_T_P, _VOID_P,
        ]
        self.library.uray_max_pool1d_backward.restype = ctypes.c_int
        self.library.uray_avg_pool1d_forward.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _VOID_P, _VOID_P,
        ]
        self.library.uray_avg_pool1d_forward.restype = ctypes.c_int
        self.library.uray_avg_pool1d_backward.argtypes = [
            _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T, _SIZE_T,
            _VOID_P, _VOID_P,
        ]
        self.library.uray_avg_pool1d_backward.restype = ctypes.c_int
        self.library.uray_relu_forward.argtypes = [
            _SIZE_T, _VOID_P, _VOID_P,
        ]
        self.library.uray_relu_forward.restype = None
        self.library.uray_relu_backward.argtypes = [
            _SIZE_T, _VOID_P, _VOID_P, _VOID_P,
        ]
        self.library.uray_relu_backward.restype = None
        self.library.uray_attention_forward.argtypes = (
            [_SIZE_T] * 4 + [ctypes.c_int] + [_VOID_P] * 15
            + [ctypes.c_int, ctypes.c_int]
        )
        self.library.uray_attention_forward.restype = ctypes.c_int
        self.library.uray_attention_backward.argtypes = (
            [_SIZE_T] * 4 + [ctypes.c_int] + [_VOID_P] * 20
            + [ctypes.c_int, ctypes.c_int]
        )
        self.library.uray_attention_backward.restype = ctypes.c_int
        self.library.uray_incremental_attention_forward.argtypes = (
            [_SIZE_T] * 4 + [_VOID_P] * 7
        )
        self.library.uray_incremental_attention_forward.restype = ctypes.c_int
        self.library.uray_linear_project_rows.argtypes = (
            [_SIZE_T] * 4 + [_VOID_P] * 4
        )
        self.library.uray_linear_project_rows.restype = ctypes.c_int
        self.library.uray_attention_cache_append.argtypes = (
            [_SIZE_T] * 3 + [_VOID_P] * 3
        )
        self.library.uray_attention_cache_append.restype = ctypes.c_int
        self.library.uray_layer_norm_forward.argtypes = [
            _SIZE_T, _SIZE_T, _VOID_P, _VOID_P, _VOID_P,
            ctypes.c_double, _VOID_P, _VOID_P, _VOID_P,
        ]
        self.library.uray_layer_norm_forward.restype = ctypes.c_int
        self.library.uray_layer_norm_backward.argtypes = [
            _SIZE_T, _SIZE_T, _VOID_P, _VOID_P, _VOID_P, _VOID_P,
            _VOID_P, _VOID_P, _VOID_P,
        ]
        self.library.uray_layer_norm_backward.restype = ctypes.c_int

    def _array_is_finite(self, values):
        if not values:
            return True
        pointer, reference = _array_pointer(values, ctypes.c_double)
        return bool(
            self.library.uray_all_finite(len(values), pointer)
        )

    def _flat_numeric_array(self, data, name, validate=True):
        from tensor import NativeTensorBuffer

        if isinstance(data, NativeTensorBuffer):
            values = data.values
            if validate and not self._array_is_finite(values):
                raise RuntimeErrorUray(
                    f"{name}: элементы должны быть конечными числами"
                )
            return values
        return _flat_array(data, name, self._array_is_finite)

    def add(self, left, right):
        """Add equal-shaped values while preserving contiguous native storage."""
        from tensor import NativeTensorBuffer, Tensor

        shape = Tensor._shape_list(left)
        if Tensor._shape_list(right) != shape:
            raise RuntimeErrorUray("native add требует одинаковые формы")
        count = math.prod(shape)
        left_values = self._flat_numeric_array(left, "add left", validate=False)
        right_values = self._flat_numeric_array(right, "add right", validate=False)
        if len(left_values) != count or len(right_values) != count:
            raise RuntimeErrorUray("native add: неверная длина данных")
        if count == 0:
            return NativeTensorBuffer(array.array("d"), shape)
        result = array.array("d", [0.0]) * count
        left_pointer, left_ref = _array_pointer(left_values, ctypes.c_double)
        right_pointer, right_ref = _array_pointer(right_values, ctypes.c_double)
        result_pointer, result_ref = _array_pointer(result, ctypes.c_double)
        status = self.library.uray_add(
            count, left_pointer, right_pointer, result_pointer
        )
        if status:
            raise RuntimeErrorUray(
                f"Нативное сложение завершилось с кодом ошибки {status}"
            )
        return NativeTensorBuffer(result, shape)

    def multiply(self, left, right):
        """Multiply equal-shaped values in the native contiguous CPU kernel."""
        from tensor import NativeTensorBuffer, Tensor

        shape = Tensor._shape_list(left)
        if Tensor._shape_list(right) != shape:
            raise RuntimeErrorUray(
                "native multiply требует одинаковые формы"
            )
        count = math.prod(shape)
        left_values = self._flat_numeric_array(
            left, "multiply left", validate=False
        )
        right_values = self._flat_numeric_array(
            right, "multiply right", validate=False
        )
        if len(left_values) != count or len(right_values) != count:
            raise RuntimeErrorUray("native multiply: неверная длина данных")
        if count == 0:
            return NativeTensorBuffer(array.array("d"), shape)
        result = array.array("d", [0.0]) * count
        left_pointer, left_ref = _array_pointer(left_values, ctypes.c_double)
        right_pointer, right_ref = _array_pointer(right_values, ctypes.c_double)
        result_pointer, result_ref = _array_pointer(result, ctypes.c_double)
        status = self.library.uray_multiply(
            count, left_pointer, right_pointer, result_pointer
        )
        if status:
            raise RuntimeErrorUray(
                f"Нативное умножение завершилось с кодом ошибки {status}"
            )
        return NativeTensorBuffer(result, shape)

    def scale(self, data, scalar):
        """Scale numeric values while preserving contiguous native storage."""
        from tensor import NativeTensorBuffer, Tensor

        shape = Tensor._shape_list(data)
        count = math.prod(shape)
        values = self._flat_numeric_array(data, "scale", validate=False)
        if len(values) != count:
            raise RuntimeErrorUray("native scale: неверная длина данных")
        scalar = float(scalar)
        if count == 0:
            return NativeTensorBuffer(array.array("d"), shape)
        result = array.array("d", [0.0]) * count
        values_pointer, values_ref = _array_pointer(values, ctypes.c_double)
        result_pointer, result_ref = _array_pointer(result, ctypes.c_double)
        status = self.library.uray_scale(
            count, values_pointer, scalar, result_pointer
        )
        if status:
            raise RuntimeErrorUray(
                f"Нативное масштабирование завершилось с кодом ошибки {status}"
            )
        return NativeTensorBuffer(result, shape)

    def adam_update(
        self, parameters, gradient, first_moment, second_moment,
        learning_rate, beta1, beta2, epsilon, step,
    ):
        """Update parameters and Adam moments in flat native storage."""
        from tensor import NativeTensorBuffer, Tensor

        shape = Tensor._shape_list(parameters)
        if (
            Tensor._shape_list(gradient) != shape
            or Tensor._shape_list(first_moment) != shape
            or Tensor._shape_list(second_moment) != shape
        ):
            raise RuntimeErrorUray("Adam: формы параметров и состояний не совпадают")
        if not isinstance(step, int) or isinstance(step, bool) or step <= 0:
            raise RuntimeErrorUray("Adam: step должен быть положительным целым")
        # The C kernel validates every buffer before mutating any of them, so
        # avoid scanning native arrays a second time in this Python wrapper.
        def native_values(data, name):
            if isinstance(data, NativeTensorBuffer):
                return data.values
            return self._flat_numeric_array(data, name)

        parameter_values = native_values(parameters, "Adam parameters")
        gradient_values = native_values(gradient, "Adam gradient")
        first_values = native_values(first_moment, "Adam first moment")
        second_values = native_values(second_moment, "Adam second moment")
        count = math.prod(shape)
        if any(
            len(values) != count
            for values in (
                parameter_values, gradient_values, first_values, second_values
            )
        ):
            raise RuntimeErrorUray("Adam: неверная длина параметров или градиента")
        if count:
            parameter_pointer, parameter_ref = _array_pointer(
                parameter_values, ctypes.c_double
            )
            gradient_pointer, gradient_ref = _array_pointer(
                gradient_values, ctypes.c_double
            )
            first_pointer, first_ref = _array_pointer(
                first_values, ctypes.c_double
            )
            second_pointer, second_ref = _array_pointer(
                second_values, ctypes.c_double
            )
            adam_function = (
                self.library.uray_adam_update_scaled
                if self.use_scaled_adam
                else self.library.uray_adam_update
            )
            status = adam_function(
                count,
                parameter_pointer,
                gradient_pointer,
                first_pointer,
                second_pointer,
                float(learning_rate),
                float(beta1),
                float(beta2),
                float(epsilon),
                step,
            )
            if status:
                raise RuntimeErrorUray(
                    f"Нативный Adam завершился с кодом ошибки {status}"
                )
        return (
            NativeTensorBuffer(parameter_values, shape),
            NativeTensorBuffer(first_values, shape),
            NativeTensorBuffer(second_values, shape),
        )

    def reduce_sum_rows(self, data, as_buffer=False):
        """Sum a contiguous [rows, features] matrix along its row axis."""
        from tensor import NativeTensorBuffer, Tensor

        shape = Tensor._shape_list(data)
        if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
            raise RuntimeErrorUray("sum_rows ожидает матрицу [rows, features]")
        values = self._flat_numeric_array(data, "sum_rows input")
        result = array.array("d", [0.0]) * shape[1]
        input_pointer, input_ref = _array_pointer(values, ctypes.c_double)
        output_pointer, output_ref = _array_pointer(result, ctypes.c_double)
        status = self.library.uray_reduce_sum_rows(
            shape[0], shape[1], input_pointer, output_pointer
        )
        if status:
            raise RuntimeErrorUray(
                f"Нативная сумма строк завершилась с кодом ошибки {status}"
            )
        return (
            NativeTensorBuffer(result, [shape[1]])
            if as_buffer else list(result)
        )

    def softmax_cross_entropy_forward(self, logits, targets, as_buffer=False):
        """Compute stable softmax cross-entropy and probabilities in C."""
        from tensor import NativeTensorBuffer, Tensor

        shape = Tensor._shape_list(logits)
        if len(shape) not in (1, 2) or not shape or any(dim <= 0 for dim in shape):
            raise RuntimeErrorUray(
                "cross_entropy ожидает непустые logits формы [C] или [N,C]"
            )
        if Tensor._shape_list(targets) != shape:
            raise RuntimeErrorUray(
                "cross_entropy ожидает logits и labels одинаковой формы"
            )
        single = len(shape) == 1
        rows = 1 if single else shape[0]
        classes = shape[-1]
        count = rows * classes
        logits_values = self._flat_numeric_array(logits, "cross_entropy logits")
        target_values = self._flat_numeric_array(targets, "cross_entropy targets")
        if len(logits_values) != count or len(target_values) != count:
            raise RuntimeErrorUray("cross_entropy: неверная длина входных данных")

        probabilities = array.array("d", [0.0]) * count
        logits_pointer, logits_ref = _array_pointer(
            logits_values, ctypes.c_double
        )
        targets_pointer, targets_ref = _array_pointer(
            target_values, ctypes.c_double
        )
        probabilities_pointer, probabilities_ref = _array_pointer(
            probabilities, ctypes.c_double
        )
        loss = ctypes.c_double(0.0)
        status = self.library.uray_softmax_cross_entropy_forward(
            rows,
            classes,
            logits_pointer,
            targets_pointer,
            probabilities_pointer,
            ctypes.byref(loss),
        )
        if status:
            raise RuntimeErrorUray(
                f"Нативный cross_entropy завершился с кодом ошибки {status}"
            )
        probability_data = (
            NativeTensorBuffer(probabilities, shape)
            if as_buffer else (
                probabilities.tolist()
                if single else _nested_from_flat(probabilities, shape)
            )
        )
        return loss.value, probability_data

    def softmax_cross_entropy_backward(
        self, gradient, probabilities, targets, as_buffer=False
    ):
        """Return dL/dlogits for the matching native forward operation."""
        from tensor import NativeTensorBuffer, Tensor

        shape = Tensor._shape_list(probabilities)
        if len(shape) not in (1, 2) or not shape or any(dim <= 0 for dim in shape):
            raise RuntimeErrorUray(
                "cross_entropy backward ожидает непустую форму [C] или [N,C]"
            )
        if Tensor._shape_list(targets) != shape:
            raise RuntimeErrorUray(
                "cross_entropy backward ожидает одинаковые формы"
            )
        single = len(shape) == 1
        rows = 1 if single else shape[0]
        classes = shape[-1]
        count = rows * classes
        probability_values = self._flat_numeric_array(
            probabilities, "cross_entropy probabilities"
        )
        target_values = self._flat_numeric_array(targets, "cross_entropy targets")
        result = array.array("d", [0.0]) * count
        probabilities_pointer, probabilities_ref = _array_pointer(
            probability_values, ctypes.c_double
        )
        targets_pointer, targets_ref = _array_pointer(
            target_values, ctypes.c_double
        )
        result_pointer, result_ref = _array_pointer(result, ctypes.c_double)
        status = self.library.uray_softmax_cross_entropy_backward(
            rows,
            classes,
            probabilities_pointer,
            targets_pointer,
            float(gradient),
            result_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                f"Нативный cross_entropy backward завершился с кодом ошибки {status}"
            )
        if as_buffer:
            return NativeTensorBuffer(result, shape)
        return result.tolist() if single else _nested_from_flat(result, shape)

    def softmax_cross_entropy_indices_forward(
        self, logits, targets, as_buffer=False
    ):
        """Compute softmax cross-entropy from integer class indices in C."""
        from tensor import NativeTensorBuffer, Tensor

        shape = Tensor._shape_list(logits)
        if len(shape) not in (1, 2) or not shape or any(dim <= 0 for dim in shape):
            raise RuntimeErrorUray(
                "cross_entropy_indices ожидает logits формы [C] или [N,C]"
            )
        single = len(shape) == 1
        rows = 1 if single else shape[0]
        classes = shape[-1]
        if isinstance(targets, int) and not isinstance(targets, bool):
            target_values = [targets]
        elif isinstance(targets, (list, tuple)):
            target_values = list(targets)
        else:
            raise RuntimeErrorUray(
                "cross_entropy_indices ожидает целочисленные индексы классов"
            )
        if len(target_values) != rows:
            raise RuntimeErrorUray(
                "cross_entropy_indices: число меток не совпадает с числом строк"
            )
        for target in target_values:
            if (
                not isinstance(target, int) or isinstance(target, bool) or
                target < 0 or target >= classes
            ):
                raise RuntimeErrorUray(
                    "cross_entropy_indices: индекс класса вне допустимого диапазона"
                )

        count = rows * classes
        logits_values = self._flat_numeric_array(
            logits, "cross_entropy_indices logits"
        )
        if len(logits_values) != count:
            raise RuntimeErrorUray(
                "cross_entropy_indices: неверная длина logits"
            )
        probabilities = array.array("d", [0.0]) * count
        logits_pointer, logits_ref = _array_pointer(
            logits_values, ctypes.c_double
        )
        target_storage = (_SIZE_T * rows)(*target_values)
        probabilities_pointer, probabilities_ref = _array_pointer(
            probabilities, ctypes.c_double
        )
        loss = ctypes.c_double(0.0)
        status = self.library.uray_softmax_cross_entropy_indices_forward(
            rows,
            classes,
            logits_pointer,
            target_storage,
            probabilities_pointer,
            ctypes.byref(loss),
        )
        if status:
            raise RuntimeErrorUray(
                "Нативный cross_entropy_indices завершился с "
                f"кодом ошибки {status}"
            )
        probability_data = (
            NativeTensorBuffer(probabilities, shape)
            if as_buffer else (
                probabilities.tolist()
                if single else _nested_from_flat(probabilities, shape)
            )
        )
        return loss.value, probability_data

    def softmax_cross_entropy_indices_backward(
        self, gradient, probabilities, targets, as_buffer=False
    ):
        """Return dL/dlogits for sparse class-index labels."""
        from tensor import NativeTensorBuffer, Tensor

        shape = Tensor._shape_list(probabilities)
        if len(shape) not in (1, 2) or not shape or any(dim <= 0 for dim in shape):
            raise RuntimeErrorUray(
                "cross_entropy_indices backward ожидает форму [C] или [N,C]"
            )
        single = len(shape) == 1
        rows = 1 if single else shape[0]
        classes = shape[-1]
        if isinstance(targets, int) and not isinstance(targets, bool):
            target_values = [targets]
        elif isinstance(targets, (list, tuple)):
            target_values = list(targets)
        else:
            raise RuntimeErrorUray(
                "cross_entropy_indices backward ожидает индексы классов"
            )
        if len(target_values) != rows:
            raise RuntimeErrorUray(
                "cross_entropy_indices backward: неверное число меток"
            )
        for target in target_values:
            if (
                not isinstance(target, int) or isinstance(target, bool) or
                target < 0 or target >= classes
            ):
                raise RuntimeErrorUray(
                    "cross_entropy_indices backward: индекс класса вне диапазона"
                )

        count = rows * classes
        probability_values = self._flat_numeric_array(
            probabilities, "cross_entropy_indices probabilities"
        )
        if len(probability_values) != count:
            raise RuntimeErrorUray(
                "cross_entropy_indices backward: неверная длина probabilities"
            )
        result = array.array("d", [0.0]) * count
        probabilities_pointer, probabilities_ref = _array_pointer(
            probability_values, ctypes.c_double
        )
        target_storage = (_SIZE_T * rows)(*target_values)
        result_pointer, result_ref = _array_pointer(result, ctypes.c_double)
        status = self.library.uray_softmax_cross_entropy_indices_backward(
            rows,
            classes,
            probabilities_pointer,
            target_storage,
            float(gradient),
            result_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                "Нативный cross_entropy_indices backward завершился с "
                f"кодом ошибки {status}"
            )
        if as_buffer:
            return NativeTensorBuffer(result, shape)
        return result.tolist() if single else _nested_from_flat(result, shape)

    def sum_all(self, data):
        """Sum nested tensor data without recursively visiting every scalar."""
        from tensor import NativeTensorBuffer, Tensor

        shape = Tensor._shape_list(data)
        values = array.array("d")
        if isinstance(data, NativeTensorBuffer):
            values = data.values
        elif len(shape) == 4:
            values = _flat_4d_array(data)
        elif len(shape) == 3:
            for sample in data:
                for row in sample:
                    values.extend(row)
        elif len(shape) == 2:
            for row in data:
                values.extend(row)
        elif len(shape) == 1:
            values.extend(data)
        else:
            values = self._flat_numeric_array(data, "sum")
        if not values:
            return 0.0
        result = ctypes.c_double()
        values_pointer, values_ref = _array_pointer(values, ctypes.c_double)
        status = self.library.uray_sum_all(
            len(values), values_pointer, ctypes.byref(result)
        )
        if status == 0:
            return result.value
        try:
            return math.fsum(values)
        except (OverflowError, ValueError):
            return sum(values)

    def full_like(self, data, scalar):
        """Build independent nested rows filled with one scalar."""
        from tensor import NativeTensorBuffer, Tensor

        shape = Tensor._shape_list(data)
        scalar = float(scalar)
        if isinstance(data, NativeTensorBuffer):
            return NativeTensorBuffer(
                array.array("d", [scalar]) * math.prod(shape), shape
            )

        def build(dimensions):
            if not dimensions:
                return scalar
            if len(dimensions) == 1:
                return [scalar] * dimensions[0]
            return [build(dimensions[1:]) for _ in range(dimensions[0])]

        return build(shape)

    def layer_norm_forward(self, data, weight, bias, epsilon, as_buffer=False):
        from tensor import NativeTensorBuffer, Tensor

        shape = Tensor._shape_list(data)
        if not shape or shape[-1] <= 0:
            raise RuntimeErrorUray("layer_norm ожидает непустую ось признаков")
        features = shape[-1]
        count = math.prod(shape)
        rows = count // features
        if rows <= 0:
            raise RuntimeErrorUray("layer_norm ожидает непустые строки")

        input_values = self._flat_numeric_array(data, "layer_norm input")
        weight_values = self._flat_numeric_array(weight, "layer_norm weight")
        bias_values = self._flat_numeric_array(bias, "layer_norm bias")
        if len(input_values) != count or len(weight_values) != features or len(bias_values) != features:
            raise RuntimeErrorUray("layer_norm: неверные размерности")

        normalized = array.array("d", [0.0]) * count
        inverse_std = array.array("d", [0.0]) * rows
        output = array.array("d", [0.0]) * count
        input_pointer, input_ref = _array_pointer(input_values, ctypes.c_double)
        weight_pointer, weight_ref = _array_pointer(weight_values, ctypes.c_double)
        bias_pointer, bias_ref = _array_pointer(bias_values, ctypes.c_double)
        normalized_pointer, normalized_ref = _array_pointer(
            normalized, ctypes.c_double
        )
        inverse_pointer, inverse_ref = _array_pointer(
            inverse_std, ctypes.c_double
        )
        output_pointer, output_ref = _array_pointer(output, ctypes.c_double)
        status = self.library.uray_layer_norm_forward(
            rows, features, input_pointer, weight_pointer, bias_pointer,
            float(epsilon), normalized_pointer, inverse_pointer, output_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                f"Нативная layer_norm завершилась с кодом ошибки {status}"
            )
        context = {
            "shape": shape,
            "features": features,
            "normalized": normalized,
            "inverse_std": inverse_std,
            "weight": weight_values,
        }
        output_data = (
            NativeTensorBuffer(output, shape)
            if as_buffer else _nested_from_flat(output, shape)
        )
        return output_data, context

    def layer_norm_backward(self, gradient, context, as_buffer=False):
        shape = context["shape"]
        features = context["features"]
        count = math.prod(shape)
        rows = count // features
        gradient_values = self._flat_numeric_array(
            gradient, "layer_norm gradient"
        )
        if len(gradient_values) != count:
            raise RuntimeErrorUray(
                "layer_norm: неверная форма градиента"
            )
        normalized = context["normalized"]
        inverse_std = context["inverse_std"]
        weights = context["weight"]
        grad_input = array.array("d", [0.0]) * count
        grad_weight = array.array("d", [0.0]) * features
        grad_bias = array.array("d", [0.0]) * features
        gradient_pointer, gradient_ref = _array_pointer(
            gradient_values, ctypes.c_double
        )
        normalized_pointer, normalized_ref = _array_pointer(
            normalized, ctypes.c_double
        )
        inverse_pointer, inverse_ref = _array_pointer(
            inverse_std, ctypes.c_double
        )
        weight_pointer, weight_ref = _array_pointer(weights, ctypes.c_double)
        input_pointer, input_ref = _array_pointer(grad_input, ctypes.c_double)
        weight_grad_pointer, weight_grad_ref = _array_pointer(
            grad_weight, ctypes.c_double
        )
        bias_grad_pointer, bias_grad_ref = _array_pointer(
            grad_bias, ctypes.c_double
        )
        status = self.library.uray_layer_norm_backward(
            rows, features, gradient_pointer, normalized_pointer,
            inverse_pointer, weight_pointer, input_pointer,
            weight_grad_pointer, bias_grad_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                f"Нативный backward layer_norm завершился с кодом ошибки {status}"
            )
        from tensor import NativeTensorBuffer

        input_gradient = (
            NativeTensorBuffer(grad_input, shape)
            if as_buffer else _nested_from_flat(grad_input, shape)
        )
        return (
            input_gradient,
            list(grad_weight),
            list(grad_bias),
        )

    def embedding_lookup(self, weights, indices, as_buffer=False):
        """Gather embedding rows for integer-valued token indices."""
        from tensor import NativeTensorBuffer, Tensor

        weight_shape = Tensor._shape_list(weights)
        index_shape = Tensor._shape_list(indices)
        if (
            len(weight_shape) != 2
            or any(dimension <= 0 for dimension in weight_shape)
            or any(dimension <= 0 for dimension in index_shape)
        ):
            raise RuntimeErrorUray(
                "embedding ожидает таблицу [vocabulary, features] "
                "и непустые индексы"
            )
        vocabulary_size, embedding_dim = weight_shape
        index_count = math.prod(index_shape) if index_shape else 1
        weight_values = self._flat_numeric_array(
            weights, "embedding weights", validate=False
        )
        index_values = self._flat_numeric_array(
            indices, "embedding indices", validate=False
        )
        if len(weight_values) != vocabulary_size * embedding_dim:
            raise RuntimeErrorUray("embedding: неверная длина таблицы")
        if len(index_values) != index_count:
            raise RuntimeErrorUray("embedding: неверная длина индексов")
        output_shape = index_shape + [embedding_dim]
        output = array.array("d", [0.0]) * (index_count * embedding_dim)
        weight_pointer, weight_ref = _array_pointer(
            weight_values, ctypes.c_double
        )
        index_pointer, index_ref = _array_pointer(
            index_values, ctypes.c_double
        )
        output_pointer, output_ref = _array_pointer(
            output, ctypes.c_double
        )
        status = self.library.uray_embedding_lookup(
            vocabulary_size,
            embedding_dim,
            index_count,
            weight_pointer,
            index_pointer,
            output_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                "embedding: индексы должны быть целыми числами в диапазоне "
                f"[0, {vocabulary_size}), а выбранные веса — конечными"
            )
        if as_buffer:
            return NativeTensorBuffer(output, output_shape)
        return _nested_from_flat(output, output_shape)

    def embedding_backward(
        self, indices, output_gradient, vocabulary_size, embedding_dim,
        as_buffer=False,
    ):
        """Scatter-add embedding gradients into a dense weight gradient."""
        from tensor import NativeTensorBuffer, Tensor

        index_shape = Tensor._shape_list(indices)
        gradient_shape = Tensor._shape_list(output_gradient)
        expected_shape = index_shape + [embedding_dim]
        if (
            vocabulary_size <= 0
            or embedding_dim <= 0
            or any(dimension <= 0 for dimension in index_shape)
            or gradient_shape != expected_shape
        ):
            raise RuntimeErrorUray("embedding backward: несовместимые формы")
        index_count = math.prod(index_shape) if index_shape else 1
        index_values = self._flat_numeric_array(
            indices, "embedding indices", validate=False
        )
        gradient_values = self._flat_numeric_array(
            output_gradient, "embedding output gradient", validate=False
        )
        if len(index_values) != index_count:
            raise RuntimeErrorUray("embedding backward: неверная длина индексов")
        if len(gradient_values) != index_count * embedding_dim:
            raise RuntimeErrorUray(
                "embedding backward: неверная длина градиента"
            )
        result = array.array(
            "d", [0.0]
        ) * (vocabulary_size * embedding_dim)
        index_pointer, index_ref = _array_pointer(
            index_values, ctypes.c_double
        )
        gradient_pointer, gradient_ref = _array_pointer(
            gradient_values, ctypes.c_double
        )
        result_pointer, result_ref = _array_pointer(
            result, ctypes.c_double
        )
        status = self.library.uray_embedding_backward(
            vocabulary_size,
            embedding_dim,
            index_count,
            index_pointer,
            gradient_pointer,
            result_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                "embedding backward: invalid index or non-finite gradient"
            )
        if as_buffer:
            return NativeTensorBuffer(result, [vocabulary_size, embedding_dim])
        return _nested_from_flat(result, [vocabulary_size, embedding_dim])

    @staticmethod
    def _index_arguments(shape, indices, axis, name):
        if (
            not isinstance(axis, int)
            or isinstance(axis, bool)
            or axis < 0
            or axis >= len(shape)
        ):
            raise RuntimeErrorUray(f"{name}: ось вне диапазона")
        if not isinstance(indices, (list, tuple)):
            raise RuntimeErrorUray(f"{name}: индексы должны быть списком")
        if not indices:
            raise RuntimeErrorUray(f"{name}: список индексов не может быть пустым")
        axis_size = shape[axis]
        checked = []
        for index in indices:
            if (
                not isinstance(index, int)
                or isinstance(index, bool)
                or index < 0
                or index >= axis_size
            ):
                raise RuntimeErrorUray(f"{name}: индекс вне диапазона")
            checked.append(index)
        outer_count = math.prod(shape[:axis]) if axis else 1
        inner_count = math.prod(shape[axis + 1:]) if axis + 1 < len(shape) else 1
        return outer_count, axis_size, inner_count, checked

    def index_select(self, data, indices, axis=0, as_buffer=False):
        """Select arbitrary positions along one axis using the built-in C kernel."""
        from tensor import NativeTensorBuffer, Tensor

        shape = Tensor._shape_list(data)
        outer, axis_size, inner, checked = self._index_arguments(
            shape, indices, axis, "index_select"
        )
        values = self._flat_numeric_array(data, "index_select input")
        if len(values) != math.prod(shape):
            raise RuntimeErrorUray("index_select: неверная длина тензора")
        output_shape = list(shape)
        output_shape[axis] = len(checked)
        output = array.array("d", [0.0]) * math.prod(output_shape)
        index_values = (_SIZE_T * len(checked))(*checked)
        input_pointer, input_ref = _array_pointer(values, ctypes.c_double)
        index_pointer = ctypes.cast(index_values, _VOID_P) if checked else _VOID_P()
        index_ref = index_values
        output_pointer, output_ref = _array_pointer(output, ctypes.c_double)
        status = self.library.uray_index_select(
            outer, axis_size, inner, len(checked),
            input_pointer, index_pointer, output_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                "index_select: неверные индексы или нечисловые данные"
            )
        if as_buffer:
            return NativeTensorBuffer(output, output_shape)
        return _nested_from_flat(output, output_shape)

    def index_add(self, base, indices, updates, axis=0, as_buffer=False):
        """Add rows at indexed positions; repeated indices accumulate."""
        from tensor import NativeTensorBuffer, Tensor

        shape = Tensor._shape_list(base)
        outer, axis_size, inner, checked = self._index_arguments(
            shape, indices, axis, "index_add"
        )
        expected = list(shape)
        expected[axis] = len(checked)
        if Tensor._shape_list(updates) != expected:
            raise RuntimeErrorUray(
                f"index_add: updates должны иметь форму {expected}"
            )
        base_values = self._flat_numeric_array(base, "index_add base")
        update_values = self._flat_numeric_array(updates, "index_add updates")
        if len(base_values) != math.prod(shape) or len(update_values) != math.prod(expected):
            raise RuntimeErrorUray("index_add: неверная длина данных")
        output = array.array("d", [0.0]) * math.prod(shape)
        index_values = (_SIZE_T * len(checked))(*checked)
        base_pointer, base_ref = _array_pointer(base_values, ctypes.c_double)
        index_pointer = ctypes.cast(index_values, _VOID_P) if checked else _VOID_P()
        index_ref = index_values
        update_pointer, update_ref = _array_pointer(update_values, ctypes.c_double)
        output_pointer, output_ref = _array_pointer(output, ctypes.c_double)
        status = self.library.uray_index_add(
            outer, axis_size, inner, len(checked),
            base_pointer, index_pointer, update_pointer, output_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                "index_add: неверные индексы или нечисловые данные"
            )
        if as_buffer:
            return NativeTensorBuffer(output, shape)
        return _nested_from_flat(output, shape)

    def matmul(
        self, left, right, validated=False, transposed_left=False,
        transposed_right=False, as_buffer=False, output_shape=None,
    ):
        from tensor import NativeTensorBuffer, Tensor

        left_shape = Tensor._shape_list(left)
        right_shape = Tensor._shape_list(right)
        left_vector = len(left_shape) == 1
        right_vector = len(right_shape) == 1
        if left_vector:
            left = (
                left.reshape([1, left_shape[0]])
                if isinstance(left, NativeTensorBuffer) else [left]
            )
            left_shape = Tensor._shape_list(left)
        if right_vector:
            right = (
                right.reshape([right_shape[0], 1])
                if isinstance(right, NativeTensorBuffer)
                else [[value] for value in right]
            )
            right_shape = Tensor._shape_list(right)
        if len(left_shape) != 2 or len(right_shape) != 2:
            raise RuntimeErrorUray("matmul: ожидаются непустые матрицы")
        if validated:
            for value, shape, name in (
                (left, left_shape, "left"),
                (right, right_shape, "right"),
            ):
                if (
                    not isinstance(value, NativeTensorBuffer)
                    and (
                        not isinstance(value, list) or not value
                        or not isinstance(value[0], list)
                    )
                ):
                    raise RuntimeErrorUray(
                        f"matmul: {name} должен быть матрицей"
                    )

        if transposed_left:
            m, k = left_shape[1], left_shape[0]
        else:
            m, k = left_shape
        if transposed_right:
            right_k, n = right_shape[1], right_shape[0]
        else:
            right_k, n = right_shape
        if k != right_k:
            raise RuntimeErrorUray("Несовместимые размерности для matmul")
        if m <= 0 or k <= 0 or n <= 0:
            raise RuntimeErrorUray("matmul: ожидаются непустые матрицы")
        a = self._flat_numeric_array(left, "matmul left", validate=False)
        b = self._flat_numeric_array(right, "matmul right", validate=False)
        if len(a) != m * k or len(b) != k * n:
            raise RuntimeErrorUray("matmul: неверная длина матриц")
        c = array.array("d", [0.0]) * (m * n)
        ap, ar = _array_pointer(a, ctypes.c_double)
        bp, br = _array_pointer(b, ctypes.c_double)
        cp, cr = _array_pointer(c, ctypes.c_double)
        matmul_function = (
            self.library.uray_matmul_f32_ex
            if self.use_float32_matmul else self.library.uray_matmul_ex
        )
        status = matmul_function(
            m, k, n, ap, bp,
            int(transposed_left), int(transposed_right), cp,
        )
        if status:
            raise RuntimeErrorUray(
                f"Нативный matmul завершился с кодом ошибки {status}"
            )
        if as_buffer:
            return NativeTensorBuffer(
                c, output_shape if output_shape is not None else [m, n]
            )
        if left_vector and right_vector:
            return c[0]
        if left_vector:
            return list(c)
        if right_vector:
            return [c[row] for row in range(m)]
        return [list(c[row * n:(row + 1) * n]) for row in range(m)]

    def matmul_bias(
        self, left, right, bias, validated=False, as_buffer=False,
        output_shape=None, transpose_right=False,
    ):
        """Compute a dense linear layer in one native call."""
        from tensor import NativeTensorBuffer, Tensor

        if validated:
            left_rows = left
            right_rows = right
            if (
                not isinstance(left_rows, NativeTensorBuffer)
                and (
                    not isinstance(left_rows, list) or not left_rows
                    or not isinstance(left_rows[0], list)
                )
            ) or (
                not isinstance(right_rows, NativeTensorBuffer)
                and (
                    not isinstance(right_rows, list) or not right_rows
                    or not isinstance(right_rows[0], list)
                )
            ):
                raise RuntimeErrorUray("linear: ожидаются непустые матрицы")
        else:
            left_rows = (
                left if isinstance(left, NativeTensorBuffer)
                else _as_matrix(left, "linear")
            )
            right_rows = (
                right if isinstance(right, NativeTensorBuffer)
                else _as_matrix(right, "linear")
            )
        if isinstance(left_rows, NativeTensorBuffer):
            if len(left_rows.shape) != 2:
                raise RuntimeErrorUray("linear: native input должен быть матрицей")
            m, k = left_rows.shape
        else:
            m, k = len(left_rows), len(left_rows[0])
        right_shape = Tensor._shape_list(right_rows)
        if len(right_shape) != 2:
            raise RuntimeErrorUray("linear: weight должен быть матрицей")
        if transpose_right:
            n, right_k = right_shape
        else:
            right_k, n = right_shape
        if k != right_k:
            raise RuntimeErrorUray("Несовместимые размерности для linear")
        # The native entry point validates every value before writing output;
        # avoid scanning these buffers once in Python and again in C.
        bias_values = self._flat_numeric_array(
            bias, "linear bias", validate=False
        )
        if len(bias_values) != n:
            raise RuntimeErrorUray("linear bias должен иметь форму [output_size]")

        a = self._flat_numeric_array(
            left_rows, "linear input", validate=False
        )
        b = self._flat_numeric_array(
            right_rows, "linear weight", validate=False
        )
        c = array.array("d", [0.0]) * (m * n)
        ap, ar = _array_pointer(a, ctypes.c_double)
        bp, br = _array_pointer(b, ctypes.c_double)
        bias_pointer, bias_ref = _array_pointer(bias_values, ctypes.c_double)
        cp, cr = _array_pointer(c, ctypes.c_double)
        matmul_bias_function = (
            self.library.uray_matmul_bias_f32
            if self.use_float32_matmul else self.library.uray_matmul_bias
        )
        status = matmul_bias_function(
            m, k, n, ap, bp, bias_pointer, int(transpose_right), cp
        )
        if status:
            raise RuntimeErrorUray(
                f"Нативный linear завершился с кодом ошибки {status}"
            )
        if as_buffer:
            from tensor import NativeTensorBuffer

            return NativeTensorBuffer(
                c, output_shape if output_shape is not None else [m, n]
            )
        return [list(c[row * n:(row + 1) * n]) for row in range(m)]

    def linear_project_rows(self, inputs, weights, bias):
        from tensor import NativeTensorBuffer, Tensor

        input_shape = Tensor._shape_list(inputs)
        weight_shape = Tensor._shape_list(weights)
        bias_shape = Tensor._shape_list(bias)
        if len(input_shape) != 3:
            raise RuntimeErrorUray(
                "native linear_project_rows ожидает [batch, rows, features]"
            )
        batches, rows, input_features = input_shape
        if (
            batches <= 0
            or rows <= 0
            or input_features <= 0
            or len(weight_shape) != 2
            or weight_shape[0] != input_features
            or weight_shape[1] <= 0
            or bias_shape != [weight_shape[1]]
        ):
            raise RuntimeErrorUray(
                "native linear_project_rows: несовместимые формы"
            )
        output_features = weight_shape[1]
        input_values = self._flat_numeric_array(
            inputs, "native projection input"
        )
        weight_values = self._flat_numeric_array(
            weights, "native projection weight"
        )
        bias_values = self._flat_numeric_array(
            bias, "native projection bias"
        )
        output_values = array.array(
            "d", [0.0]
        ) * (batches * rows * output_features)
        buffers = [input_values, weight_values, bias_values, output_values]
        pointer_refs = [
            _array_pointer(buffer, ctypes.c_double) for buffer in buffers
        ]
        pointers = [pointer[0] for pointer in pointer_refs]
        status = self.library.uray_linear_project_rows(
            batches, rows, input_features, output_features, *pointers
        )
        if status:
            raise RuntimeErrorUray(
                f"native projection завершилась с кодом ошибки {status}"
            )
        return NativeTensorBuffer(
            output_values, [batches, rows, output_features]
        )

    def append_attention_cache(
        self, past, current_rows, batches, past_length, features
    ):
        from tensor import NativeTensorBuffer, Tensor

        if (
            not isinstance(batches, int)
            or isinstance(batches, bool)
            or batches <= 0
            or not isinstance(past_length, int)
            or isinstance(past_length, bool)
            or past_length < 0
            or not isinstance(features, int)
            or isinstance(features, bool)
            or features <= 0
        ):
            raise RuntimeErrorUray("native attention cache: неверные размеры")
        current_shape = Tensor._shape_list(current_rows)
        if current_shape != [batches, features]:
            raise RuntimeErrorUray(
                "native attention cache: current rows имеют неверную форму"
            )
        if past_length == 0:
            if past is not None:
                raise RuntimeErrorUray(
                    "native attention cache: past должен отсутствовать при length=0"
                )
            past_values = None
        else:
            if past is None:
                raise RuntimeErrorUray(
                    "native attention cache: отсутствуют past keys/values"
                )
            if Tensor._shape_list(past) != [
                batches, past_length, features
            ]:
                raise RuntimeErrorUray(
                    "native attention cache: past имеет неверную форму"
                )
            past_values = self._flat_numeric_array(
                past, "native attention cache past"
            )
        current_values = self._flat_numeric_array(
            current_rows, "native attention cache current"
        )
        output_length = past_length + 1
        output_values = array.array(
            "d", [0.0]
        ) * (batches * output_length * features)
        if past_values is None:
            past_pointer = _VOID_P()
            past_reference = None
        else:
            past_pointer, past_reference = _array_pointer(
                past_values, ctypes.c_double
            )
        current_pointer, current_reference = _array_pointer(
            current_values, ctypes.c_double
        )
        output_pointer, output_reference = _array_pointer(
            output_values, ctypes.c_double
        )
        status = self.library.uray_attention_cache_append(
            batches, past_length, features,
            past_pointer, current_pointer, output_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                f"native attention cache append завершился с кодом {status}"
            )
        return NativeTensorBuffer(
            output_values, [batches, output_length, features]
        )

    def incremental_attention_forward(
        self, queries, keys, values, key_padding_mask,
        output_weight, output_bias, heads, as_buffer=False
    ):
        from tensor import NativeTensorBuffer, Tensor

        query_shape = Tensor._shape_list(queries)
        key_shape = Tensor._shape_list(keys)
        value_shape = Tensor._shape_list(values)
        if (
            len(query_shape) != 2
            or len(key_shape) != 3
            or value_shape != key_shape
        ):
            raise RuntimeErrorUray(
                "incremental attention ожидает query [batch, features] "
                "и key/value [batch, sequence, features]"
            )
        batches, features = query_shape
        key_batches, key_length, key_features = key_shape
        if (
            batches <= 0
            or key_batches != batches
            or key_length <= 0
            or key_features != features
            or heads <= 0
            or features % heads
        ):
            raise RuntimeErrorUray(
                "incremental attention: несовместимые batch/features/heads"
            )
        mask_shape = Tensor._shape_list(key_padding_mask)
        if mask_shape != [batches, key_length] or any(
            type(value) is not bool
            for row in key_padding_mask for value in row
        ):
            raise RuntimeErrorUray(
                "incremental attention: неверная форма key_padding_mask"
            )
        if Tensor._shape_list(output_weight) != [features, features]:
            raise RuntimeErrorUray(
                "incremental attention: output_weight должен иметь форму "
                "[features, features]"
            )
        if Tensor._shape_list(output_bias) != [features]:
            raise RuntimeErrorUray(
                "incremental attention: output_bias должен иметь форму [features]"
            )

        query_values = self._flat_numeric_array(
            queries, "incremental attention query"
        )
        key_values = self._flat_numeric_array(
            keys, "incremental attention keys"
        )
        value_values = self._flat_numeric_array(
            values, "incremental attention values"
        )
        weight_values = self._flat_numeric_array(
            output_weight, "incremental attention output weight"
        )
        bias_values = self._flat_numeric_array(
            output_bias, "incremental attention output bias"
        )
        mask_values = array.array(
            "i",
            (
                1 if padded else 0
                for row in key_padding_mask
                for padded in row
            ),
        )
        output_values = array.array("d", [0.0]) * (batches * features)
        buffers = [
            query_values, key_values, value_values, mask_values,
            weight_values, bias_values, output_values,
        ]
        pointer_refs = [
            _array_pointer(
                buffer,
                ctypes.c_int if buffer is mask_values else ctypes.c_double,
            )
            for buffer in buffers
        ]
        pointers = [pointer[0] for pointer in pointer_refs]
        status = self.library.uray_incremental_attention_forward(
            batches, features, key_length, heads, *pointers
        )
        if status == 3:
            raise RuntimeErrorUray(
                "incremental attention: для query нет доступного encoder key"
            )
        if status:
            raise RuntimeErrorUray(
                f"Нативный incremental attention завершился с кодом ошибки {status}"
            )
        result_shape = [batches, features]
        if as_buffer:
            return NativeTensorBuffer(output_values, result_shape)
        return _nested_from_flat(output_values, result_shape)

    def multihead_attention_forward(
        self, input_data, weights, biases, heads, causal, as_buffer=False
    ):
        from tensor import NativeTensorBuffer, Tensor

        original_shape = Tensor._shape_list(input_data)
        squeeze_batch = len(original_shape) == 2
        if squeeze_batch:
            batches, sequence, features = 1, *original_shape
        elif len(original_shape) == 3:
            batches, sequence, features = original_shape
        else:
            raise RuntimeErrorUray(
                "Нативный attention ожидает [sequence, features] "
                "или [batch, sequence, features]"
            )
        if (
            batches <= 0 or sequence <= 0 or features <= 0 or heads <= 0
            or features % heads != 0
            or len(weights) != 4 or len(biases) != 4
        ):
            raise RuntimeErrorUray("Неверные размерности нативного attention")

        input_values = self._flat_numeric_array(input_data, "attention input")
        weight_values = [
            self._flat_numeric_array(value, "attention weight")
            for value in weights
        ]
        bias_values = [
            self._flat_numeric_array(value, "attention bias")
            for value in biases
        ]
        output_count = batches * sequence * features
        attention_count = batches * sequence * features
        score_count = batches * heads * sequence * sequence
        output_values = array.array("d", [0.0]) * output_count
        queries = array.array("d", [0.0]) * attention_count
        keys = array.array("d", [0.0]) * attention_count
        values = array.array("d", [0.0]) * attention_count
        probabilities = array.array("d", [0.0]) * score_count
        merged = array.array("d", [0.0]) * output_count
        buffers = [
            input_values, *weight_values, *bias_values, output_values,
            queries, keys, values, probabilities, merged,
        ]
        pointer_refs = [
            _array_pointer(buffer, ctypes.c_double) for buffer in buffers
        ]
        pointers = [pointer[0] for pointer in pointer_refs]
        use_fused_attention = (
            self.use_fused_attention and not self.use_float32_matmul
        )
        status = self.library.uray_attention_forward(
            batches, sequence, features, heads, int(causal), *pointers,
            int(self.use_float32_matmul),
            int(use_fused_attention),
        )
        if status:
            raise RuntimeErrorUray(
                f"Нативный attention forward завершился с кодом ошибки {status}"
            )
        result_shape = (
            [sequence, features] if squeeze_batch
            else [batches, sequence, features]
        )
        context = {
            "shape": (batches, sequence, features),
            "squeeze_batch": squeeze_batch,
            "heads": heads,
            "causal": bool(causal),
            "float32_matmul": bool(self.use_float32_matmul),
            "input": input_values,
            "weights": weight_values,
            "queries": queries,
            "keys": keys,
            "values": values,
            "probabilities": probabilities,
            "merged": merged,
        }
        output_data = (
            NativeTensorBuffer(output_values, result_shape)
            if as_buffer else _nested_from_flat(output_values, result_shape)
        )
        return output_data, context

    def multihead_attention_backward(self, gradient, context, as_buffer=False):
        batches, sequence, features = context["shape"]
        heads = context["heads"]
        input_values = context["input"]
        weight_values = context["weights"]
        gradient_values = self._flat_numeric_array(
            gradient, "attention gradient"
        )
        input_count = batches * sequence * features
        matrix_count = features * features
        grad_input = array.array("d", [0.0]) * input_count
        grad_weights = [
            array.array("d", [0.0]) * matrix_count for _ in range(4)
        ]
        grad_biases = [
            array.array("d", [0.0]) * features for _ in range(4)
        ]
        buffers = [
            input_values, context["queries"], context["keys"],
            context["values"], context["probabilities"], context["merged"],
            *weight_values, gradient_values, grad_input,
            *grad_weights, *grad_biases,
        ]
        pointer_refs = [
            _array_pointer(buffer, ctypes.c_double) for buffer in buffers
        ]
        pointers = [pointer[0] for pointer in pointer_refs]
        status = self.library.uray_attention_backward(
            batches, sequence, features, heads,
            int(context["causal"]), *pointers,
            int(context.get("float32_matmul", False)),
            int(self.use_specialized_attention_head_gemm),
        )
        if status:
            raise RuntimeErrorUray(
                f"Нативный attention backward завершился с кодом ошибки {status}"
            )
        input_shape = (
            [sequence, features] if context["squeeze_batch"]
            else [batches, sequence, features]
        )
        from tensor import NativeTensorBuffer

        input_gradient = (
            NativeTensorBuffer(grad_input, input_shape)
            if as_buffer else _nested_from_flat(grad_input, input_shape)
        )
        weight_gradients = [
            NativeTensorBuffer(value, [features, features])
            if as_buffer else _nested_from_flat(value, [features, features])
            for value in grad_weights
        ]
        bias_gradients = [
            NativeTensorBuffer(value, [features])
            if as_buffer else _nested_from_flat(value, [features])
            for value in grad_biases
        ]
        return (
            input_gradient,
            *weight_gradients,
            *bias_gradients,
        )

    def create_mlp_trainer(self, model, x_data, y_data, count, optimizer):
        return NativeMLPTrainer(self, model, x_data, y_data, count, optimizer)

    def conv1d_forward(
        self, x_data, weight_data, bias_data, stride, padding, dilation=1,
        as_buffer=False,
    ):
        from tensor import NativeTensorBuffer, Tensor

        x_shape = Tensor._shape_list(x_data)
        weight_shape = Tensor._shape_list(weight_data)
        if len(x_shape) != 3 or len(weight_shape) != 3:
            raise RuntimeErrorUray(
                "Нативная conv1d ожидает NCL-вход и OIK-веса"
            )
        batches, in_channels, length = x_shape
        out_channels, weight_channels, kernel_size = weight_shape
        if (
            batches <= 0 or in_channels <= 0 or length <= 0
            or out_channels <= 0 or kernel_size <= 0
            or in_channels != weight_channels
            or not isinstance(stride, int) or isinstance(stride, bool)
            or stride <= 0
            or not isinstance(padding, int) or isinstance(padding, bool)
            or padding < 0
            or not isinstance(dilation, int) or isinstance(dilation, bool)
            or dilation <= 0
        ):
            raise RuntimeErrorUray("conv1d: некорректные размеры или параметры")
        padded_length = length + 2 * padding
        effective_kernel = dilation * (kernel_size - 1) + 1
        output_length = (padded_length - effective_kernel) // stride + 1
        if output_length <= 0:
            raise RuntimeErrorUray("conv1d: ядро больше дополненного входа")
        if bias_data is not None and Tensor._shape_list(bias_data) != [out_channels]:
            raise RuntimeErrorUray("conv1d: неверная форма bias")

        input_values = self._flat_numeric_array(
            x_data, "conv1d input", validate=False
        )
        weight_values = self._flat_numeric_array(
            weight_data, "conv1d weights", validate=False
        )
        bias_values = (
            self._flat_numeric_array(
                bias_data, "conv1d bias", validate=False
            )
            if bias_data is not None else None
        )
        output_values = array.array(
            "d", [0.0]
        ) * (batches * out_channels * output_length)
        reduction = in_channels * kernel_size
        use_im2col = (
            reduction > 0
            and batches * out_channels * output_length > 32768 // reduction
        )
        if use_im2col:
            rows = batches * output_length
            im2col_values = array.array("d", [0.0]) * (rows * reduction)
            weights_col_values = array.array("d", [0.0]) * (
                reduction * out_channels
            )
        else:
            im2col_values = None
            weights_col_values = None
        input_pointer, input_ref = _array_pointer(input_values, ctypes.c_double)
        weight_pointer, weight_ref = _array_pointer(weight_values, ctypes.c_double)
        bias_pointer, bias_ref = (
            _array_pointer(bias_values, ctypes.c_double)
            if bias_values is not None else (_VOID_P(), None)
        )
        output_pointer, output_ref = _array_pointer(output_values, ctypes.c_double)
        im2col_pointer, im2col_ref = (
            _array_pointer(im2col_values, ctypes.c_double)
            if im2col_values is not None else (_VOID_P(), None)
        )
        weights_col_pointer, weights_col_ref = (
            _array_pointer(weights_col_values, ctypes.c_double)
            if weights_col_values is not None else (_VOID_P(), None)
        )
        status = self.library.uray_conv1d_forward(
            batches, in_channels, length, out_channels, kernel_size,
            stride, padding, dilation, input_pointer, weight_pointer, bias_pointer,
            output_pointer, im2col_pointer, weights_col_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                f"Нативная conv1d завершилась с кодом ошибки {status}"
            )
        output_shape = [batches, out_channels, output_length]
        output = (
            NativeTensorBuffer(output_values, output_shape)
            if as_buffer else _nested_from_flat(output_values, output_shape)
        )
        context = {
            "shape": (batches, in_channels, length),
            "weight_shape": (out_channels, in_channels, kernel_size),
            "stride": stride,
            "padding": padding,
            "dilation": dilation,
            "input": input_values,
            "weights": weight_values,
            "im2col": im2col_values,
            "weights_col": weights_col_values,
        }
        return output, context

    def conv1d_backward(
        self, context, grad_output, include_bias, as_buffer=False
    ):
        from tensor import NativeTensorBuffer

        batches, in_channels, length = context["shape"]
        out_channels, _, kernel_size = context["weight_shape"]
        stride = context["stride"]
        padding = context["padding"]
        dilation = context["dilation"]
        effective_kernel = dilation * (kernel_size - 1) + 1
        output_length = (length + 2 * padding - effective_kernel) // stride + 1
        grad_values = self._flat_numeric_array(
            grad_output, "conv1d gradient", validate=False
        )
        if len(grad_values) != batches * out_channels * output_length:
            raise RuntimeErrorUray("conv1d: неверная форма градиента")
        grad_input = array.array("d", [0.0]) * (
            batches * in_channels * length
        )
        grad_weights = array.array("d", [0.0]) * (
            out_channels * in_channels * kernel_size
        )
        grad_bias = (
            array.array("d", [0.0]) * out_channels
            if include_bias else None
        )
        input_pointer, input_ref = _array_pointer(
            context["input"], ctypes.c_double
        )
        weight_pointer, weight_ref = _array_pointer(
            context["weights"], ctypes.c_double
        )
        grad_pointer, grad_ref = _array_pointer(grad_values, ctypes.c_double)
        im2col_pointer, im2col_ref = (
            _array_pointer(context["im2col"], ctypes.c_double)
            if context["im2col"] is not None else (_VOID_P(), None)
        )
        weights_col_pointer, weights_col_ref = (
            _array_pointer(context["weights_col"], ctypes.c_double)
            if context["weights_col"] is not None else (_VOID_P(), None)
        )
        input_gradient_pointer, input_gradient_ref = _array_pointer(
            grad_input, ctypes.c_double
        )
        weight_gradient_pointer, weight_gradient_ref = _array_pointer(
            grad_weights, ctypes.c_double
        )
        bias_gradient_pointer, bias_gradient_ref = (
            _array_pointer(grad_bias, ctypes.c_double)
            if grad_bias is not None else (_VOID_P(), None)
        )
        status = self.library.uray_conv1d_backward(
            batches, in_channels, length, out_channels, kernel_size,
            stride, padding, dilation, input_pointer, weight_pointer, grad_pointer,
            im2col_pointer, weights_col_pointer,
            input_gradient_pointer, weight_gradient_pointer,
            bias_gradient_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                f"Обратный проход conv1d завершился с кодом ошибки {status}"
            )
        input_shape = [batches, in_channels, length]
        weight_shape = [out_channels, in_channels, kernel_size]
        input_result = (
            NativeTensorBuffer(grad_input, input_shape)
            if as_buffer else _nested_from_flat(grad_input, input_shape)
        )
        weight_result = (
            NativeTensorBuffer(grad_weights, weight_shape)
            if as_buffer else _nested_from_flat(grad_weights, weight_shape)
        )
        result = (input_result, weight_result)
        if grad_bias is not None:
            result += (
                NativeTensorBuffer(grad_bias, [out_channels])
                if as_buffer else list(grad_bias),
            )
        return result

    def conv2d_forward(
        self, x_data, weight_data, bias_data, stride, padding, as_buffer=False,
        groups=1,
    ):
        from tensor import NativeTensorBuffer, Tensor

        x_shape = Tensor._shape_list(x_data)
        weight_shape = Tensor._shape_list(weight_data)
        if len(x_shape) != 4 or len(weight_shape) != 4:
            raise RuntimeErrorUray("Нативная conv2d ожидает NCHW-вход и OIHW-веса")
        batches, in_channels, height, width = x_shape
        out_channels, weight_channels, kernel_h, kernel_w = weight_shape
        if (
            not isinstance(groups, int) or isinstance(groups, bool) or groups <= 0
            or in_channels % groups != 0 or out_channels % groups != 0
            or weight_channels != in_channels // groups
        ):
            raise RuntimeErrorUray("conv2d: несовместимые группы и каналы")
        out_h = (height + 2 * padding - kernel_h) // stride + 1
        out_w = (width + 2 * padding - kernel_w) // stride + 1
        if out_h <= 0 or out_w <= 0:
            raise RuntimeErrorUray("conv2d: ядро больше входа")
        input_values = _flat_4d_array(x_data)
        weight_values = _flat_4d_array(weight_data)
        bias_values = (
            self._flat_numeric_array(bias_data, "conv2d bias")
            if bias_data is not None else None
        )
        output_values = array.array(
            "d", [0.0]
        ) * (batches * out_channels * out_h * out_w)
        if groups != 1:
            input_pointer, input_ref = _array_pointer(
                input_values, ctypes.c_double
            )
            weight_pointer, weight_ref = _array_pointer(
                weight_values, ctypes.c_double
            )
            bias_pointer, bias_ref = (
                _array_pointer(bias_values, ctypes.c_double)
                if bias_values is not None else (_VOID_P(), None)
            )
            output_pointer, output_ref = _array_pointer(
                output_values, ctypes.c_double
            )
            status = self.library.uray_grouped_conv2d_forward(
                batches, in_channels, height, width,
                out_channels, kernel_h, kernel_w, stride, padding, groups,
                input_pointer, weight_pointer, bias_pointer, output_pointer,
            )
            if status:
                raise RuntimeErrorUray(
                    "Нативная grouped conv2d завершилась с кодом ошибки "
                    f"{status}"
                )
            context = {
                "shape": (batches, in_channels, height, width),
                "weight_shape": weight_shape,
                "stride": stride,
                "padding": padding,
                "groups": groups,
                "input_values": input_values,
                "weight_values": weight_values,
            }
            output_shape = [batches, out_channels, out_h, out_w]
            output = (
                NativeTensorBuffer(output_values, output_shape)
                if as_buffer
                else _nested_from_flat(output_values, output_shape)
            )
            return output, context

        im2col = array.array(
            "d", [0.0]
        ) * (batches * out_h * out_w * in_channels * kernel_h * kernel_w)
        weights_col = array.array(
            "d", [0.0]
        ) * (in_channels * kernel_h * kernel_w * out_channels)
        input_pointer, input_ref = _array_pointer(input_values, ctypes.c_double)
        weight_pointer, weight_ref = _array_pointer(weight_values, ctypes.c_double)
        bias_pointer, bias_ref = (
            _array_pointer(bias_values, ctypes.c_double)
            if bias_values is not None else (_VOID_P(), None)
        )
        output_pointer, output_ref = _array_pointer(output_values, ctypes.c_double)
        im2col_pointer, im2col_ref = _array_pointer(im2col, ctypes.c_double)
        weights_col_pointer, weights_col_ref = _array_pointer(
            weights_col, ctypes.c_double
        )
        status = self.library.uray_conv2d_forward(
            batches, in_channels, height, width,
            out_channels, kernel_h, kernel_w, stride, padding,
            input_pointer, weight_pointer, bias_pointer, output_pointer,
            im2col_pointer, weights_col_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                f"Нативная conv2d завершилась с кодом ошибки {status}"
            )
        context = {
            "shape": (batches, in_channels, height, width),
            "weight_shape": weight_shape,
            "stride": stride,
            "padding": padding,
            "groups": 1,
            "im2col": im2col,
            "weights_col": weights_col,
        }
        output_shape = [batches, out_channels, out_h, out_w]
        output = (
            NativeTensorBuffer(output_values, output_shape)
            if as_buffer
            else _nested_from_flat(output_values, output_shape)
        )
        return output, context

    def conv2d_relu_max_pool2d_forward(
        self, x_data, weight_data, bias_data, stride, padding,
        pool_kernel, pool_stride,
    ):
        from tensor import Tensor

        x_shape = Tensor._shape_list(x_data)
        weight_shape = Tensor._shape_list(weight_data)
        if len(x_shape) != 4 or len(weight_shape) != 4:
            raise RuntimeErrorUray(
                "Слияние conv-ReLU-pool ожидает NCHW-вход и OIHW-веса"
            )
        batches, in_channels, height, width = x_shape
        out_channels, weight_channels, kernel_h, kernel_w = weight_shape
        if in_channels != weight_channels:
            raise RuntimeErrorUray("conv2d: число каналов не совпадает")
        conv_h = (height + 2 * padding - kernel_h) // stride + 1
        conv_w = (width + 2 * padding - kernel_w) // stride + 1
        if conv_h <= 0 or conv_w <= 0:
            raise RuntimeErrorUray("conv2d: ядро больше входа")
        if pool_kernel <= 0 or pool_stride <= 0:
            raise RuntimeErrorUray(
                "max_pool2d: kernel и stride должны быть >0"
            )
        pool_h = (conv_h - pool_kernel) // pool_stride + 1
        pool_w = (conv_w - pool_kernel) // pool_stride + 1
        if pool_h <= 0 or pool_w <= 0:
            raise RuntimeErrorUray("max_pool2d: окно больше входа")

        input_values = _flat_4d_array(x_data)
        weight_values = _flat_4d_array(weight_data)
        bias_values = (
            self._flat_numeric_array(bias_data, "conv2d bias")
            if bias_data is not None else None
        )
        reduction = in_channels * kernel_h * kernel_w
        rows = batches * conv_h * conv_w
        conv_count = batches * out_channels * conv_h * conv_w
        pool_count = batches * out_channels * pool_h * pool_w
        im2col = array.array("d", [0.0]) * (rows * reduction)
        weights_col = array.array("d", [0.0]) * (reduction * out_channels)
        conv_values = array.array("d", [0.0]) * conv_count
        pooled_values = array.array("d", [0.0]) * pool_count
        pool_indices = (ctypes.c_size_t * pool_count)()
        input_pointer, input_ref = _array_pointer(input_values, ctypes.c_double)
        weight_pointer, weight_ref = _array_pointer(
            weight_values, ctypes.c_double
        )
        bias_pointer, bias_ref = (
            _array_pointer(bias_values, ctypes.c_double)
            if bias_values is not None else (_VOID_P(), None)
        )
        conv_pointer, conv_ref = _array_pointer(conv_values, ctypes.c_double)
        im2col_pointer, im2col_ref = _array_pointer(im2col, ctypes.c_double)
        weights_col_pointer, weights_col_ref = _array_pointer(
            weights_col, ctypes.c_double
        )
        status = self.library.uray_conv2d_forward(
            batches, in_channels, height, width,
            out_channels, kernel_h, kernel_w, stride, padding,
            input_pointer, weight_pointer, bias_pointer, conv_pointer,
            im2col_pointer, weights_col_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                f"Нативная conv2d завершилась с кодом ошибки {status}"
            )
        self.library.uray_relu_forward(
            conv_count, conv_pointer, conv_pointer
        )
        pool_pointer, pool_ref = _array_pointer(
            pooled_values, ctypes.c_double
        )
        status = self.library.uray_max_pool2d_forward(
            batches, out_channels, conv_h, conv_w, pool_kernel, pool_stride,
            conv_pointer, pool_pointer, pool_indices,
        )
        if status:
            raise RuntimeErrorUray(
                f"Нативный max_pool2d завершился с кодом ошибки {status}"
            )

        context = {
            "shape": (batches, in_channels, height, width),
            "weight_shape": (out_channels, in_channels, kernel_h, kernel_w),
            "stride": stride,
            "padding": padding,
            "im2col": im2col,
            "weights_col": weights_col,
            "activation": conv_values,
            "conv_shape": (batches, out_channels, conv_h, conv_w),
            "pool_kernel": pool_kernel,
            "pool_stride": pool_stride,
            "pool_indices": pool_indices,
        }
        return (
            _nested_from_flat(
                pooled_values, [batches, out_channels, pool_h, pool_w]
            ),
            context,
        )

    def conv2d_relu_max_pool2d_backward(
        self, context, grad_output, include_bias
    ):
        batches, out_channels, conv_h, conv_w = context["conv_shape"]
        conv_count = batches * out_channels * conv_h * conv_w
        grad_pool = _flat_4d_array(grad_output)
        grad_activation = array.array("d", [0.0]) * conv_count
        grad_conv = array.array("d", [0.0]) * conv_count
        grad_pool_pointer, grad_pool_ref = _array_pointer(
            grad_pool, ctypes.c_double
        )
        grad_activation_pointer, grad_activation_ref = _array_pointer(
            grad_activation, ctypes.c_double
        )
        activation_pointer, activation_ref = _array_pointer(
            context["activation"], ctypes.c_double
        )
        status = self.library.uray_max_pool2d_backward(
            batches, out_channels, conv_h, conv_w,
            context["pool_kernel"], context["pool_stride"],
            grad_pool_pointer, context["pool_indices"],
            grad_activation_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                f"Обратный проход max_pool2d завершился с кодом ошибки {status}"
            )
        grad_conv_pointer, grad_conv_ref = _array_pointer(
            grad_conv, ctypes.c_double
        )
        self.library.uray_relu_backward(
            conv_count, activation_pointer, grad_activation_pointer,
            grad_conv_pointer,
        )
        return self._conv2d_backward_flat(
            context, grad_conv, include_bias
        )

    def conv2d_backward(
        self, context, grad_output, include_bias, as_buffer=False
    ):
        return self._conv2d_backward_flat(
            context, _flat_4d_array(grad_output), include_bias, as_buffer
        )

    def _conv2d_backward_flat(
        self, context, grad_values, include_bias, as_buffer=False
    ):
        from tensor import NativeTensorBuffer

        batches, in_channels, height, width = context["shape"]
        out_channels, weight_channels, kernel_h, kernel_w = context["weight_shape"]
        stride = context["stride"]
        padding = context["padding"]
        groups = context.get("groups", 1)
        out_h = (height + 2 * padding - kernel_h) // stride + 1
        out_w = (width + 2 * padding - kernel_w) // stride + 1
        grad_input = array.array("d", [0.0]) * (
            batches * in_channels * height * width
        )
        grad_weights = array.array("d", [0.0]) * (
            out_channels * weight_channels * kernel_h * kernel_w
        )
        grad_bias = array.array("d", [0.0]) * out_channels
        grad_pointer, grad_ref = _array_pointer(grad_values, ctypes.c_double)
        if groups != 1:
            input_pointer, input_ref = _array_pointer(
                context["input_values"], ctypes.c_double
            )
            weight_pointer, weight_ref = _array_pointer(
                context["weight_values"], ctypes.c_double
            )
            input_grad_pointer, input_grad_ref = _array_pointer(
                grad_input, ctypes.c_double
            )
            weight_grad_pointer, weight_grad_ref = _array_pointer(
                grad_weights, ctypes.c_double
            )
            bias_grad_pointer, bias_grad_ref = _array_pointer(
                grad_bias, ctypes.c_double
            )
            status = self.library.uray_grouped_conv2d_backward(
                batches, in_channels, height, width,
                out_channels, kernel_h, kernel_w, stride, padding, groups,
                input_pointer, weight_pointer, grad_pointer,
                input_grad_pointer, weight_grad_pointer, bias_grad_pointer,
            )
            if status:
                raise RuntimeErrorUray(
                    "Нативный backward grouped conv2d завершился с кодом "
                    f"ошибки {status}"
                )
            input_shape = [batches, in_channels, height, width]
            weight_shape = [out_channels, in_channels // groups, kernel_h, kernel_w]
            input_gradient = (
                NativeTensorBuffer(grad_input, input_shape)
                if as_buffer
                else _nested_from_flat(grad_input, input_shape)
            )
            weight_gradient = (
                NativeTensorBuffer(grad_weights, weight_shape)
                if as_buffer
                else _nested_from_flat(grad_weights, weight_shape)
            )
            result = (input_gradient, weight_gradient)
            if include_bias:
                result += (
                    NativeTensorBuffer(grad_bias, [out_channels])
                    if as_buffer else list(grad_bias),
                )
            return result

        im2col_pointer, im2col_ref = _array_pointer(
            context["im2col"], ctypes.c_double
        )
        weights_col_pointer, weights_col_ref = _array_pointer(
            context["weights_col"], ctypes.c_double
        )
        input_pointer, input_ref = _array_pointer(grad_input, ctypes.c_double)
        weights_pointer, weights_ref = _array_pointer(grad_weights, ctypes.c_double)
        bias_pointer, bias_ref = _array_pointer(grad_bias, ctypes.c_double)
        status = self.library.uray_conv2d_backward(
            batches, in_channels, height, width,
            out_channels, kernel_h, kernel_w, stride, padding,
            grad_pointer, im2col_pointer, weights_col_pointer,
            input_pointer, weights_pointer, bias_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                f"Обратный проход conv2d завершился с кодом ошибки {status}"
            )
        input_shape = [batches, in_channels, height, width]
        weight_shape = [out_channels, in_channels, kernel_h, kernel_w]
        input_gradient = (
            NativeTensorBuffer(grad_input, input_shape)
            if as_buffer
            else _nested_from_flat(grad_input, input_shape)
        )
        weight_gradient = (
            NativeTensorBuffer(grad_weights, weight_shape)
            if as_buffer
            else _nested_from_flat(grad_weights, weight_shape)
        )
        result = (input_gradient, weight_gradient)
        if include_bias:
            result += (
                NativeTensorBuffer(grad_bias, [out_channels])
                if as_buffer else list(grad_bias),
            )
        return result

    def conv_transpose1d_forward(
        self, x_data, weight_data, bias_data, stride, padding,
        output_padding, as_buffer=False,
    ):
        from tensor import NativeTensorBuffer, Tensor

        x_shape = Tensor._shape_list(x_data)
        weight_shape = Tensor._shape_list(weight_data)
        if len(x_shape) != 3 or len(weight_shape) != 3:
            raise RuntimeErrorUray(
                "Нативная conv_transpose1d ожидает NCL-вход и IOK-веса"
            )
        batches, in_channels, length = x_shape
        weight_channels, out_channels, kernel = weight_shape
        if (
            in_channels != weight_channels
            or min(batches, in_channels, length, out_channels, kernel) <= 0
            or not isinstance(stride, int) or isinstance(stride, bool)
            or stride <= 0
            or not isinstance(padding, int) or isinstance(padding, bool)
            or padding < 0
            or not isinstance(output_padding, int)
            or isinstance(output_padding, bool)
            or output_padding < 0 or output_padding >= stride
        ):
            raise RuntimeErrorUray(
                "conv_transpose1d: несовместимые формы или параметры"
            )
        output_length = (
            (length - 1) * stride - 2 * padding + kernel + output_padding
        )
        if output_length <= 0:
            raise RuntimeErrorUray("conv_transpose1d: размер выхода <= 0")
        input_values = _flat_3d_array(x_data)
        weight_values = _flat_3d_array(weight_data)
        bias_values = (
            self._flat_numeric_array(bias_data, "conv_transpose1d bias")
            if bias_data is not None else None
        )
        if bias_values is not None and len(bias_values) != out_channels:
            raise RuntimeErrorUray(
                "conv_transpose1d: bias должен иметь форму [out_channels]"
            )
        output_values = array.array("d", [0.0]) * (
            batches * out_channels * output_length
        )
        input_pointer, input_ref = _array_pointer(input_values, ctypes.c_double)
        weight_pointer, weight_ref = _array_pointer(weight_values, ctypes.c_double)
        bias_pointer, bias_ref = (
            _array_pointer(bias_values, ctypes.c_double)
            if bias_values is not None else (_VOID_P(), None)
        )
        output_pointer, output_ref = _array_pointer(output_values, ctypes.c_double)
        status = self.library.uray_conv_transpose1d_forward(
            batches, in_channels, length, out_channels, kernel,
            stride, padding, output_padding,
            input_pointer, weight_pointer, bias_pointer, output_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                "Нативный conv_transpose1d завершился с кодом ошибки "
                f"{status}"
            )
        context = {
            "shape": tuple(x_shape),
            "weight_shape": tuple(weight_shape),
            "stride": stride,
            "padding": padding,
            "output_padding": output_padding,
            "input_values": input_values,
            "weight_values": weight_values,
        }
        output_shape = [batches, out_channels, output_length]
        output = (
            NativeTensorBuffer(output_values, output_shape)
            if as_buffer else _nested_from_flat(output_values, output_shape)
        )
        return output, context

    def conv_transpose1d_backward(
        self, context, grad_output, include_bias, as_buffer=False
    ):
        from tensor import NativeTensorBuffer

        batches, in_channels, length = context["shape"]
        _, out_channels, kernel = context["weight_shape"]
        stride = context["stride"]
        padding = context["padding"]
        output_padding = context["output_padding"]
        output_length = (
            (length - 1) * stride - 2 * padding + kernel + output_padding
        )
        grad_values = _flat_3d_array(grad_output)
        expected_count = batches * out_channels * output_length
        if len(grad_values) != expected_count:
            raise RuntimeErrorUray(
                "conv_transpose1d: неверная форма градиента"
            )
        grad_input = array.array("d", [0.0]) * (
            batches * in_channels * length
        )
        grad_weights = array.array("d", [0.0]) * (
            in_channels * out_channels * kernel
        )
        grad_bias = array.array("d", [0.0]) * out_channels
        input_pointer, input_ref = _array_pointer(
            context["input_values"], ctypes.c_double
        )
        weight_pointer, weight_ref = _array_pointer(
            context["weight_values"], ctypes.c_double
        )
        grad_pointer, grad_ref = _array_pointer(grad_values, ctypes.c_double)
        input_grad_pointer, input_grad_ref = _array_pointer(
            grad_input, ctypes.c_double
        )
        weight_grad_pointer, weight_grad_ref = _array_pointer(
            grad_weights, ctypes.c_double
        )
        bias_grad_pointer, bias_grad_ref = _array_pointer(
            grad_bias, ctypes.c_double
        )
        status = self.library.uray_conv_transpose1d_backward(
            batches, in_channels, length, out_channels, kernel,
            stride, padding, output_padding,
            input_pointer, weight_pointer, grad_pointer,
            input_grad_pointer, weight_grad_pointer, bias_grad_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                "Обратный проход conv_transpose1d завершился с кодом ошибки "
                f"{status}"
            )
        input_shape = [batches, in_channels, length]
        weight_shape = [in_channels, out_channels, kernel]
        input_gradient = (
            NativeTensorBuffer(grad_input, input_shape)
            if as_buffer else _nested_from_flat(grad_input, input_shape)
        )
        weight_gradient = (
            NativeTensorBuffer(grad_weights, weight_shape)
            if as_buffer else _nested_from_flat(grad_weights, weight_shape)
        )
        result = (input_gradient, weight_gradient)
        if include_bias:
            result += (
                NativeTensorBuffer(grad_bias, [out_channels])
                if as_buffer else list(grad_bias),
            )
        return result

    def conv_transpose2d_forward(
        self, x_data, weight_data, bias_data, stride, padding,
        output_padding, as_buffer=False,
    ):
        from tensor import NativeTensorBuffer, Tensor

        x_shape = Tensor._shape_list(x_data)
        weight_shape = Tensor._shape_list(weight_data)
        if len(x_shape) != 4 or len(weight_shape) != 4:
            raise RuntimeErrorUray(
                "Нативная conv_transpose2d ожидает NCHW-вход и IOHW-веса"
            )
        batches, in_channels, height, width = x_shape
        weight_channels, out_channels, kernel_h, kernel_w = weight_shape
        if (
            in_channels != weight_channels
            or min(batches, in_channels, height, width, out_channels,
                   kernel_h, kernel_w) <= 0
            or not isinstance(stride, int) or isinstance(stride, bool)
            or stride <= 0
            or not isinstance(padding, int) or isinstance(padding, bool)
            or padding < 0
            or not isinstance(output_padding, int)
            or isinstance(output_padding, bool)
            or output_padding < 0 or output_padding >= stride
        ):
            raise RuntimeErrorUray(
                "conv_transpose2d: несовместимые формы или параметры"
            )
        out_h = (height - 1) * stride - 2 * padding + kernel_h + output_padding
        out_w = (width - 1) * stride - 2 * padding + kernel_w + output_padding
        if out_h <= 0 or out_w <= 0:
            raise RuntimeErrorUray("conv_transpose2d: размер выхода <= 0")
        input_values = _flat_4d_array(x_data)
        weight_values = _flat_4d_array(weight_data)
        bias_values = (
            self._flat_numeric_array(bias_data, "conv_transpose2d bias")
            if bias_data is not None else None
        )
        if bias_values is not None and len(bias_values) != out_channels:
            raise RuntimeErrorUray(
                "conv_transpose2d: bias должен иметь форму [out_channels]"
            )
        output_values = array.array("d", [0.0]) * (
            batches * out_channels * out_h * out_w
        )
        input_pointer, input_ref = _array_pointer(input_values, ctypes.c_double)
        weight_pointer, weight_ref = _array_pointer(weight_values, ctypes.c_double)
        bias_pointer, bias_ref = (
            _array_pointer(bias_values, ctypes.c_double)
            if bias_values is not None else (_VOID_P(), None)
        )
        output_pointer, output_ref = _array_pointer(output_values, ctypes.c_double)
        status = self.library.uray_conv_transpose2d_forward(
            batches, in_channels, height, width, out_channels,
            kernel_h, kernel_w, stride, padding, output_padding,
            input_pointer, weight_pointer, bias_pointer, output_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                "Нативный conv_transpose2d завершился с кодом ошибки "
                f"{status}"
            )
        context = {
            "shape": tuple(x_shape),
            "weight_shape": tuple(weight_shape),
            "stride": stride,
            "padding": padding,
            "output_padding": output_padding,
            "input_values": input_values,
            "weight_values": weight_values,
        }
        output_shape = [batches, out_channels, out_h, out_w]
        output = (
            NativeTensorBuffer(output_values, output_shape)
            if as_buffer else _nested_from_flat(output_values, output_shape)
        )
        return output, context

    def conv_transpose2d_backward(
        self, context, grad_output, include_bias, as_buffer=False
    ):
        from tensor import NativeTensorBuffer

        batches, in_channels, height, width = context["shape"]
        _, out_channels, kernel_h, kernel_w = context["weight_shape"]
        stride = context["stride"]
        padding = context["padding"]
        output_padding = context["output_padding"]
        out_h = (height - 1) * stride - 2 * padding + kernel_h + output_padding
        out_w = (width - 1) * stride - 2 * padding + kernel_w + output_padding
        grad_values = _flat_4d_array(grad_output)
        expected_count = batches * out_channels * out_h * out_w
        if len(grad_values) != expected_count:
            raise RuntimeErrorUray(
                "conv_transpose2d: неверная форма градиента"
            )
        grad_input = array.array("d", [0.0]) * (
            batches * in_channels * height * width
        )
        grad_weights = array.array("d", [0.0]) * (
            in_channels * out_channels * kernel_h * kernel_w
        )
        grad_bias = array.array("d", [0.0]) * out_channels
        input_pointer, input_ref = _array_pointer(
            context["input_values"], ctypes.c_double
        )
        weight_pointer, weight_ref = _array_pointer(
            context["weight_values"], ctypes.c_double
        )
        grad_pointer, grad_ref = _array_pointer(grad_values, ctypes.c_double)
        input_grad_pointer, input_grad_ref = _array_pointer(
            grad_input, ctypes.c_double
        )
        weight_grad_pointer, weight_grad_ref = _array_pointer(
            grad_weights, ctypes.c_double
        )
        bias_grad_pointer, bias_grad_ref = _array_pointer(
            grad_bias, ctypes.c_double
        )
        status = self.library.uray_conv_transpose2d_backward(
            batches, in_channels, height, width, out_channels,
            kernel_h, kernel_w, stride, padding, output_padding,
            input_pointer, weight_pointer, grad_pointer,
            input_grad_pointer, weight_grad_pointer, bias_grad_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                "Обратный проход conv_transpose2d завершился с кодом ошибки "
                f"{status}"
            )
        input_shape = [batches, in_channels, height, width]
        weight_shape = [in_channels, out_channels, kernel_h, kernel_w]
        input_gradient = (
            NativeTensorBuffer(grad_input, input_shape)
            if as_buffer else _nested_from_flat(grad_input, input_shape)
        )
        weight_gradient = (
            NativeTensorBuffer(grad_weights, weight_shape)
            if as_buffer else _nested_from_flat(grad_weights, weight_shape)
        )
        result = (input_gradient, weight_gradient)
        if include_bias:
            result += (
                NativeTensorBuffer(grad_bias, [out_channels])
                if as_buffer else list(grad_bias),
            )
        return result

    def conv_transpose3d_forward(
        self, x_data, weight_data, bias_data, stride, padding,
        output_padding, as_buffer=False,
    ):
        from tensor import NativeTensorBuffer, Tensor

        x_shape = Tensor._shape_list(x_data)
        weight_shape = Tensor._shape_list(weight_data)
        if len(x_shape) != 5 or len(weight_shape) != 5:
            raise RuntimeErrorUray(
                "Нативная conv_transpose3d ожидает NCDHW-вход и IODHW-веса"
            )
        batches, in_channels, depth, height, width = x_shape
        weight_channels, out_channels, kernel_d, kernel_h, kernel_w = weight_shape
        if (
            in_channels != weight_channels
            or min(
                batches, in_channels, depth, height, width, out_channels,
                kernel_d, kernel_h, kernel_w,
            ) <= 0
            or not isinstance(stride, int) or isinstance(stride, bool)
            or stride <= 0
            or not isinstance(padding, int) or isinstance(padding, bool)
            or padding < 0
            or not isinstance(output_padding, int)
            or isinstance(output_padding, bool)
            or output_padding < 0 or output_padding >= stride
        ):
            raise RuntimeErrorUray(
                "conv_transpose3d: несовместимые формы или параметры"
            )
        output_depth = (
            (depth - 1) * stride - 2 * padding + kernel_d + output_padding
        )
        output_height = (
            (height - 1) * stride - 2 * padding + kernel_h + output_padding
        )
        output_width = (
            (width - 1) * stride - 2 * padding + kernel_w + output_padding
        )
        if min(output_depth, output_height, output_width) <= 0:
            raise RuntimeErrorUray("conv_transpose3d: размер выхода <= 0")
        input_values = _flat_5d_array(x_data)
        weight_values = _flat_5d_array(weight_data)
        bias_values = (
            self._flat_numeric_array(bias_data, "conv_transpose3d bias")
            if bias_data is not None else None
        )
        if bias_values is not None and len(bias_values) != out_channels:
            raise RuntimeErrorUray(
                "conv_transpose3d: bias должен иметь форму [out_channels]"
            )
        output_shape = [
            batches, out_channels, output_depth, output_height, output_width
        ]
        output_values = array.array("d", [0.0]) * math.prod(output_shape)
        input_pointer, input_ref = _array_pointer(input_values, ctypes.c_double)
        weight_pointer, weight_ref = _array_pointer(weight_values, ctypes.c_double)
        bias_pointer, bias_ref = (
            _array_pointer(bias_values, ctypes.c_double)
            if bias_values is not None else (_VOID_P(), None)
        )
        output_pointer, output_ref = _array_pointer(output_values, ctypes.c_double)
        status = self.library.uray_conv_transpose3d_forward(
            batches, in_channels, depth, height, width, out_channels,
            kernel_d, kernel_h, kernel_w, stride, padding, output_padding,
            input_pointer, weight_pointer, bias_pointer, output_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                "Нативный conv_transpose3d завершился с кодом ошибки "
                f"{status}"
            )
        context = {
            "shape": tuple(x_shape),
            "weight_shape": tuple(weight_shape),
            "stride": stride,
            "padding": padding,
            "output_padding": output_padding,
            "input_values": input_values,
            "weight_values": weight_values,
        }
        output = (
            NativeTensorBuffer(output_values, output_shape)
            if as_buffer else _nested_from_flat(output_values, output_shape)
        )
        return output, context

    def conv_transpose3d_backward(
        self, context, grad_output, include_bias, as_buffer=False
    ):
        from tensor import NativeTensorBuffer

        batches, in_channels, depth, height, width = context["shape"]
        _, out_channels, kernel_d, kernel_h, kernel_w = context["weight_shape"]
        stride = context["stride"]
        padding = context["padding"]
        output_padding = context["output_padding"]
        output_depth = (
            (depth - 1) * stride - 2 * padding + kernel_d + output_padding
        )
        output_height = (
            (height - 1) * stride - 2 * padding + kernel_h + output_padding
        )
        output_width = (
            (width - 1) * stride - 2 * padding + kernel_w + output_padding
        )
        grad_values = _flat_5d_array(grad_output)
        expected_count = (
            batches * out_channels * output_depth * output_height * output_width
        )
        if len(grad_values) != expected_count:
            raise RuntimeErrorUray(
                "conv_transpose3d: неверная форма градиента"
            )
        grad_input = array.array("d", [0.0]) * (
            batches * in_channels * depth * height * width
        )
        grad_weights = array.array("d", [0.0]) * (
            in_channels * out_channels * kernel_d * kernel_h * kernel_w
        )
        grad_bias = array.array("d", [0.0]) * out_channels
        input_pointer, input_ref = _array_pointer(
            context["input_values"], ctypes.c_double
        )
        weight_pointer, weight_ref = _array_pointer(
            context["weight_values"], ctypes.c_double
        )
        grad_pointer, grad_ref = _array_pointer(grad_values, ctypes.c_double)
        input_grad_pointer, input_grad_ref = _array_pointer(
            grad_input, ctypes.c_double
        )
        weight_grad_pointer, weight_grad_ref = _array_pointer(
            grad_weights, ctypes.c_double
        )
        bias_grad_pointer, bias_grad_ref = _array_pointer(
            grad_bias, ctypes.c_double
        )
        status = self.library.uray_conv_transpose3d_backward(
            batches, in_channels, depth, height, width, out_channels,
            kernel_d, kernel_h, kernel_w, stride, padding, output_padding,
            input_pointer, weight_pointer, grad_pointer,
            input_grad_pointer, weight_grad_pointer, bias_grad_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                "Обратный проход conv_transpose3d завершился с кодом ошибки "
                f"{status}"
            )
        input_shape = [batches, in_channels, depth, height, width]
        weight_shape = [
            in_channels, out_channels, kernel_d, kernel_h, kernel_w
        ]
        input_gradient = (
            NativeTensorBuffer(grad_input, input_shape)
            if as_buffer else _nested_from_flat(grad_input, input_shape)
        )
        weight_gradient = (
            NativeTensorBuffer(grad_weights, weight_shape)
            if as_buffer else _nested_from_flat(grad_weights, weight_shape)
        )
        result = (input_gradient, weight_gradient)
        if include_bias:
            result += (
                NativeTensorBuffer(grad_bias, [out_channels])
                if as_buffer else list(grad_bias),
            )
        return result

    def conv3d_forward(
        self, x_data, weight_data, bias_data, stride, padding, as_buffer=False
    ):
        from tensor import NativeTensorBuffer, Tensor

        x_shape = Tensor._shape_list(x_data)
        weight_shape = Tensor._shape_list(weight_data)
        if len(x_shape) != 5 or len(weight_shape) != 5:
            raise RuntimeErrorUray(
                "Нативная conv3d ожидает NCDHW-вход и OIDHW-веса"
            )
        batches, in_channels, depth, height, width = x_shape
        out_channels, weight_channels, kernel_d, kernel_h, kernel_w = weight_shape
        if (
            in_channels != weight_channels
            or stride <= 0 or padding < 0
            or min(batches, in_channels, depth, height, width,
                   out_channels, kernel_d, kernel_h, kernel_w) <= 0
        ):
            raise RuntimeErrorUray("conv3d: несовместимые формы или параметры")
        out_d = (depth + 2 * padding - kernel_d) // stride + 1
        out_h = (height + 2 * padding - kernel_h) // stride + 1
        out_w = (width + 2 * padding - kernel_w) // stride + 1
        if min(out_d, out_h, out_w) <= 0:
            raise RuntimeErrorUray("conv3d: ядро больше входного объёма")

        input_values = _flat_5d_array(x_data)
        weight_values = _flat_5d_array(weight_data)
        bias_values = (
            self._flat_numeric_array(bias_data, "conv3d bias")
            if bias_data is not None else None
        )
        output_values = array.array("d", [0.0]) * (
            batches * out_channels * out_d * out_h * out_w
        )
        input_pointer, input_ref = _array_pointer(input_values, ctypes.c_double)
        weight_pointer, weight_ref = _array_pointer(weight_values, ctypes.c_double)
        bias_pointer, bias_ref = (
            _array_pointer(bias_values, ctypes.c_double)
            if bias_values is not None else (_VOID_P(), None)
        )
        output_pointer, output_ref = _array_pointer(output_values, ctypes.c_double)
        status = self.library.uray_conv3d_forward(
            batches, in_channels, depth, height, width,
            out_channels, kernel_d, kernel_h, kernel_w, stride, padding,
            input_pointer, weight_pointer, bias_pointer, output_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                f"Нативная conv3d завершилась с кодом ошибки {status}"
            )
        context = {
            "shape": tuple(x_shape),
            "weight_shape": tuple(weight_shape),
            "stride": stride,
            "padding": padding,
            "input_values": input_values,
            "weight_values": weight_values,
        }
        output_shape = [batches, out_channels, out_d, out_h, out_w]
        output = (
            NativeTensorBuffer(output_values, output_shape)
            if as_buffer else _nested_from_flat(output_values, output_shape)
        )
        return output, context

    def conv3d_backward(self, context, grad_output, include_bias, as_buffer=False):
        from tensor import NativeTensorBuffer

        batches, in_channels, depth, height, width = context["shape"]
        out_channels, _, kernel_d, kernel_h, kernel_w = context["weight_shape"]
        stride = context["stride"]
        padding = context["padding"]
        out_d = (depth + 2 * padding - kernel_d) // stride + 1
        out_h = (height + 2 * padding - kernel_h) // stride + 1
        out_w = (width + 2 * padding - kernel_w) // stride + 1
        grad_input = array.array("d", [0.0]) * (
            batches * in_channels * depth * height * width
        )
        grad_weights = array.array("d", [0.0]) * (
            out_channels * in_channels * kernel_d * kernel_h * kernel_w
        )
        grad_bias = array.array("d", [0.0]) * out_channels
        input_pointer, input_ref = _array_pointer(
            context["input_values"], ctypes.c_double
        )
        weight_pointer, weight_ref = _array_pointer(
            context["weight_values"], ctypes.c_double
        )
        grad_pointer, grad_ref = _array_pointer(
            _flat_5d_array(grad_output), ctypes.c_double
        )
        input_grad_pointer, input_grad_ref = _array_pointer(
            grad_input, ctypes.c_double
        )
        weight_grad_pointer, weight_grad_ref = _array_pointer(
            grad_weights, ctypes.c_double
        )
        bias_grad_pointer, bias_grad_ref = _array_pointer(
            grad_bias, ctypes.c_double
        )
        status = self.library.uray_conv3d_backward(
            batches, in_channels, depth, height, width,
            out_channels, kernel_d, kernel_h, kernel_w, stride, padding,
            input_pointer, weight_pointer, grad_pointer,
            input_grad_pointer, weight_grad_pointer, bias_grad_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                f"Обратный проход conv3d завершился с кодом ошибки {status}"
            )
        input_shape = [batches, in_channels, depth, height, width]
        weight_shape = [out_channels, in_channels, kernel_d, kernel_h, kernel_w]
        input_gradient = (
            NativeTensorBuffer(grad_input, input_shape)
            if as_buffer else _nested_from_flat(grad_input, input_shape)
        )
        weight_gradient = (
            NativeTensorBuffer(grad_weights, weight_shape)
            if as_buffer else _nested_from_flat(grad_weights, weight_shape)
        )
        result = (input_gradient, weight_gradient)
        if include_bias:
            result += (
                NativeTensorBuffer(grad_bias, [out_channels])
                if as_buffer else list(grad_bias),
            )
        return result

    def upsample_nearest1d_forward(self, x_data, scale, as_buffer=False):
        from tensor import NativeTensorBuffer, Tensor

        shape = Tensor._shape_list(x_data)
        if len(shape) != 3:
            raise RuntimeErrorUray(
                "Нативный upsample_nearest1d ожидает вход NCL"
            )
        batches, channels, length = shape
        if (
            min(shape) <= 0
            or not isinstance(scale, int) or isinstance(scale, bool)
            or scale <= 0
        ):
            raise RuntimeErrorUray(
                "upsample_nearest1d: размер и scale должны быть "
                "положительными целыми"
            )
        output_shape = [batches, channels, length * scale]
        input_values = _flat_3d_array(x_data)
        output_values = array.array("d", [0.0]) * math.prod(output_shape)
        input_pointer, input_ref = _array_pointer(input_values, ctypes.c_double)
        output_pointer, output_ref = _array_pointer(output_values, ctypes.c_double)
        status = self.library.uray_upsample_nearest1d_forward(
            batches, channels, length, scale, input_pointer, output_pointer
        )
        if status:
            raise RuntimeErrorUray(
                "Нативный upsample_nearest1d завершился с кодом ошибки "
                f"{status}"
            )
        context = {"shape": tuple(shape), "scale": scale}
        output = (
            NativeTensorBuffer(output_values, output_shape)
            if as_buffer else _nested_from_flat(output_values, output_shape)
        )
        return output, context

    def upsample_nearest1d_backward(self, context, grad_output, as_buffer=False):
        from tensor import NativeTensorBuffer, Tensor

        batches, channels, length = context["shape"]
        scale = context["scale"]
        expected_shape = [batches, channels, length * scale]
        if Tensor._shape_list(grad_output) != expected_shape:
            raise RuntimeErrorUray(
                "upsample_nearest1d: неверная форма градиента"
            )
        grad_values = _flat_3d_array(grad_output)
        grad_input = array.array("d", [0.0]) * (batches * channels * length)
        grad_pointer, grad_ref = _array_pointer(grad_values, ctypes.c_double)
        input_grad_pointer, input_grad_ref = _array_pointer(
            grad_input, ctypes.c_double
        )
        status = self.library.uray_upsample_nearest1d_backward(
            batches, channels, length, scale, grad_pointer, input_grad_pointer
        )
        if status:
            raise RuntimeErrorUray(
                "Обратный проход upsample_nearest1d завершился с кодом ошибки "
                f"{status}"
            )
        input_shape = [batches, channels, length]
        return (
            NativeTensorBuffer(grad_input, input_shape)
            if as_buffer else _nested_from_flat(grad_input, input_shape)
        )

    def upsample_nearest2d_forward(
        self, x_data, scale_h, scale_w, as_buffer=False
    ):
        from tensor import NativeTensorBuffer, Tensor

        shape = Tensor._shape_list(x_data)
        if len(shape) != 4:
            raise RuntimeErrorUray(
                "Нативный upsample_nearest2d ожидает вход NCHW"
            )
        batches, channels, height, width = shape
        if (
            min(shape) <= 0
            or not isinstance(scale_h, int) or isinstance(scale_h, bool)
            or scale_h <= 0
            or not isinstance(scale_w, int) or isinstance(scale_w, bool)
            or scale_w <= 0
        ):
            raise RuntimeErrorUray(
                "upsample_nearest2d: размеры и масштабы должны быть "
                "положительными целыми"
            )
        output_shape = [
            batches, channels, height * scale_h, width * scale_w
        ]
        input_values = _flat_4d_array(x_data)
        output_values = array.array("d", [0.0]) * math.prod(output_shape)
        input_pointer, input_ref = _array_pointer(input_values, ctypes.c_double)
        output_pointer, output_ref = _array_pointer(output_values, ctypes.c_double)
        status = self.library.uray_upsample_nearest2d_forward(
            batches, channels, height, width, scale_h, scale_w,
            input_pointer, output_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                "Нативный upsample_nearest2d завершился с кодом ошибки "
                f"{status}"
            )
        context = {
            "shape": tuple(shape),
            "scale_h": scale_h,
            "scale_w": scale_w,
        }
        output = (
            NativeTensorBuffer(output_values, output_shape)
            if as_buffer else _nested_from_flat(output_values, output_shape)
        )
        return output, context

    def upsample_nearest2d_backward(
        self, context, grad_output, as_buffer=False
    ):
        from tensor import NativeTensorBuffer, Tensor

        batches, channels, height, width = context["shape"]
        scale_h = context["scale_h"]
        scale_w = context["scale_w"]
        expected_shape = [
            batches, channels, height * scale_h, width * scale_w
        ]
        if Tensor._shape_list(grad_output) != expected_shape:
            raise RuntimeErrorUray(
                "upsample_nearest2d: неверная форма градиента"
            )
        grad_values = _flat_4d_array(grad_output)
        grad_input = array.array("d", [0.0]) * (
            batches * channels * height * width
        )
        grad_pointer, grad_ref = _array_pointer(grad_values, ctypes.c_double)
        input_grad_pointer, input_grad_ref = _array_pointer(
            grad_input, ctypes.c_double
        )
        status = self.library.uray_upsample_nearest2d_backward(
            batches, channels, height, width, scale_h, scale_w,
            grad_pointer, input_grad_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                "Обратный проход upsample_nearest2d завершился с кодом ошибки "
                f"{status}"
            )
        input_shape = [batches, channels, height, width]
        return (
            NativeTensorBuffer(grad_input, input_shape)
            if as_buffer else _nested_from_flat(grad_input, input_shape)
        )

    def upsample_bilinear2d_forward(
        self, x_data, scale_h, scale_w, align_corners=False, as_buffer=False
    ):
        from tensor import NativeTensorBuffer, Tensor

        shape = Tensor._shape_list(x_data)
        if len(shape) != 4:
            raise RuntimeErrorUray(
                "Нативный upsample_bilinear2d ожидает вход NCHW"
            )
        batches, channels, height, width = shape
        if (
            min(shape) <= 0
            or not isinstance(scale_h, int) or isinstance(scale_h, bool)
            or scale_h <= 0
            or not isinstance(scale_w, int) or isinstance(scale_w, bool)
            or scale_w <= 0
            or not isinstance(align_corners, bool)
        ):
            raise RuntimeErrorUray(
                "upsample_bilinear2d: размеры/масштабы должны быть >0, "
                "align_corners должен быть bool"
            )
        output_shape = [
            batches, channels, height * scale_h, width * scale_w
        ]
        input_values = _flat_4d_array(x_data)
        output_values = array.array("d", [0.0]) * math.prod(output_shape)
        input_pointer, input_ref = _array_pointer(input_values, ctypes.c_double)
        output_pointer, output_ref = _array_pointer(output_values, ctypes.c_double)
        status = self.library.uray_upsample_bilinear2d_forward(
            batches, channels, height, width, scale_h, scale_w,
            int(align_corners), input_pointer, output_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                "Нативный upsample_bilinear2d завершился с кодом ошибки "
                f"{status}"
            )
        context = {
            "shape": tuple(shape),
            "scale_h": scale_h,
            "scale_w": scale_w,
            "align_corners": int(align_corners),
        }
        output = (
            NativeTensorBuffer(output_values, output_shape)
            if as_buffer else _nested_from_flat(output_values, output_shape)
        )
        return output, context

    def upsample_bilinear2d_backward(
        self, context, grad_output, as_buffer=False
    ):
        from tensor import NativeTensorBuffer, Tensor

        batches, channels, height, width = context["shape"]
        scale_h, scale_w = context["scale_h"], context["scale_w"]
        expected_shape = [
            batches, channels, height * scale_h, width * scale_w
        ]
        if Tensor._shape_list(grad_output) != expected_shape:
            raise RuntimeErrorUray(
                "upsample_bilinear2d: неверная форма градиента"
            )
        grad_values = _flat_4d_array(grad_output)
        grad_input = array.array("d", [0.0]) * (
            batches * channels * height * width
        )
        grad_pointer, grad_ref = _array_pointer(grad_values, ctypes.c_double)
        input_grad_pointer, input_grad_ref = _array_pointer(
            grad_input, ctypes.c_double
        )
        status = self.library.uray_upsample_bilinear2d_backward(
            batches, channels, height, width, scale_h, scale_w,
            context["align_corners"], grad_pointer, input_grad_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                "Обратный проход upsample_bilinear2d завершился с кодом ошибки "
                f"{status}"
            )
        input_shape = [batches, channels, height, width]
        return (
            NativeTensorBuffer(grad_input, input_shape)
            if as_buffer else _nested_from_flat(grad_input, input_shape)
        )

    def upsample_nearest3d_forward(
        self, x_data, scale_d, scale_h, scale_w, as_buffer=False
    ):
        from tensor import NativeTensorBuffer, Tensor

        shape = Tensor._shape_list(x_data)
        if len(shape) != 5:
            raise RuntimeErrorUray(
                "Нативный upsample_nearest3d ожидает вход NCDHW"
            )
        batches, channels, depth, height, width = shape
        scales = (scale_d, scale_h, scale_w)
        if (
            min(shape) <= 0
            or any(
                not isinstance(scale, int) or isinstance(scale, bool)
                or scale <= 0
                for scale in scales
            )
        ):
            raise RuntimeErrorUray(
                "upsample_nearest3d: размеры и масштабы должны быть "
                "положительными целыми"
            )
        output_shape = [
            batches, channels, depth * scale_d,
            height * scale_h, width * scale_w,
        ]
        input_values = _flat_5d_array(x_data)
        output_values = array.array("d", [0.0]) * math.prod(output_shape)
        input_pointer, input_ref = _array_pointer(input_values, ctypes.c_double)
        output_pointer, output_ref = _array_pointer(output_values, ctypes.c_double)
        status = self.library.uray_upsample_nearest3d_forward(
            batches, channels, depth, height, width,
            scale_d, scale_h, scale_w, input_pointer, output_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                "Нативный upsample_nearest3d завершился с кодом ошибки "
                f"{status}"
            )
        context = {"shape": tuple(shape), "scales": scales}
        output = (
            NativeTensorBuffer(output_values, output_shape)
            if as_buffer else _nested_from_flat(output_values, output_shape)
        )
        return output, context

    def upsample_nearest3d_backward(
        self, context, grad_output, as_buffer=False
    ):
        from tensor import NativeTensorBuffer, Tensor

        batches, channels, depth, height, width = context["shape"]
        scale_d, scale_h, scale_w = context["scales"]
        expected_shape = [
            batches, channels, depth * scale_d,
            height * scale_h, width * scale_w,
        ]
        if Tensor._shape_list(grad_output) != expected_shape:
            raise RuntimeErrorUray(
                "upsample_nearest3d: неверная форма градиента"
            )
        grad_values = _flat_5d_array(grad_output)
        grad_input = array.array("d", [0.0]) * (
            batches * channels * depth * height * width
        )
        grad_pointer, grad_ref = _array_pointer(grad_values, ctypes.c_double)
        input_grad_pointer, input_grad_ref = _array_pointer(
            grad_input, ctypes.c_double
        )
        status = self.library.uray_upsample_nearest3d_backward(
            batches, channels, depth, height, width,
            scale_d, scale_h, scale_w, grad_pointer, input_grad_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                "Обратный проход upsample_nearest3d завершился с кодом ошибки "
                f"{status}"
            )
        input_shape = [batches, channels, depth, height, width]
        return (
            NativeTensorBuffer(grad_input, input_shape)
            if as_buffer else _nested_from_flat(grad_input, input_shape)
        )

    def upsample_trilinear3d_forward(
        self, x_data, scale_d, scale_h, scale_w,
        align_corners=False, as_buffer=False,
    ):
        from tensor import NativeTensorBuffer, Tensor

        shape = Tensor._shape_list(x_data)
        if len(shape) != 5:
            raise RuntimeErrorUray(
                "Нативный upsample_trilinear3d ожидает вход NCDHW"
            )
        batches, channels, depth, height, width = shape
        scales = (scale_d, scale_h, scale_w)
        if (
            min(shape) <= 0
            or any(
                not isinstance(scale, int) or isinstance(scale, bool)
                or scale <= 0
                for scale in scales
            )
            or not isinstance(align_corners, bool)
        ):
            raise RuntimeErrorUray(
                "upsample_trilinear3d: размеры/масштабы должны быть >0, "
                "align_corners должен быть bool"
            )
        output_shape = [
            batches, channels, depth * scale_d,
            height * scale_h, width * scale_w,
        ]
        input_values = _flat_5d_array(x_data)
        output_values = array.array("d", [0.0]) * math.prod(output_shape)
        input_pointer, input_ref = _array_pointer(input_values, ctypes.c_double)
        output_pointer, output_ref = _array_pointer(output_values, ctypes.c_double)
        status = self.library.uray_upsample_trilinear3d_forward(
            batches, channels, depth, height, width,
            scale_d, scale_h, scale_w, int(align_corners),
            input_pointer, output_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                "Нативный upsample_trilinear3d завершился с кодом ошибки "
                f"{status}"
            )
        context = {
            "shape": tuple(shape),
            "scales": scales,
            "align_corners": int(align_corners),
        }
        output = (
            NativeTensorBuffer(output_values, output_shape)
            if as_buffer else _nested_from_flat(output_values, output_shape)
        )
        return output, context

    def upsample_trilinear3d_backward(
        self, context, grad_output, as_buffer=False
    ):
        from tensor import NativeTensorBuffer, Tensor

        batches, channels, depth, height, width = context["shape"]
        scale_d, scale_h, scale_w = context["scales"]
        expected_shape = [
            batches, channels, depth * scale_d,
            height * scale_h, width * scale_w,
        ]
        if Tensor._shape_list(grad_output) != expected_shape:
            raise RuntimeErrorUray(
                "upsample_trilinear3d: неверная форма градиента"
            )
        grad_values = _flat_5d_array(grad_output)
        grad_input = array.array("d", [0.0]) * (
            batches * channels * depth * height * width
        )
        grad_pointer, grad_ref = _array_pointer(grad_values, ctypes.c_double)
        input_grad_pointer, input_grad_ref = _array_pointer(
            grad_input, ctypes.c_double
        )
        status = self.library.uray_upsample_trilinear3d_backward(
            batches, channels, depth, height, width,
            scale_d, scale_h, scale_w, context["align_corners"],
            grad_pointer, input_grad_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                "Обратный проход upsample_trilinear3d завершился с кодом ошибки "
                f"{status}"
            )
        input_shape = [batches, channels, depth, height, width]
        return (
            NativeTensorBuffer(grad_input, input_shape)
            if as_buffer else _nested_from_flat(grad_input, input_shape)
        )

    def max_pool2d_forward(self, x_data, kernel, stride):
        from tensor import Tensor

        shape = Tensor._shape_list(x_data)
        if len(shape) != 4:
            raise RuntimeErrorUray("Нативный max_pool2d ожидает NCHW-вход")
        batches, channels, height, width = shape
        out_h = (height - kernel) // stride + 1
        out_w = (width - kernel) // stride + 1
        if out_h <= 0 or out_w <= 0:
            raise RuntimeErrorUray("max_pool2d: окно больше входа")
        input_values = _flat_4d_array(x_data)
        output_values = array.array(
            "d", [0.0]
        ) * (batches * channels * out_h * out_w)
        indices = (ctypes.c_size_t * len(output_values))()
        input_pointer, input_ref = _array_pointer(input_values, ctypes.c_double)
        output_pointer, output_ref = _array_pointer(output_values, ctypes.c_double)
        status = self.library.uray_max_pool2d_forward(
            batches, channels, height, width, kernel, stride,
            input_pointer, output_pointer, indices,
        )
        if status:
            raise RuntimeErrorUray(
                f"Нативный max_pool2d завершился с кодом ошибки {status}"
            )
        context = {
            "shape": shape,
            "kernel": kernel,
            "stride": stride,
            "indices": indices,
        }
        return (
            _nested_from_flat(
                output_values, [batches, channels, out_h, out_w]
            ),
            context,
        )

    def max_pool2d_backward(self, context, grad_output):
        batches, channels, height, width = context["shape"]
        kernel = context["kernel"]
        stride = context["stride"]
        grad_values = _flat_4d_array(grad_output)
        grad_input = array.array(
            "d", [0.0]
        ) * (batches * channels * height * width)
        grad_pointer, grad_ref = _array_pointer(grad_values, ctypes.c_double)
        input_pointer, input_ref = _array_pointer(grad_input, ctypes.c_double)
        status = self.library.uray_max_pool2d_backward(
            batches, channels, height, width, kernel, stride,
            grad_pointer, context["indices"], input_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                f"Обратный проход max_pool2d завершился с кодом ошибки {status}"
            )
        return _nested_from_flat(
            grad_input, [batches, channels, height, width]
        )

    def avg_pool2d_forward(self, x_data, kernel, stride):
        from tensor import Tensor

        shape = Tensor._shape_list(x_data)
        if len(shape) != 4:
            raise RuntimeErrorUray("Нативный avg_pool2d ожидает NCHW-вход")
        batches, channels, height, width = shape
        if (
            not isinstance(kernel, int) or isinstance(kernel, bool)
            or kernel <= 0 or not isinstance(stride, int)
            or isinstance(stride, bool) or stride <= 0
            or kernel > height or kernel > width
        ):
            raise RuntimeErrorUray("avg_pool2d: некорректные kernel/stride")
        out_h = (height - kernel) // stride + 1
        out_w = (width - kernel) // stride + 1
        input_values = _flat_4d_array(x_data)
        output_values = array.array(
            "d", [0.0]
        ) * (batches * channels * out_h * out_w)
        input_pointer, input_ref = _array_pointer(input_values, ctypes.c_double)
        output_pointer, output_ref = _array_pointer(output_values, ctypes.c_double)
        status = self.library.uray_avg_pool2d_forward(
            batches, channels, height, width, kernel, stride,
            input_pointer, output_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                f"Нативный avg_pool2d завершился с кодом ошибки {status}"
            )
        context = {
            "shape": shape,
            "kernel": kernel,
            "stride": stride,
            "out_h": out_h,
            "out_w": out_w,
        }
        return (
            _nested_from_flat(
                output_values, [batches, channels, out_h, out_w]
            ),
            context,
        )

    def avg_pool2d_backward(self, context, grad_output):
        batches, channels, height, width = context["shape"]
        out_h = context["out_h"]
        out_w = context["out_w"]
        grad_values = _flat_4d_array(grad_output)
        output_count = batches * channels * out_h * out_w
        if len(grad_values) != output_count:
            raise RuntimeErrorUray("avg_pool2d: неверная форма градиента")
        grad_input = array.array(
            "d", [0.0]
        ) * (batches * channels * height * width)
        grad_pointer, grad_ref = _array_pointer(grad_values, ctypes.c_double)
        input_pointer, input_ref = _array_pointer(grad_input, ctypes.c_double)
        status = self.library.uray_avg_pool2d_backward(
            batches, channels, height, width,
            context["kernel"], context["stride"],
            grad_pointer, input_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                f"Обратный проход avg_pool2d завершился с кодом ошибки {status}"
            )
        return _nested_from_flat(
            grad_input, [batches, channels, height, width]
        )

    def max_pool3d_forward(self, x_data, kernel, stride):
        from tensor import Tensor

        shape = Tensor._shape_list(x_data)
        if len(shape) != 5:
            raise RuntimeErrorUray("Нативный max_pool3d ожидает NCDHW-вход")
        batches, channels, depth, height, width = shape
        if (
            not isinstance(kernel, int) or isinstance(kernel, bool)
            or kernel <= 0 or not isinstance(stride, int)
            or isinstance(stride, bool) or stride <= 0
            or min(batches, channels, depth, height, width) <= 0
            or kernel > depth or kernel > height or kernel > width
        ):
            raise RuntimeErrorUray("max_pool3d: некорректные kernel/stride")
        out_d = (depth - kernel) // stride + 1
        out_h = (height - kernel) // stride + 1
        out_w = (width - kernel) // stride + 1
        input_values = _flat_5d_array(x_data)
        output_count = batches * channels * out_d * out_h * out_w
        output_values = array.array("d", [0.0]) * output_count
        indices = (ctypes.c_size_t * output_count)()
        input_pointer, input_ref = _array_pointer(input_values, ctypes.c_double)
        output_pointer, output_ref = _array_pointer(output_values, ctypes.c_double)
        status = self.library.uray_max_pool3d_forward(
            batches, channels, depth, height, width, kernel, stride,
            input_pointer, output_pointer, indices,
        )
        if status:
            raise RuntimeErrorUray(
                f"Нативный max_pool3d завершился с кодом ошибки {status}"
            )
        context = {
            "shape": shape,
            "kernel": kernel,
            "stride": stride,
            "indices": indices,
        }
        output_shape = [batches, channels, out_d, out_h, out_w]
        return _nested_from_flat(output_values, output_shape), context

    def max_pool3d_backward(self, context, grad_output):
        batches, channels, depth, height, width = context["shape"]
        kernel = context["kernel"]
        stride = context["stride"]
        grad_values = _flat_5d_array(grad_output)
        out_d = (depth - kernel) // stride + 1
        out_h = (height - kernel) // stride + 1
        out_w = (width - kernel) // stride + 1
        expected_count = batches * channels * out_d * out_h * out_w
        if len(grad_values) != expected_count:
            raise RuntimeErrorUray("max_pool3d: неверная форма градиента")
        grad_input = array.array("d", [0.0]) * (
            batches * channels * depth * height * width
        )
        grad_pointer, grad_ref = _array_pointer(grad_values, ctypes.c_double)
        input_pointer, input_ref = _array_pointer(grad_input, ctypes.c_double)
        status = self.library.uray_max_pool3d_backward(
            batches, channels, depth, height, width, kernel, stride,
            grad_pointer, context["indices"], input_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                f"Обратный проход max_pool3d завершился с кодом ошибки {status}"
            )
        return _nested_from_flat(
            grad_input, [batches, channels, depth, height, width]
        )

    def avg_pool3d_forward(self, x_data, kernel, stride):
        from tensor import Tensor

        shape = Tensor._shape_list(x_data)
        if len(shape) != 5:
            raise RuntimeErrorUray("Нативный avg_pool3d ожидает NCDHW-вход")
        batches, channels, depth, height, width = shape
        if (
            not isinstance(kernel, int) or isinstance(kernel, bool)
            or kernel <= 0 or not isinstance(stride, int)
            or isinstance(stride, bool) or stride <= 0
            or min(batches, channels, depth, height, width) <= 0
            or kernel > depth or kernel > height or kernel > width
        ):
            raise RuntimeErrorUray("avg_pool3d: некорректные kernel/stride")
        out_d = (depth - kernel) // stride + 1
        out_h = (height - kernel) // stride + 1
        out_w = (width - kernel) // stride + 1
        input_values = _flat_5d_array(x_data)
        output_values = array.array("d", [0.0]) * (
            batches * channels * out_d * out_h * out_w
        )
        input_pointer, input_ref = _array_pointer(input_values, ctypes.c_double)
        output_pointer, output_ref = _array_pointer(output_values, ctypes.c_double)
        status = self.library.uray_avg_pool3d_forward(
            batches, channels, depth, height, width, kernel, stride,
            input_pointer, output_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                f"Нативный avg_pool3d завершился с кодом ошибки {status}"
            )
        context = {
            "shape": shape,
            "kernel": kernel,
            "stride": stride,
            "out_d": out_d,
            "out_h": out_h,
            "out_w": out_w,
        }
        return (
            _nested_from_flat(
                output_values, [batches, channels, out_d, out_h, out_w]
            ),
            context,
        )

    def avg_pool3d_backward(self, context, grad_output):
        batches, channels, depth, height, width = context["shape"]
        output_count = (
            batches * channels
            * context["out_d"] * context["out_h"] * context["out_w"]
        )
        grad_values = _flat_5d_array(grad_output)
        if len(grad_values) != output_count:
            raise RuntimeErrorUray("avg_pool3d: неверная форма градиента")
        grad_input = array.array("d", [0.0]) * (
            batches * channels * depth * height * width
        )
        grad_pointer, grad_ref = _array_pointer(grad_values, ctypes.c_double)
        input_pointer, input_ref = _array_pointer(grad_input, ctypes.c_double)
        status = self.library.uray_avg_pool3d_backward(
            batches, channels, depth, height, width,
            context["kernel"], context["stride"],
            grad_pointer, input_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                f"Обратный проход avg_pool3d завершился с кодом ошибки {status}"
            )
        return _nested_from_flat(
            grad_input, [batches, channels, depth, height, width]
        )

    def max_pool1d_forward(self, x_data, kernel, stride):
        from tensor import Tensor

        shape = Tensor._shape_list(x_data)
        if len(shape) != 3:
            raise RuntimeErrorUray("Нативный max_pool1d ожидает NCL-вход")
        batches, channels, length = shape
        if (
            not isinstance(kernel, int) or isinstance(kernel, bool)
            or kernel <= 0 or not isinstance(stride, int)
            or isinstance(stride, bool) or stride <= 0
            or kernel > length
        ):
            raise RuntimeErrorUray("max_pool1d: некорректные kernel/stride")
        output_length = (length - kernel) // stride + 1
        input_values = self._flat_numeric_array(x_data, "max_pool1d input")
        output_count = batches * channels * output_length
        output_values = array.array("d", [0.0]) * output_count
        indices = (ctypes.c_size_t * output_count)()
        input_pointer, input_ref = _array_pointer(
            input_values, ctypes.c_double
        )
        output_pointer, output_ref = _array_pointer(
            output_values, ctypes.c_double
        )
        status = self.library.uray_max_pool1d_forward(
            batches, channels, length, kernel, stride,
            input_pointer, output_pointer, indices,
        )
        if status:
            raise RuntimeErrorUray(
                f"Нативный max_pool1d завершился с кодом ошибки {status}"
            )
        context = {
            "shape": shape,
            "kernel": kernel,
            "stride": stride,
            "output_length": output_length,
            "indices": indices,
        }
        return (
            _nested_from_flat(output_values, [batches, channels, output_length]),
            context,
        )

    def max_pool1d_backward(self, context, grad_output):
        batches, channels, length = context["shape"]
        output_length = context["output_length"]
        grad_values = self._flat_numeric_array(
            grad_output, "max_pool1d gradient"
        )
        output_count = batches * channels * output_length
        if len(grad_values) != output_count:
            raise RuntimeErrorUray("max_pool1d: неверная форма градиента")
        grad_input = array.array("d", [0.0]) * (
            batches * channels * length
        )
        grad_pointer, grad_ref = _array_pointer(
            grad_values, ctypes.c_double
        )
        input_pointer, input_ref = _array_pointer(
            grad_input, ctypes.c_double
        )
        status = self.library.uray_max_pool1d_backward(
            batches, channels, length, context["kernel"], context["stride"],
            grad_pointer, context["indices"], input_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                f"Обратный проход max_pool1d завершился с кодом ошибки {status}"
            )
        return _nested_from_flat(grad_input, [batches, channels, length])

    def avg_pool1d_forward(self, x_data, kernel, stride):
        from tensor import Tensor

        shape = Tensor._shape_list(x_data)
        if len(shape) != 3:
            raise RuntimeErrorUray("Нативный avg_pool1d ожидает NCL-вход")
        batches, channels, length = shape
        if (
            not isinstance(kernel, int) or isinstance(kernel, bool)
            or kernel <= 0 or not isinstance(stride, int)
            or isinstance(stride, bool) or stride <= 0
            or kernel > length
        ):
            raise RuntimeErrorUray("avg_pool1d: некорректные kernel/stride")
        output_length = (length - kernel) // stride + 1
        input_values = self._flat_numeric_array(
            x_data, "avg_pool1d input", validate=False
        )
        output_count = batches * channels * output_length
        output_values = array.array("d", [0.0]) * output_count
        input_pointer, input_ref = _array_pointer(
            input_values, ctypes.c_double
        )
        output_pointer, output_ref = _array_pointer(
            output_values, ctypes.c_double
        )
        status = self.library.uray_avg_pool1d_forward(
            batches, channels, length, kernel, stride,
            input_pointer, output_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                f"Нативный avg_pool1d завершился с кодом ошибки {status}"
            )
        context = {
            "shape": shape,
            "kernel": kernel,
            "stride": stride,
            "output_length": output_length,
        }
        return (
            _nested_from_flat(output_values, [batches, channels, output_length]),
            context,
        )

    def avg_pool1d_backward(self, context, grad_output):
        batches, channels, length = context["shape"]
        output_length = context["output_length"]
        grad_values = self._flat_numeric_array(
            grad_output, "avg_pool1d gradient", validate=False
        )
        output_count = batches * channels * output_length
        if len(grad_values) != output_count:
            raise RuntimeErrorUray("avg_pool1d: неверная форма градиента")
        grad_input = array.array("d", [0.0]) * (
            batches * channels * length
        )
        grad_pointer, grad_ref = _array_pointer(
            grad_values, ctypes.c_double
        )
        input_pointer, input_ref = _array_pointer(
            grad_input, ctypes.c_double
        )
        status = self.library.uray_avg_pool1d_backward(
            batches, channels, length, context["kernel"], context["stride"],
            grad_pointer, input_pointer,
        )
        if status:
            raise RuntimeErrorUray(
                f"Обратный проход avg_pool1d завершился с кодом ошибки {status}"
            )
        return _nested_from_flat(grad_input, [batches, channels, length])

    def relu_forward(self, data, as_buffer=False):
        from tensor import NativeTensorBuffer, Tensor

        shape = Tensor._shape_list(data)
        values = (
            _flat_4d_array(data)
            if len(shape) == 4 and not isinstance(data, NativeTensorBuffer)
            else self._flat_numeric_array(data, "ReLU input")
        )
        output = array.array("d", [0.0]) * len(values)
        input_pointer, input_ref = _array_pointer(values, ctypes.c_double)
        output_pointer, output_ref = _array_pointer(output, ctypes.c_double)
        self.library.uray_relu_forward(len(values), input_pointer, output_pointer)
        context = {"shape": shape, "input": values}
        output_data = (
            NativeTensorBuffer(output, shape)
            if as_buffer else _nested_from_flat(output, shape)
        )
        return output_data, context

    def relu_inplace(self, data):
        """Apply ReLU in place to an owned native output buffer."""
        from tensor import NativeTensorBuffer

        if not isinstance(data, NativeTensorBuffer):
            raise RuntimeErrorUray("ReLU in-place ожидает native output buffer")
        values = data.values
        pointer, reference = _array_pointer(values, ctypes.c_double)
        self.library.uray_relu_forward(len(values), pointer, pointer)
        return NativeTensorBuffer(values, data.shape)

    def relu_backward(self, context, grad_output, as_buffer=False):
        from tensor import NativeTensorBuffer

        shape = context["shape"]
        values = (
            _flat_4d_array(grad_output)
            if len(shape) == 4 and not isinstance(
                grad_output, NativeTensorBuffer
            ) else self._flat_numeric_array(
                grad_output, "ReLU gradient"
            )
        )
        if len(values) != len(context["input"]):
            raise RuntimeErrorUray("ReLU: градиент имеет неверный размер")
        output = array.array("d", [0.0]) * len(values)
        input_pointer, input_ref = _array_pointer(
            context["input"], ctypes.c_double
        )
        grad_pointer, grad_ref = _array_pointer(values, ctypes.c_double)
        output_pointer, output_ref = _array_pointer(output, ctypes.c_double)
        self.library.uray_relu_backward(
            len(values), input_pointer, grad_pointer, output_pointer
        )
        if as_buffer:
            from tensor import NativeTensorBuffer

            return NativeTensorBuffer(output, shape)
        return _nested_from_flat(output, shape)

    def _predict_or_evaluate(
        self, model, x_data, y_data, loss_name, batch_size, return_predictions
    ):
        count = len(x_data)
        dims, weights, biases = _model_arrays(model)
        data = _dataset_buffers(x_data, y_data, count)
        if dims[0] != data["input_dim"]:
            raise RuntimeErrorUray(
                f"Модель ожидает {dims[0]} входов, получено {data['input_dim']}"
            )
        _dims = (ctypes.c_int * len(dims))(*dims)
        wp, wr = _array_pointer(weights, ctypes.c_double)
        bp, br = _array_pointer(biases, ctypes.c_double)
        output_dim = dims[-1]
        predictions = (
            array.array("d", [0.0]) * (count * output_dim)
            if return_predictions else None
        )
        pp, pr = (
            _array_pointer(predictions, ctypes.c_double)
            if predictions is not None else (_VOID_P(), None)
        )
        metrics = (ctypes.c_double * 2)() if y_data is not None else None
        mp = ctypes.cast(metrics, _DOUBLE_P) if metrics is not None else _DOUBLE_P()
        status = self.library.uray_mlp_evaluate(
            count,
            data["x_pointer"],
            data["y_pointer"],
            data["image_pointer"],
            data["label_pointer"],
            data["mnist_mode"],
            _dims,
            len(dims) - 1,
            wp,
            bp,
            {"relu": 0, "leaky_relu": 1, "sigmoid": 2}[model["act"]],
            {"linear": 0, "sigmoid": 1, "softmax": 2}[model["out_act"]],
            {"mse": 0, "cce": 1, "bce": 2}[loss_name],
            batch_size,
            pp,
            mp,
        )
        if status:
            raise RuntimeErrorUray(
                f"Нативная оценка завершилась с кодом ошибки {status}"
            )
        if return_predictions:
            return [
                list(predictions[start:start + output_dim])
                for start in range(0, len(predictions), output_dim)
            ]
        return [metrics[0], metrics[1]]

    def predict_mlp(self, model, x_data, limit=None, batch_size=512):
        count = len(x_data) if limit is None else min(len(x_data), limit)
        if count == 0:
            return []
        # The C evaluator receives a prefix of the dataset.
        result = self._predict_or_evaluate(
            model, x_data[:count] if isinstance(x_data, list) else x_data,
            None, "mse", batch_size, True
        )
        return result[:count]

    def evaluate_mlp(self, model, x_data, y_data, loss_name, batch_size=512):
        return self._predict_or_evaluate(
            model, x_data, y_data, loss_name, batch_size, False
        )


def load_native():
    global _ENGINE
    if _ENGINE is not None:
        return _ENGINE
    library_path = _compile_library()
    try:
        library = ctypes.CDLL(str(library_path))
    except OSError as error:
        raise RuntimeErrorUray(
            f"Не удалось загрузить нативное ядро U-Ray: {error}"
        ) from error
    _ENGINE = NativeBackend(library)
    return _ENGINE
