"""Reverse-mode automatic differentiation for U-Ray tensors.

The existing Tensor class remains the lightweight, non-differentiable tensor
used by the language runtime. GradTensor adds an operation graph and is
intentionally composable: model code is built from tensor operations rather
than a trainer that knows one particular architecture.
"""

import math
import operator

from errors import RuntimeErrorUray
from tensor import (
    NativeTensorBuffer,
    Tensor,
    get_backend,
    get_native,
    get_numpy,
)

_GPU_ADAM_KERNELS = {}
_GPU_LAYER_NORM_KERNELS = {}
_GPU_CROSS_ENTROPY_KERNELS = {}
_GPU_SOFTMAX_KERNELS = {}
_GPU_LINEAR_KERNELS = {}
_GPU_ATTENTION_SOFTMAX_KERNELS = {}
_GPU_ATTENTION_SOFTMAX_BACKWARD_KERNELS = {}
_GPU_ATTENTION_ROW_KERNELS = {}


def _gpu_adam_kernel(array_module):
    kernel = _GPU_ADAM_KERNELS.get(array_module)
    if kernel is None:
        kernel = array_module.ElementwiseKernel(
            "T value, T gradient, T first_previous, T second_previous, "
            "T learning_rate, T beta1, T beta2, T first_correction, "
            "T second_correction, T epsilon",
            "T updated_value, T first, T second",
            """
            T first_value =
                beta1 * first_previous + (1 - beta1) * gradient;
            T second_value =
                beta2 * second_previous
                + (1 - beta2) * gradient * gradient;
            first = first_value;
            second = second_value;
            updated_value = value - learning_rate
                * (first_value / first_correction)
                / (sqrt(second_value / second_correction) + epsilon);
            """,
            "uray_adam_update",
        )
        _GPU_ADAM_KERNELS[array_module] = kernel
    return kernel


def _gpu_layer_norm_kernels(array_module):
    kernels = _GPU_LAYER_NORM_KERNELS.get(array_module)
    if kernels is None:
        forward = array_module.ElementwiseKernel(
            "T value, raw T mean, raw T variance, raw T weight, "
            "raw T bias, int64 features, T epsilon",
            "T output, T normalized_output, T inverse_std_output",
            """
            long long row = i / features;
            long long feature = i % features;
            T inverse_std = 1.0 / sqrt(variance[row] + epsilon);
            T normalized = (value - mean[row]) * inverse_std;
            output = normalized * weight[feature] + bias[feature];
            normalized_output = normalized;
            inverse_std_output = inverse_std;
            """,
            "uray_layer_norm_forward",
        )
        backward = array_module.ElementwiseKernel(
            "T gradient, raw T normalized, raw T inverse_std, "
            "raw T weight, raw T grad_sum, raw T normalized_grad_sum, "
            "int64 features",
            "T grad_input",
            """
            long long row = i / features;
            long long feature = i % features;
            grad_input = weight[feature] * inverse_std[i] / features
                * (
                    features * gradient
                    - grad_sum[row]
                    - normalized[i] * normalized_grad_sum[row]
                );
            """,
            "uray_layer_norm_backward",
        )
        kernels = (forward, backward)
        _GPU_LAYER_NORM_KERNELS[array_module] = kernels
    return kernels


def _gpu_cross_entropy_kernels(array_module):
    kernels = _GPU_CROSS_ENTROPY_KERNELS.get(array_module)
    if kernels is None:
        forward = array_module.ElementwiseKernel(
            "T value, raw T logits, raw int64 targets, int64 classes, "
            "T epsilon",
            "T probability, T loss_contribution",
            """
            long long row = i / classes;
            long long feature = i % classes;
            T maximum = logits[row * classes];
            for (long long column = 1; column < classes; ++column) {
                T candidate = logits[row * classes + column];
                if (candidate > maximum) {
                    maximum = candidate;
                }
            }
            T total = 0;
            for (long long column = 0; column < classes; ++column) {
                total += exp(logits[row * classes + column] - maximum);
            }
            probability = exp(value - maximum) / total;
            loss_contribution = 0;
            if (feature == targets[row]) {
                T target_probability =
                    exp(value - maximum) / total;
                loss_contribution =
                    -log(target_probability > epsilon
                        ? target_probability : epsilon);
            }
            """,
            "uray_cross_entropy_forward",
        )
        backward = array_module.ElementwiseKernel(
            "T probability, raw int64 targets, T gradient, "
            "int64 rows, int64 classes",
            "T grad_logits",
            """
            long long row = i / classes;
            long long feature = i % classes;
            T target = feature == targets[row] ? 1 : 0;
            grad_logits = (probability - target) * gradient / rows;
            """,
            "uray_cross_entropy_backward",
        )
        kernels = (forward, backward)
        _GPU_CROSS_ENTROPY_KERNELS[array_module] = kernels
    return kernels


def _gpu_softmax_kernels(array_module):
    kernels = _GPU_SOFTMAX_KERNELS.get(array_module)
    if kernels is None:
        forward = array_module.ElementwiseKernel(
            "T value, raw T logits, int64 features",
            "T probability",
            """
            long long row = i / features;
            T maximum = logits[row * features];
            for (long long column = 1; column < features; ++column) {
                T candidate = logits[row * features + column];
                if (candidate > maximum) {
                    maximum = candidate;
                }
            }
            T total = 0;
            for (long long column = 0; column < features; ++column) {
                total += exp(logits[row * features + column] - maximum);
            }
            probability = exp(value - maximum) / total;
            """,
            "uray_softmax_forward",
        )
        backward = array_module.ElementwiseKernel(
            "T gradient, raw T gradient_row, raw T probabilities, "
            "int64 features",
            "T grad_input",
            """
            long long row = i / features;
            T dot = 0;
            for (long long column = 0; column < features; ++column) {
                long long index = row * features + column;
                dot += gradient_row[index] * probabilities[index];
            }
            grad_input = probabilities[i] * (gradient - dot);
            """,
            "uray_softmax_backward",
        )
        kernels = (forward, backward)
        _GPU_SOFTMAX_KERNELS[array_module] = kernels
    return kernels


def _gpu_linear_kernels(array_module):
    kernels = _GPU_LINEAR_KERNELS.get(array_module)
    if kernels is None:
        forward = array_module.ElementwiseKernel(
            "T value, raw T bias, int64 features",
            "T output",
            """
            long long feature = i % features;
            T affine = value + bias[feature];
            output = affine > 0 ? affine : 0;
            """,
            "uray_linear_bias_relu_forward",
        )
        backward = array_module.ElementwiseKernel(
            "T gradient, raw T output",
            "T grad_affine",
            "grad_affine = output[i] > 0 ? gradient : 0;",
            "uray_linear_bias_relu_backward",
        )
        kernels = (forward, backward)
        _GPU_LINEAR_KERNELS[array_module] = kernels
    return kernels


def _gpu_attention_softmax_kernel(array_module):
    kernel = _GPU_ATTENTION_SOFTMAX_KERNELS.get(array_module)
    if kernel is None:
        kernel = array_module.ElementwiseKernel(
            "T value, raw T scores, int64 sequence, T scale, int64 causal",
            "T probability",
            """
            long long row = i / sequence;
            long long column = i % sequence;
            long long query_position = row % sequence;
            T value_score = -1e30;
            if (!causal || column <= query_position) {
                value_score = value * scale;
            }
            T maximum = -1e30;
            for (long long key = 0; key < sequence; ++key) {
                T score = -1e30;
                if (!causal || key <= query_position) {
                    score = scores[row * sequence + key] * scale;
                }
                if (score > maximum) {
                    maximum = score;
                }
            }
            T total = 0;
            for (long long key = 0; key < sequence; ++key) {
                if (!causal || key <= query_position) {
                    total += exp(
                        scores[row * sequence + key] * scale - maximum
                    );
                }
            }
            probability = exp(value_score - maximum) / total;
            """,
            "uray_attention_scaled_causal_softmax_forward",
        )
        _GPU_ATTENTION_SOFTMAX_KERNELS[array_module] = kernel
    return kernel


def _gpu_attention_softmax_backward_kernel(array_module):
    kernel = _GPU_ATTENTION_SOFTMAX_BACKWARD_KERNELS.get(array_module)
    if kernel is None:
        kernel = array_module.ElementwiseKernel(
            "T gradient, raw T gradient_row, raw T probabilities, "
            "int64 features, T scale",
            "T grad_input",
            """
            long long row = i / features;
            T dot = 0;
            for (long long column = 0; column < features; ++column) {
                long long index = row * features + column;
                dot += gradient_row[index] * probabilities[index];
            }
            grad_input = probabilities[i] * (gradient - dot) * scale;
            """,
            "uray_attention_softmax_scaled_backward",
        )
        _GPU_ATTENTION_SOFTMAX_BACKWARD_KERNELS[array_module] = kernel
    return kernel


def _gpu_attention_row_kernels(array_module, dtype):
    if not hasattr(array_module, "RawKernel"):
        return None
    key = (array_module, dtype.str)
    kernels = _GPU_ATTENTION_ROW_KERNELS.get(key)
    if kernels is None:
        scalar_type = "float" if dtype.itemsize == 4 else "double"
        exp_function = "expf" if dtype.itemsize == 4 else "exp"
        forward_source = f"""
        #include <math.h>
        extern "C" __global__ void uray_attention_row_softmax_forward(
            const {scalar_type}* scores,
            {scalar_type}* probabilities,
            long long sequence,
            {scalar_type} scale,
            long long causal
        ) {{
            long long row = (long long)blockIdx.x;
            long long query_position = row % sequence;
            long long offset = row * sequence;
            {scalar_type} maximum = -1e30;
            for (long long column = 0; column < sequence; ++column) {{
                if (!causal || column <= query_position) {{
                    {scalar_type} value =
                        scores[offset + column] * scale;
                    if (value > maximum) maximum = value;
                }}
            }}
            {scalar_type} total = 0;
            for (long long column = 0; column < sequence; ++column) {{
                if (!causal || column <= query_position) {{
                    total += {exp_function}(
                        scores[offset + column] * scale - maximum
                    );
                }}
            }}
            for (long long column = 0; column < sequence; ++column) {{
                if (!causal || column <= query_position) {{
                    probabilities[offset + column] =
                        {exp_function}(
                            scores[offset + column] * scale - maximum
                        ) / total;
                }} else {{
                    probabilities[offset + column] = 0;
                }}
            }}
        }}
        """
        backward_source = f"""
        extern "C" __global__ void uray_attention_row_softmax_backward(
            const {scalar_type}* gradient,
            const {scalar_type}* probabilities,
            {scalar_type}* grad_scores,
            long long sequence,
            {scalar_type} scale
        ) {{
            long long row = (long long)blockIdx.x;
            long long offset = row * sequence;
            {scalar_type} dot = 0;
            for (long long column = 0; column < sequence; ++column) {{
                dot += gradient[offset + column]
                    * probabilities[offset + column];
            }}
            for (long long column = 0; column < sequence; ++column) {{
                long long index = offset + column;
                grad_scores[index] = probabilities[index]
                    * (gradient[index] - dot) * scale;
            }}
        }}
        """
        kernels = (
            array_module.RawKernel(
                forward_source, "uray_attention_row_softmax_forward"
            ),
            array_module.RawKernel(
                backward_source, "uray_attention_row_softmax_backward"
            ),
        )
        _GPU_ATTENTION_ROW_KERNELS[key] = kernels
    return kernels


def _shape(value):
    return Tensor._shape_list(value)


def _matrix_inverse_logdet(matrix):
    if not isinstance(matrix, (list, tuple)) or not matrix:
        raise RuntimeErrorUray("Glow matrix должна быть непустой квадратной")
    size = len(matrix)
    if any(not isinstance(row, (list, tuple)) or len(row) != size for row in matrix):
        raise RuntimeErrorUray("Glow matrix должна быть квадратной")
    values = [[float(value) for value in row] for row in matrix]
    if any(not math.isfinite(value) for row in values for value in row):
        raise RuntimeErrorUray("Glow matrix содержит не конечные значения")
    scale = max(abs(value) for row in values for value in row)
    threshold = 1e-14 * scale
    augmented = [
        values[row][:] + [
            1.0 if row == column else 0.0 for column in range(size)
        ]
        for row in range(size)
    ]
    log_abs_det = 0.0
    for column in range(size):
        pivot_row = max(
            range(column, size),
            key=lambda row: abs(augmented[row][column]),
        )
        pivot = augmented[pivot_row][column]
        if abs(pivot) <= threshold:
            raise RuntimeErrorUray("Glow matrix вырождена или почти вырождена")
        if pivot_row != column:
            augmented[column], augmented[pivot_row] = (
                augmented[pivot_row], augmented[column]
            )
        pivot = augmented[column][column]
        log_abs_det += math.log(abs(pivot))
        augmented[column] = [value / pivot for value in augmented[column]]
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            if factor:
                augmented[row] = [
                    augmented[row][index]
                    - factor * augmented[column][index]
                    for index in range(2 * size)
                ]
    inverse = [row[size:] for row in augmented]
    if any(not math.isfinite(value) for row in inverse for value in row):
        raise RuntimeErrorUray("Glow inverse переполнен")
    return inverse, log_abs_det


def _map(value, fn):
    if isinstance(value, NativeTensorBuffer):
        value = value.to_nested()
    np = get_numpy()
    if get_backend() == "gpu" and np is not None and hasattr(value, "shape"):
        array = np.asarray(value)
        try:
            mapped = np.asarray(fn(array), dtype=float)
            if tuple(mapped.shape) != tuple(array.shape):
                raise TypeError("GPU map изменил форму массива")
        except (TypeError, ValueError, OverflowError, NotImplementedError):
            mapped = np.asarray(
                _map(array.tolist(), fn),
                dtype=float,
            )
        return _array_to_data(mapped)
    if isinstance(value, list):
        if not value or not isinstance(value[0], list):
            return [fn(item) for item in value]
        return [_map(item, fn) for item in value]
    return fn(value)


def _zip_map(left, right, fn):
    if isinstance(left, NativeTensorBuffer):
        left = left.to_nested()
    if isinstance(right, NativeTensorBuffer):
        right = right.to_nested()
    np = get_numpy()
    if (
        get_backend() == "gpu"
        and np is not None
        and (hasattr(left, "shape") or hasattr(right, "shape"))
    ):
        left_shape = _shape(left)
        right_shape = _shape(right)
        if left_shape != right_shape:
            raise RuntimeErrorUray(
                f"Несовместимые размерности тензоров: "
                f"{left_shape} и {right_shape}"
            )
        left_array = np.asarray(left, dtype=float)
        right_array = np.asarray(right, dtype=float)
        try:
            mapped = np.asarray(
                fn(left_array, right_array),
                dtype=float,
            )
            if tuple(mapped.shape) != left_shape:
                raise TypeError("GPU zip_map изменил форму массива")
        except (TypeError, ValueError, OverflowError, NotImplementedError):
            left_host = left_array.tolist()
            right_host = right_array.tolist()
            try:
                mapped = np.asarray(
                    _zip_map(left_host, right_host, fn),
                    dtype=float,
                )
            except (TypeError, ValueError, OverflowError) as host_error:
                raise RuntimeErrorUray(
                    f"Несовместимые размерности тензоров: "
                    f"{left_shape} и {right_shape}"
                ) from host_error
        return _array_to_data(mapped)
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            raise RuntimeErrorUray("Несовместимые размерности тензоров")
        if not left or not isinstance(left[0], list):
            return [fn(a, b) for a, b in zip(left, right)]
        return [_zip_map(a, b, fn) for a, b in zip(left, right)]
    return fn(left, right)


def _zeros_like(value):
    np = get_numpy()
    if get_backend() == "gpu" and np is not None and hasattr(value, "shape"):
        return _array_to_data(np.zeros_like(value, dtype=float))
    return _map(value, lambda _: 0.0)


def _ones_like(value):
    np = get_numpy()
    if get_backend() == "gpu" and np is not None and hasattr(value, "shape"):
        return _array_to_data(np.ones_like(value, dtype=float))
    return _map(value, lambda _: 1.0)


def _add_data(left, right):
    np = get_numpy()
    if np is not None:
        return _array_to_data(
            np.asarray(left, dtype=float) + np.asarray(right, dtype=float)
        )
    native = get_native()
    if (
        native is not None
        and isinstance(left, NativeTensorBuffer)
        and isinstance(right, NativeTensorBuffer)
        and left.shape == right.shape
    ):
        return native.add(left, right)
    return _zip_map(left, right, lambda a, b: a + b)


def _scale_data(value, scalar):
    np = get_numpy()
    if np is not None:
        return _array_to_data(np.asarray(value, dtype=float) * scalar)
    native = get_native()
    if native is not None and isinstance(value, NativeTensorBuffer):
        return native.scale(value, scalar)
    if isinstance(value, NativeTensorBuffer):
        value = value.to_nested()
    return _map(value, lambda x: x * scalar)


def _sum_data(value):
    np = get_numpy()
    if np is not None:
        total = np.sum(np.asarray(value, dtype=float))
        if get_backend() == "gpu":
            return _array_to_data(total)
        return float(total)
    if isinstance(value, NativeTensorBuffer):
        return math.fsum(value.values)
    if isinstance(value, list):
        return sum(_sum_data(item) for item in value)
    return float(value)


def _count(value):
    np = get_numpy()
    if np is not None:
        return int(np.asarray(value).size)
    if isinstance(value, list):
        return sum(_count(item) for item in value)
    return 1


def _array_to_data(value):
    if getattr(value, "ndim", 0) == 0:
        if get_backend() == "gpu":
            return get_numpy().asarray(value, dtype=float)
        scalar = value.item() if hasattr(value, "item") else value
        return float(scalar)
    if get_backend() == "gpu":
        return value
    return value.tolist()


def _unbroadcast(value, target_shape):
    np = get_numpy()
    if np is None:
        return _sum_to_shape(value, target_shape)
    result = np.asarray(value, dtype=float)
    if not target_shape:
        return _sum_data(result)
    while result.ndim > len(target_shape):
        result = result.sum(axis=0)
    for axis, target_dim in enumerate(target_shape):
        if target_dim == 1 and result.shape[axis] != 1:
            result = result.sum(axis=axis, keepdims=True)
    if tuple(result.shape) != tuple(target_shape):
        raise RuntimeErrorUray(
            f"Невозможно свести градиент формы {result.shape} к {target_shape}"
        )
    return _array_to_data(result)


def _sum_axis0(value):
    np = get_numpy()
    if get_backend() == "gpu" and np is not None and hasattr(value, "shape"):
        return _array_to_data(np.sum(value, axis=0))
    if not value:
        return []
    if not isinstance(value[0], list):
        return sum(value)
    return [
        _sum_axis0([row[index] for row in value])
        for index in range(len(value[0]))
    ]


def _sum_to_shape(value, target_shape):
    current_shape = _shape(value)
    if current_shape == target_shape:
        return value
    if isinstance(value, NativeTensorBuffer):
        value = value.to_nested()
    if not target_shape:
        return _sum_data(value)
    if (
        len(target_shape) == 1
        and len(current_shape) >= 2
        and current_shape[-1] == target_shape[0]
    ):
        reduced = value
        for _ in range(len(current_shape) - 1):
            reduced = _sum_axis0(reduced)
        return reduced
    raise RuntimeErrorUray(
        f"Невозможно свести градиент формы {current_shape} к {target_shape}"
    )


def _broadcast_binary(left, right, operation):
    if isinstance(left, NativeTensorBuffer):
        left = left.to_nested()
    if isinstance(right, NativeTensorBuffer):
        right = right.to_nested()
    left_shape = _shape(left)
    right_shape = _shape(right)
    if get_backend() == "gpu":
        compatible = (
            left_shape == right_shape
            or not left_shape
            or not right_shape
            or (
                len(left_shape) >= 2
                and len(right_shape) == 1
                and left_shape[-1] == right_shape[0]
            )
            or (
                len(right_shape) >= 2
                and len(left_shape) == 1
                and right_shape[-1] == left_shape[0]
            )
        )
        if not compatible:
            raise RuntimeErrorUray(
                f"Несовместимые размерности для broadcasting: "
                f"{left_shape} и {right_shape}"
            )
        np = get_numpy()
        try:
            return _array_to_data(operation(
                np.asarray(left, dtype=float),
                np.asarray(right, dtype=float),
            ))
        except (TypeError, ValueError, OverflowError) as error:
            raise RuntimeErrorUray(
                f"Несовместимые размерности для broadcasting: "
                f"{left_shape} и {right_shape}"
            ) from error
    if left_shape == right_shape:
        return _zip_map(left, right, operation)
    if not left_shape:
        return _map(right, lambda x: operation(left, x))
    if not right_shape:
        return _map(left, lambda x: operation(x, right))
    if (
        len(left_shape) >= 2
        and len(right_shape) == 1
        and left_shape[-1] == right_shape[0]
    ):
        def add_last(row, vector):
            if isinstance(row, list) and row and isinstance(row[0], list):
                return [add_last(item, vector) for item in row]
            return _zip_map(row, vector, operation)
        return add_last(left, right)
    if (
        len(right_shape) >= 2
        and len(left_shape) == 1
        and right_shape[-1] == left_shape[0]
    ):
        return _broadcast_binary(right, left, lambda a, b: operation(b, a))
    raise RuntimeErrorUray(
        f"Несовместимые размерности для broadcasting: {left_shape} и {right_shape}"
    )


def _flatten(value):
    if isinstance(value, NativeTensorBuffer):
        return list(value.values)
    if get_backend() == "gpu" and get_numpy() is not None and hasattr(value, "shape"):
        return get_numpy().asarray(value).reshape(-1).tolist()
    result = []
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, list):
            if item and not isinstance(item[0], list):
                result.extend(item)
            else:
                pending.extend(reversed(item))
        else:
            result.append(item)
    return result


def _from_flat(values, shape):
    if get_backend() == "gpu":
        np = get_numpy()
        if np is not None:
            try:
                flat = np.asarray(values, dtype=float)
                if flat.size != math.prod(shape):
                    raise RuntimeErrorUray(
                        "Неверное число элементов при reshape"
                    )
                return _array_to_data(flat.reshape(shape))
            except (TypeError, ValueError) as error:
                raise RuntimeErrorUray(
                    f"Невозможно сформировать тензор формы {shape}"
                ) from error
    if not shape:
        if len(values) != 1:
            raise RuntimeErrorUray("Неверное число элементов при reshape")
        return values[0]
    if len(shape) == 2 and shape[0] > 0 and shape[1] > 0:
        rows, columns = shape
        if rows * columns != len(values):
            raise RuntimeErrorUray("Неверное число элементов при reshape")
        return [
            values[start:start + columns]
            for start in range(0, len(values), columns)
        ]
    if len(shape) == 3 and all(dimension > 0 for dimension in shape):
        batches, rows, columns = shape
        if batches * rows * columns != len(values):
            raise RuntimeErrorUray("Неверное число элементов при reshape")
        plane = rows * columns
        return [
            [
                values[start + row * columns:start + (row + 1) * columns]
                for row in range(rows)
            ]
            for start in range(0, len(values), plane)
        ]
    size = shape[0]
    tail_size = math.prod(shape[1:]) if len(shape) > 1 else 1
    return [
        _from_flat(values[index * tail_size:(index + 1) * tail_size], shape[1:])
        for index in range(size)
    ]


def _flatten_image_batch(data):
    if isinstance(data, NativeTensorBuffer):
        data = data.to_nested()
    return [
        [value for channel in sample for row in channel for value in row]
        for sample in data
    ]


def _rows_to_image_batch(data, shape):
    if isinstance(data, NativeTensorBuffer):
        data = data.to_nested()
    _, channels, height, width = shape
    plane_size = height * width
    return [
        [
            [
                sample[
                    channel * plane_size + row * width:
                    channel * plane_size + (row + 1) * width
                ]
                for row in range(height)
            ]
            for channel in range(channels)
        ]
        for sample in data
    ]


def _transpose(data):
    if isinstance(data, NativeTensorBuffer):
        data = data.to_nested()
    np = get_numpy()
    if get_backend() == "gpu" and np is not None and hasattr(data, "shape"):
        if len(data.shape) != 2:
            raise RuntimeErrorUray("Транспонирование ожидает двумерный тензор")
        return _array_to_data(np.transpose(data))
    if not isinstance(data, list) or not data or not isinstance(data[0], list):
        raise RuntimeErrorUray("Транспонирование ожидает двумерный тензор")
    if any(len(row) != len(data[0]) for row in data):
        raise RuntimeErrorUray("Транспонирование ожидает прямоугольную матрицу")
    return [list(column) for column in zip(*data)]


def _matmul(left, right):
    left_shape = _shape(left)
    right_shape = _shape(right)
    if len(left_shape) not in (1, 2) or len(right_shape) not in (1, 2):
        raise RuntimeErrorUray("matmul поддерживает векторы и матрицы")
    if left_shape[-1] != right_shape[0]:
        raise RuntimeErrorUray(
            f"Несовместимые размерности для matmul: {left_shape} и {right_shape}"
        )
    np = get_numpy()
    if np is not None:
        try:
            result = np.matmul(
                np.asarray(left, dtype=float), np.asarray(right, dtype=float)
            )
            return _array_to_data(result)
        except (TypeError, ValueError) as error:
            raise RuntimeErrorUray(f"matmul: {error}") from error
    native = get_native()
    if native is not None:
        left_matrix = [left] if len(left_shape) == 1 else left
        right_matrix = (
            [[value] for value in right]
            if len(right_shape) == 1 else right
        )
        result = native.matmul(left_matrix, right_matrix, validated=True)
        if len(left_shape) == 1 and len(right_shape) == 1:
            return result[0][0]
        if len(right_shape) == 1:
            return [row[0] for row in result]
        if len(left_shape) == 1:
            return result[0]
        return result
    if len(left_shape) == 1 and len(right_shape) == 1:
        return sum(a * b for a, b in zip(left, right))
    if len(left_shape) == 2 and len(right_shape) == 1:
        return [sum(a * b for a, b in zip(row, right)) for row in left]
    if len(left_shape) == 1 and len(right_shape) == 2:
        return [
            sum(left[k] * right[k][column] for k in range(left_shape[0]))
            for column in range(right_shape[1])
        ]
    columns = list(zip(*right))
    return [
        [sum(a * b for a, b in zip(row, column)) for column in columns]
        for row in left
    ]


def _outer(left, right):
    np = get_numpy()
    if get_backend() == "gpu" and np is not None:
        return _array_to_data(np.outer(
            np.asarray(left, dtype=float),
            np.asarray(right, dtype=float),
        ))
    return [[a * b for b in right] for a in left]


def _softmax_rows(data):
    np = get_numpy()
    if np is not None:
        values = np.asarray(data, dtype=float)
        if values.ndim == 0:
            raise RuntimeErrorUray("softmax ожидает вектор или матрицу")
        if any(dimension == 0 for dimension in values.shape):
            raise RuntimeErrorUray("softmax от пустого тензора")
        shifted = values - np.max(values, axis=-1, keepdims=True)
        exponentials = np.exp(shifted)
        return _array_to_data(
            exponentials / np.sum(exponentials, axis=-1, keepdims=True)
        )
    if isinstance(data, list) and data and isinstance(data[0], list):
        return [_softmax_rows(row) for row in data]
    values = [float(x) for x in data]
    if not values:
        raise RuntimeErrorUray("softmax от пустого тензора")
    maximum = max(values)
    exp_values = [math.exp(x - maximum) for x in values]
    total = sum(exp_values)
    return [x / total for x in exp_values]


def _rowwise(data, fn):
    if isinstance(data, list) and data and isinstance(data[0], list):
        return [_rowwise(row, fn) for row in data]
    return fn(data)


class GradTensor(Tensor):
    """Tensor with a reverse-mode computation graph.

    Gradients from independent backward passes accumulate on leaf tensors.
    Call zero_grad before the next optimizer step.
    """

    def __setattr__(self, name, value):
        if (
            name == "_data"
            and not isinstance(value, NativeTensorBuffer)
            and get_native() is not None
        ):
            shape = Tensor._shape_list(value)
            value = NativeTensorBuffer(_flatten(value), shape)
        object.__setattr__(self, name, value)

    @property
    def grad(self):
        if isinstance(self._grad, NativeTensorBuffer):
            return self._grad.to_nested()
        return self._grad

    @grad.setter
    def grad(self, value):
        self._grad = value

    def __init__(self, data, requires_grad=False, parents=(), backward_fn=None):
        if (
            get_backend() == "gpu"
            and get_numpy() is not None
            and not isinstance(data, NativeTensorBuffer)
        ):
            try:
                self._data = get_numpy().asarray(data, dtype=float)
            except (TypeError, ValueError, OverflowError) as error:
                raise RuntimeErrorUray(
                    "Данные тензора должны быть прямоугольными числами"
                ) from error
        elif get_native() is not None and not isinstance(data, NativeTensorBuffer):
            shape = Tensor._shape_list(data)
            self._data = NativeTensorBuffer.from_nested(data, shape)
        else:
            super().__init__(data)
        self.requires_grad = bool(requires_grad)
        self.grad = None
        self._parents = tuple(parents)
        self._backward_fn = backward_fn
        self._graph_consumed = False

    @classmethod
    def _from_owned(cls, data, requires_grad=False):
        """Wrap freshly-created data without recopying or revalidating it."""
        result = cls.__new__(cls)
        result._data = data
        result.requires_grad = bool(requires_grad)
        result.grad = None
        result._parents = ()
        result._backward_fn = None
        result._graph_consumed = False
        return result

    def _result(self, data, parents, backward_fn):
        # Internal operation results are newly allocated; reuse them instead of
        # recursively copying and revalidating every nested-list element.
        return self._result_owned(data, parents, backward_fn)

    def _result_owned(self, data, parents, backward_fn):
        result = GradTensor.__new__(GradTensor)
        result._data = data
        result.requires_grad = any(parent.requires_grad for parent in parents)
        result.grad = None
        result._parents = tuple(parents)
        result._backward_fn = backward_fn
        result._graph_consumed = False
        return result

    def add(self, other):
        other = as_grad_tensor(other)
        left_shape, right_shape = self.shape(), other.shape()
        np = get_numpy()
        if np is not None:
            result = _array_to_data(
                np.asarray(self.data, dtype=float)
                + np.asarray(other.data, dtype=float)
            )
        elif get_native() is not None and left_shape == right_shape:
            result = get_native().add(self._data, other._data)
        else:
            result = _broadcast_binary(self.data, other.data, lambda a, b: a + b)

        def backward(grad):
            return (
                _unbroadcast(grad, left_shape),
                _unbroadcast(grad, right_shape),
            )

        return self._result_owned(result, (self, other), backward)

    def sub(self, other):
        other = as_grad_tensor(other)
        left_shape, right_shape = self.shape(), other.shape()
        np = get_numpy()
        if np is not None:
            result = _array_to_data(
                np.asarray(self.data, dtype=float)
                - np.asarray(other.data, dtype=float)
            )
        else:
            result = _broadcast_binary(self.data, other.data, lambda a, b: a - b)

        def backward(grad):
            return (
                _unbroadcast(grad, left_shape),
                _unbroadcast(_scale_data(grad, -1.0), right_shape),
            )

        return self._result_owned(result, (self, other), backward)

    def mul(self, other):
        other = as_grad_tensor(other)
        left_shape, right_shape = self.shape(), other.shape()
        np = get_numpy()
        native = get_native()
        native_equal_shape = (
            native is not None
            and left_shape == right_shape
            and isinstance(self._data, NativeTensorBuffer)
            and isinstance(other._data, NativeTensorBuffer)
        )
        if np is not None:
            left_array = np.asarray(self.data, dtype=float)
            right_array = np.asarray(other.data, dtype=float)
            result = _array_to_data(left_array * right_array)
        elif native_equal_shape:
            left_array = right_array = None
            result = native.multiply(self._data, other._data)
        else:
            left_array = right_array = None
            result = _broadcast_binary(self.data, other.data, lambda a, b: a * b)

        def backward(grad):
            if np is not None:
                grad_array = np.asarray(grad, dtype=float)
                left_grad = _array_to_data(grad_array * right_array)
                right_grad = _array_to_data(grad_array * left_array)
            elif native_equal_shape and isinstance(grad, NativeTensorBuffer):
                left_grad = native.multiply(grad, other._data)
                right_grad = native.multiply(grad, self._data)
            else:
                left_grad = _broadcast_binary(grad, other.data, lambda g, b: g * b)
                right_grad = _broadcast_binary(grad, self.data, lambda g, a: g * a)
            return (
                _unbroadcast(left_grad, left_shape),
                _unbroadcast(right_grad, right_shape),
            )

        return self._result_owned(result, (self, other), backward)

    def div(self, other):
        other = as_grad_tensor(other)
        left_shape, right_shape = self.shape(), other.shape()
        np = get_numpy()
        if np is not None:
            left_array = np.asarray(self.data, dtype=float)
            right_array = np.asarray(other.data, dtype=float)
            if np.any(right_array == 0):
                raise RuntimeErrorUray("Деление тензоров на ноль")
            with np.errstate(divide="raise", invalid="raise", over="raise"):
                result = _array_to_data(left_array / right_array)
        elif _sum_data(_map(other.data, lambda x: 1.0 if x == 0 else 0.0)):
            raise RuntimeErrorUray("Деление тензоров на ноль")
        else:
            left_array = right_array = None
            result = _broadcast_binary(self.data, other.data, lambda a, b: a / b)

        def backward(grad):
            if np is not None:
                grad_array = np.asarray(grad, dtype=float)
                left_grad = _array_to_data(grad_array / right_array)
                right_grad = _array_to_data(
                    -grad_array * left_array / (right_array * right_array)
                )
            else:
                left_local = _broadcast_binary(
                    self.data, other.data, lambda a, b: 1.0 / b
                )
                right_local = _broadcast_binary(
                    self.data, other.data, lambda a, b: -a / (b * b)
                )
                left_grad = _broadcast_binary(
                    grad, left_local, lambda g, x: g * x
                )
                right_grad = _broadcast_binary(
                    grad, right_local, lambda g, x: g * x
                )
            return (
                _unbroadcast(left_grad, left_shape),
                _unbroadcast(right_grad, right_shape),
            )

        return self._result(result, (self, other), backward)

    def pow(self, exponent):
        if not isinstance(exponent, (int, float)) or isinstance(exponent, bool):
            raise RuntimeErrorUray("Степень тензора должна быть числом")
        exponent = float(exponent)
        np = get_numpy()
        try:
            if np is not None:
                array = np.asarray(self.data, dtype=float)
                result = _array_to_data(np.power(array, exponent))
                gradient = (
                    np.zeros_like(array)
                    if exponent == 0.0
                    else exponent * np.power(array, exponent - 1.0)
                )
            else:
                result = _map(self.data, lambda value: float(value) ** exponent)
                gradient = (
                    _zeros_like(self.data)
                    if exponent == 0.0
                    else _map(
                        self.data,
                        lambda value: exponent
                        * (float(value) ** (exponent - 1.0)),
                    )
                )
        except (ValueError, OverflowError, ZeroDivisionError) as error:
            raise RuntimeErrorUray(f"Степень тензора: {error}") from error

        def backward(grad):
            if np is not None:
                return (
                    _array_to_data(np.asarray(grad, dtype=float) * gradient),
                )
            return (
                _broadcast_binary(grad, gradient, lambda g, local: g * local),
            )

        return self._result(
            result,
            (self,),
            backward,
        )

    def reparameterize(self, log_variance, epsilon):
        """Sample z = mean + exp(log_variance / 2) * epsilon."""
        log_variance = as_grad_tensor(log_variance)
        epsilon = as_grad_tensor(epsilon)
        mean_shape = self.shape()
        if (
            mean_shape != log_variance.shape()
            or mean_shape != epsilon.shape()
            or not mean_shape
        ):
            raise RuntimeErrorUray(
                "reparameterize: mean, log_variance и epsilon должны иметь "
                "одинаковую непустую форму"
            )
        try:
            std = _map(
                log_variance.data,
                lambda value: math.exp(0.5 * float(value)),
            )
            scaled_noise = _zip_map(
                std, epsilon.data, lambda scale, noise: scale * float(noise)
            )
            result = _zip_map(
                self.data, scaled_noise, lambda mean, noise: float(mean) + noise
            )
        except (TypeError, ValueError, OverflowError) as error:
            raise RuntimeErrorUray(
                f"reparameterize: некорректное log_variance/epsilon: {error}"
            ) from error
        if any(
            not math.isfinite(value)
            for value in _flatten(result)
        ):
            raise RuntimeErrorUray("reparameterize: результат не конечен")

        def backward(grad):
            grad_mean = _map(grad, float)
            grad_log_variance = _zip_map(
                grad,
                _zip_map(
                    std,
                    epsilon.data,
                    lambda scale, noise: 0.5 * scale * float(noise),
                ),
                lambda value, local: float(value) * local,
            )
            return grad_mean, grad_log_variance

        return self._result_owned(result, (self, log_variance), backward)

    def kl_divergence_standard_normal(self, log_variance):
        """KL(q||N(0,1)): sum latent features, mean over leading samples."""
        log_variance = as_grad_tensor(log_variance)
        shape = self.shape()
        if shape != log_variance.shape() or not shape:
            raise RuntimeErrorUray(
                "kl_divergence_standard_normal: mean и log_variance должны "
                "иметь одинаковую непустую форму"
            )
        sample_count = math.prod(shape[:-1]) if len(shape) > 1 else 1
        try:
            terms = _zip_map(
                self.data,
                log_variance.data,
                lambda mean, log_var: 0.5 * (
                    float(mean) * float(mean)
                    + math.exp(float(log_var))
                    - 1.0
                    - float(log_var)
                ),
            )
            result = _sum_data(terms) / sample_count
        except (TypeError, ValueError, OverflowError) as error:
            raise RuntimeErrorUray(
                f"kl_divergence_standard_normal: некорректный вход: {error}"
            ) from error
        if not math.isfinite(result):
            raise RuntimeErrorUray(
                "kl_divergence_standard_normal: результат не конечен"
            )

        def backward(grad):
            if not isinstance(grad, (int, float)) or not math.isfinite(grad):
                raise RuntimeErrorUray(
                    "kl_divergence_standard_normal: градиент должен быть конечным scalar"
                )
            grad_mean = _map(
                self.data,
                lambda mean: float(grad) * float(mean) / sample_count,
            )
            grad_log_variance = _map(
                log_variance.data,
                lambda value: float(grad)
                * 0.5
                * (math.exp(float(value)) - 1.0)
                / sample_count,
            )
            return grad_mean, grad_log_variance

        result_data = (
            _array_to_data(result)
            if get_backend() == "gpu" else float(result)
        )
        return self._result_owned(
            result_data, (self, log_variance), backward
        )

    def diffusion_q_sample(self, noise, alpha_bars, timesteps):
        """DDPM forward noising with gradients to clean data and noise."""
        noise = as_grad_tensor(noise)
        shape = self.shape()
        if shape != noise.shape() or not shape:
            raise RuntimeErrorUray(
                "diffusion_q_sample: clean и noise должны иметь одинаковую "
                "непустую форму"
            )
        if not isinstance(alpha_bars, (list, tuple)) or not alpha_bars:
            raise RuntimeErrorUray(
                "diffusion_q_sample: alpha_bars должен быть непустым списком"
            )
        checked_alpha_bars = []
        for index, value in enumerate(alpha_bars):
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                or value <= 0.0
                or value > 1.0
            ):
                raise RuntimeErrorUray(
                    f"diffusion_q_sample: alpha_bar[{index}] должен быть "
                    "конечным числом в (0, 1]"
                )
            checked_alpha_bars.append(float(value))

        batched = len(shape) > 1
        batch_size = shape[0] if batched else 1
        if isinstance(timesteps, int) and not isinstance(timesteps, bool):
            timestep_values = [timesteps] * batch_size
        elif (
            batched
            and isinstance(timesteps, (list, tuple))
            and len(timesteps) == batch_size
        ):
            timestep_values = list(timesteps)
        else:
            raise RuntimeErrorUray(
                "diffusion_q_sample: t должен быть целым индексом или "
                "списком индексов по batch"
            )
        coefficients = []
        for timestep in timestep_values:
            if (
                not isinstance(timestep, int)
                or isinstance(timestep, bool)
                or timestep < 0
                or timestep >= len(checked_alpha_bars)
            ):
                raise RuntimeErrorUray(
                    "diffusion_q_sample: timestep вне диапазона schedule"
                )
            alpha_bar = checked_alpha_bars[timestep]
            coefficients.append((
                math.sqrt(alpha_bar),
                math.sqrt(max(0.0, 1.0 - alpha_bar)),
            ))

        clean_data = (
            self.data.to_nested()
            if isinstance(self.data, NativeTensorBuffer) else self.data
        )
        noise_data = (
            noise.data.to_nested()
            if isinstance(noise.data, NativeTensorBuffer) else noise.data
        )
        if batched:
            result = [
                _zip_map(
                    _map(clean_data[index], lambda value: value * scale_clean),
                    _map(noise_data[index], lambda value: value * scale_noise),
                    lambda clean, noisy: clean + noisy,
                )
                for index, (scale_clean, scale_noise) in enumerate(coefficients)
            ]
        else:
            scale_clean, scale_noise = coefficients[0]
            result = _zip_map(
                _map(clean_data, lambda value: value * scale_clean),
                _map(noise_data, lambda value: value * scale_noise),
                lambda clean, noisy: clean + noisy,
            )

        def backward(grad):
            if isinstance(grad, NativeTensorBuffer):
                grad = grad.to_nested()
            if batched:
                grad_clean = [
                    _map(grad[index], lambda value: value * scale_clean)
                    for index, (scale_clean, _) in enumerate(coefficients)
                ]
                grad_noise = [
                    _map(grad[index], lambda value: value * scale_noise)
                    for index, (_, scale_noise) in enumerate(coefficients)
                ]
            else:
                scale_clean, scale_noise = coefficients[0]
                grad_clean = _map(grad, lambda value: value * scale_clean)
                grad_noise = _map(grad, lambda value: value * scale_noise)
            return grad_clean, grad_noise

        return self._result_owned(result, (self, noise), backward)

    def diffusion_p_sample(self, predicted_noise, betas, alpha_bars,
                           timesteps, noise):
        """One DDPM reverse step with gradients to x_t and predicted epsilon."""
        predicted_noise = as_grad_tensor(predicted_noise)
        noise = as_grad_tensor(noise)
        shape = self.shape()
        if (
            shape != predicted_noise.shape()
            or shape != noise.shape()
            or not shape
        ):
            raise RuntimeErrorUray(
                "diffusion_p_sample: noisy, predicted_noise и noise должны "
                "иметь одинаковую непустую форму"
            )
        if (
            not isinstance(betas, (list, tuple))
            or not betas
            or not isinstance(alpha_bars, (list, tuple))
            or len(alpha_bars) != len(betas)
        ):
            raise RuntimeErrorUray(
                "diffusion_p_sample: betas и alpha_bars должны быть "
                "непустыми списками одинаковой длины"
            )

        checked = []
        for index, (beta, alpha_bar) in enumerate(zip(betas, alpha_bars)):
            if (
                not isinstance(beta, (int, float))
                or isinstance(beta, bool)
                or not math.isfinite(beta)
                or beta <= 0.0
                or beta >= 1.0
                or not isinstance(alpha_bar, (int, float))
                or isinstance(alpha_bar, bool)
                or not math.isfinite(alpha_bar)
                or alpha_bar <= 0.0
                or alpha_bar > 1.0
            ):
                raise RuntimeErrorUray(
                    f"diffusion_p_sample: некорректный schedule в индексе {index}"
                )
            checked.append((float(beta), float(alpha_bar)))

        batched = len(shape) > 1
        batch_size = shape[0] if batched else 1
        if isinstance(timesteps, int) and not isinstance(timesteps, bool):
            timestep_values = [timesteps] * batch_size
        elif (
            batched
            and isinstance(timesteps, (list, tuple))
            and len(timesteps) == batch_size
        ):
            timestep_values = list(timesteps)
        else:
            raise RuntimeErrorUray(
                "diffusion_p_sample: t должен быть целым индексом или "
                "списком индексов по batch"
            )

        coefficients = []
        for timestep in timestep_values:
            if (
                not isinstance(timestep, int)
                or isinstance(timestep, bool)
                or timestep < 0
                or timestep >= len(checked)
            ):
                raise RuntimeErrorUray(
                    "diffusion_p_sample: timestep вне диапазона schedule"
                )
            beta, alpha_bar = checked[timestep]
            alpha = 1.0 - beta
            alpha_bar_previous = (
                checked[timestep - 1][1] if timestep > 0 else 1.0
            )
            denominator = math.sqrt(max(0.0, 1.0 - alpha_bar))
            if alpha <= 0.0 or denominator <= 0.0:
                raise RuntimeErrorUray(
                    "diffusion_p_sample: schedule даёт нулевой знаменатель"
                )
            mean_x_scale = 1.0 / math.sqrt(alpha)
            mean_noise_scale = (
                -beta / (math.sqrt(alpha) * denominator)
            )
            variance = (
                beta * (1.0 - alpha_bar_previous) / (1.0 - alpha_bar)
            )
            coefficients.append((
                mean_x_scale,
                mean_noise_scale,
                math.sqrt(max(0.0, variance)),
            ))

        noisy_data = (
            self.data.to_nested()
            if isinstance(self.data, NativeTensorBuffer) else self.data
        )
        predicted_data = (
            predicted_noise.data.to_nested()
            if isinstance(predicted_noise.data, NativeTensorBuffer)
            else predicted_noise.data
        )
        noise_data = (
            noise.data.to_nested()
            if isinstance(noise.data, NativeTensorBuffer) else noise.data
        )

        def reverse_step(x_t, epsilon, z, scales):
            x_scale, epsilon_scale, variance_scale = scales
            return _zip_map(
                _zip_map(
                    _map(x_t, lambda value: value * x_scale),
                    _map(epsilon, lambda value: value * epsilon_scale),
                    lambda left, right: left + right,
                ),
                _map(z, lambda value: value * variance_scale),
                lambda mean, random_component: mean + random_component,
            )

        if batched:
            result = [
                reverse_step(
                    noisy_data[index],
                    predicted_data[index],
                    noise_data[index],
                    coefficients[index],
                )
                for index in range(batch_size)
            ]
        else:
            result = reverse_step(
                noisy_data,
                predicted_data,
                noise_data,
                coefficients[0],
            )

        def backward(grad):
            if isinstance(grad, NativeTensorBuffer):
                grad = grad.to_nested()

            def scaled_batch_grad(scale_index):
                if batched:
                    return [
                        _map(
                            grad[index],
                            lambda value: value * coefficients[index][scale_index],
                        )
                        for index in range(batch_size)
                    ]
                return _map(
                    grad,
                    lambda value: value * coefficients[0][scale_index],
                )

            return (
                scaled_batch_grad(0),
                scaled_batch_grad(1),
                scaled_batch_grad(2),
            )

        return self._result_owned(
            result, (self, predicted_noise, noise), backward
        )

    def rbf_features(self, centers, gamma=1.0):
        """Gaussian radial-basis features for a vector or a batch of vectors."""
        centers = as_grad_tensor(centers)
        input_shape = self.shape()
        center_shape = centers.shape()
        if (
            len(input_shape) not in (1, 2)
            or len(center_shape) != 2
            or not input_shape[-1]
            or not center_shape[0]
            or center_shape[1] != input_shape[-1]
            or (len(input_shape) == 2 and not input_shape[0])
        ):
            raise RuntimeErrorUray(
                "rbf_features: x должен иметь форму [D] или [N,D], "
                "centers — [K,D] с непустыми измерениями"
            )
        if (
            not isinstance(gamma, (int, float))
            or isinstance(gamma, bool)
            or not math.isfinite(gamma)
            or gamma <= 0.0
        ):
            raise RuntimeErrorUray(
                "rbf_features: gamma должен быть конечным числом больше нуля"
            )

        input_data = (
            self.data.to_nested()
            if isinstance(self.data, NativeTensorBuffer) else self.data
        )
        center_data = (
            centers.data.to_nested()
            if isinstance(centers.data, NativeTensorBuffer) else centers.data
        )
        batched = len(input_shape) == 2
        input_rows = input_data if batched else [input_data]
        feature_rows = []
        for input_row in input_rows:
            feature_row = []
            for center in center_data:
                squared_distance = 0.0
                for input_value, center_value in zip(input_row, center):
                    input_value = float(input_value)
                    center_value = float(center_value)
                    if not math.isfinite(input_value) or not math.isfinite(center_value):
                        raise RuntimeErrorUray(
                            "rbf_features: x и centers должны содержать "
                            "только конечные числа"
                        )
                    difference = input_value - center_value
                    squared_distance += difference * difference
                feature_row.append(
                    math.exp(-float(gamma) * squared_distance)
                )
            feature_rows.append(feature_row)
        result = feature_rows if batched else feature_rows[0]

        def backward(grad):
            if isinstance(grad, NativeTensorBuffer):
                grad = grad.to_nested()
            grad_rows = grad if batched else [grad]
            grad_input_rows = [
                [0.0] * input_shape[-1] for _ in input_rows
            ]
            grad_centers = [
                [0.0] * center_shape[1] for _ in range(center_shape[0])
            ]
            for batch_index, input_row in enumerate(input_rows):
                for center_index, center in enumerate(center_data):
                    scale = (
                        float(grad_rows[batch_index][center_index])
                        * feature_rows[batch_index][center_index]
                        * -2.0
                        * float(gamma)
                    )
                    for dimension, (input_value, center_value) in enumerate(
                        zip(input_row, center)
                    ):
                        difference = float(input_value) - float(center_value)
                        contribution = scale * difference
                        grad_input_rows[batch_index][dimension] += contribution
                        grad_centers[center_index][dimension] -= contribution
            grad_input = (
                grad_input_rows if batched else grad_input_rows[0]
            )
            return grad_input, grad_centers

        return self._result_owned(result, (self, centers), backward)

    def matmul(self, other):
        other = as_grad_tensor(other)
        left_shape, right_shape = self.shape(), other.shape()
        native = get_native()
        if (
            native is not None
            and len(left_shape) in (1, 2)
            and len(right_shape) in (1, 2)
            and not (len(left_shape) == len(right_shape) == 1)
        ):
            if left_shape[-1] != right_shape[0]:
                raise RuntimeErrorUray(
                    f"Несовместимые размерности для matmul: "
                    f"{left_shape} и {right_shape}"
                )
            left_vector = len(left_shape) == 1
            right_vector = len(right_shape) == 1
            if left_vector:
                output_shape = [right_shape[1]]
            elif right_vector:
                output_shape = [left_shape[0]]
            else:
                output_shape = [left_shape[0], right_shape[1]]

            def as_native_buffer(value, shape):
                if isinstance(value, NativeTensorBuffer):
                    return value
                return NativeTensorBuffer.from_nested(value, shape)

            left_buffer = as_native_buffer(self._data, left_shape)
            right_buffer = as_native_buffer(other._data, right_shape)
            result = native.matmul(
                left_buffer,
                right_buffer,
                validated=True,
                as_buffer=True,
                output_shape=output_shape,
            )

            def backward(grad):
                grad_buffer = as_native_buffer(grad, output_shape)
                if left_vector:
                    grad_left = native.matmul(
                        right_buffer,
                        grad_buffer,
                        validated=True,
                        as_buffer=True,
                        output_shape=left_shape,
                    )
                    grad_right = native.matmul(
                        left_buffer.reshape([left_shape[0], 1]),
                        grad_buffer.reshape([1, right_shape[1]]),
                        validated=True,
                        as_buffer=True,
                        output_shape=right_shape,
                    )
                elif right_vector:
                    grad_left = native.matmul(
                        grad_buffer.reshape([left_shape[0], 1]),
                        right_buffer.reshape([1, right_shape[0]]),
                        validated=True,
                        as_buffer=True,
                        output_shape=left_shape,
                    )
                    grad_right = native.matmul(
                        left_buffer,
                        grad_buffer,
                        validated=True,
                        transposed_left=True,
                        as_buffer=True,
                        output_shape=right_shape,
                    )
                else:
                    grad_left = native.matmul(
                        grad_buffer,
                        right_buffer,
                        validated=True,
                        transposed_right=True,
                        as_buffer=True,
                        output_shape=left_shape,
                    )
                    grad_right = native.matmul(
                        left_buffer,
                        grad_buffer,
                        validated=True,
                        transposed_left=True,
                        as_buffer=True,
                        output_shape=right_shape,
                    )
                return grad_left, grad_right

            return self._result_owned(result, (self, other), backward)

        result = _matmul(self.data, other.data)

        def backward(grad):
            if len(left_shape) == 1 and len(right_shape) == 1:
                return (
                    [grad * value for value in other.data],
                    [grad * value for value in self.data],
                )
            if len(left_shape) == 2 and len(right_shape) == 1:
                return (
                    _outer(grad, other.data),
                    _matmul(_transpose(self.data), grad),
                )
            if len(left_shape) == 1 and len(right_shape) == 2:
                return (
                    _matmul(other.data, grad),
                    _outer(self.data, grad),
                )
            return (
                _matmul(grad, _transpose(other.data)),
                _matmul(_transpose(self.data), grad),
            )

        return self._result_owned(result, (self, other), backward)

    def embedding(self, indices):
        """Look up rows of a trainable [vocabulary, features] table."""
        table_shape = self.shape()
        if (
            len(table_shape) != 2
            or table_shape[0] <= 0
            or table_shape[1] <= 0
        ):
            raise RuntimeErrorUray(
                "embedding ожидает таблицу формы [vocabulary, features]"
            )
        index_data = (
            indices._data if isinstance(indices, Tensor) else indices
        )
        index_shape = _shape(index_data)
        if any(dimension <= 0 for dimension in index_shape):
            raise RuntimeErrorUray("embedding не принимает пустые индексы")
        if get_backend() == "gpu" and get_numpy() is not None:
            np = get_numpy()
            index_array = np.asarray(index_data, dtype=float)
            valid = (
                np.isfinite(index_array)
                & (index_array == np.floor(index_array))
                & (index_array >= 0)
                & (index_array < table_shape[0])
            )
            if not bool(np.all(valid)):
                raise RuntimeErrorUray(
                    f"embedding индекс должен быть целым в диапазоне "
                    f"[0, {table_shape[0]})"
                )
            index_array = index_array.astype(np.int64, copy=False)
            result = _array_to_data(
                np.asarray(self._data, dtype=float)[index_array]
            )

            def gpu_backward(gradient):
                table_gradient = np.zeros(table_shape, dtype=float)
                np.add.at(
                    table_gradient,
                    index_array.reshape(-1),
                    np.asarray(gradient, dtype=float).reshape(
                        (-1, table_shape[1])
                    ),
                )
                return (_array_to_data(table_gradient),)

            return self._result_owned(
                result, (self,), gpu_backward
            )
        index_values = _flatten(index_data)
        vocabulary_size, embedding_dim = table_shape
        checked_indices = []
        for value in index_values:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise RuntimeErrorUray("embedding индексы должны быть целыми")
            number = float(value)
            if (
                not math.isfinite(number)
                or not number.is_integer()
                or number < 0
                or number >= vocabulary_size
            ):
                raise RuntimeErrorUray(
                    f"embedding индекс должен быть целым в диапазоне "
                    f"[0, {vocabulary_size})"
                )
            checked_indices.append(int(number))
        if not checked_indices:
            raise RuntimeErrorUray("embedding не принимает пустые индексы")

        output_shape = index_shape + [embedding_dim]
        native = get_native()
        if native is not None:
            result = native.embedding_lookup(
                self._data, index_data, as_buffer=True
            )
        else:
            table_values = _flatten(self._data)
            output_values = []
            for token in checked_indices:
                offset = token * embedding_dim
                output_values.extend(
                    table_values[offset:offset + embedding_dim]
                )
            result = _from_flat(output_values, output_shape)

        def backward(gradient):
            if native is not None:
                weight_gradient = native.embedding_backward(
                    index_data,
                    gradient,
                    vocabulary_size,
                    embedding_dim,
                    as_buffer=True,
                )
            else:
                flat_gradient = _flatten(gradient)
                if len(flat_gradient) != len(checked_indices) * embedding_dim:
                    raise RuntimeErrorUray(
                        "embedding backward: несовместимая форма градиента"
                    )
                values = [0.0] * (vocabulary_size * embedding_dim)
                for row, token in enumerate(checked_indices):
                    source_offset = row * embedding_dim
                    target_offset = token * embedding_dim
                    for feature in range(embedding_dim):
                        values[target_offset + feature] += float(
                            flat_gradient[source_offset + feature]
                        )
                weight_gradient = _from_flat(
                    values, [vocabulary_size, embedding_dim]
                )
            return (weight_gradient,)

        return self._result_owned(result, (self,), backward)

    def linear(self, weight, bias, fused_relu=False):
        """Apply a dense affine layer as one autograd operation."""
        if not isinstance(fused_relu, bool):
            raise RuntimeErrorUray("linear fused_relu должен быть bool")
        weight = as_grad_tensor(weight)
        bias = as_grad_tensor(bias)
        input_shape = self.shape()
        weight_shape = weight.shape()
        bias_shape = bias.shape()
        if (
            not input_shape
            or len(weight_shape) != 2
            or bias_shape != [weight_shape[0]]
            or input_shape[-1] != weight_shape[1]
            or any(dimension <= 0 for dimension in input_shape)
            or any(dimension <= 0 for dimension in weight_shape)
        ):
            raise RuntimeErrorUray(
                "linear ожидает input [..., in], weight [out, in] "
                "и bias [out] с совместимыми ненулевыми размерами"
            )

        input_features = weight_shape[1]
        output_features = weight_shape[0]
        native = get_native()
        rows = math.prod(input_shape[:-1]) if len(input_shape) > 1 else 1
        if native is not None and isinstance(
            self._data, NativeTensorBuffer
        ):
            input_matrix = self._data.reshape([rows, input_features])
        elif get_backend() == "gpu":
            input_matrix = get_numpy().asarray(
                self._data, dtype=float
            ).reshape((rows, input_features))
        else:
            input_values = _flatten(self.data)
            rows = len(input_values) // input_features
            input_matrix = [
                input_values[start:start + input_features]
                for start in range(0, len(input_values), input_features)
            ]
        if rows <= 0:
            raise RuntimeErrorUray("linear не принимает пустой batch")

        output_shape = input_shape[:-1] + [output_features]
        if fused_relu and native is None and get_backend() != "gpu":
            return self.linear(weight, bias).relu()
        gpu_kernels = None
        if native is not None:
            output_matrix = native.matmul_bias(
                input_matrix,
                weight._data,
                bias._data,
                validated=True,
                as_buffer=True,
                output_shape=output_shape,
                transpose_right=True,
            )
            if fused_relu:
                output_matrix = native.relu_inplace(output_matrix)
            output_data = output_matrix
        elif get_backend() == "gpu":
            numpy = get_numpy()
            weight_transposed = _transpose(weight._data)
            affine = _matmul(input_matrix, weight_transposed)
            if fused_relu:
                gpu_kernels = _gpu_linear_kernels(numpy)
                forward_kernel, backward_kernel = gpu_kernels
                output_matrix = forward_kernel(
                    affine,
                    numpy.asarray(bias._data, dtype=float),
                    numpy.int64(output_features),
                )
            else:
                output_matrix = _broadcast_binary(
                    affine,
                    bias._data,
                    lambda value, offset: value + offset,
                )
            output_data = _array_to_data(
                numpy.asarray(output_matrix, dtype=float).reshape(output_shape)
            )
        else:
            weight_transposed = _transpose(weight.data)
            output_matrix = _broadcast_binary(
                _matmul(input_matrix, weight_transposed),
                bias.data,
                lambda value, offset: value + offset,
            )
            output_data = _from_flat(_flatten(output_matrix), output_shape)

        def backward(gradient):
            if native is not None:
                gradient_matrix = (
                    gradient.reshape([rows, output_features])
                    if isinstance(gradient, NativeTensorBuffer)
                    else NativeTensorBuffer(
                        _flatten(gradient), [rows, output_features]
                    )
                )
                if fused_relu:
                    gradient_matrix = native.relu_backward(
                        {
                            "shape": [rows, output_features],
                            "input": output_matrix.values,
                        },
                        gradient_matrix,
                        as_buffer=True,
                    )
                input_gradient = native.matmul(
                    gradient_matrix,
                    weight._data,
                    as_buffer=True,
                    output_shape=input_shape,
                )
                weight_gradient = native.matmul(
                    gradient_matrix,
                    input_matrix,
                    transposed_left=True,
                    as_buffer=True,
                    output_shape=weight_shape,
                )
                bias_gradient = native.reduce_sum_rows(
                    gradient_matrix, as_buffer=True
                )
            elif get_backend() == "gpu":
                numpy = get_numpy()
                gradient_matrix = numpy.asarray(
                    gradient, dtype=float
                ).reshape((rows, output_features))
                if gpu_kernels is not None:
                    gradient_matrix = gpu_kernels[1](
                        gradient_matrix,
                        output_matrix,
                    )
                weight_array = numpy.asarray(weight._data, dtype=float)
                input_gradient = numpy.matmul(
                    gradient_matrix, weight_array
                ).reshape(input_shape)
                weight_gradient = numpy.matmul(
                    numpy.transpose(gradient_matrix), input_matrix
                )
                bias_gradient = numpy.sum(gradient_matrix, axis=0)
                return (
                    _array_to_data(input_gradient),
                    _array_to_data(weight_gradient),
                    _array_to_data(bias_gradient),
                )
            else:
                gradient_values = _flatten(gradient)
                gradient_matrix = [
                    gradient_values[start:start + output_features]
                    for start in range(0, len(gradient_values), output_features)
                ]
                input_gradient = _matmul(
                    gradient_matrix, weight.data
                )
                weight_gradient = _matmul(
                    _transpose(gradient_matrix), input_matrix
                )
                bias_gradient = [
                    sum(row[index] for row in gradient_matrix)
                    for index in range(output_features)
                ]
            return (
                input_gradient
                if native is not None
                else _from_flat(_flatten(input_gradient), input_shape),
                weight_gradient,
                bias_gradient,
            )

        return self._result_owned(output_data, (self, weight, bias), backward)

    def transpose(self):
        data = _transpose(self.data)
        return self._result(data, (self,), lambda grad: (_transpose(grad),))

    def permute(self, axes):
        shape = self.shape()
        if (
            not isinstance(axes, list)
            or len(axes) != len(shape)
            or any(
                not isinstance(axis, int) or isinstance(axis, bool)
                for axis in axes
            )
            or sorted(axes) != list(range(len(shape)))
        ):
            raise RuntimeErrorUray(
                "permute axes должен быть перестановкой осей tensor"
            )
        output_shape = [shape[axis] for axis in axes]
        source = _flatten(self.data)
        source_strides = [1] * len(shape)
        for index in range(len(shape) - 2, -1, -1):
            source_strides[index] = (
                source_strides[index + 1] * shape[index + 1]
            )
        output_size = math.prod(output_shape)
        output = [0.0] * output_size
        for output_index in range(output_size):
            remainder = output_index
            output_coordinates = [0] * len(output_shape)
            for axis in range(len(output_shape) - 1, -1, -1):
                dimension = output_shape[axis]
                output_coordinates[axis] = remainder % dimension
                remainder //= dimension
            source_index = 0
            for output_axis, source_axis in enumerate(axes):
                source_index += (
                    output_coordinates[output_axis]
                    * source_strides[source_axis]
                )
            output[output_index] = source[source_index]

        def backward(gradient):
            gradient_flat = _flatten(gradient)
            restored = [0.0] * len(source)
            for output_index in range(output_size):
                remainder = output_index
                output_coordinates = [0] * len(output_shape)
                for axis in range(len(output_shape) - 1, -1, -1):
                    dimension = output_shape[axis]
                    output_coordinates[axis] = remainder % dimension
                    remainder //= dimension
                source_index = 0
                for output_axis, source_axis in enumerate(axes):
                    source_index += (
                        output_coordinates[output_axis]
                        * source_strides[source_axis]
                    )
                restored[source_index] = gradient_flat[output_index]
            return (_from_flat(restored, shape),)

        return self._result_owned(
            _from_flat(output, output_shape), (self,), backward
        )

    def reshape(self, shape):
        if not isinstance(shape, list) or any(
            not isinstance(dim, int) or isinstance(dim, bool) or dim < -1
            for dim in shape
        ) or shape.count(-1) > 1:
            raise RuntimeErrorUray(
                "reshape ожидает размеры >= 0 и не более одного -1"
            )
        values = None
        np = get_numpy()
        old_shape = self.shape()
        size = math.prod(old_shape)
        if -1 in shape:
            known = math.prod(dim for dim in shape if dim != -1)
            if known == 0 or size % known:
                raise RuntimeErrorUray("reshape: невозможно вывести размер -1")
            shape = [size // known if dim == -1 else dim for dim in shape]
        if size != math.prod(shape):
            raise RuntimeErrorUray(
                f"reshape: {size} элементов нельзя разместить в форме {shape}"
            )
        if np is not None:
            data = _array_to_data(
                np.asarray(self.data, dtype=float).reshape(shape)
            )
            backward = lambda grad: (
                _array_to_data(np.asarray(grad).reshape(old_shape)),
            )
        elif get_native() is not None and isinstance(
            self._data, NativeTensorBuffer
        ):
            data = self._data.reshape(shape)

            def backward(grad):
                if isinstance(grad, NativeTensorBuffer):
                    return (grad.reshape(old_shape),)
                return (_from_flat(_flatten(grad), old_shape),)
        elif (
            len(old_shape) == 2
            and len(shape) == 4
            and old_shape[0] == shape[0]
            and old_shape[1] == math.prod(shape[1:])
        ):
            data = _rows_to_image_batch(self.data, shape)
            backward = lambda grad: (_flatten_image_batch(grad),)
        elif (
            len(old_shape) == 4
            and len(shape) == 2
            and old_shape[0] == shape[0]
            and math.prod(old_shape[1:]) == shape[1]
        ):
            data = _flatten_image_batch(self.data)
            backward = lambda grad: (_rows_to_image_batch(grad, old_shape),)
        else:
            values = _flatten(self.data)
            data = _from_flat(values, shape)
            backward = lambda grad: (_from_flat(_flatten(grad), old_shape),)
        return self._result_owned(
            data,
            (self,),
            backward,
        )

    def flatten(self, preserve_batch=True):
        if preserve_batch and len(self.shape()) >= 2:
            return self.reshape([self.shape()[0], -1])
        return self.reshape([math.prod(self.shape())])

    def select(self, index, axis=0):
        """Select one index along an axis and scatter its gradient on backward."""
        shape = self.shape()
        if (
            not isinstance(axis, int)
            or isinstance(axis, bool)
            or axis < 0
            or axis >= len(shape)
            or not isinstance(index, int)
            or isinstance(index, bool)
            or index < 0
            or index >= shape[axis]
        ):
            raise RuntimeErrorUray("select: индекс или ось вне диапазона")
        output_shape = shape[:axis] + shape[axis + 1:]
        outer_count = math.prod(shape[:axis]) if axis else 1
        inner_count = math.prod(shape[axis + 1:]) if axis + 1 < len(shape) else 1
        native = get_native()
        if get_backend() == "gpu":
            output_data = _array_to_data(
                get_numpy().take(self._data, index, axis=axis)
            )
        else:
            flat = _flatten(self._data)
            selected = []
            for outer in range(outer_count):
                start = (outer * shape[axis] + index) * inner_count
                selected.extend(flat[start:start + inner_count])
            if native is not None and isinstance(
                self._data, NativeTensorBuffer
            ):
                output_data = NativeTensorBuffer(selected, output_shape)
            else:
                output_data = _from_flat(selected, output_shape)

        def backward(gradient):
            if get_backend() == "gpu":
                np = get_numpy()
                full_gradient = np.zeros(shape, dtype=float)
                target = [slice(None)] * len(shape)
                target[axis] = index
                full_gradient[tuple(target)] = np.asarray(
                    gradient, dtype=float
                )
                return (_array_to_data(full_gradient),)
            gradient_flat = _flatten(gradient)
            full_gradient = [0.0] * math.prod(shape)
            for outer in range(outer_count):
                source_start = outer * inner_count
                target_start = (outer * shape[axis] + index) * inner_count
                full_gradient[target_start:target_start + inner_count] = (
                    gradient_flat[source_start:source_start + inner_count]
                )
            if native is not None and isinstance(
                self._data, NativeTensorBuffer
            ):
                return (NativeTensorBuffer(full_gradient, shape),)
            return (_from_flat(full_gradient, shape),)

        return self._result_owned(output_data, (self,), backward)

    @staticmethod
    def _checked_indices(indices, axis_size, operation):
        if not isinstance(indices, (list, tuple)):
            raise RuntimeErrorUray(f"{operation}: индексы должны быть списком")
        if not indices:
            raise RuntimeErrorUray(
                f"{operation}: список индексов не может быть пустым"
            )
        checked = []
        for index in indices:
            if (
                not isinstance(index, int)
                or isinstance(index, bool)
                or index < 0
                or index >= axis_size
            ):
                raise RuntimeErrorUray(f"{operation}: индекс вне диапазона")
            checked.append(index)
        return checked

    def index_select(self, indices, axis=0):
        """Gather arbitrary positions along an axis; backward sums duplicates."""
        shape = self.shape()
        if (
            not isinstance(axis, int)
            or isinstance(axis, bool)
            or axis < 0
            or axis >= len(shape)
        ):
            raise RuntimeErrorUray("index_select: ось вне диапазона")
        checked = self._checked_indices(indices, shape[axis], "index_select")
        output_shape = list(shape)
        output_shape[axis] = len(checked)
        native = get_native()
        if get_backend() == "gpu":
            output_data = _array_to_data(
                get_numpy().take(self._data, checked, axis=axis)
            )
        elif native is not None and isinstance(self._data, NativeTensorBuffer):
            output_data = native.index_select(
                self._data, checked, axis=axis, as_buffer=True
            )
        else:
            outer_count = math.prod(shape[:axis]) if axis else 1
            inner_count = math.prod(shape[axis + 1:]) if axis + 1 < len(shape) else 1
            flat = _flatten(self._data)
            selected = []
            for outer in range(outer_count):
                for index in checked:
                    start = (outer * shape[axis] + index) * inner_count
                    selected.extend(flat[start:start + inner_count])
            output_data = _from_flat(selected, output_shape)

        def backward(gradient):
            if get_backend() == "gpu":
                np = get_numpy()
                gradient_array = np.asarray(gradient, dtype=float)
                full_gradient = np.zeros(shape, dtype=float)
                for index_position, index in enumerate(checked):
                    target = [slice(None)] * len(shape)
                    source = [slice(None)] * len(output_shape)
                    target[axis] = index
                    source[axis] = index_position
                    full_gradient[tuple(target)] += gradient_array[
                        tuple(source)
                    ]
                return (_array_to_data(full_gradient),)
            if native is not None and isinstance(
                self._data, NativeTensorBuffer
            ):
                zeros = NativeTensorBuffer(
                    [0.0] * math.prod(shape), shape
                )
                return (
                    native.index_add(
                        zeros, checked, gradient, axis=axis, as_buffer=True
                    ),
                )
            outer_count = math.prod(shape[:axis]) if axis else 1
            inner_count = math.prod(shape[axis + 1:]) if axis + 1 < len(shape) else 1
            gradient_flat = _flatten(gradient)
            full_gradient = [0.0] * math.prod(shape)
            for outer in range(outer_count):
                for index_position, index in enumerate(checked):
                    source = (outer * len(checked) + index_position) * inner_count
                    target = (outer * shape[axis] + index) * inner_count
                    for inner in range(inner_count):
                        full_gradient[target + inner] += gradient_flat[source + inner]
            if native is not None and isinstance(
                self._data, NativeTensorBuffer
            ):
                return (NativeTensorBuffer(full_gradient, shape),)
            return (_from_flat(full_gradient, shape),)

        return self._result_owned(output_data, (self,), backward)

    def index_add(self, indices, updates, axis=0):
        """Return a tensor with updates scatter-added along one axis."""
        shape = self.shape()
        if (
            not isinstance(axis, int)
            or isinstance(axis, bool)
            or axis < 0
            or axis >= len(shape)
        ):
            raise RuntimeErrorUray("index_add: ось вне диапазона")
        checked = self._checked_indices(indices, shape[axis], "index_add")
        updates = as_grad_tensor(updates)
        expected = list(shape)
        expected[axis] = len(checked)
        if updates.shape() != expected:
            raise RuntimeErrorUray(
                f"index_add: updates должны иметь форму {expected}"
            )
        native = get_native()
        if (
            native is not None
            and isinstance(self._data, NativeTensorBuffer)
            and isinstance(updates._data, NativeTensorBuffer)
        ):
            output_data = native.index_add(
                self._data, checked, updates._data,
                axis=axis, as_buffer=True,
            )
        else:
            outer_count = math.prod(shape[:axis]) if axis else 1
            inner_count = math.prod(shape[axis + 1:]) if axis + 1 < len(shape) else 1
            base_flat = _flatten(self._data)
            update_flat = _flatten(updates.data)
            output_flat = list(base_flat)
            for outer in range(outer_count):
                for index_position, index in enumerate(checked):
                    target = (outer * shape[axis] + index) * inner_count
                    source = (outer * len(checked) + index_position) * inner_count
                    for inner in range(inner_count):
                        output_flat[target + inner] += update_flat[source + inner]
            output_data = _from_flat(output_flat, shape)

        def backward(gradient):
            if native is not None and isinstance(
                gradient, NativeTensorBuffer
            ):
                update_gradient = native.index_select(
                    gradient, checked, axis=axis, as_buffer=True
                )
            else:
                update_gradient = as_grad_tensor(gradient).index_select(
                    checked, axis=axis
                ).data
            return gradient, update_gradient

        return self._result_owned(output_data, (self, updates), backward)

    @staticmethod
    def stack(tensors, axis=0):
        """Stack equal-shaped tensors and split the incoming gradient per input."""
        if not isinstance(tensors, (list, tuple)) or not tensors:
            raise RuntimeErrorUray("stack ожидает непустой список тензоров")
        items = [as_grad_tensor(tensor) for tensor in tensors]
        shape = items[0].shape()
        if any(item.shape() != shape for item in items[1:]):
            raise RuntimeErrorUray("stack: формы всех тензоров должны совпадать")
        rank = len(shape)
        if (
            not isinstance(axis, int)
            or isinstance(axis, bool)
            or axis < 0
            or axis > rank
        ):
            raise RuntimeErrorUray("stack: ось вне диапазона")
        prefix_count = math.prod(shape[:axis]) if axis else 1
        block_count = math.prod(shape[axis:]) if axis < rank else 1
        output_shape = shape[:axis] + [len(items)] + shape[axis:]
        if get_backend() == "gpu":
            np = get_numpy()
            output_data = _array_to_data(np.stack(
                [np.asarray(item._data, dtype=float) for item in items],
                axis=axis,
            ))

            def gpu_backward(gradient):
                values = np.asarray(gradient, dtype=float)
                return tuple(
                    _array_to_data(np.take(values, index, axis=axis))
                    for index in range(len(items))
                )

            return items[0]._result_owned(
                output_data, tuple(items), gpu_backward
            )
        flattened = [_flatten(item._data) for item in items]
        output_values = []
        for prefix in range(prefix_count):
            start = prefix * block_count
            for item_values in flattened:
                output_values.extend(item_values[start:start + block_count])

        native = get_native()
        if native is not None and all(
            isinstance(item._data, NativeTensorBuffer) for item in items
        ):
            output_data = NativeTensorBuffer(output_values, output_shape)
        else:
            output_data = _from_flat(output_values, output_shape)

        def backward(gradient):
            gradient_values = _flatten(gradient)
            item_gradients = [[] for _ in items]
            for prefix in range(prefix_count):
                start = prefix * len(items) * block_count
                for item_index in range(len(items)):
                    item_start = start + item_index * block_count
                    item_gradients[item_index].extend(
                        gradient_values[item_start:item_start + block_count]
                    )
            result = []
            for item, values in zip(items, item_gradients):
                if native is not None and isinstance(
                    item._data, NativeTensorBuffer
                ):
                    result.append(NativeTensorBuffer(values, shape))
                else:
                    result.append(_from_flat(values, shape))
            return tuple(result)

        return items[0]._result_owned(output_data, tuple(items), backward)

    def sum_all(self):
        native = get_native()
        data = (
            native.sum_all(self._data)
            if native is not None else _sum_data(self.data)
        )

        def backward(grad):
            np = get_numpy()
            if np is not None:
                return (
                    _array_to_data(
                        np.full_like(np.asarray(self.data, dtype=float), grad)
                    ),
                )
            native = get_native()
            if native is not None:
                return (native.full_like(self._data, grad),)
            return (_map(self.data, lambda _: grad),)

        return self._result(
            data,
            (self,),
            backward,
        )

    def mean(self):
        size = math.prod(self.shape())
        if size == 0:
            raise RuntimeErrorUray("mean от пустого тензора")
        return self.sum_all().scalar_mul(1.0 / size)

    def affine_coupling(self, shift, log_scale, mask, inverse=False):
        shift = as_grad_tensor(shift)
        log_scale = as_grad_tensor(log_scale)
        shape = self.shape()
        if not shape or shape[-1] == 0:
            raise RuntimeErrorUray("affine_coupling требует tensor [...,D]")
        width = shape[-1]
        shared_shift = shift.shape() == [width]
        shared_scale = log_scale.shape() == [width]
        if not shared_shift and shift.shape() != shape:
            raise RuntimeErrorUray(
                "affine_coupling shift должен иметь форму [D] или [...,D]"
            )
        if not shared_scale and log_scale.shape() != shape:
            raise RuntimeErrorUray(
                "affine_coupling log_scale должен иметь форму [D] или [...,D]"
            )
        values_data = _flatten(self.data)
        shift_source = _flatten(shift.data)
        scale_source = _flatten(log_scale.data)
        row_count = len(values_data) // width
        shift_data = (
            shift_source * row_count if shared_shift else shift_source
        )
        scale_data = (
            scale_source * row_count if shared_scale else scale_source
        )
        if not isinstance(mask, (list, tuple)) or len(mask) != width:
            raise RuntimeErrorUray("affine_coupling mask должен иметь форму [D]")
        clean_mask = []
        for bit in mask:
            if isinstance(bit, bool):
                clean_mask.append(1 if bit else 0)
            elif isinstance(bit, (int, float)) and bit in (0, 1):
                clean_mask.append(int(bit))
            else:
                raise RuntimeErrorUray("affine_coupling mask должен содержать 0/1")
        if 0 not in clean_mask or 1 not in clean_mask:
            raise RuntimeErrorUray("affine_coupling mask должен делить координаты")
        if any(not math.isfinite(value) for value in (
            values_data + shift_data + scale_data
        )):
            raise RuntimeErrorUray("affine_coupling получил не конечные значения")
        if any(abs(value) > 700.0 for value in scale_data):
            raise RuntimeErrorUray("affine_coupling |log_scale| больше 700")
        transformed = []
        scales = []
        determinant = 0.0
        for index, value in enumerate(values_data):
            feature = index % width
            scale = math.exp(
                -scale_data[index] if inverse else scale_data[index]
            )
            scales.append(scale)
            if clean_mask[feature]:
                transformed.append(value)
                continue
            if inverse:
                output = (value - shift_data[index]) * scale
                determinant -= scale_data[index]
            else:
                output = value * scale + shift_data[index]
                determinant += scale_data[index]
            if not math.isfinite(output):
                raise RuntimeErrorUray("affine_coupling output переполнен")
            transformed.append(output)

        def output_backward(gradient):
            gradient_flat = _flatten(gradient)
            input_gradient = [0.0] * len(values_data)
            shift_gradient_flat = [0.0] * len(values_data)
            scale_gradient_flat = [0.0] * len(values_data)
            for index, grad in enumerate(gradient_flat):
                if clean_mask[index % width]:
                    input_gradient[index] = grad
                elif inverse:
                    input_gradient[index] = grad * scales[index]
                    shift_gradient_flat[index] = -grad * scales[index]
                    scale_gradient_flat[index] = -grad * transformed[index]
                else:
                    input_gradient[index] = grad * scales[index]
                    shift_gradient_flat[index] = grad
                    scale_gradient_flat[index] = (
                        grad * values_data[index] * scales[index]
                    )
            if shared_shift:
                shift_gradient = [0.0] * width
                for row in range(row_count):
                    for feature in range(width):
                        shift_gradient[feature] += shift_gradient_flat[
                            row * width + feature
                        ]
            else:
                shift_gradient = _from_flat(shift_gradient_flat, shape)
            if shared_scale:
                scale_gradient = [0.0] * width
                for row in range(row_count):
                    for feature in range(width):
                        scale_gradient[feature] += scale_gradient_flat[
                            row * width + feature
                        ]
            else:
                scale_gradient = _from_flat(scale_gradient_flat, shape)
            return (
                _from_flat(input_gradient, shape),
                shift_gradient,
                scale_gradient,
            )

        def determinant_backward(gradient):
            scale_gradient_flat = [
                (0.0 if clean_mask[index % width] else
                 (-gradient if inverse else gradient))
                for index in range(len(values_data))
            ]
            if shared_scale:
                scale_gradient = [0.0] * width
                for row in range(row_count):
                    for feature in range(width):
                        scale_gradient[feature] += scale_gradient_flat[
                            row * width + feature
                        ]
            else:
                scale_gradient = _from_flat(scale_gradient_flat, shape)
            return (
                _from_flat([0.0] * len(values_data), shape),
                [0.0] * width if shared_shift else _from_flat(
                    [0.0] * len(values_data), shape
                ),
                scale_gradient,
            )

        output_tensor = self._result_owned(
            _from_flat(transformed, shape),
            (self, shift, log_scale),
            output_backward,
        )
        determinant_tensor = self._result_owned(
            determinant, (self, shift, log_scale), determinant_backward
        )
        return [output_tensor, determinant_tensor]

    def autoregressive_affine(self, shift, log_scale):
        shift = as_grad_tensor(shift)
        log_scale = as_grad_tensor(log_scale)
        shape = self.shape()
        if not shape:
            raise RuntimeErrorUray(
                "autoregressive_affine требует tensor [...,D]"
            )
        width = shape[-1]
        shared_shift = shift.shape() == [width]
        shared_scale = log_scale.shape() == [width]
        if not shared_shift and shift.shape() != shape:
            raise RuntimeErrorUray(
                "autoregressive_affine shift должен иметь форму [D] или [...,D]"
            )
        if not shared_scale and log_scale.shape() != shape:
            raise RuntimeErrorUray(
                "autoregressive_affine log_scale должен иметь форму [D] или [...,D]"
            )
        values_data = _flatten(self.data)
        shift_source = _flatten(shift.data)
        scale_source = _flatten(log_scale.data)
        row_count = len(values_data) // width
        shift_data = shift_source * row_count if shared_shift else shift_source
        scale_data = scale_source * row_count if shared_scale else scale_source
        if any(
            not math.isfinite(value)
            for value in values_data + shift_data + scale_data
        ):
            raise RuntimeErrorUray(
                "autoregressive_affine получил не конечные значения"
            )
        if any(abs(value) > 700.0 for value in scale_data):
            raise RuntimeErrorUray(
                "autoregressive_affine |log_scale| больше 700"
            )
        scales = [math.exp(value) for value in scale_data]
        output = [
            values_data[index] * scales[index] + shift_data[index]
            for index in range(len(values_data))
        ]
        if any(not math.isfinite(value) for value in output):
            raise RuntimeErrorUray("autoregressive_affine output переполнен")
        determinant = sum(scale_data)

        def output_backward(gradient):
            gradient_flat = _flatten(gradient)
            input_gradient = [
                gradient_flat[index] * scales[index]
                for index in range(len(values_data))
            ]
            shift_gradient_flat = list(gradient_flat)
            scale_gradient_flat = [
                gradient_flat[index] * values_data[index] * scales[index]
                for index in range(len(values_data))
            ]
            if shared_shift:
                shift_gradient = [0.0] * width
                for row in range(row_count):
                    for channel in range(width):
                        shift_gradient[channel] += shift_gradient_flat[
                            row * width + channel
                        ]
            else:
                shift_gradient = _from_flat(shift_gradient_flat, shape)
            if shared_scale:
                scale_gradient = [0.0] * width
                for row in range(row_count):
                    for channel in range(width):
                        scale_gradient[channel] += scale_gradient_flat[
                            row * width + channel
                        ]
            else:
                scale_gradient = _from_flat(scale_gradient_flat, shape)
            return (
                _from_flat(input_gradient, shape),
                shift_gradient,
                scale_gradient,
            )

        def determinant_backward(gradient):
            scale_gradient_flat = [gradient] * len(values_data)
            if shared_scale:
                scale_gradient = [gradient * row_count] * width
            else:
                scale_gradient = _from_flat(scale_gradient_flat, shape)
            return (
                _from_flat([0.0] * len(values_data), shape),
                [0.0] * width if shared_shift else _from_flat(
                    [0.0] * len(values_data), shape
                ),
                scale_gradient,
            )

        return [
            self._result_owned(
                _from_flat(output, shape),
                (self, shift, log_scale),
                output_backward,
            ),
            self._result_owned(
                determinant, (self, shift, log_scale), determinant_backward
            ),
        ]

    def glow_mix(self, matrix):
        matrix = as_grad_tensor(matrix)
        shape = self.shape()
        if not shape or matrix.shape() != [shape[-1], shape[-1]]:
            raise RuntimeErrorUray(
                "glow_mix ожидает tensor [...,D] и матрицу [D,D]"
            )
        values_data = _flatten(self.data)
        matrix_data = matrix.data
        inverse, log_abs_det = _matrix_inverse_logdet(matrix_data)
        width = shape[-1]
        row_count = len(values_data) // width
        output_flat = [0.0] * len(values_data)
        for row in range(row_count):
            offset = row * width
            for column in range(width):
                output_flat[offset + column] = sum(
                    values_data[offset + index] * matrix_data[index][column]
                    for index in range(width)
                )
        output = _from_flat(output_flat, shape)

        def output_backward(gradient):
            gradient_flat = _flatten(gradient)
            input_gradient = [0.0] * len(values_data)
            matrix_gradient = [[0.0] * width for _ in range(width)]
            for row in range(row_count):
                offset = row * width
                for input_index in range(width):
                    input_gradient[offset + input_index] = sum(
                        gradient_flat[offset + output_index]
                        * matrix_data[input_index][output_index]
                        for output_index in range(width)
                    )
                    for output_index in range(width):
                        matrix_gradient[input_index][output_index] += (
                            values_data[offset + input_index]
                            * gradient_flat[offset + output_index]
                        )
            return _from_flat(input_gradient, shape), matrix_gradient

        def determinant_backward(gradient):
            return (
                _from_flat([0.0] * len(values_data), shape),
                [
                    [
                        gradient * row_count * inverse[column][row]
                        for column in range(width)
                    ]
                    for row in range(width)
                ],
            )

        return [
            self._result_owned(output, (self, matrix), output_backward),
            self._result_owned(
                log_abs_det * row_count,
                (self, matrix),
                determinant_backward,
            ),
        ]

    def glow_squeeze(self):
        shape = self.shape()
        if (
            len(shape) != 3
            or min(shape) <= 0
            or shape[0] % 2
            or shape[1] % 2
        ):
            raise RuntimeErrorUray(
                "glow_squeeze ожидает image [H,W,C] с чётными H и W"
            )
        height, width, channels = shape
        source = self.data
        output = [
            [
                [0.0] * (channels * 4)
                for _ in range(width // 2)
            ]
            for _ in range(height // 2)
        ]
        for row in range(height // 2):
            for column in range(width // 2):
                for delta_row in range(2):
                    for delta_column in range(2):
                        offset = (delta_row * 2 + delta_column) * channels
                        for channel in range(channels):
                            output[row][column][offset + channel] = source[
                                row * 2 + delta_row
                            ][column * 2 + delta_column][channel]

        def backward(gradient):
            restored = [
                [[0.0] * channels for _ in range(width)]
                for _ in range(height)
            ]
            for row in range(height // 2):
                for column in range(width // 2):
                    for delta_row in range(2):
                        for delta_column in range(2):
                            offset = (
                                delta_row * 2 + delta_column
                            ) * channels
                            for channel in range(channels):
                                restored[row * 2 + delta_row][
                                    column * 2 + delta_column
                                ][channel] = gradient[row][column][
                                    offset + channel
                                ]
            return (restored,)

        return self._result_owned(output, (self,), backward)

    def glow_unsqueeze(self):
        shape = self.shape()
        if (
            len(shape) != 3
            or shape[0] == 0
            or shape[1] == 0
            or shape[2] == 0
            or shape[2] % 4
        ):
            raise RuntimeErrorUray(
                "glow_unsqueeze ожидает [H,W,4C] с C > 0"
            )
        height, width, packed_channels = shape
        channels = packed_channels // 4
        source = self.data
        output = [
            [[0.0] * channels for _ in range(width * 2)]
            for _ in range(height * 2)
        ]
        for row in range(height):
            for column in range(width):
                for delta_row in range(2):
                    for delta_column in range(2):
                        offset = (delta_row * 2 + delta_column) * channels
                        for channel in range(channels):
                            output[row * 2 + delta_row][
                                column * 2 + delta_column
                            ][channel] = source[row][column][offset + channel]

        def backward(gradient):
            packed = [
                [[0.0] * packed_channels for _ in range(width)]
                for _ in range(height)
            ]
            for row in range(height):
                for column in range(width):
                    for delta_row in range(2):
                        for delta_column in range(2):
                            offset = (
                                delta_row * 2 + delta_column
                            ) * channels
                            for channel in range(channels):
                                packed[row][column][offset + channel] = gradient[
                                    row * 2 + delta_row
                                ][column * 2 + delta_column][channel]
            return (packed,)

        return self._result_owned(output, (self,), backward)

    def glow_split(self, split_index):
        shape = self.shape()
        if not shape or shape[-1] < 2:
            raise RuntimeErrorUray("glow_split ожидает tensor [...,D], D >= 2")
        if (
            not isinstance(split_index, int)
            or isinstance(split_index, bool)
            or not 0 < split_index < shape[-1]
        ):
            raise RuntimeErrorUray("glow_split split_index должен быть внутри [1,D-1]")
        width = shape[-1]
        right_width = width - split_index
        row_count = math.prod(shape[:-1]) if len(shape) > 1 else 1
        values = _flatten(self.data)
        left_values = []
        right_values = []
        for row in range(row_count):
            offset = row * width
            left_values.extend(values[offset:offset + split_index])
            right_values.extend(values[offset + split_index:offset + width])
        left_shape = list(shape[:-1]) + [split_index]
        right_shape = list(shape[:-1]) + [right_width]

        def left_backward(gradient):
            gradient_flat = _flatten(gradient)
            restored = [0.0] * len(values)
            for row in range(row_count):
                source_offset = row * split_index
                target_offset = row * width
                restored[target_offset:target_offset + split_index] = (
                    gradient_flat[source_offset:source_offset + split_index]
                )
            return (_from_flat(restored, shape),)

        def right_backward(gradient):
            gradient_flat = _flatten(gradient)
            restored = [0.0] * len(values)
            for row in range(row_count):
                source_offset = row * right_width
                target_offset = row * width + split_index
                restored[target_offset:target_offset + right_width] = (
                    gradient_flat[source_offset:source_offset + right_width]
                )
            return (_from_flat(restored, shape),)

        return [
            self._result_owned(
                _from_flat(left_values, left_shape), (self,), left_backward
            ),
            self._result_owned(
                _from_flat(right_values, right_shape), (self,), right_backward
            ),
        ]

    @staticmethod
    def glow_merge(left, right):
        left = as_grad_tensor(left)
        right = as_grad_tensor(right)
        left_shape = left.shape()
        right_shape = right.shape()
        if (
            not left_shape
            or not right_shape
            or left_shape[:-1] != right_shape[:-1]
            or left_shape[-1] == 0
            or right_shape[-1] == 0
        ):
            raise RuntimeErrorUray(
                "glow_merge ожидает [...,A] и [...,B] с одинаковыми leading dims"
            )
        width_left = left_shape[-1]
        width_right = right_shape[-1]
        width = width_left + width_right
        output_shape = list(left_shape[:-1]) + [width]
        row_count = math.prod(left_shape[:-1]) if len(left_shape) > 1 else 1
        left_values = _flatten(left.data)
        right_values = _flatten(right.data)
        output = []
        for row in range(row_count):
            output.extend(
                left_values[row * width_left:(row + 1) * width_left]
            )
            output.extend(
                right_values[row * width_right:(row + 1) * width_right]
            )

        def backward(gradient):
            gradient_flat = _flatten(gradient)
            left_gradient = []
            right_gradient = []
            for row in range(row_count):
                offset = row * width
                left_gradient.extend(
                    gradient_flat[offset:offset + width_left]
                )
                right_gradient.extend(
                    gradient_flat[offset + width_left:offset + width]
                )
            return (
                _from_flat(left_gradient, left_shape),
                _from_flat(right_gradient, right_shape),
            )

        return left._result_owned(
            _from_flat(output, output_shape), (left, right), backward
        )

    def scalar_mul(self, scalar):
        if not isinstance(scalar, (int, float)) or isinstance(scalar, bool):
            raise RuntimeErrorUray("Умножение требует число")
        data = _scale_data(self.data, float(scalar))
        return self._result(
            data, (self,), lambda grad: (_scale_data(grad, float(scalar)),)
        )

    def relu(self):
        np = get_numpy()
        native = get_native()
        if np is not None:
            array = np.asarray(self.data, dtype=float)
            output = _array_to_data(np.maximum(array, 0.0))
        elif native is not None:
            output, context = native.relu_forward(
                self._data, as_buffer=True
            )
        else:
            array = None
            output = _map(self.data, lambda x: max(0.0, x))

        def backward(grad):
            if np is not None:
                return (_array_to_data(np.asarray(grad) * (array > 0.0)),)
            if native is not None:
                return (
                    native.relu_backward(context, grad, as_buffer=True),
                )
            return (
                _zip_map(
                    grad,
                    self.data,
                    lambda g, x: g if x > 0.0 else 0.0,
                ),
            )

        return self._result_owned(output, (self,), backward)

    def sigmoid(self):
        np = get_numpy()
        if np is not None:
            array = np.asarray(self.data, dtype=float)
            clipped = np.clip(array, -700.0, 700.0)
            output = _array_to_data(1.0 / (1.0 + np.exp(-clipped)))
        else:
            output = _map(
                self.data,
                lambda x: 1.0 / (1.0 + math.exp(-x))
                if x >= 0
                else math.exp(x) / (1.0 + math.exp(x)),
            )

        def backward(grad):
            if np is not None:
                grad_array = np.asarray(grad, dtype=float)
                output_array = np.asarray(output, dtype=float)
                return (
                    _array_to_data(
                        grad_array * output_array * (1.0 - output_array)
                    ),
                )
            return (
                _zip_map(
                    _zip_map(grad, output, lambda g, y: g * y),
                    output,
                    lambda gy, y: gy * (1.0 - y),
                ),
            )

        return self._result(
            output,
            (self,),
            backward,
        )

    def tanh(self):
        np = get_numpy()
        if np is not None:
            array = np.asarray(self.data, dtype=float)
            output = _array_to_data(np.tanh(array))
        else:
            output = _map(self.data, math.tanh)

        def backward(grad):
            if np is not None:
                grad_array = np.asarray(grad, dtype=float)
                output_array = np.asarray(output, dtype=float)
                return (
                    _array_to_data(grad_array * (1.0 - output_array * output_array)),
                )
            return (
                _zip_map(
                    grad,
                    output,
                    lambda g, y: g * (1.0 - y * y),
                ),
            )

        return self._result(
            output,
            (self,),
            backward,
        )

    def softmax(self):
        np = get_numpy()
        gpu_kernels = None
        array = None
        if np is not None:
            array = np.asarray(self.data, dtype=float)
            if (
                get_backend() == "gpu"
                and array.ndim > 0
                and 0 < array.shape[-1] <= 256
                and hasattr(np, "ElementwiseKernel")
            ):
                gpu_kernels = _gpu_softmax_kernels(np)
                if not array.flags.c_contiguous:
                    array = np.ascontiguousarray(array)
                forward_kernel, backward_kernel = gpu_kernels
                output = _array_to_data(
                    forward_kernel(
                        array,
                        array,
                        np.int64(array.shape[-1]),
                    )
                )
            else:
                shifted = array - np.max(array, axis=-1, keepdims=True)
                exp_values = np.exp(shifted)
                output = _array_to_data(
                    exp_values / np.sum(exp_values, axis=-1, keepdims=True)
                )
        else:
            output = _softmax_rows(self.data)

        def backward(grad):
            if np is not None:
                grad_array = np.asarray(grad, dtype=float)
                output_array = np.asarray(output, dtype=float)
                if gpu_kernels is not None:
                    if not grad_array.flags.c_contiguous:
                        grad_array = np.ascontiguousarray(grad_array)
                    return (
                        _array_to_data(
                            backward_kernel(
                                grad_array,
                                grad_array,
                                output_array,
                                np.int64(array.shape[-1]),
                            )
                        ),
                    )
                dot = np.sum(grad_array * output_array, axis=-1, keepdims=True)
                return (
                    _array_to_data(output_array * (grad_array - dot)),
                )
            def rows_grad(g_row, y_row):
                if (
                    isinstance(g_row, list)
                    and g_row
                    and isinstance(g_row[0], list)
                ):
                    return [
                        rows_grad(g, y)
                        for g, y in zip(g_row, y_row)
                    ]
                dot = sum(g * y for g, y in zip(g_row, y_row))
                return [y * (g - dot) for g, y in zip(g_row, y_row)]
            return (rows_grad(grad, output),)

        return self._result(output, (self,), backward)

    def mse_loss(self, target):
        target = as_grad_tensor(target)
        left_shape, right_shape = self.shape(), target.shape()
        if left_shape != right_shape:
            raise RuntimeErrorUray(
                f"MSE ожидает одинаковые формы, получено {left_shape} и {right_shape}"
            )
        size = math.prod(left_shape)
        if size == 0:
            raise RuntimeErrorUray("MSE от пустого тензора")
        diffs = _zip_map(self.data, target.data, lambda a, b: a - b)
        loss = _array_to_data(
            _sum_data(_map(diffs, lambda x: x * x)) / size
        )

        def backward(grad):
            scale = 2.0 * grad / size
            return (
                _scale_data(diffs, scale),
                _scale_data(diffs, -scale),
            )

        return self._result(loss, (self, target), backward)

    def cross_entropy(self, target):
        target = as_grad_tensor(target)
        if self.shape() != target.shape() or len(self.shape()) not in (1, 2):
            raise RuntimeErrorUray(
                "cross_entropy ожидает logits и labels одинаковой формы [C] или [N,C]"
            )
        native = get_native()
        gpu = get_backend() == "gpu"
        if gpu:
            numpy = get_numpy()
            logits_rows = numpy.asarray(self._data, dtype=float)
            target_rows = numpy.asarray(target._data, dtype=float)
            single = logits_rows.ndim == 1
            if single:
                logits_rows = logits_rows.reshape((1, -1))
                target_rows = target_rows.reshape((1, -1))
            probabilities = _softmax_rows(logits_rows)
            eps = 1e-12
            loss = -numpy.mean(numpy.sum(
                target_rows * numpy.log(numpy.maximum(probabilities, eps)),
                axis=1,
            ))
            loss = _array_to_data(loss)
        elif native is None:
            probabilities = _softmax_rows(self.data)
            loss = None
        else:
            loss, probabilities = native.softmax_cross_entropy_forward(
                self._data, target._data, as_buffer=True
            )
        single = len(self.shape()) == 1
        if loss is None:
            logits_rows = [self.data] if single else self.data
            target_rows = [target.data] if single else target.data
            probability_rows = [probabilities] if single else probabilities
            eps = 1e-12
            loss = 0.0
            for p_row, y_row in zip(probability_rows, target_rows):
                loss -= sum(
                    float(y) * math.log(max(float(p), eps))
                    for p, y in zip(p_row, y_row)
                )
            loss /= len(logits_rows)

        def backward(grad):
            if gpu:
                gradients = (
                    probabilities - target_rows
                ) * (numpy.asarray(grad, dtype=float) / len(logits_rows))
                return (
                    _array_to_data(
                        gradients[0] if single else gradients
                    ),
                    None,
                )
            if native is not None:
                return (
                    native.softmax_cross_entropy_backward(
                        grad, probabilities, target._data, as_buffer=True
                    ),
                    None,
                )
            result = [
                [(p - y) * grad / len(logits_rows) for p, y in zip(p_row, y_row)]
                for p_row, y_row in zip(probability_rows, target_rows)
            ]
            return (result[0] if single else result, None)

        # Labels are data, not trainable parameters; the second returned
        # gradient is ignored by the graph engine.
        return self._result(loss, (self, target), backward)

    def cross_entropy_indices(self, targets):
        """Softmax cross-entropy for integer class labels."""
        shape = self.shape()
        if len(shape) not in (1, 2) or not shape or any(dim <= 0 for dim in shape):
            raise RuntimeErrorUray(
                "cross_entropy_indices ожидает logits формы [C] или [N,C]"
            )
        rows = 1 if len(shape) == 1 else shape[0]
        classes = shape[-1]
        if isinstance(targets, (list, tuple)):
            raw_targets = list(targets)
        else:
            raw_targets = [targets]
        if len(raw_targets) != rows:
            raise RuntimeErrorUray(
                "cross_entropy_indices: число меток не совпадает с числом строк"
            )
        class_indices = []
        for target in raw_targets:
            if isinstance(target, bool):
                raise RuntimeErrorUray(
                    "cross_entropy_indices ожидает целочисленные индексы классов"
                )
            try:
                index = operator.index(target)
            except TypeError as error:
                raise RuntimeErrorUray(
                    "cross_entropy_indices ожидает целочисленные индексы классов"
                ) from error
            if index < 0 or index >= classes:
                raise RuntimeErrorUray(
                    "cross_entropy_indices: индекс класса вне допустимого диапазона"
                )
            class_indices.append(index)

        native = get_native()
        single = len(shape) == 1
        gpu = get_backend() == "gpu"
        if gpu:
            numpy = get_numpy()
            logits_rows = numpy.asarray(self._data, dtype=float)
            if single:
                logits_rows = logits_rows.reshape((1, classes))
            target_indices = numpy.asarray(class_indices, dtype=int)
            gpu_kernels = (
                _gpu_cross_entropy_kernels(numpy)
                if classes <= 256 and hasattr(numpy, "ElementwiseKernel")
                else None
            )
            if gpu_kernels is not None:
                if not logits_rows.flags.c_contiguous:
                    logits_rows = numpy.ascontiguousarray(logits_rows)
                forward_kernel, backward_kernel = gpu_kernels
                probabilities, loss_contributions = forward_kernel(
                    logits_rows,
                    logits_rows,
                    target_indices,
                    numpy.int64(classes),
                    logits_rows.dtype.type(1e-12),
                )
                loss = _array_to_data(
                    numpy.sum(loss_contributions) / rows
                )
            else:
                probabilities = _softmax_rows(logits_rows)
                row_indices = numpy.arange(rows)
                selected_probabilities = probabilities[
                    row_indices, target_indices
                ]
                loss = _array_to_data(
                    -numpy.mean(numpy.log(
                        numpy.maximum(selected_probabilities, 1e-12)
                    ))
                )
        elif native is not None:
            loss, probabilities = native.softmax_cross_entropy_indices_forward(
                self._data, class_indices, as_buffer=True
            )
        else:
            probability_rows = _softmax_rows(
                [self.data] if single else self.data
            )
            loss = sum(
                -math.log(max(probability_rows[row][target], 1e-12))
                for row, target in enumerate(class_indices)
            ) / rows
            probabilities = probability_rows[0] if single else probability_rows

        def backward(gradient):
            if gpu:
                if gpu_kernels is not None:
                    gradients = backward_kernel(
                        probabilities,
                        target_indices,
                        numpy.asarray(gradient, dtype=float),
                        numpy.int64(rows),
                        numpy.int64(classes),
                    )
                    return (
                        _array_to_data(
                            gradients[0] if single else gradients
                        ),
                    )
                gradients = probabilities.copy()
                gradients[row_indices, target_indices] -= 1.0
                gradients *= numpy.asarray(gradient, dtype=float) / rows
                return (
                    _array_to_data(
                        gradients[0] if single else gradients
                    ),
                )
            if native is not None:
                return (
                    native.softmax_cross_entropy_indices_backward(
                        gradient, probabilities, class_indices, as_buffer=True
                    ),
                )
            probability_rows = (
                [probabilities] if single else probabilities
            )
            scale = gradient / rows
            result = [
                [
                    (probability - (column == class_indices[row])) * scale
                    for column, probability in enumerate(probability_row)
                ]
                for row, probability_row in enumerate(probability_rows)
            ]
            return (result[0] if single else result,)

        return self._result(loss, (self,), backward)

    def categorical_cross_entropy(self, target):
        target = as_grad_tensor(target)
        if self.shape() != target.shape() or len(self.shape()) not in (1, 2):
            raise RuntimeErrorUray(
                "categorical_cross_entropy ожидает вероятности и labels формы [C] или [N,C]"
            )
        single = len(self.shape()) == 1
        probabilities = [self.data] if single else self.data
        targets = [target.data] if single else target.data
        classes = len(probabilities[0]) if probabilities else 0
        rows = len(probabilities)
        if not classes or not rows:
            raise RuntimeErrorUray("categorical_cross_entropy от пустого тензора")
        eps = 1e-12
        loss = 0.0
        for probability_row, target_row in zip(probabilities, targets):
            loss -= sum(
                float(label) * math.log(max(float(probability), eps))
                for probability, label in zip(probability_row, target_row)
            )
        loss /= rows * classes

        def backward(grad):
            result = [
                [
                    -float(label) * grad / (rows * classes * float(probability))
                    if float(probability) > eps else 0.0
                    for probability, label in zip(probability_row, target_row)
                ]
                for probability_row, target_row in zip(probabilities, targets)
            ]
            return (result[0] if single else result, None)

        return self._result(loss, (self, target), backward)

    def binary_cross_entropy_probabilities(self, target):
        target = as_grad_tensor(target)
        if self.shape() != target.shape() or not self.shape():
            raise RuntimeErrorUray(
                "binary_cross_entropy ожидает вероятности и labels одинаковой формы"
            )
        size = math.prod(self.shape())
        eps = 1e-12
        loss = 0.0
        gradients = []
        for probability, label in zip(_flatten(self.data), _flatten(target.data)):
            p = min(max(float(probability), eps), 1.0 - eps)
            y = float(label)
            loss -= y * math.log(p) + (1.0 - y) * math.log(1.0 - p)
            gradients.append(
                0.0
                if probability <= eps or probability >= 1.0 - eps
                else (p - y) / (p * (1.0 - p) * size)
            )
        loss /= size
        gradient = _from_flat(gradients, self.shape())
        return self._result(
            loss,
            (self, target),
            lambda grad: (_scale_data(gradient, grad), None),
        )

    def binary_cross_entropy(self, target):
        target = as_grad_tensor(target)
        if self.shape() != target.shape() or not self.shape():
            raise RuntimeErrorUray(
                "binary_cross_entropy ожидает logits и labels одинаковой ненулевой формы"
            )
        size = math.prod(self.shape())
        loss = _zip_map(
            self.data,
            target.data,
            lambda x, y: max(x, 0.0) - x * y + math.log1p(math.exp(-abs(x))),
        )
        loss = _array_to_data(_sum_data(loss) / size)

        def backward(grad):
            def sigmoid(x):
                if x >= 0:
                    return 1.0 / (1.0 + math.exp(-x))
                exp_x = math.exp(x)
                return exp_x / (1.0 + exp_x)
            values = _zip_map(
                self.data,
                target.data,
                lambda x, y: (sigmoid(x) - y) * grad / size,
            )
            return (values, None)

        return self._result(loss, (self, target), backward)

    def conv3d(self, weight, bias=None, stride=1, padding=0):
        weight = as_grad_tensor(weight)
        bias_tensor = as_grad_tensor(bias) if bias is not None else None
        parents = (self, weight) + ((bias_tensor,) if bias_tensor is not None else ())
        original_shape, weight_shape = self.shape(), weight.shape()
        numpy = get_numpy()
        native = get_native()
        squeeze_batch = len(original_shape) == 4
        if squeeze_batch:
            input_shape = [1] + original_shape
            input_data = None if native is not None else [self.data]
        elif len(original_shape) == 5:
            input_shape = original_shape
            input_data = None if native is not None else self.data
        else:
            raise RuntimeErrorUray("conv3d ожидает вход CDHW или NCDHW")
        if len(weight_shape) != 5:
            raise RuntimeErrorUray(
                "conv3d: веса должны иметь форму [out,in,kd,kh,kw]"
            )
        if (
            not isinstance(stride, int) or isinstance(stride, bool) or stride <= 0
            or not isinstance(padding, int) or isinstance(padding, bool) or padding < 0
        ):
            raise RuntimeErrorUray(
                "conv3d: stride должен быть >0, padding >=0"
            )
        batches, in_channels, depth, height, width = input_shape
        out_channels, weight_channels, kernel_d, kernel_h, kernel_w = weight_shape
        if (
            min(in_channels, depth, height, width, out_channels,
                kernel_d, kernel_h, kernel_w) <= 0
            or in_channels != weight_channels
        ):
            raise RuntimeErrorUray(
                "conv3d: размерности весов не совпадают с входом"
            )
        out_d = (depth + 2 * padding - kernel_d) // stride + 1
        out_h = (height + 2 * padding - kernel_h) // stride + 1
        out_w = (width + 2 * padding - kernel_w) // stride + 1
        if min(out_d, out_h, out_w) <= 0:
            raise RuntimeErrorUray("conv3d: ядро больше входного объёма")
        if bias_tensor is not None and bias_tensor.shape() != [out_channels]:
            raise RuntimeErrorUray("conv3d: bias должен иметь форму [out_channels]")

        if numpy is not None:
            input_array = numpy.asarray(input_data, dtype=float)
            weight_array = numpy.asarray(weight.data, dtype=float)
            padded = numpy.pad(
                input_array,
                ((0, 0), (0, 0), (padding, padding),
                 (padding, padding), (padding, padding)),
            )
            windows = numpy.lib.stride_tricks.sliding_window_view(
                padded, (kernel_d, kernel_h, kernel_w), axis=(2, 3, 4)
            )[:, :, ::stride, ::stride, ::stride, :, :, :]
            output = numpy.einsum(
                "ncdhwklm,ocklm->nodhw", windows, weight_array
            )
            if bias_tensor is not None:
                output += numpy.asarray(
                    bias_tensor.data, dtype=float
                )[None, :, None, None, None]
            output_data = _array_to_data(output)

            def backward(grad):
                grad_array = numpy.asarray(grad, dtype=float)
                grad_weight = numpy.einsum(
                    "ncdhwklm,nodhw->ocklm", windows, grad_array
                )
                grad_input_padded = numpy.zeros_like(padded)
                for kd in range(kernel_d):
                    for kh in range(kernel_h):
                        for kw in range(kernel_w):
                            contribution = numpy.einsum(
                                "nodhw,oc->ncdhw",
                                grad_array,
                                weight_array[:, :, kd, kh, kw],
                            )
                            grad_input_padded[
                                :, :, kd:kd + out_d * stride:stride,
                                kh:kh + out_h * stride:stride,
                                kw:kw + out_w * stride:stride,
                            ] += contribution
                if padding:
                    grad_input = grad_input_padded[
                        :, :, padding:-padding, padding:-padding,
                        padding:-padding,
                    ]
                else:
                    grad_input = grad_input_padded
                result = [
                    _array_to_data(
                        grad_input[0] if squeeze_batch else grad_input
                    ),
                    _array_to_data(grad_weight),
                ]
                if bias_tensor is not None:
                    result.append(_array_to_data(
                        grad_array.sum(axis=(0, 2, 3, 4))
                    ))
                return tuple(result)
        elif native is not None:
            native_input = self._data
            if squeeze_batch and isinstance(native_input, NativeTensorBuffer):
                native_input = native_input.reshape(input_shape)
            output_data, context = native.conv3d_forward(
                native_input,
                weight._data,
                bias_tensor._data if bias_tensor is not None else None,
                stride,
                padding,
                as_buffer=True,
            )

            def backward(grad):
                if squeeze_batch and isinstance(grad, NativeTensorBuffer):
                    grad_batches = grad.reshape([1] + list(grad.shape))
                else:
                    grad_batches = [grad] if squeeze_batch else grad
                values = native.conv3d_backward(
                    context, grad_batches, bias_tensor is not None,
                    as_buffer=True,
                )
                grad_input = values[0]
                if squeeze_batch and isinstance(grad_input, NativeTensorBuffer):
                    grad_input = grad_input.reshape(self.shape())
                elif squeeze_batch:
                    grad_input = grad_input[0]
                return (grad_input,) + values[1:]
        else:
            padded = [
                [
                    [
                        [[0.0] * (width + 2 * padding)
                         for _ in range(height + 2 * padding)]
                        for _ in range(depth + 2 * padding)
                    ]
                    for _ in range(in_channels)
                ]
                for _ in range(batches)
            ]
            for batch in range(batches):
                for channel in range(in_channels):
                    for plane in range(depth):
                        for row in range(height):
                            for col in range(width):
                                padded[batch][channel][plane + padding][row + padding][col + padding] = (
                                    input_data[batch][channel][plane][row][col]
                                )
            output_data = [
                [
                    [
                        [[0.0] * out_w for _ in range(out_h)]
                        for _ in range(out_d)
                    ]
                    for _ in range(out_channels)
                ]
                for _ in range(batches)
            ]
            for batch in range(batches):
                for out_channel in range(out_channels):
                    for out_z in range(out_d):
                        for out_y in range(out_h):
                            for out_x in range(out_w):
                                value = (
                                    bias_tensor.data[out_channel]
                                    if bias_tensor is not None else 0.0
                                )
                                for in_channel in range(in_channels):
                                    for kz in range(kernel_d):
                                        for ky in range(kernel_h):
                                            for kx in range(kernel_w):
                                                value += (
                                                    padded[batch][in_channel]
                                                    [out_z * stride + kz]
                                                    [out_y * stride + ky]
                                                    [out_x * stride + kx]
                                                    * weight.data[out_channel]
                                                    [in_channel][kz][ky][kx]
                                                )
                                output_data[batch][out_channel][out_z][out_y][out_x] = value

            def backward(grad):
                grad_input_padded = _zeros_like(padded)
                grad_weight = _zeros_like(weight.data)
                grad_bias = [0.0] * out_channels
                grad_batches = [grad] if squeeze_batch else grad
                for batch in range(batches):
                    for out_channel in range(out_channels):
                        for out_z in range(out_d):
                            for out_y in range(out_h):
                                for out_x in range(out_w):
                                    value = grad_batches[batch][out_channel][out_z][out_y][out_x]
                                    grad_bias[out_channel] += value
                                    for in_channel in range(in_channels):
                                        for kz in range(kernel_d):
                                            for ky in range(kernel_h):
                                                for kx in range(kernel_w):
                                                    iz = out_z * stride + kz
                                                    iy = out_y * stride + ky
                                                    ix = out_x * stride + kx
                                                    grad_weight[out_channel][in_channel][kz][ky][kx] += (
                                                        padded[batch][in_channel][iz][iy][ix]
                                                        * value
                                                    )
                                                    grad_input_padded[batch][in_channel][iz][iy][ix] += (
                                                        weight.data[out_channel][in_channel][kz][ky][kx]
                                                        * value
                                                    )
                if padding:
                    grad_input = [
                        [
                            [
                                [row[padding:-padding] for row in plane[padding:-padding]]
                                for plane in channel[padding:-padding]
                            ]
                            for channel in sample
                        ]
                        for sample in grad_input_padded
                    ]
                else:
                    grad_input = grad_input_padded
                result = [
                    grad_input[0] if squeeze_batch else grad_input,
                    grad_weight,
                ]
                if bias_tensor is not None:
                    result.append(grad_bias)
                return tuple(result)

        if squeeze_batch and isinstance(output_data, NativeTensorBuffer):
            output_data = output_data.reshape(output_data.shape[1:])
        elif squeeze_batch:
            output_data = output_data[0]
        return self._result_owned(output_data, parents, backward)

    def conv_transpose1d(
        self, weight, bias=None, stride=1, padding=0, output_padding=0
    ):
        weight = as_grad_tensor(weight)
        bias_tensor = as_grad_tensor(bias) if bias is not None else None
        parents = (self, weight) + ((bias_tensor,) if bias_tensor is not None else ())
        input_shape, weight_shape = self.shape(), weight.shape()
        numpy = get_numpy()
        native = get_native()
        squeeze_batch = len(input_shape) == 2
        if squeeze_batch:
            batches, in_channels, length = 1, input_shape[0], input_shape[1]
            input_data = None if native is not None else [self.data]
        elif len(input_shape) == 3:
            batches, in_channels, length = input_shape
            input_data = None if native is not None else self.data
        else:
            raise RuntimeErrorUray("conv_transpose1d ожидает вход [C,L] или [N,C,L]")
        if len(weight_shape) != 3:
            raise RuntimeErrorUray(
                "conv_transpose1d: веса должны иметь форму [in,out,kernel]"
            )
        if (
            not isinstance(stride, int) or isinstance(stride, bool) or stride <= 0
            or not isinstance(padding, int) or isinstance(padding, bool)
            or padding < 0
            or not isinstance(output_padding, int)
            or isinstance(output_padding, bool)
            or output_padding < 0 or output_padding >= stride
        ):
            raise RuntimeErrorUray(
                "conv_transpose1d: stride >0, padding >=0, "
                "0 <= output_padding < stride"
            )
        weight_channels, out_channels, kernel = weight_shape
        if (
            min(batches, in_channels, length, out_channels, kernel) <= 0
            or in_channels != weight_channels
        ):
            raise RuntimeErrorUray(
                "conv_transpose1d: несовместимые размерности входа и весов"
            )
        output_length = (
            (length - 1) * stride - 2 * padding + kernel + output_padding
        )
        if output_length <= 0:
            raise RuntimeErrorUray("conv_transpose1d: размер выхода <= 0")
        if bias_tensor is not None and bias_tensor.shape() != [out_channels]:
            raise RuntimeErrorUray(
                "conv_transpose1d: bias должен иметь форму [out_channels]"
            )

        if numpy is not None:
            x_array = numpy.asarray(input_data, dtype=float)
            w_array = numpy.asarray(weight.data, dtype=float)
            output = numpy.zeros(
                (batches, out_channels, output_length), dtype=float
            )
            if bias_tensor is not None:
                output += numpy.asarray(
                    bias_tensor.data, dtype=float
                )[None, :, None]
            for position in range(length):
                input_slice = x_array[:, :, position]
                for offset in range(kernel):
                    out_position = position * stride - padding + offset
                    if 0 <= out_position < output_length:
                        output[:, :, out_position] += numpy.einsum(
                            "ni,io->no",
                            input_slice,
                            w_array[:, :, offset],
                        )
            output_data = _array_to_data(output)

            def backward(grad):
                grad_array = numpy.asarray(grad, dtype=float)
                grad_input = numpy.zeros_like(x_array)
                grad_weight = numpy.zeros_like(w_array)
                grad_bias = (
                    grad_array.sum(axis=(0, 2))
                    if bias_tensor is not None else None
                )
                for position in range(length):
                    input_slice = x_array[:, :, position]
                    for offset in range(kernel):
                        out_position = position * stride - padding + offset
                        if 0 <= out_position < output_length:
                            grad_slice = grad_array[:, :, out_position]
                            grad_input[:, :, position] += numpy.einsum(
                                "no,io->ni",
                                grad_slice,
                                w_array[:, :, offset],
                            )
                            grad_weight[:, :, offset] += numpy.einsum(
                                "ni,no->io", input_slice, grad_slice
                            )
                result = [
                    _array_to_data(
                        grad_input[0] if squeeze_batch else grad_input
                    ),
                    _array_to_data(grad_weight),
                ]
                if bias_tensor is not None:
                    result.append(_array_to_data(grad_bias))
                return tuple(result)
        elif native is not None:
            native_input = self._data
            if squeeze_batch:
                if isinstance(native_input, NativeTensorBuffer):
                    native_input = native_input.reshape([1] + input_shape)
                else:
                    native_input = [native_input]
            output_data, context = native.conv_transpose1d_forward(
                native_input,
                weight._data,
                bias_tensor._data if bias_tensor is not None else None,
                stride,
                padding,
                output_padding,
                as_buffer=True,
            )

            def backward(grad):
                if squeeze_batch and isinstance(grad, NativeTensorBuffer):
                    grad_batches = grad.reshape([1] + list(grad.shape))
                else:
                    grad_batches = [grad] if squeeze_batch else grad
                values = native.conv_transpose1d_backward(
                    context, grad_batches, bias_tensor is not None,
                    as_buffer=True,
                )
                grad_input = values[0]
                if squeeze_batch and isinstance(grad_input, NativeTensorBuffer):
                    grad_input = grad_input.reshape(self.shape())
                elif squeeze_batch:
                    grad_input = grad_input[0]
                return (grad_input,) + values[1:]
        else:
            x_batches = [self.data] if squeeze_batch else self.data
            output_data = [
                [
                    [
                        bias_tensor.data[out] if bias_tensor is not None else 0.0
                        for _ in range(output_length)
                    ]
                    for out in range(out_channels)
                ]
                for _ in range(batches)
            ]
            for batch in range(batches):
                for in_channel in range(in_channels):
                    for position in range(length):
                        input_value = x_batches[batch][in_channel][position]
                        for out_channel in range(out_channels):
                            for offset in range(kernel):
                                out_position = position * stride - padding + offset
                                if 0 <= out_position < output_length:
                                    output_data[batch][out_channel][out_position] += (
                                        input_value
                                        * weight.data[in_channel][out_channel][offset]
                                    )

            def backward(grad):
                grad_input = _zeros_like(x_batches)
                grad_weight = _zeros_like(weight.data)
                grad_bias = [0.0] * out_channels
                grad_batches = [grad] if squeeze_batch else grad
                for batch in range(batches):
                    for out_channel in range(out_channels):
                        for out_position in range(output_length):
                            grad_bias[out_channel] += (
                                grad_batches[batch][out_channel][out_position]
                            )
                    for in_channel in range(in_channels):
                        for position in range(length):
                            input_value = x_batches[batch][in_channel][position]
                            for out_channel in range(out_channels):
                                for offset in range(kernel):
                                    out_position = (
                                        position * stride - padding + offset
                                    )
                                    if 0 <= out_position < output_length:
                                        value = grad_batches[batch][out_channel][out_position]
                                        grad_input[batch][in_channel][position] += (
                                            value
                                            * weight.data[in_channel][out_channel][offset]
                                        )
                                        grad_weight[in_channel][out_channel][offset] += (
                                            input_value * value
                                        )
                result = [
                    grad_input[0] if squeeze_batch else grad_input,
                    grad_weight,
                ]
                if bias_tensor is not None:
                    result.append(grad_bias)
                return tuple(result)

        if squeeze_batch and isinstance(output_data, NativeTensorBuffer):
            output_data = output_data.reshape(output_data.shape[1:])
        elif squeeze_batch:
            output_data = output_data[0]
        return self._result_owned(output_data, parents, backward)

    def conv_transpose3d(
        self, weight, bias=None, stride=1, padding=0, output_padding=0
    ):
        weight = as_grad_tensor(weight)
        bias_tensor = as_grad_tensor(bias) if bias is not None else None
        parents = (self, weight) + ((bias_tensor,) if bias_tensor is not None else ())
        input_shape, weight_shape = self.shape(), weight.shape()
        numpy = get_numpy()
        native = get_native()
        squeeze_batch = len(input_shape) == 4
        if squeeze_batch:
            batches, in_channels, depth, height, width = (1,) + tuple(input_shape)
            input_data = None if native is not None else [self.data]
        elif len(input_shape) == 5:
            batches, in_channels, depth, height, width = input_shape
            input_data = None if native is not None else self.data
        else:
            raise RuntimeErrorUray(
                "conv_transpose3d ожидает вход [C,D,H,W] или [N,C,D,H,W]"
            )
        if len(weight_shape) != 5:
            raise RuntimeErrorUray(
                "conv_transpose3d: веса должны иметь форму [in,out,kD,kH,kW]"
            )
        if (
            not isinstance(stride, int) or isinstance(stride, bool) or stride <= 0
            or not isinstance(padding, int) or isinstance(padding, bool)
            or padding < 0
            or not isinstance(output_padding, int)
            or isinstance(output_padding, bool)
            or output_padding < 0 or output_padding >= stride
        ):
            raise RuntimeErrorUray(
                "conv_transpose3d: stride >0, padding >=0, "
                "0 <= output_padding < stride"
            )
        weight_channels, out_channels, kernel_d, kernel_h, kernel_w = weight_shape
        if (
            min(
                batches, in_channels, depth, height, width, out_channels,
                kernel_d, kernel_h, kernel_w,
            ) <= 0
            or in_channels != weight_channels
        ):
            raise RuntimeErrorUray(
                "conv_transpose3d: несовместимые размерности входа и весов"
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
        if bias_tensor is not None and bias_tensor.shape() != [out_channels]:
            raise RuntimeErrorUray(
                "conv_transpose3d: bias должен иметь форму [out_channels]"
            )

        if numpy is not None:
            x_array = numpy.asarray(input_data, dtype=float)
            w_array = numpy.asarray(weight.data, dtype=float)
            output = numpy.zeros(
                (batches, out_channels, output_depth, output_height, output_width),
                dtype=float,
            )
            if bias_tensor is not None:
                output += numpy.asarray(
                    bias_tensor.data, dtype=float
                )[None, :, None, None, None]
            for id_ in range(depth):
                for ih in range(height):
                    for iw in range(width):
                        input_slice = x_array[:, :, id_, ih, iw]
                        for kd in range(kernel_d):
                            od = id_ * stride - padding + kd
                            if od < 0 or od >= output_depth:
                                continue
                            for kh in range(kernel_h):
                                oh = ih * stride - padding + kh
                                if oh < 0 or oh >= output_height:
                                    continue
                                for kw in range(kernel_w):
                                    ow = iw * stride - padding + kw
                                    if 0 <= ow < output_width:
                                        output[:, :, od, oh, ow] += numpy.einsum(
                                            "ni,io->no",
                                            input_slice,
                                            w_array[:, :, kd, kh, kw],
                                        )
            output_data = _array_to_data(output)

            def backward(grad):
                grad_array = numpy.asarray(grad, dtype=float)
                grad_input = numpy.zeros_like(x_array)
                grad_weight = numpy.zeros_like(w_array)
                grad_bias = (
                    grad_array.sum(axis=(0, 2, 3, 4))
                    if bias_tensor is not None else None
                )
                for id_ in range(depth):
                    for ih in range(height):
                        for iw in range(width):
                            input_slice = x_array[:, :, id_, ih, iw]
                            for kd in range(kernel_d):
                                od = id_ * stride - padding + kd
                                if od < 0 or od >= output_depth:
                                    continue
                                for kh in range(kernel_h):
                                    oh = ih * stride - padding + kh
                                    if oh < 0 or oh >= output_height:
                                        continue
                                    for kw in range(kernel_w):
                                        ow = iw * stride - padding + kw
                                        if 0 <= ow < output_width:
                                            grad_slice = grad_array[:, :, od, oh, ow]
                                            grad_input[:, :, id_, ih, iw] += numpy.einsum(
                                                "no,io->ni",
                                                grad_slice,
                                                w_array[:, :, kd, kh, kw],
                                            )
                                            grad_weight[:, :, kd, kh, kw] += numpy.einsum(
                                                "ni,no->io", input_slice, grad_slice
                                            )
                result = [
                    _array_to_data(
                        grad_input[0] if squeeze_batch else grad_input
                    ),
                    _array_to_data(grad_weight),
                ]
                if bias_tensor is not None:
                    result.append(_array_to_data(grad_bias))
                return tuple(result)
        elif native is not None:
            native_input = self._data
            if squeeze_batch:
                if isinstance(native_input, NativeTensorBuffer):
                    native_input = native_input.reshape([1] + input_shape)
                else:
                    native_input = [native_input]
            output_data, context = native.conv_transpose3d_forward(
                native_input,
                weight._data,
                bias_tensor._data if bias_tensor is not None else None,
                stride,
                padding,
                output_padding,
                as_buffer=True,
            )

            def backward(grad):
                if squeeze_batch and isinstance(grad, NativeTensorBuffer):
                    grad_batches = grad.reshape([1] + list(grad.shape))
                else:
                    grad_batches = [grad] if squeeze_batch else grad
                values = native.conv_transpose3d_backward(
                    context, grad_batches, bias_tensor is not None,
                    as_buffer=True,
                )
                grad_input = values[0]
                if squeeze_batch and isinstance(grad_input, NativeTensorBuffer):
                    grad_input = grad_input.reshape(self.shape())
                elif squeeze_batch:
                    grad_input = grad_input[0]
                return (grad_input,) + values[1:]
        else:
            x_batches = [self.data] if squeeze_batch else self.data
            output_data = [
                [
                    [
                        [
                            [
                                bias_tensor.data[out] if bias_tensor is not None else 0.0
                                for _ in range(output_width)
                            ]
                            for _ in range(output_height)
                        ]
                        for _ in range(output_depth)
                    ]
                    for out in range(out_channels)
                ]
                for _ in range(batches)
            ]
            for batch in range(batches):
                for in_channel in range(in_channels):
                    for id_ in range(depth):
                        for ih in range(height):
                            for iw in range(width):
                                input_value = x_batches[batch][in_channel][id_][ih][iw]
                                for out_channel in range(out_channels):
                                    for kd in range(kernel_d):
                                        od = id_ * stride - padding + kd
                                        if od < 0 or od >= output_depth:
                                            continue
                                        for kh in range(kernel_h):
                                            oh = ih * stride - padding + kh
                                            if oh < 0 or oh >= output_height:
                                                continue
                                            for kw in range(kernel_w):
                                                ow = iw * stride - padding + kw
                                                if 0 <= ow < output_width:
                                                    output_data[batch][out_channel][od][oh][ow] += (
                                                        input_value
                                                        * weight.data[in_channel][out_channel][kd][kh][kw]
                                                    )

            def backward(grad):
                grad_input = _zeros_like(x_batches)
                grad_weight = _zeros_like(weight.data)
                grad_bias = [0.0] * out_channels
                grad_batches = [grad] if squeeze_batch else grad
                for batch in range(batches):
                    for out_channel in range(out_channels):
                        for od in range(output_depth):
                            for oh in range(output_height):
                                for ow in range(output_width):
                                    grad_bias[out_channel] += (
                                        grad_batches[batch][out_channel][od][oh][ow]
                                    )
                    for in_channel in range(in_channels):
                        for id_ in range(depth):
                            for ih in range(height):
                                for iw in range(width):
                                    input_value = x_batches[batch][in_channel][id_][ih][iw]
                                    for out_channel in range(out_channels):
                                        for kd in range(kernel_d):
                                            od = id_ * stride - padding + kd
                                            if od < 0 or od >= output_depth:
                                                continue
                                            for kh in range(kernel_h):
                                                oh = ih * stride - padding + kh
                                                if oh < 0 or oh >= output_height:
                                                    continue
                                                for kw in range(kernel_w):
                                                    ow = iw * stride - padding + kw
                                                    if 0 <= ow < output_width:
                                                        value = grad_batches[batch][out_channel][od][oh][ow]
                                                        grad_input[batch][in_channel][id_][ih][iw] += (
                                                            value
                                                            * weight.data[in_channel][out_channel][kd][kh][kw]
                                                        )
                                                        grad_weight[in_channel][out_channel][kd][kh][kw] += (
                                                            input_value * value
                                                        )
                result = [
                    grad_input[0] if squeeze_batch else grad_input,
                    grad_weight,
                ]
                if bias_tensor is not None:
                    result.append(grad_bias)
                return tuple(result)

        if squeeze_batch and isinstance(output_data, NativeTensorBuffer):
            output_data = output_data.reshape(output_data.shape[1:])
        elif squeeze_batch:
            output_data = output_data[0]
        return self._result_owned(output_data, parents, backward)

    def conv_transpose2d(
        self, weight, bias=None, stride=1, padding=0, output_padding=0
    ):
        weight = as_grad_tensor(weight)
        bias_tensor = as_grad_tensor(bias) if bias is not None else None
        parents = (self, weight) + ((bias_tensor,) if bias_tensor is not None else ())
        input_shape, weight_shape = self.shape(), weight.shape()
        numpy = get_numpy()
        native = get_native()
        squeeze_batch = len(input_shape) == 3
        if squeeze_batch:
            batches, in_channels, height, width = [1] + input_shape
            input_data = None if native is not None else [self.data]
        elif len(input_shape) == 4:
            batches, in_channels, height, width = input_shape
            input_data = None if native is not None else self.data
        else:
            raise RuntimeErrorUray(
                "conv_transpose2d ожидает вход CHW или NCHW"
            )
        if len(weight_shape) != 4:
            raise RuntimeErrorUray(
                "conv_transpose2d: веса должны иметь форму [in,out,kh,kw]"
            )
        if (
            not isinstance(stride, int) or isinstance(stride, bool) or stride <= 0
            or not isinstance(padding, int) or isinstance(padding, bool)
            or padding < 0
            or not isinstance(output_padding, int)
            or isinstance(output_padding, bool)
            or output_padding < 0 or output_padding >= stride
        ):
            raise RuntimeErrorUray(
                "conv_transpose2d: stride >0, padding >=0, "
                "0 <= output_padding < stride"
            )
        weight_channels, out_channels, kernel_h, kernel_w = weight_shape
        if (
            min(batches, in_channels, height, width, out_channels,
                kernel_h, kernel_w) <= 0
            or in_channels != weight_channels
        ):
            raise RuntimeErrorUray(
                "conv_transpose2d: несовместимые размерности входа и весов"
            )
        out_h = (
            (height - 1) * stride - 2 * padding
            + kernel_h + output_padding
        )
        out_w = (
            (width - 1) * stride - 2 * padding
            + kernel_w + output_padding
        )
        if out_h <= 0 or out_w <= 0:
            raise RuntimeErrorUray("conv_transpose2d: размер выхода <= 0")
        if bias_tensor is not None and bias_tensor.shape() != [out_channels]:
            raise RuntimeErrorUray(
                "conv_transpose2d: bias должен иметь форму [out_channels]"
            )

        if numpy is not None:
            x_array = numpy.asarray(input_data, dtype=float)
            w_array = numpy.asarray(weight.data, dtype=float)
            output = numpy.zeros(
                (batches, out_channels, out_h, out_w), dtype=float
            )
            if bias_tensor is not None:
                output += numpy.asarray(
                    bias_tensor.data, dtype=float
                )[None, :, None, None]
            for iy in range(height):
                for ix in range(width):
                    input_slice = x_array[:, :, iy, ix]
                    for kh in range(kernel_h):
                        oy = iy * stride - padding + kh
                        if oy < 0 or oy >= out_h:
                            continue
                        for kw in range(kernel_w):
                            ox = ix * stride - padding + kw
                            if ox < 0 or ox >= out_w:
                                continue
                            output[:, :, oy, ox] += numpy.einsum(
                                "ni,io->no",
                                input_slice,
                                w_array[:, :, kh, kw],
                            )
            output_data = _array_to_data(output)

            def backward(grad):
                grad_array = numpy.asarray(grad, dtype=float)
                grad_input = numpy.zeros_like(x_array)
                grad_weight = numpy.zeros_like(w_array)
                grad_bias = (
                    grad_array.sum(axis=(0, 2, 3))
                    if bias_tensor is not None else None
                )
                for iy in range(height):
                    for ix in range(width):
                        input_slice = x_array[:, :, iy, ix]
                        for kh in range(kernel_h):
                            oy = iy * stride - padding + kh
                            if oy < 0 or oy >= out_h:
                                continue
                            for kw in range(kernel_w):
                                ox = ix * stride - padding + kw
                                if ox < 0 or ox >= out_w:
                                    continue
                                grad_slice = grad_array[:, :, oy, ox]
                                grad_input[:, :, iy, ix] += numpy.einsum(
                                    "no,io->ni",
                                    grad_slice,
                                    w_array[:, :, kh, kw],
                                )
                                grad_weight[:, :, kh, kw] += numpy.einsum(
                                    "ni,no->io", input_slice, grad_slice
                                )
                result = [
                    _array_to_data(
                        grad_input[0] if squeeze_batch else grad_input
                    ),
                    _array_to_data(grad_weight),
                ]
                if bias_tensor is not None:
                    result.append(_array_to_data(grad_bias))
                return tuple(result)
        elif native is not None:
            native_input = self._data
            if squeeze_batch:
                if isinstance(native_input, NativeTensorBuffer):
                    native_input = native_input.reshape([1] + input_shape)
                else:
                    native_input = [native_input]
            output_data, context = native.conv_transpose2d_forward(
                native_input,
                weight._data,
                bias_tensor._data if bias_tensor is not None else None,
                stride,
                padding,
                output_padding,
                as_buffer=True,
            )

            def backward(grad):
                if squeeze_batch and isinstance(grad, NativeTensorBuffer):
                    grad_batches = grad.reshape([1] + list(grad.shape))
                else:
                    grad_batches = [grad] if squeeze_batch else grad
                values = native.conv_transpose2d_backward(
                    context, grad_batches, bias_tensor is not None,
                    as_buffer=True,
                )
                grad_input = values[0]
                if squeeze_batch and isinstance(grad_input, NativeTensorBuffer):
                    grad_input = grad_input.reshape(self.shape())
                elif squeeze_batch:
                    grad_input = grad_input[0]
                return (grad_input,) + values[1:]
        else:
            x_batches = [self.data] if squeeze_batch else self.data
            output_data = [
                [
                    [[
                        bias_tensor.data[out] if bias_tensor is not None else 0.0
                        for _ in range(out_w)
                    ] for _ in range(out_h)]
                    for out in range(out_channels)
                ]
                for _ in range(batches)
            ]
            for batch in range(batches):
                for in_channel in range(in_channels):
                    for iy in range(height):
                        for ix in range(width):
                            value = x_batches[batch][in_channel][iy][ix]
                            for out_channel in range(out_channels):
                                for kh in range(kernel_h):
                                    oy = iy * stride - padding + kh
                                    if oy < 0 or oy >= out_h:
                                        continue
                                    for kw in range(kernel_w):
                                        ox = ix * stride - padding + kw
                                        if ox < 0 or ox >= out_w:
                                            continue
                                        output_data[batch][out_channel][oy][ox] += (
                                            value * weight.data[in_channel]
                                            [out_channel][kh][kw]
                                        )

            def backward(grad):
                grad_input = _zeros_like(x_batches)
                grad_weight = _zeros_like(weight.data)
                grad_bias = [0.0] * out_channels
                grad_batches = [grad] if squeeze_batch else grad
                for batch in range(batches):
                    for out_channel in range(out_channels):
                        for oy in range(out_h):
                            for ox in range(out_w):
                                grad_bias[out_channel] += (
                                    grad_batches[batch][out_channel][oy][ox]
                                )
                    for in_channel in range(in_channels):
                        for iy in range(height):
                            for ix in range(width):
                                input_value = x_batches[batch][in_channel][iy][ix]
                                for out_channel in range(out_channels):
                                    for kh in range(kernel_h):
                                        oy = iy * stride - padding + kh
                                        if oy < 0 or oy >= out_h:
                                            continue
                                        for kw in range(kernel_w):
                                            ox = ix * stride - padding + kw
                                            if ox < 0 or ox >= out_w:
                                                continue
                                            value = grad_batches[batch][out_channel][oy][ox]
                                            grad_input[batch][in_channel][iy][ix] += (
                                                value * weight.data[in_channel]
                                                [out_channel][kh][kw]
                                            )
                                            grad_weight[in_channel][out_channel][kh][kw] += (
                                                input_value * value
                                            )
                result = [
                    grad_input[0] if squeeze_batch else grad_input,
                    grad_weight,
                ]
                if bias_tensor is not None:
                    result.append(grad_bias)
                return tuple(result)

        if squeeze_batch and isinstance(output_data, NativeTensorBuffer):
            output_data = output_data.reshape(output_data.shape[1:])
        elif squeeze_batch:
            output_data = output_data[0]
        return self._result_owned(output_data, parents, backward)

    def conv2d(self, weight, bias=None, stride=1, padding=0, groups=1):
        weight = as_grad_tensor(weight)
        bias_tensor = as_grad_tensor(bias) if bias is not None else None
        parents = (self, weight) + ((bias_tensor,) if bias_tensor is not None else ())
        x_shape, w_shape = self.shape(), weight.shape()
        np = get_numpy()
        native = get_native()
        squeeze_batch = len(x_shape) == 3
        if squeeze_batch:
            x_shape = [1] + x_shape
            x_data = None if native is not None else [self.data]
        elif len(x_shape) == 4:
            x_data = None if native is not None else self.data
        else:
            raise RuntimeErrorUray("conv2d ожидает вход CHW или NCHW")
        if len(w_shape) != 4:
            raise RuntimeErrorUray("conv2d: веса должны иметь форму [out,in,kh,kw]")
        if (
            not isinstance(stride, int) or isinstance(stride, bool) or stride <= 0
            or not isinstance(padding, int) or isinstance(padding, bool) or padding < 0
            or not isinstance(groups, int) or isinstance(groups, bool) or groups <= 0
        ):
            raise RuntimeErrorUray(
                "conv2d: stride/groups должны быть >0, padding >=0"
            )
        batches, in_channels, height, width = x_shape
        out_channels, weight_channels, kernel_h, kernel_w = w_shape
        if (
            in_channels <= 0 or out_channels <= 0 or kernel_h <= 0
            or kernel_w <= 0 or in_channels % groups != 0
            or out_channels % groups != 0
            or weight_channels != in_channels // groups
        ):
            raise RuntimeErrorUray(
                "conv2d: groups должны делить входные и выходные каналы; "
                "число каналов весов должно быть in_channels/groups"
            )
        out_h = (height + 2 * padding - kernel_h) // stride + 1
        out_w = (width + 2 * padding - kernel_w) // stride + 1
        if out_h <= 0 or out_w <= 0:
            raise RuntimeErrorUray("conv2d: ядро больше входного изображения")
        if bias_tensor is not None and bias_tensor.shape() != [out_channels]:
            raise RuntimeErrorUray("conv2d: bias должен иметь форму [out_channels]")

        if np is not None:
            x_array = np.asarray(x_data, dtype=float)
            w_array = np.asarray(weight.data, dtype=float)
            padded = np.pad(
                x_array,
                ((0, 0), (0, 0), (padding, padding), (padding, padding)),
            )
            windows = np.lib.stride_tricks.sliding_window_view(
                padded, (kernel_h, kernel_w), axis=(2, 3)
            )[:, :, ::stride, ::stride, :, :]
            if groups == 1:
                output = np.einsum("nchwkl,ockl->nohw", windows, w_array)
            else:
                output = np.zeros(
                    (batches, out_channels, out_h, out_w), dtype=float
                )
                out_per_group = out_channels // groups
                in_per_group = in_channels // groups
                for group in range(groups):
                    out_start = group * out_per_group
                    out_end = out_start + out_per_group
                    in_start = group * in_per_group
                    in_end = in_start + in_per_group
                    output[:, out_start:out_end] = np.einsum(
                        "nchwkl,ockl->nohw",
                        windows[:, in_start:in_end],
                        w_array[out_start:out_end],
                    )
            if bias_tensor is not None:
                output += np.asarray(bias_tensor.data, dtype=float)[None, :, None, None]
            output_data = _array_to_data(output)

            def backward(grad):
                grad_array = np.asarray(grad, dtype=float)
                if groups == 1:
                    grad_weight = np.einsum(
                        "nchwkl,nohw->ockl", windows, grad_array
                    )
                else:
                    grad_weight = np.zeros_like(w_array)
                grad_input_padded = np.zeros_like(padded)
                out_per_group = out_channels // groups
                in_per_group = in_channels // groups
                for group in range(groups):
                    out_start = group * out_per_group
                    out_end = out_start + out_per_group
                    in_start = group * in_per_group
                    in_end = in_start + in_per_group
                    group_grad = grad_array[:, out_start:out_end]
                    group_weights = w_array[out_start:out_end]
                    if groups != 1:
                        grad_weight[out_start:out_end] = np.einsum(
                            "nchwkl,nohw->ockl",
                            windows[:, in_start:in_end],
                            group_grad,
                        )
                    for row in range(kernel_h):
                        for col in range(kernel_w):
                            contribution = np.einsum(
                                "nohw,oc->nchw",
                                group_grad,
                                group_weights[:, :, row, col],
                            )
                            grad_input_padded[
                                :, in_start:in_end,
                                row:row + out_h * stride:stride,
                                col:col + out_w * stride:stride,
                            ] += contribution
                if padding:
                    grad_input = grad_input_padded[
                        :, :, padding:-padding, padding:-padding
                    ]
                else:
                    grad_input = grad_input_padded
                grad_values = [
                    _array_to_data(
                        grad_input[0] if squeeze_batch else grad_input
                    ),
                    _array_to_data(grad_weight),
                ]
                if bias_tensor is not None:
                    grad_values.append(_array_to_data(
                        grad_array.sum(axis=(0, 2, 3))
                    ))
                return tuple(grad_values)
        elif native is not None:
            native_x_data = self._data
            if squeeze_batch and isinstance(native_x_data, NativeTensorBuffer):
                native_x_data = native_x_data.reshape(x_shape)
            output_data, context = native.conv2d_forward(
                native_x_data,
                weight._data,
                bias_tensor._data if bias_tensor is not None else None,
                stride,
                padding,
                groups=groups,
                as_buffer=True,
            )

            def backward(grad):
                if squeeze_batch and isinstance(grad, NativeTensorBuffer):
                    grad_batches = grad.reshape([1] + list(grad.shape))
                else:
                    grad_batches = [grad] if squeeze_batch else grad
                values = native.conv2d_backward(
                    context,
                    grad_batches,
                    bias_tensor is not None,
                    as_buffer=True,
                )
                grad_input = values[0]
                if squeeze_batch and isinstance(grad_input, NativeTensorBuffer):
                    grad_input = grad_input.reshape(self.shape())
                elif squeeze_batch:
                    grad_input = grad_input[0]
                return (grad_input,) + values[1:]
        else:
            padded = [
                [
                    [[0.0] * (width + 2 * padding) for _ in range(height + 2 * padding)]
                    for _ in range(in_channels)
                ]
                for _ in range(batches)
            ]
            for n in range(batches):
                for c in range(in_channels):
                    for row in range(height):
                        for col in range(width):
                            padded[n][c][row + padding][col + padding] = x_data[n][c][row][col]
            output_data = [
                [
                    [[0.0] * out_w for _ in range(out_h)]
                    for _ in range(out_channels)
                ]
                for _ in range(batches)
            ]
            out_per_group = out_channels // groups
            in_per_group = in_channels // groups
            for n in range(batches):
                for oc in range(out_channels):
                    input_channel_start = (oc // out_per_group) * in_per_group
                    for oh in range(out_h):
                        for ow in range(out_w):
                            value = bias_tensor.data[oc] if bias_tensor is not None else 0.0
                            for local_ic in range(in_per_group):
                                ic = input_channel_start + local_ic
                                for kh in range(kernel_h):
                                    for kw in range(kernel_w):
                                        value += (
                                            padded[n][ic][oh * stride + kh][ow * stride + kw]
                                            * weight.data[oc][local_ic][kh][kw]
                                        )
                            output_data[n][oc][oh][ow] = value

            def backward(grad):
                grad_input_pad = _zeros_like(padded)
                grad_weight = _zeros_like(weight.data)
                grad_bias = [0.0] * out_channels
                grad_batches = [grad] if squeeze_batch else grad
                for n in range(batches):
                    for oc in range(out_channels):
                        input_channel_start = (oc // out_per_group) * in_per_group
                        for oh in range(out_h):
                            for ow in range(out_w):
                                g = grad_batches[n][oc][oh][ow]
                                grad_bias[oc] += g
                                for local_ic in range(in_per_group):
                                    ic = input_channel_start + local_ic
                                    for kh in range(kernel_h):
                                        for kw in range(kernel_w):
                                            ih = oh * stride + kh
                                            iw = ow * stride + kw
                                            grad_weight[oc][local_ic][kh][kw] += padded[n][ic][ih][iw] * g
                                            grad_input_pad[n][ic][ih][iw] += weight.data[oc][local_ic][kh][kw] * g
                if padding:
                    grad_input = [
                        [
                            [row[padding:-padding] for row in channel[padding:-padding]]
                            for channel in sample
                        ]
                        for sample in grad_input_pad
                    ]
                else:
                    grad_input = grad_input_pad
                result = [grad_input[0] if squeeze_batch else grad_input, grad_weight]
                if bias_tensor is not None:
                    result.append(grad_bias)
                return tuple(result)
        if squeeze_batch and isinstance(output_data, NativeTensorBuffer):
            output_data = output_data.reshape(output_data.shape[1:])
        elif squeeze_batch:
            output_data = output_data[0]
        return self._result_owned(output_data, parents, backward)

    def conv2d_relu_max_pool2d(
        self, weight, bias, stride, padding, pool_kernel, pool_stride
    ):
        """Fuse the native Conv2D -> ReLU -> MaxPool sequence."""
        native = get_native()
        if native is None or get_numpy() is not None:
            return (
                self.conv2d(weight, bias, stride, padding)
                .relu()
                .max_pool2d(pool_kernel, pool_stride)
            )

        weight = as_grad_tensor(weight)
        bias_tensor = as_grad_tensor(bias) if bias is not None else None
        x_shape = self.shape()
        weight_shape = weight.shape()
        if len(x_shape) == 3:
            return (
                self.conv2d(weight, bias_tensor, stride, padding)
                .relu()
                .max_pool2d(pool_kernel, pool_stride)
            )
        if len(x_shape) != 4 or len(weight_shape) != 4:
            raise RuntimeErrorUray(
                "Слияние conv-ReLU-pool ожидает NCHW-вход и OIHW-веса"
            )
        if (
            not isinstance(stride, int) or isinstance(stride, bool) or stride <= 0
            or not isinstance(padding, int) or isinstance(padding, bool) or padding < 0
        ):
            raise RuntimeErrorUray("conv2d: stride должен быть >0, padding >=0")
        if (
            not isinstance(pool_kernel, int) or isinstance(pool_kernel, bool)
            or pool_kernel <= 0
            or not isinstance(pool_stride, int) or isinstance(pool_stride, bool)
            or pool_stride <= 0
        ):
            raise RuntimeErrorUray(
                "max_pool2d: kernel и stride должны быть >0"
            )
        if x_shape[1] != weight_shape[1]:
            raise RuntimeErrorUray("conv2d: число входных каналов не совпадает с весами")
        if bias_tensor is not None and bias_tensor.shape() != [weight_shape[0]]:
            raise RuntimeErrorUray("conv2d: bias должен иметь форму [out_channels]")

        output_data, context = native.conv2d_relu_max_pool2d_forward(
            self.data, weight.data,
            bias_tensor.data if bias_tensor is not None else None,
            stride, padding, pool_kernel, pool_stride,
        )
        parents = (self, weight) + ((bias_tensor,) if bias_tensor is not None else ())

        def backward(gradient):
            return native.conv2d_relu_max_pool2d_backward(
                context, gradient, bias_tensor is not None
            )

        return self._result_owned(output_data, parents, backward)

    def conv1d(self, weight, bias=None, stride=1, padding=0, dilation=1):
        """Differentiable channels-first Conv1D with a Python-op fallback."""
        weight = as_grad_tensor(weight)
        bias_tensor = as_grad_tensor(bias) if bias is not None else None
        input_shape = self.shape()
        squeeze_batch = len(input_shape) == 2
        if squeeze_batch:
            channels, length = input_shape
            batches = 1
            source = self.reshape([1, channels, length])
        elif len(input_shape) == 3:
            batches, channels, length = input_shape
            source = self
        else:
            raise RuntimeErrorUray("conv1d ожидает вход [C,L] или [N,C,L]")
        weight_shape = weight.shape()
        if len(weight_shape) != 3:
            raise RuntimeErrorUray(
                "conv1d: веса должны иметь форму [out_channels,in_channels,kernel]"
            )
        out_channels, weight_channels, kernel_size = weight_shape
        if (
            batches <= 0 or channels <= 0 or length <= 0
            or out_channels <= 0 or kernel_size <= 0
            or channels != weight_channels
        ):
            raise RuntimeErrorUray("conv1d: некорректные размеры входа или весов")
        if (
            not isinstance(stride, int) or isinstance(stride, bool) or stride <= 0
            or not isinstance(padding, int) or isinstance(padding, bool)
            or padding < 0
            or not isinstance(dilation, int) or isinstance(dilation, bool)
            or dilation <= 0
        ):
            raise RuntimeErrorUray(
                "conv1d: stride и dilation должны быть >0, padding >=0"
            )
        if bias_tensor is not None and bias_tensor.shape() != [out_channels]:
            raise RuntimeErrorUray(
                "conv1d: bias должен иметь форму [out_channels]"
            )
        effective_kernel = dilation * (kernel_size - 1) + 1
        output_length = (
            length + 2 * padding - effective_kernel
        ) // stride + 1
        if output_length <= 0:
            raise RuntimeErrorUray("conv1d: ядро больше дополненного входа")

        native = get_native()
        if native is not None and get_numpy() is None:
            native_input = self._data
            if squeeze_batch and isinstance(
                native_input, NativeTensorBuffer
            ):
                native_input = native_input.reshape([1, channels, length])
            elif squeeze_batch:
                native_input = [self.data]
            output_data, context = native.conv1d_forward(
                native_input,
                weight._data,
                bias_tensor._data if bias_tensor is not None else None,
                stride,
                padding,
                dilation,
                as_buffer=True,
            )
            if squeeze_batch:
                output_data = output_data.reshape(
                    [out_channels, output_length]
                )
            parents = (
                (self, weight)
                if bias_tensor is None
                else (self, weight, bias_tensor)
            )

            def backward(gradient):
                grad_batches = gradient
                if squeeze_batch and isinstance(
                    grad_batches, NativeTensorBuffer
                ):
                    grad_batches = grad_batches.reshape(
                        [1] + list(grad_batches.shape)
                    )
                elif squeeze_batch:
                    grad_batches = [grad_batches]
                values = native.conv1d_backward(
                    context,
                    grad_batches,
                    bias_tensor is not None,
                    as_buffer=True,
                )
                grad_input = values[0]
                if squeeze_batch and isinstance(
                    grad_input, NativeTensorBuffer
                ):
                    grad_input = grad_input.reshape(self.shape())
                elif squeeze_batch:
                    grad_input = grad_input[0]
                return (grad_input,) + values[1:]

            return self._result_owned(output_data, parents, backward)

        if padding:
            zero = as_grad_tensor([[0.0] * channels for _ in range(batches)])
            padded_steps = [zero] * padding
            padded_steps.extend(
                source.index_select([position], axis=2).reshape(
                    [batches, channels]
                )
                for position in range(length)
            )
            padded_steps.extend([zero] * padding)
            padded = GradTensor.stack(padded_steps, axis=2)
        else:
            padded = source

        kernels = [
            weight.index_select([kernel_index], axis=2).reshape(
                [out_channels, channels]
            ).transpose()
            for kernel_index in range(kernel_size)
        ]
        output_steps = []
        for output_position in range(output_length):
            value = None
            start = output_position * stride
            for kernel_index, kernel in enumerate(kernels):
                sample = padded.index_select(
                    [start + kernel_index * dilation], axis=2
                ).reshape([batches, channels])
                contribution = sample.matmul(kernel)
                value = (
                    contribution
                    if value is None else value.add(contribution)
                )
            if bias_tensor is not None:
                value = value.add(bias_tensor)
            output_steps.append(value)
        output = GradTensor.stack(output_steps, axis=2)
        if squeeze_batch:
            output = output.reshape([out_channels, output_length])
        return output

    def max_pool1d(self, kernel_size=2, stride=None):
        if stride is None:
            stride = kernel_size
        if (
            not isinstance(kernel_size, int)
            or isinstance(kernel_size, bool)
            or kernel_size <= 0
            or not isinstance(stride, int)
            or isinstance(stride, bool)
            or stride <= 0
        ):
            raise RuntimeErrorUray("max_pool1d: kernel и stride должны быть >0")
        original_shape = self.shape()
        squeeze_batch = len(original_shape) == 2
        if squeeze_batch:
            x_data = [self.data]
            batches, channels, length = [1] + original_shape
        elif len(original_shape) == 3:
            x_data = self.data
            batches, channels, length = original_shape
        else:
            raise RuntimeErrorUray("max_pool1d ожидает вход [C,L] или [N,C,L]")
        output_length = (length - kernel_size) // stride + 1
        if output_length <= 0:
            raise RuntimeErrorUray("max_pool1d: окно больше входа")

        native = get_native()
        if native is not None:
            output_data, context = native.max_pool1d_forward(
                x_data, kernel_size, stride
            )

            def backward(grad):
                grad_batches = [grad] if squeeze_batch else grad
                grad_input = native.max_pool1d_backward(context, grad_batches)
                return (grad_input[0] if squeeze_batch else grad_input,)
        else:
            output_data = [
                [[0.0] * output_length for _ in range(channels)]
                for _ in range(batches)
            ]
            indices = [
                [[0] * output_length for _ in range(channels)]
                for _ in range(batches)
            ]
            for batch in range(batches):
                for channel in range(channels):
                    for out_position in range(output_length):
                        start = out_position * stride
                        best_index = 0
                        best_value = x_data[batch][channel][start]
                        for kernel_index in range(1, kernel_size):
                            value = x_data[batch][channel][start + kernel_index]
                            if value > best_value:
                                best_value = value
                                best_index = kernel_index
                        output_data[batch][channel][out_position] = best_value
                        indices[batch][channel][out_position] = best_index

            def backward(grad):
                grad_batches = [grad] if squeeze_batch else grad
                grad_input = _zeros_like(x_data)
                for batch in range(batches):
                    for channel in range(channels):
                        for out_position in range(output_length):
                            input_position = (
                                out_position * stride
                                + indices[batch][channel][out_position]
                            )
                            grad_input[batch][channel][input_position] += (
                                grad_batches[batch][channel][out_position]
                            )
                return (grad_input[0] if squeeze_batch else grad_input,)

        if squeeze_batch:
            output_data = output_data[0]
        return self._result_owned(output_data, (self,), backward)

    def avg_pool1d(self, kernel_size=2, stride=None):
        if stride is None:
            stride = kernel_size
        if (
            not isinstance(kernel_size, int)
            or isinstance(kernel_size, bool)
            or kernel_size <= 0
            or not isinstance(stride, int)
            or isinstance(stride, bool)
            or stride <= 0
        ):
            raise RuntimeErrorUray("avg_pool1d: kernel и stride должны быть >0")
        original_shape = self.shape()
        squeeze_batch = len(original_shape) == 2
        if squeeze_batch:
            x_data = [self.data]
            batches, channels, length = [1] + original_shape
        elif len(original_shape) == 3:
            x_data = self.data
            batches, channels, length = original_shape
        else:
            raise RuntimeErrorUray("avg_pool1d ожидает вход [C,L] или [N,C,L]")
        if batches <= 0 or channels <= 0 or length <= 0:
            raise RuntimeErrorUray("avg_pool1d требует непустые размеры")
        output_length = (length - kernel_size) // stride + 1
        if output_length <= 0:
            raise RuntimeErrorUray("avg_pool1d: окно больше входа")

        native = get_native()
        if native is not None:
            output_data, context = native.avg_pool1d_forward(
                x_data, kernel_size, stride
            )

            def backward(grad):
                grad_batches = [grad] if squeeze_batch else grad
                grad_input = native.avg_pool1d_backward(context, grad_batches)
                return (grad_input[0] if squeeze_batch else grad_input,)
        else:
            output_data = [
                [[0.0] * output_length for _ in range(channels)]
                for _ in range(batches)
            ]
            for batch in range(batches):
                for channel in range(channels):
                    for out_position in range(output_length):
                        start = out_position * stride
                        total = 0.0
                        for kernel_index in range(kernel_size):
                            total += x_data[batch][channel][
                                start + kernel_index
                            ]
                        output_data[batch][channel][out_position] = (
                            total / kernel_size
                        )

            def backward(grad):
                grad_batches = [grad] if squeeze_batch else grad
                grad_input = _zeros_like(x_data)
                scale = 1.0 / kernel_size
                for batch in range(batches):
                    for channel in range(channels):
                        for out_position in range(output_length):
                            contribution = (
                                grad_batches[batch][channel][out_position]
                                * scale
                            )
                            start = out_position * stride
                            for kernel_index in range(kernel_size):
                                grad_input[batch][channel][
                                    start + kernel_index
                                ] += contribution
                return (grad_input[0] if squeeze_batch else grad_input,)

        if squeeze_batch:
            output_data = output_data[0]
        return self._result_owned(output_data, (self,), backward)

    def upsample_nearest1d(self, scale_factor):
        numpy = get_numpy()
        native = get_native()
        input_shape = self.shape()
        squeeze_batch = len(input_shape) == 2
        if squeeze_batch:
            batches, channels, length = (1,) + tuple(input_shape)
            input_data = None if native is not None else [self.data]
        elif len(input_shape) == 3:
            batches, channels, length = input_shape
            input_data = None if native is not None else self.data
        else:
            raise RuntimeErrorUray(
                "upsample_nearest1d ожидает вход [C,L] или [N,C,L]"
            )
        if (
            not isinstance(scale_factor, int) or isinstance(scale_factor, bool)
            or scale_factor <= 0 or min(batches, channels, length) <= 0
        ):
            raise RuntimeErrorUray(
                "upsample_nearest1d: scale_factor и размеры должны быть "
                "положительными целыми"
            )
        scale = scale_factor
        if numpy is not None:
            x_array = numpy.asarray(input_data, dtype=float)
            output_data = _array_to_data(
                numpy.repeat(x_array, scale, axis=-1)
            )

            def backward(grad):
                grad_array = numpy.asarray(grad, dtype=float)
                grad_input = grad_array.reshape(
                    (batches, channels, length, scale)
                ).sum(axis=-1)
                return (
                    _array_to_data(
                        grad_input[0] if squeeze_batch else grad_input
                    ),
                )
        elif native is not None:
            native_input = self._data
            if squeeze_batch:
                native_input = (
                    native_input.reshape([1] + input_shape)
                    if isinstance(native_input, NativeTensorBuffer)
                    else [native_input]
                )
            output_data, context = native.upsample_nearest1d_forward(
                native_input, scale, as_buffer=True
            )

            def backward(grad):
                grad_batches = (
                    grad.reshape([1] + list(grad.shape))
                    if squeeze_batch and isinstance(grad, NativeTensorBuffer)
                    else [grad] if squeeze_batch else grad
                )
                grad_input = native.upsample_nearest1d_backward(
                    context, grad_batches, as_buffer=True
                )
                if squeeze_batch and isinstance(grad_input, NativeTensorBuffer):
                    grad_input = grad_input.reshape(self.shape())
                elif squeeze_batch:
                    grad_input = grad_input[0]
                return (grad_input,)
        else:
            x_batches = [self.data] if squeeze_batch else self.data
            output_data = [
                [
                    [
                        value
                        for value in sequence
                        for _ in range(scale)
                    ]
                    for sequence in sample
                ]
                for sample in x_batches
            ]

            def backward(grad):
                grad_batches = [grad] if squeeze_batch else grad
                grad_input = _zeros_like(x_batches)
                for batch in range(batches):
                    for channel in range(channels):
                        for position in range(length):
                            grad_input[batch][channel][position] = sum(
                                grad_batches[batch][channel][
                                    position * scale + offset
                                ]
                                for offset in range(scale)
                            )
                return (grad_input[0] if squeeze_batch else grad_input,)
        if squeeze_batch and isinstance(output_data, NativeTensorBuffer):
            output_data = output_data.reshape(output_data.shape[1:])
        elif squeeze_batch:
            output_data = output_data[0]
        return self._result_owned(output_data, (self,), backward)

    def upsample_trilinear3d(self, scale_factor, align_corners=False):
        numpy = get_numpy()
        native = get_native()
        input_shape = self.shape()
        squeeze_batch = len(input_shape) == 4
        if squeeze_batch:
            batches, channels, depth, height, width = (1,) + tuple(input_shape)
            input_data = None if native is not None else [self.data]
        elif len(input_shape) == 5:
            batches, channels, depth, height, width = input_shape
            input_data = None if native is not None else self.data
        else:
            raise RuntimeErrorUray(
                "upsample_trilinear3d ожидает CDHW или NCDHW"
            )
        if isinstance(scale_factor, int) and not isinstance(scale_factor, bool):
            scale_d = scale_h = scale_w = scale_factor
        elif (
            isinstance(scale_factor, (list, tuple))
            and len(scale_factor) == 3
        ):
            scale_d, scale_h, scale_w = scale_factor
        else:
            raise RuntimeErrorUray(
                "upsample_trilinear3d: scale_factor должен быть целым числом "
                "или тройкой [scale_d, scale_h, scale_w]"
            )
        scales = (scale_d, scale_h, scale_w)
        if (
            min(batches, channels, depth, height, width) <= 0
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
        out_d, out_h, out_w = (
            depth * scale_d, height * scale_h, width * scale_w
        )

        def axis_coords(index, input_size, output_size):
            if align_corners:
                source = (
                    0.0 if output_size <= 1 else
                    index * (input_size - 1) / (output_size - 1)
                )
            else:
                source = max(
                    0.0,
                    min(
                        (index + 0.5) * input_size / output_size - 0.5,
                        float(input_size - 1),
                    ),
                )
            low = int(source)
            high = min(low + 1, input_size - 1)
            return low, high, source - low

        def neighbors(od, oh, ow):
            d0, d1, wd = axis_coords(od, depth, out_d)
            h0, h1, wh = axis_coords(oh, height, out_h)
            w0, w1, ww = axis_coords(ow, width, out_w)
            for id_, weight_d in ((d0, 1.0 - wd), (d1, wd)):
                for ih, weight_h in ((h0, 1.0 - wh), (h1, wh)):
                    for iw, weight_w in ((w0, 1.0 - ww), (w1, ww)):
                        yield id_, ih, iw, weight_d * weight_h * weight_w

        if numpy is not None:
            x_array = numpy.asarray(input_data, dtype=float)
            output = numpy.zeros(
                (batches, channels, out_d, out_h, out_w), dtype=float
            )
            for od in range(out_d):
                for oh in range(out_h):
                    for ow in range(out_w):
                        for id_, ih, iw, weight in neighbors(od, oh, ow):
                            output[:, :, od, oh, ow] += (
                                x_array[:, :, id_, ih, iw] * weight
                            )
            output_data = _array_to_data(output)

            def backward(grad):
                grad_array = numpy.asarray(grad, dtype=float)
                grad_input = numpy.zeros_like(x_array)
                for od in range(out_d):
                    for oh in range(out_h):
                        for ow in range(out_w):
                            value = grad_array[:, :, od, oh, ow]
                            for id_, ih, iw, weight in neighbors(od, oh, ow):
                                grad_input[:, :, id_, ih, iw] += value * weight
                values = (
                    _array_to_data(
                        grad_input[0] if squeeze_batch else grad_input
                    )
                )
                return (values,)
        elif native is not None:
            native_input = self._data
            if squeeze_batch:
                native_input = (
                    native_input.reshape([1] + input_shape)
                    if isinstance(native_input, NativeTensorBuffer)
                    else [native_input]
                )
            output_data, context = native.upsample_trilinear3d_forward(
                native_input, scale_d, scale_h, scale_w,
                align_corners, as_buffer=True,
            )

            def backward(grad):
                grad_batches = (
                    grad.reshape([1] + list(grad.shape))
                    if squeeze_batch and isinstance(grad, NativeTensorBuffer)
                    else [grad] if squeeze_batch else grad
                )
                grad_input = native.upsample_trilinear3d_backward(
                    context, grad_batches, as_buffer=True
                )
                if squeeze_batch and isinstance(grad_input, NativeTensorBuffer):
                    grad_input = grad_input.reshape(self.shape())
                elif squeeze_batch:
                    grad_input = grad_input[0]
                return (grad_input,)
        else:
            x_batches = [self.data] if squeeze_batch else self.data
            output_data = [
                [
                    [
                        [[0.0] * out_w for _ in range(out_h)]
                        for _ in range(out_d)
                    ]
                    for _ in range(channels)
                ]
                for _ in range(batches)
            ]
            for batch in range(batches):
                for channel in range(channels):
                    for od in range(out_d):
                        for oh in range(out_h):
                            for ow in range(out_w):
                                output_data[batch][channel][od][oh][ow] = sum(
                                    x_batches[batch][channel][id_][ih][iw] * weight
                                    for id_, ih, iw, weight in neighbors(od, oh, ow)
                                )

            def backward(grad):
                grad_batches = [grad] if squeeze_batch else grad
                grad_input = _zeros_like(x_batches)
                for batch in range(batches):
                    for channel in range(channels):
                        for od in range(out_d):
                            for oh in range(out_h):
                                for ow in range(out_w):
                                    value = grad_batches[batch][channel][od][oh][ow]
                                    for id_, ih, iw, weight in neighbors(od, oh, ow):
                                        grad_input[batch][channel][id_][ih][iw] += (
                                            value * weight
                                        )
                return (grad_input[0] if squeeze_batch else grad_input,)
        if squeeze_batch and isinstance(output_data, NativeTensorBuffer):
            output_data = output_data.reshape(output_data.shape[1:])
        elif squeeze_batch:
            output_data = output_data[0]
        return self._result_owned(output_data, (self,), backward)

    def upsample_nearest3d(self, scale_factor):
        numpy = get_numpy()
        native = get_native()
        input_shape = self.shape()
        squeeze_batch = len(input_shape) == 4
        if squeeze_batch:
            batches, channels, depth, height, width = (1,) + tuple(input_shape)
            input_data = None if native is not None else [self.data]
        elif len(input_shape) == 5:
            batches, channels, depth, height, width = input_shape
            input_data = None if native is not None else self.data
        else:
            raise RuntimeErrorUray(
                "upsample_nearest3d ожидает CDHW или NCDHW"
            )
        if isinstance(scale_factor, int) and not isinstance(scale_factor, bool):
            scale_d = scale_h = scale_w = scale_factor
        elif (
            isinstance(scale_factor, (list, tuple))
            and len(scale_factor) == 3
        ):
            scale_d, scale_h, scale_w = scale_factor
        else:
            raise RuntimeErrorUray(
                "upsample_nearest3d: scale_factor должен быть целым числом "
                "или тройкой [scale_d, scale_h, scale_w]"
            )
        scales = (scale_d, scale_h, scale_w)
        if (
            min(batches, channels, depth, height, width) <= 0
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
        out_d, out_h, out_w = (
            depth * scale_d, height * scale_h, width * scale_w
        )
        if numpy is not None:
            x_array = numpy.asarray(input_data, dtype=float)
            output = numpy.repeat(
                numpy.repeat(
                    numpy.repeat(x_array, scale_d, axis=-3),
                    scale_h, axis=-2,
                ),
                scale_w, axis=-1,
            )
            output_data = _array_to_data(output)

            def backward(grad):
                grad_array = numpy.asarray(grad, dtype=float).reshape(
                    (
                        batches, channels, depth, scale_d,
                        height, scale_h, width, scale_w,
                    )
                )
                grad_input = grad_array.sum(axis=(3, 5, 7))
                return (
                    _array_to_data(
                        grad_input[0] if squeeze_batch else grad_input
                    ),
                )
        elif native is not None:
            native_input = self._data
            if squeeze_batch:
                native_input = (
                    native_input.reshape([1] + input_shape)
                    if isinstance(native_input, NativeTensorBuffer)
                    else [native_input]
                )
            output_data, context = native.upsample_nearest3d_forward(
                native_input, scale_d, scale_h, scale_w, as_buffer=True
            )

            def backward(grad):
                grad_batches = (
                    grad.reshape([1] + list(grad.shape))
                    if squeeze_batch and isinstance(grad, NativeTensorBuffer)
                    else [grad] if squeeze_batch else grad
                )
                grad_input = native.upsample_nearest3d_backward(
                    context, grad_batches, as_buffer=True
                )
                if squeeze_batch and isinstance(grad_input, NativeTensorBuffer):
                    grad_input = grad_input.reshape(self.shape())
                elif squeeze_batch:
                    grad_input = grad_input[0]
                return (grad_input,)
        else:
            x_batches = [self.data] if squeeze_batch else self.data
            output_data = []
            for batch in range(batches):
                batch_data = []
                for channel in range(channels):
                    planes = []
                    for id_ in range(depth):
                        for _ in range(scale_d):
                            rows = []
                            for ih in range(height):
                                for _ in range(scale_h):
                                    row = []
                                    for iw in range(width):
                                        row.extend(
                                            [x_batches[batch][channel][id_][ih][iw]]
                                            * scale_w
                                        )
                                    rows.append(row)
                            planes.append(rows)
                    batch_data.append(planes)
                output_data.append(batch_data)

            def backward(grad):
                grad_batches = [grad] if squeeze_batch else grad
                grad_input = _zeros_like(x_batches)
                for batch in range(batches):
                    for channel in range(channels):
                        for id_ in range(depth):
                            for ih in range(height):
                                for iw in range(width):
                                    total = 0.0
                                    for sd in range(scale_d):
                                        for sh in range(scale_h):
                                            for sw in range(scale_w):
                                                total += grad_batches[batch][channel][
                                                    id_ * scale_d + sd
                                                ][ih * scale_h + sh][
                                                    iw * scale_w + sw
                                                ]
                                    grad_input[batch][channel][id_][ih][iw] = total
                return (grad_input[0] if squeeze_batch else grad_input,)
        if squeeze_batch and isinstance(output_data, NativeTensorBuffer):
            output_data = output_data.reshape(output_data.shape[1:])
        elif squeeze_batch:
            output_data = output_data[0]
        return self._result_owned(output_data, (self,), backward)

    def upsample_bilinear2d(self, scale_factor, align_corners=False):
        numpy = get_numpy()
        native = get_native()
        input_shape = self.shape()
        squeeze_batch = len(input_shape) == 3
        if squeeze_batch:
            batches, channels, height, width = (1,) + tuple(input_shape)
            input_data = None if native is not None else [self.data]
        elif len(input_shape) == 4:
            batches, channels, height, width = input_shape
            input_data = None if native is not None else self.data
        else:
            raise RuntimeErrorUray(
                "upsample_bilinear2d ожидает вход [C,H,W] или [N,C,H,W]"
            )
        if isinstance(scale_factor, int) and not isinstance(scale_factor, bool):
            scale_h = scale_w = scale_factor
        elif (
            isinstance(scale_factor, (list, tuple))
            and len(scale_factor) == 2
        ):
            scale_h, scale_w = scale_factor
        else:
            raise RuntimeErrorUray(
                "upsample_bilinear2d: scale_factor должен быть целым числом "
                "или парой [scale_h, scale_w]"
            )
        if (
            min(batches, channels, height, width) <= 0
            or any(
                not isinstance(scale, int) or isinstance(scale, bool)
                or scale <= 0
                for scale in (scale_h, scale_w)
            )
            or not isinstance(align_corners, bool)
        ):
            raise RuntimeErrorUray(
                "upsample_bilinear2d: масштабы должны быть >0, "
                "align_corners должен быть bool"
            )
        out_h, out_w = height * scale_h, width * scale_w

        def coordinates(out_y, out_x):
            if align_corners:
                source_y = (
                    0.0 if out_h <= 1 else
                    out_y * (height - 1) / (out_h - 1)
                )
                source_x = (
                    0.0 if out_w <= 1 else
                    out_x * (width - 1) / (out_w - 1)
                )
            else:
                source_y = max(
                    0.0,
                    min(
                        (out_y + 0.5) * height / out_h - 0.5,
                        float(height - 1),
                    ),
                )
                source_x = max(
                    0.0,
                    min(
                        (out_x + 0.5) * width / out_w - 0.5,
                        float(width - 1),
                    ),
                )
            y0, x0 = int(source_y), int(source_x)
            y1, x1 = min(y0 + 1, height - 1), min(x0 + 1, width - 1)
            return y0, y1, x0, x1, source_y - y0, source_x - x0

        if numpy is not None:
            x_array = numpy.asarray(input_data, dtype=float)
            output = numpy.zeros(
                (batches, channels, out_h, out_w), dtype=float
            )
            for out_y in range(out_h):
                for out_x in range(out_w):
                    y0, y1, x0, x1, wy, wx = coordinates(out_y, out_x)
                    top = (
                        x_array[:, :, y0, x0] * (1.0 - wx)
                        + x_array[:, :, y0, x1] * wx
                    )
                    bottom = (
                        x_array[:, :, y1, x0] * (1.0 - wx)
                        + x_array[:, :, y1, x1] * wx
                    )
                    output[:, :, out_y, out_x] = (
                        top * (1.0 - wy) + bottom * wy
                    )
            output_data = _array_to_data(output)

            def backward(grad):
                grad_array = numpy.asarray(grad, dtype=float)
                grad_input = numpy.zeros_like(x_array)
                for out_y in range(out_h):
                    for out_x in range(out_w):
                        y0, y1, x0, x1, wy, wx = coordinates(out_y, out_x)
                        value = grad_array[:, :, out_y, out_x]
                        grad_input[:, :, y0, x0] += value * (1.0 - wy) * (1.0 - wx)
                        grad_input[:, :, y0, x1] += value * (1.0 - wy) * wx
                        grad_input[:, :, y1, x0] += value * wy * (1.0 - wx)
                        grad_input[:, :, y1, x1] += value * wy * wx
                values = (
                    _array_to_data(
                        grad_input[0] if squeeze_batch else grad_input
                    )
                )
                return (values,)
        elif native is not None:
            native_input = self._data
            if squeeze_batch:
                native_input = (
                    native_input.reshape([1] + input_shape)
                    if isinstance(native_input, NativeTensorBuffer)
                    else [native_input]
                )
            output_data, context = native.upsample_bilinear2d_forward(
                native_input, scale_h, scale_w, align_corners, as_buffer=True
            )

            def backward(grad):
                grad_batches = (
                    grad.reshape([1] + list(grad.shape))
                    if squeeze_batch and isinstance(grad, NativeTensorBuffer)
                    else [grad] if squeeze_batch else grad
                )
                grad_input = native.upsample_bilinear2d_backward(
                    context, grad_batches, as_buffer=True
                )
                if squeeze_batch and isinstance(grad_input, NativeTensorBuffer):
                    grad_input = grad_input.reshape(self.shape())
                elif squeeze_batch:
                    grad_input = grad_input[0]
                return (grad_input,)
        else:
            x_batches = [self.data] if squeeze_batch else self.data
            output_data = [
                [
                    [[0.0] * out_w for _ in range(out_h)]
                    for _ in range(channels)
                ]
                for _ in range(batches)
            ]
            for batch in range(batches):
                for channel in range(channels):
                    for out_y in range(out_h):
                        for out_x in range(out_w):
                            y0, y1, x0, x1, wy, wx = coordinates(out_y, out_x)
                            top = (
                                x_batches[batch][channel][y0][x0] * (1.0 - wx)
                                + x_batches[batch][channel][y0][x1] * wx
                            )
                            bottom = (
                                x_batches[batch][channel][y1][x0] * (1.0 - wx)
                                + x_batches[batch][channel][y1][x1] * wx
                            )
                            output_data[batch][channel][out_y][out_x] = (
                                top * (1.0 - wy) + bottom * wy
                            )

            def backward(grad):
                grad_batches = [grad] if squeeze_batch else grad
                grad_input = _zeros_like(x_batches)
                for batch in range(batches):
                    for channel in range(channels):
                        for out_y in range(out_h):
                            for out_x in range(out_w):
                                y0, y1, x0, x1, wy, wx = coordinates(out_y, out_x)
                                value = grad_batches[batch][channel][out_y][out_x]
                                grad_input[batch][channel][y0][x0] += (
                                    value * (1.0 - wy) * (1.0 - wx)
                                )
                                grad_input[batch][channel][y0][x1] += (
                                    value * (1.0 - wy) * wx
                                )
                                grad_input[batch][channel][y1][x0] += (
                                    value * wy * (1.0 - wx)
                                )
                                grad_input[batch][channel][y1][x1] += (
                                    value * wy * wx
                                )
                return (grad_input[0] if squeeze_batch else grad_input,)
        if squeeze_batch and isinstance(output_data, NativeTensorBuffer):
            output_data = output_data.reshape(output_data.shape[1:])
        elif squeeze_batch:
            output_data = output_data[0]
        return self._result_owned(output_data, (self,), backward)

    def upsample_nearest2d(self, scale_factor):
        numpy = get_numpy()
        native = get_native()
        input_shape = self.shape()
        squeeze_batch = len(input_shape) == 3
        if squeeze_batch:
            batches, channels, height, width = (1,) + tuple(input_shape)
            input_data = None if native is not None else [self.data]
        elif len(input_shape) == 4:
            batches, channels, height, width = input_shape
            input_data = None if native is not None else self.data
        else:
            raise RuntimeErrorUray(
                "upsample_nearest2d ожидает вход [C,H,W] или [N,C,H,W]"
            )
        if isinstance(scale_factor, int) and not isinstance(scale_factor, bool):
            scale_h = scale_w = scale_factor
        elif (
            isinstance(scale_factor, (list, tuple))
            and len(scale_factor) == 2
        ):
            scale_h, scale_w = scale_factor
        else:
            raise RuntimeErrorUray(
                "upsample_nearest2d: scale_factor должен быть целым числом "
                "или парой [scale_h, scale_w]"
            )
        if (
            min(batches, channels, height, width) <= 0
            or not isinstance(scale_h, int) or isinstance(scale_h, bool)
            or scale_h <= 0
            or not isinstance(scale_w, int) or isinstance(scale_w, bool)
            or scale_w <= 0
        ):
            raise RuntimeErrorUray(
                "upsample_nearest2d: масштабы должны быть положительными целыми"
            )
        output_shape = [
            batches, channels, height * scale_h, width * scale_w
        ]
        if numpy is not None:
            x_array = numpy.asarray(input_data, dtype=float)
            output = numpy.repeat(
                numpy.repeat(x_array, scale_h, axis=-2), scale_w, axis=-1
            )
            output_data = _array_to_data(output)

            def backward(grad):
                grad_array = numpy.asarray(grad, dtype=float)
                reshaped = grad_array.reshape(
                    (batches, channels, height, scale_h, width, scale_w)
                )
                grad_input = reshaped.sum(axis=(3, 5))
                values = _array_to_data(
                    grad_input[0] if squeeze_batch else grad_input
                )
                return (values,)
        elif native is not None:
            native_input = self._data
            if squeeze_batch:
                if isinstance(native_input, NativeTensorBuffer):
                    native_input = native_input.reshape([1] + input_shape)
                else:
                    native_input = [native_input]
            output_data, context = native.upsample_nearest2d_forward(
                native_input, scale_h, scale_w, as_buffer=True
            )

            def backward(grad):
                if squeeze_batch and isinstance(grad, NativeTensorBuffer):
                    grad_batches = grad.reshape([1] + list(grad.shape))
                else:
                    grad_batches = [grad] if squeeze_batch else grad
                grad_input = native.upsample_nearest2d_backward(
                    context, grad_batches, as_buffer=True
                )
                if squeeze_batch and isinstance(grad_input, NativeTensorBuffer):
                    grad_input = grad_input.reshape(self.shape())
                elif squeeze_batch:
                    grad_input = grad_input[0]
                return (grad_input,)
        else:
            x_batches = [self.data] if squeeze_batch else self.data
            output_data = []
            for batch in range(batches):
                batch_data = []
                for channel in range(channels):
                    rows = []
                    for ih in range(height):
                        row_group = []
                        for _ in range(scale_h):
                            row = []
                            for iw in range(width):
                                row.extend(
                                    [x_batches[batch][channel][ih][iw]]
                                    * scale_w
                                )
                            row_group.append(row)
                        rows.extend(row_group)
                    batch_data.append(rows)
                output_data.append(batch_data)

            def backward(grad):
                grad_batches = [grad] if squeeze_batch else grad
                grad_input = _zeros_like(x_batches)
                for batch in range(batches):
                    for channel in range(channels):
                        for ih in range(height):
                            for iw in range(width):
                                total = 0.0
                                for sh in range(scale_h):
                                    for sw in range(scale_w):
                                        total += grad_batches[batch][channel][
                                            ih * scale_h + sh
                                        ][iw * scale_w + sw]
                                grad_input[batch][channel][ih][iw] = total
                return (grad_input[0] if squeeze_batch else grad_input,)

        if squeeze_batch and isinstance(output_data, NativeTensorBuffer):
            output_data = output_data.reshape(output_data.shape[1:])
        elif squeeze_batch:
            output_data = output_data[0]
        return self._result_owned(output_data, (self,), backward)

    def max_pool2d(self, kernel_size=2, stride=None):
        if stride is None:
            stride = kernel_size
        if (
            not isinstance(kernel_size, int) or isinstance(kernel_size, bool) or kernel_size <= 0
            or not isinstance(stride, int) or isinstance(stride, bool) or stride <= 0
        ):
            raise RuntimeErrorUray("max_pool2d: kernel и stride должны быть >0")
        original_shape = self.shape()
        squeeze_batch = len(original_shape) == 3
        if squeeze_batch:
            x_data = [self.data]
            n, channels, height, width = [1] + original_shape
        elif len(original_shape) == 4:
            x_data = self.data
            n, channels, height, width = original_shape
        else:
            raise RuntimeErrorUray("max_pool2d ожидает вход CHW или NCHW")
        out_h = (height - kernel_size) // stride + 1
        out_w = (width - kernel_size) // stride + 1
        if out_h <= 0 or out_w <= 0:
            raise RuntimeErrorUray("max_pool2d: окно больше входного изображения")
        np = get_numpy()
        native = get_native()
        if np is not None:
            array = np.asarray(x_data, dtype=float)
            windows = np.lib.stride_tricks.sliding_window_view(
                array, (kernel_size, kernel_size), axis=(2, 3)
            )[:, :, ::stride, ::stride, :, :]
            flat = windows.reshape(n, channels, out_h, out_w, -1)
            indices = np.argmax(flat, axis=-1)
            output = np.max(flat, axis=-1)
            output_data = _array_to_data(output)

            def backward(grad):
                grad_array = np.asarray(grad, dtype=float)
                grad_input = np.zeros_like(array)
                ni, ci, hi, wi = np.indices(indices.shape)
                rows = hi * stride + indices // kernel_size
                cols = wi * stride + indices % kernel_size
                np.add.at(grad_input, (ni, ci, rows, cols), grad_array)
                return (_array_to_data(
                    grad_input[0] if squeeze_batch else grad_input
                ),)
        elif native is not None:
            output_data, context = native.max_pool2d_forward(
                x_data, kernel_size, stride
            )

            def backward(grad):
                grad_batches = [grad] if squeeze_batch else grad
                grad_input = native.max_pool2d_backward(context, grad_batches)
                return (grad_input[0] if squeeze_batch else grad_input,)
        else:
            output_data = [
                [
                    [[0.0] * out_w for _ in range(out_h)]
                    for _ in range(channels)
                ]
                for _ in range(n)
            ]
            indices = [
                [
                    [[(0, 0)] * out_w for _ in range(out_h)]
                    for _ in range(channels)
                ]
                for _ in range(n)
            ]
            for batch in range(n):
                for channel in range(channels):
                    for oh in range(out_h):
                        for ow in range(out_w):
                            window = [
                                x_data[batch][channel][oh * stride + kh][ow * stride + kw]
                                for kh in range(kernel_size)
                                for kw in range(kernel_size)
                            ]
                            best = max(range(len(window)), key=window.__getitem__)
                            output_data[batch][channel][oh][ow] = window[best]
                            indices[batch][channel][oh][ow] = (
                                best // kernel_size, best % kernel_size
                            )

            def backward(grad):
                grad_input = _zeros_like(x_data)
                grad_batches = [grad] if squeeze_batch else grad
                for batch in range(n):
                    for channel in range(channels):
                        for oh in range(out_h):
                            for ow in range(out_w):
                                kh, kw = indices[batch][channel][oh][ow]
                                grad_input[batch][channel][oh * stride + kh][ow * stride + kw] += (
                                    grad_batches[batch][channel][oh][ow]
                                )
                return (grad_input[0] if squeeze_batch else grad_input,)
        if squeeze_batch:
            output_data = output_data[0]
        return self._result_owned(output_data, (self,), backward)

    def avg_pool2d(self, kernel_size=2, stride=None):
        if stride is None:
            stride = kernel_size
        if (
            not isinstance(kernel_size, int)
            or isinstance(kernel_size, bool)
            or kernel_size <= 0
            or not isinstance(stride, int)
            or isinstance(stride, bool)
            or stride <= 0
        ):
            raise RuntimeErrorUray("avg_pool2d: kernel и stride должны быть >0")
        original_shape = self.shape()
        squeeze_batch = len(original_shape) == 3
        if squeeze_batch:
            x_data = [self.data]
            batches, channels, height, width = [1] + original_shape
        elif len(original_shape) == 4:
            x_data = self.data
            batches, channels, height, width = original_shape
        else:
            raise RuntimeErrorUray("avg_pool2d ожидает вход CHW или NCHW")
        if batches <= 0 or channels <= 0 or height <= 0 or width <= 0:
            raise RuntimeErrorUray("avg_pool2d требует непустые размеры")
        out_h = (height - kernel_size) // stride + 1
        out_w = (width - kernel_size) // stride + 1
        if out_h <= 0 or out_w <= 0:
            raise RuntimeErrorUray("avg_pool2d: окно больше входа")

        native = get_native()
        if native is not None:
            output_data, context = native.avg_pool2d_forward(
                x_data, kernel_size, stride
            )

            def backward(grad):
                grad_batches = [grad] if squeeze_batch else grad
                grad_input = native.avg_pool2d_backward(context, grad_batches)
                return (grad_input[0] if squeeze_batch else grad_input,)
        else:
            output_data = [
                [
                    [[0.0] * out_w for _ in range(out_h)]
                    for _ in range(channels)
                ]
                for _ in range(batches)
            ]
            scale = 1.0 / (kernel_size * kernel_size)
            for batch in range(batches):
                for channel in range(channels):
                    for out_y in range(out_h):
                        start_y = out_y * stride
                        for out_x in range(out_w):
                            start_x = out_x * stride
                            total = 0.0
                            for kernel_y in range(kernel_size):
                                for kernel_x in range(kernel_size):
                                    total += x_data[batch][channel][
                                        start_y + kernel_y
                                    ][start_x + kernel_x]
                            output_data[batch][channel][out_y][out_x] = (
                                total * scale
                            )

            def backward(grad):
                grad_batches = [grad] if squeeze_batch else grad
                grad_input = _zeros_like(x_data)
                for batch in range(batches):
                    for channel in range(channels):
                        for out_y in range(out_h):
                            start_y = out_y * stride
                            for out_x in range(out_w):
                                contribution = (
                                    grad_batches[batch][channel][out_y][out_x]
                                    * scale
                                )
                                start_x = out_x * stride
                                for kernel_y in range(kernel_size):
                                    for kernel_x in range(kernel_size):
                                        grad_input[batch][channel][
                                            start_y + kernel_y
                                        ][start_x + kernel_x] += contribution
                return (grad_input[0] if squeeze_batch else grad_input,)

        if squeeze_batch:
            output_data = output_data[0]
        return self._result_owned(output_data, (self,), backward)

    def max_pool3d(self, kernel_size=2, stride=None):
        if stride is None:
            stride = kernel_size
        if (
            not isinstance(kernel_size, int) or isinstance(kernel_size, bool)
            or kernel_size <= 0 or not isinstance(stride, int)
            or isinstance(stride, bool) or stride <= 0
        ):
            raise RuntimeErrorUray("max_pool3d: kernel и stride должны быть >0")
        original_shape = self.shape()
        squeeze_batch = len(original_shape) == 4
        if squeeze_batch:
            x_data = [self.data]
            batches, channels, depth, height, width = [1] + original_shape
        elif len(original_shape) == 5:
            x_data = self.data
            batches, channels, depth, height, width = original_shape
        else:
            raise RuntimeErrorUray("max_pool3d ожидает вход CDHW или NCDHW")
        if min(batches, channels, depth, height, width) <= 0:
            raise RuntimeErrorUray("max_pool3d требует непустые размеры")
        out_d = (depth - kernel_size) // stride + 1
        out_h = (height - kernel_size) // stride + 1
        out_w = (width - kernel_size) // stride + 1
        if kernel_size > min(depth, height, width) or min(out_d, out_h, out_w) <= 0:
            raise RuntimeErrorUray("max_pool3d: окно больше входа")
        numpy = get_numpy()
        native = get_native()
        if numpy is not None:
            input_array = numpy.asarray(x_data, dtype=float)
            windows = numpy.lib.stride_tricks.sliding_window_view(
                input_array, (kernel_size, kernel_size, kernel_size),
                axis=(2, 3, 4),
            )[:, :, ::stride, ::stride, ::stride, :, :, :]
            flat = windows.reshape(
                batches, channels, out_d, out_h, out_w, kernel_size ** 3
            )
            indices = numpy.argmax(flat, axis=-1)
            output_data = _array_to_data(numpy.max(flat, axis=-1))

            def backward(grad):
                grad_array = numpy.asarray(grad, dtype=float)
                grad_input = numpy.zeros_like(input_array)
                ni, ci, zi, yi, xi = numpy.indices(indices.shape)
                offsets_d = indices // (kernel_size * kernel_size)
                offsets_h = (indices // kernel_size) % kernel_size
                offsets_w = indices % kernel_size
                numpy.add.at(
                    grad_input,
                    (
                        ni, ci,
                        zi * stride + offsets_d,
                        yi * stride + offsets_h,
                        xi * stride + offsets_w,
                    ),
                    grad_array,
                )
                result = _array_to_data(
                    grad_input[0] if squeeze_batch else grad_input
                )
                return (result,)
        elif native is not None:
            output_data, context = native.max_pool3d_forward(
                x_data, kernel_size, stride
            )

            def backward(grad):
                grad_batches = [grad] if squeeze_batch else grad
                grad_input = native.max_pool3d_backward(context, grad_batches)
                return (grad_input[0] if squeeze_batch else grad_input,)
        else:
            output_data = [
                [
                    [
                        [[0.0] * out_w for _ in range(out_h)]
                        for _ in range(out_d)
                    ]
                    for _ in range(channels)
                ]
                for _ in range(batches)
            ]
            indices = [
                [
                    [
                        [[0] * out_w for _ in range(out_h)]
                        for _ in range(out_d)
                    ]
                    for _ in range(channels)
                ]
                for _ in range(batches)
            ]
            for batch in range(batches):
                for channel in range(channels):
                    for oz in range(out_d):
                        for oy in range(out_h):
                            for ox in range(out_w):
                                start_z = oz * stride
                                start_y = oy * stride
                                start_x = ox * stride
                                best_value = x_data[batch][channel][start_z][start_y][start_x]
                                best_index = 0
                                for kz in range(kernel_size):
                                    for ky in range(kernel_size):
                                        for kx in range(kernel_size):
                                            index = (
                                                (kz * kernel_size + ky)
                                                * kernel_size + kx
                                            )
                                            value = x_data[batch][channel][
                                                start_z + kz
                                            ][start_y + ky][start_x + kx]
                                            if value > best_value:
                                                best_value = value
                                                best_index = index
                                output_data[batch][channel][oz][oy][ox] = best_value
                                indices[batch][channel][oz][oy][ox] = best_index

            def backward(grad):
                grad_input = _zeros_like(x_data)
                grad_batches = [grad] if squeeze_batch else grad
                for batch in range(batches):
                    for channel in range(channels):
                        for oz in range(out_d):
                            for oy in range(out_h):
                                for ox in range(out_w):
                                    index = indices[batch][channel][oz][oy][ox]
                                    kz = index // (kernel_size * kernel_size)
                                    ky = (index // kernel_size) % kernel_size
                                    kx = index % kernel_size
                                    grad_input[batch][channel][
                                        oz * stride + kz
                                    ][oy * stride + ky][ox * stride + kx] += (
                                        grad_batches[batch][channel][oz][oy][ox]
                                    )
                return (grad_input[0] if squeeze_batch else grad_input,)
        if squeeze_batch:
            output_data = output_data[0]
        return self._result_owned(output_data, (self,), backward)

    def avg_pool3d(self, kernel_size=2, stride=None):
        if stride is None:
            stride = kernel_size
        if (
            not isinstance(kernel_size, int) or isinstance(kernel_size, bool)
            or kernel_size <= 0 or not isinstance(stride, int)
            or isinstance(stride, bool) or stride <= 0
        ):
            raise RuntimeErrorUray("avg_pool3d: kernel и stride должны быть >0")
        original_shape = self.shape()
        squeeze_batch = len(original_shape) == 4
        if squeeze_batch:
            x_data = [self.data]
            batches, channels, depth, height, width = [1] + original_shape
        elif len(original_shape) == 5:
            x_data = self.data
            batches, channels, depth, height, width = original_shape
        else:
            raise RuntimeErrorUray("avg_pool3d ожидает вход CDHW или NCDHW")
        if min(batches, channels, depth, height, width) <= 0:
            raise RuntimeErrorUray("avg_pool3d требует непустые размеры")
        out_d = (depth - kernel_size) // stride + 1
        out_h = (height - kernel_size) // stride + 1
        out_w = (width - kernel_size) // stride + 1
        if kernel_size > min(depth, height, width) or min(out_d, out_h, out_w) <= 0:
            raise RuntimeErrorUray("avg_pool3d: окно больше входа")
        numpy = get_numpy()
        native = get_native()
        if numpy is not None:
            input_array = numpy.asarray(x_data, dtype=float)
            windows = numpy.lib.stride_tricks.sliding_window_view(
                input_array, (kernel_size, kernel_size, kernel_size),
                axis=(2, 3, 4),
            )[:, :, ::stride, ::stride, ::stride, :, :, :]
            output_data = _array_to_data(
                windows.mean(axis=(-1, -2, -3))
            )
            scale = 1.0 / (kernel_size ** 3)

            def backward(grad):
                grad_array = numpy.asarray(grad, dtype=float)
                grad_input = numpy.zeros_like(input_array)
                for kz in range(kernel_size):
                    for ky in range(kernel_size):
                        for kx in range(kernel_size):
                            grad_input[
                                :, :, kz:kz + out_d * stride:stride,
                                ky:ky + out_h * stride:stride,
                                kx:kx + out_w * stride:stride,
                            ] += grad_array * scale
                result = _array_to_data(
                    grad_input[0] if squeeze_batch else grad_input
                )
                return (result,)
        elif native is not None:
            output_data, context = native.avg_pool3d_forward(
                x_data, kernel_size, stride
            )

            def backward(grad):
                grad_batches = [grad] if squeeze_batch else grad
                grad_input = native.avg_pool3d_backward(context, grad_batches)
                return (grad_input[0] if squeeze_batch else grad_input,)
        else:
            output_data = [
                [
                    [
                        [[0.0] * out_w for _ in range(out_h)]
                        for _ in range(out_d)
                    ]
                    for _ in range(channels)
                ]
                for _ in range(batches)
            ]
            scale = 1.0 / (kernel_size ** 3)
            for batch in range(batches):
                for channel in range(channels):
                    for oz in range(out_d):
                        for oy in range(out_h):
                            for ox in range(out_w):
                                total = 0.0
                                for kz in range(kernel_size):
                                    for ky in range(kernel_size):
                                        for kx in range(kernel_size):
                                            total += x_data[batch][channel][
                                                oz * stride + kz
                                            ][oy * stride + ky][ox * stride + kx]
                                output_data[batch][channel][oz][oy][ox] = total * scale

            def backward(grad):
                grad_input = _zeros_like(x_data)
                grad_batches = [grad] if squeeze_batch else grad
                for batch in range(batches):
                    for channel in range(channels):
                        for oz in range(out_d):
                            for oy in range(out_h):
                                for ox in range(out_w):
                                    contribution = (
                                        grad_batches[batch][channel][oz][oy][ox]
                                        * scale
                                    )
                                    for kz in range(kernel_size):
                                        for ky in range(kernel_size):
                                            for kx in range(kernel_size):
                                                grad_input[batch][channel][
                                                    oz * stride + kz
                                                ][oy * stride + ky][ox * stride + kx] += contribution
                return (grad_input[0] if squeeze_batch else grad_input,)
        if squeeze_batch:
            output_data = output_data[0]
        return self._result_owned(output_data, (self,), backward)

    def batch_norm(
        self,
        weight,
        bias,
        running_mean,
        running_var,
        training=True,
        momentum=0.1,
        epsilon=1e-5,
        axis=-1,
    ):
        """Normalize each feature over every dimension except ``axis``."""
        weight = as_grad_tensor(weight)
        bias = as_grad_tensor(bias)
        shape = self.shape()
        if not shape or not isinstance(axis, int) or isinstance(axis, bool):
            raise RuntimeErrorUray("batch_norm ожидает тензор и целую ось признаков")
        if axis < 0:
            axis += len(shape)
        if axis < 0 or axis >= len(shape):
            raise RuntimeErrorUray("batch_norm: ось вне диапазона")
        feature_count = shape[axis]
        if (
            weight.shape() != [feature_count]
            or bias.shape() != [feature_count]
            or not isinstance(running_mean, list)
            or not isinstance(running_var, list)
            or len(running_mean) != feature_count
            or len(running_var) != feature_count
        ):
            raise RuntimeErrorUray(
                "batch_norm: размерность параметров должна совпадать с числом признаков"
            )
        if not isinstance(training, bool):
            raise RuntimeErrorUray("batch_norm: training должен быть bool")
        if not isinstance(momentum, (int, float)) or not 0.0 <= momentum <= 1.0:
            raise RuntimeErrorUray("batch_norm: momentum должен быть в диапазоне [0, 1]")
        if not isinstance(epsilon, (int, float)) or epsilon <= 0:
            raise RuntimeErrorUray("batch_norm: epsilon должен быть > 0")

        np = get_numpy()
        if np is not None:
            array = np.asarray(self.data, dtype=float)
            reduction_axes = tuple(
                index for index in range(len(shape)) if index != axis
            )
            if training:
                mean = array.mean(axis=reduction_axes)
                variance = array.var(axis=reduction_axes)
                for index in range(feature_count):
                    running_mean[index] = (
                        (1.0 - momentum) * running_mean[index]
                        + momentum * float(mean[index])
                    )
                    running_var[index] = (
                        (1.0 - momentum) * running_var[index]
                        + momentum * float(variance[index])
                    )
            else:
                mean = np.asarray(running_mean, dtype=float)
                variance = np.asarray(running_var, dtype=float)
            broadcast_shape = [1] * len(shape)
            broadcast_shape[axis] = feature_count
            mean_view = mean.reshape(broadcast_shape)
            inverse_std = 1.0 / np.sqrt(
                variance.reshape(broadcast_shape) + float(epsilon)
            )
            normalized = (array - mean_view) * inverse_std
            output = (
                normalized * np.asarray(weight.data, dtype=float).reshape(broadcast_shape)
                + np.asarray(bias.data, dtype=float).reshape(broadcast_shape)
            )
            reduction_count = math.prod(
                dimension for index, dimension in enumerate(shape) if index != axis
            )

            def backward(gradient):
                grad = np.asarray(gradient, dtype=float)
                grad_weight = np.sum(grad * normalized, axis=reduction_axes)
                grad_bias = np.sum(grad, axis=reduction_axes)
                scaled_weight = np.asarray(weight.data, dtype=float).reshape(
                    broadcast_shape
                )
                if training:
                    grad_sum = np.sum(grad, axis=reduction_axes).reshape(
                        broadcast_shape
                    )
                    normalized_grad_sum = np.sum(
                        grad * normalized, axis=reduction_axes
                    ).reshape(broadcast_shape)
                    grad_input = (
                        scaled_weight * inverse_std / reduction_count
                        * (
                            reduction_count * grad
                            - grad_sum
                            - normalized * normalized_grad_sum
                        )
                    )
                else:
                    grad_input = scaled_weight * inverse_std * grad
                return (
                    _array_to_data(grad_input),
                    _array_to_data(grad_weight),
                    _array_to_data(grad_bias),
                )

            return self._result_owned(
                _array_to_data(output), (self, weight, bias), backward
            )

        flat = _flatten(self.data)
        inner_size = math.prod(shape[axis + 1:]) if axis + 1 < len(shape) else 1
        groups = [[] for _ in range(feature_count)]
        for index, value in enumerate(flat):
            feature = (index // inner_size) % feature_count
            groups[feature].append(float(value))

        if training:
            means = [sum(group) / len(group) for group in groups]
            variances = [
                sum((value - means[i]) ** 2 for value in group) / len(group)
                for i, group in enumerate(groups)
            ]
            for index in range(feature_count):
                running_mean[index] = (
                    (1.0 - momentum) * running_mean[index]
                    + momentum * means[index]
                )
                running_var[index] = (
                    (1.0 - momentum) * running_var[index]
                    + momentum * variances[index]
                )
        else:
            means = [float(value) for value in running_mean]
            variances = [float(value) for value in running_var]

        inverse_std = [
            1.0 / math.sqrt(variance + epsilon) for variance in variances
        ]
        normalized_groups = [
            [
                (value - means[index]) * inverse_std[index]
                for value in group
            ]
            for index, group in enumerate(groups)
        ]
        output_groups = [
            [
                normalized * weight.data[feature] + bias.data[feature]
                for normalized in normalized_groups[feature]
            ]
            for feature in range(feature_count)
        ]
        offsets = [0] * feature_count
        output_flat = []
        for index in range(len(flat)):
            feature = (index // inner_size) % feature_count
            output_flat.append(output_groups[feature][offsets[feature]])
            offsets[feature] += 1
        output_data = _from_flat(output_flat, shape)
        parents = (self, weight, bias)

        def backward(gradient):
            grad_flat = _flatten(gradient)
            grad_groups = [[] for _ in range(feature_count)]
            offsets = [0] * feature_count
            for index, value in enumerate(grad_flat):
                feature = (index // inner_size) % feature_count
                grad_groups[feature].append(float(value))
                offsets[feature] += 1

            input_grad_groups = []
            weight_grad = []
            bias_grad = []
            for feature, grad_group in enumerate(grad_groups):
                normalized = normalized_groups[feature]
                grad_sum = sum(grad_group)
                normalized_grad_sum = sum(
                    grad * value for grad, value in zip(grad_group, normalized)
                )
                weight_grad.append(normalized_grad_sum)
                bias_grad.append(grad_sum)
                if training:
                    count = len(grad_group)
                    input_grad_groups.append([
                        weight.data[feature] * inverse_std[feature] / count
                        * (
                            count * grad
                            - grad_sum
                            - value * normalized_grad_sum
                        )
                        for grad, value in zip(grad_group, normalized)
                    ])
                else:
                    input_grad_groups.append([
                        grad * weight.data[feature] * inverse_std[feature]
                        for grad in grad_group
                    ])

            offsets = [0] * feature_count
            input_grad_flat = []
            for index in range(len(flat)):
                feature = (index // inner_size) % feature_count
                input_grad_flat.append(
                    input_grad_groups[feature][offsets[feature]]
                )
                offsets[feature] += 1
            return (
                _from_flat(input_grad_flat, shape),
                weight_grad,
                bias_grad,
            )

        return self._result(output_data, parents, backward)

    def layer_norm(self, weight, bias, epsilon=1e-5):
        """Normalize the last feature axis independently for every token."""
        weight = as_grad_tensor(weight)
        bias = as_grad_tensor(bias)
        shape = self.shape()
        if not shape or shape[-1] <= 0:
            raise RuntimeErrorUray("layer_norm ожидает непустую ось признаков")
        features = shape[-1]
        if weight.shape() != [features] or bias.shape() != [features]:
            raise RuntimeErrorUray(
                "layer_norm: размерность параметров не совпадает с последней осью"
            )
        if not isinstance(epsilon, (int, float)) or isinstance(epsilon, bool) or epsilon <= 0:
            raise RuntimeErrorUray("layer_norm: epsilon должен быть > 0")

        np = get_numpy()
        if np is not None:
            array = np.asarray(self.data, dtype=float)
            mean = array.mean(axis=-1, keepdims=True)
            variance = array.var(axis=-1, keepdims=True)
            gpu_kernel = (
                _gpu_layer_norm_kernels(np)
                if get_backend() == "gpu"
                and hasattr(np, "ElementwiseKernel")
                else None
            )
            if gpu_kernel is not None:
                forward_kernel, backward_kernel = gpu_kernel
                output, normalized, inverse_std = forward_kernel(
                    array,
                    mean,
                    variance,
                    np.asarray(weight.data, dtype=float),
                    np.asarray(bias.data, dtype=float),
                    np.int64(features),
                    array.dtype.type(epsilon),
                )
            else:
                inverse_std = 1.0 / np.sqrt(variance + float(epsilon))
                normalized = (array - mean) * inverse_std
                output = (
                    normalized * np.asarray(weight.data, dtype=float)
                    + np.asarray(bias.data, dtype=float)
                )

            def backward(gradient):
                grad = np.asarray(gradient, dtype=float)
                grad_weight = np.sum(grad * normalized, axis=tuple(
                    range(grad.ndim - 1)
                ))
                grad_bias = np.sum(grad, axis=tuple(range(grad.ndim - 1)))
                grad_sum = grad.sum(axis=-1, keepdims=True)
                normalized_grad_sum = (grad * normalized).sum(
                    axis=-1, keepdims=True
                )
                if gpu_kernel is not None:
                    grad_input = backward_kernel(
                        grad,
                        normalized,
                        inverse_std,
                        np.asarray(weight.data, dtype=float),
                        grad_sum,
                        normalized_grad_sum,
                        np.int64(features),
                    )
                else:
                    grad_input = (
                        np.asarray(weight.data, dtype=float)
                        * inverse_std / features
                        * (
                            features * grad
                            - grad_sum
                            - normalized * normalized_grad_sum
                        )
                    )
                return (
                    _array_to_data(grad_input),
                    _array_to_data(grad_weight),
                    _array_to_data(grad_bias),
                )

            return self._result(
                _array_to_data(output), (self, weight, bias), backward
            )

        native = get_native()
        if native is not None:
            output, context = native.layer_norm_forward(
                self._data,
                weight._data,
                bias._data,
                float(epsilon),
                as_buffer=True,
            )

            def backward(gradient):
                return native.layer_norm_backward(
                    gradient, context, as_buffer=True
                )

            return self._result_owned(
                output, (self, weight, bias), backward
            )

        flat = _flatten(self.data)
        grad_groups = None
        groups = [flat[index:index + features] for index in range(0, len(flat), features)]
        means = [sum(group) / features for group in groups]
        variances = [
            sum((value - means[index]) ** 2 for value in group) / features
            for index, group in enumerate(groups)
        ]
        inverse_std = [
            1.0 / math.sqrt(variance + float(epsilon))
            for variance in variances
        ]
        normalized_groups = [
            [
                (value - means[index]) * inverse_std[index]
                for value in group
            ]
            for index, group in enumerate(groups)
        ]
        output_groups = [
            [
                normalized_groups[group_index][feature] * weight.data[feature]
                + bias.data[feature]
                for feature in range(features)
            ]
            for group_index in range(len(groups))
        ]
        output_data = _from_flat(
            [value for group in output_groups for value in group], shape
        )

        def backward(gradient):
            flat_gradient = _flatten(gradient)
            grad_groups = [
                flat_gradient[index:index + features]
                for index in range(0, len(flat), features)
            ]
            input_groups = []
            weight_grad = [0.0] * features
            bias_grad = [0.0] * features
            for group_index, group_grad in enumerate(grad_groups):
                normalized = normalized_groups[group_index]
                grad_sum = sum(group_grad)
                norm_grad_sum = sum(
                    grad * value for grad, value in zip(group_grad, normalized)
                )
                input_groups.append([
                    weight.data[feature] * inverse_std[group_index] / features
                    * (
                        features * group_grad[feature]
                        - grad_sum
                        - normalized[feature] * norm_grad_sum
                    )
                    for feature in range(features)
                ])
                for feature in range(features):
                    weight_grad[feature] += (
                        group_grad[feature] * normalized[feature]
                    )
                    bias_grad[feature] += group_grad[feature]
            return (
                _from_flat(
                    [value for group in input_groups for value in group], shape
                ),
                weight_grad,
                bias_grad,
            )

        return self._result_owned(
            output_data, (self, weight, bias), backward
        )

    @staticmethod
    def lif_step(
        membrane, current, decay=0.9, threshold=1.0, surrogate_slope=1.0
    ):
        membrane = as_grad_tensor(membrane)
        current = as_grad_tensor(current)
        threshold_tensor = as_grad_tensor(threshold)
        shape = membrane.shape()
        if shape != current.shape() or not shape:
            raise RuntimeErrorUray(
                "lif_step ожидает membrane/current одинаковой непустой формы"
            )
        threshold_shape = threshold_tensor.shape()
        shared_threshold = (
            threshold_shape == []
            or (
                threshold_shape == [1]
                and threshold_shape != shape
            )
        )
        if not shared_threshold and threshold_shape != shape:
            raise RuntimeErrorUray(
                "lif_step threshold должен быть скаляром или иметь форму membrane"
            )
        threshold_values = _flatten(threshold_tensor.data)
        if shared_threshold:
            threshold_values = threshold_values * math.prod(shape)
        for name, value in (
            ("decay", decay),
            ("surrogate_slope", surrogate_slope),
        ):
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
            ):
                raise RuntimeErrorUray(
                    f"lif_step {name} должен быть конечным числом"
                )
        if not 0.0 <= decay <= 1.0:
            raise RuntimeErrorUray("lif_step decay должен быть в [0,1]")
        if (
            any(
                not math.isfinite(value) or value <= 0.0
                for value in threshold_values
            )
            or surrogate_slope <= 0.0
        ):
            raise RuntimeErrorUray(
                "lif_step threshold и surrogate_slope должны быть > 0"
            )
        membrane_values = _flatten(membrane.data)
        current_values = _flatten(current.data)
        if any(
            not math.isfinite(value)
            for value in membrane_values + current_values
        ):
            raise RuntimeErrorUray("lif_step требует конечные значения")
        potential = [
            decay * membrane_values[index] + current_values[index]
            for index in range(len(membrane_values))
        ]
        spikes = [
            1.0 if potential[index] >= threshold_values[index] else 0.0
            for index in range(len(potential))
        ]
        next_membrane = [
            potential[index] - spikes[index] * threshold_values[index]
            for index in range(len(potential))
        ]
        surrogate_derivatives = [
            surrogate_slope
            * max(
                0.0,
                1.0
                - abs(potential[index] - threshold_values[index])
                * surrogate_slope,
            )
            for index in range(len(potential))
        ]

        def next_membrane_backward(gradient):
            grad_next = _flatten(gradient)
            grad_potential = [
                grad_next[index]
                * (
                    1.0
                    - threshold_values[index]
                    * surrogate_derivatives[index]
                )
                for index in range(len(potential))
            ]
            grad_threshold_values = [
                grad_next[index]
                * (
                    -spikes[index]
                    + threshold_values[index]
                    * surrogate_derivatives[index]
                )
                for index in range(len(potential))
            ]
            return (
                _from_flat(
                    [decay * value for value in grad_potential], shape
                ),
                _from_flat(grad_potential, shape),
                (
                    sum(grad_threshold_values)
                    if threshold_shape == []
                    else [sum(grad_threshold_values)]
                )
                if shared_threshold
                else _from_flat(grad_threshold_values, threshold_shape),
            )

        def spikes_backward(gradient):
            grad_spikes = _flatten(gradient)
            grad_potential = [
                grad_spikes[index] * surrogate_derivatives[index]
                for index in range(len(potential))
            ]
            grad_threshold_values = [
                -grad_spikes[index] * surrogate_derivatives[index]
                for index in range(len(potential))
            ]
            return (
                _from_flat(
                    [decay * value for value in grad_potential], shape
                ),
                _from_flat(grad_potential, shape),
                (
                    sum(grad_threshold_values)
                    if threshold_shape == []
                    else [sum(grad_threshold_values)]
                )
                if shared_threshold
                else _from_flat(grad_threshold_values, threshold_shape),
            )

        return [
            membrane._result_owned(
                _from_flat(next_membrane, shape),
                (membrane, current, threshold_tensor),
                next_membrane_backward,
            ),
            membrane._result_owned(
                _from_flat(spikes, shape),
                (membrane, current, threshold_tensor),
                spikes_backward,
            ),
        ]

    @staticmethod
    def stdp_step(
        weights,
        pre_trace,
        post_trace,
        pre_spikes,
        post_spikes,
        learning_rate=0.01,
        potentiation=0.01,
        depression=0.012,
        trace_decay=0.9,
        weight_min=0.0,
        weight_max=1.0,
        reward=1.0,
    ):
        weights = as_grad_tensor(weights)
        pre_trace = as_grad_tensor(pre_trace)
        post_trace = as_grad_tensor(post_trace)
        pre_spikes = as_grad_tensor(pre_spikes)
        post_spikes = as_grad_tensor(post_spikes)
        weight_shape = weights.shape()
        if len(weight_shape) != 2:
            raise RuntimeErrorUray("stdp_step weights должны иметь форму [pre,post]")
        pre_count, post_count = weight_shape
        if (
            pre_trace.shape() != [pre_count]
            or pre_spikes.shape() != [pre_count]
            or post_trace.shape() != [post_count]
            or post_spikes.shape() != [post_count]
        ):
            raise RuntimeErrorUray(
                "stdp_step: формы traces/spikes должны совпадать с осями weights"
            )
        parameters = (
            ("learning_rate", learning_rate),
            ("potentiation", potentiation),
            ("depression", depression),
            ("trace_decay", trace_decay),
            ("weight_min", weight_min),
            ("weight_max", weight_max),
            ("reward", reward),
        )
        for name, value in parameters:
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
            ):
                raise RuntimeErrorUray(f"stdp_step {name} должен быть конечным числом")
        if learning_rate < 0.0 or potentiation < 0.0 or depression < 0.0:
            raise RuntimeErrorUray(
                "stdp_step learning_rate/potentiation/depression должны быть >= 0"
            )
        if not 0.0 <= trace_decay <= 1.0:
            raise RuntimeErrorUray("stdp_step trace_decay должен быть в [0,1]")
        if weight_min > weight_max:
            raise RuntimeErrorUray("stdp_step weight_min должен быть <= weight_max")
        if not -1.0 <= reward <= 1.0:
            raise RuntimeErrorUray("stdp_step reward должен быть в [-1,1]")

        weight_values = _flatten(weights.data)
        pre_trace_values = _flatten(pre_trace.data)
        post_trace_values = _flatten(post_trace.data)
        pre_spike_values = _flatten(pre_spikes.data)
        post_spike_values = _flatten(post_spikes.data)
        all_values = (
            weight_values
            + pre_trace_values
            + post_trace_values
            + pre_spike_values
            + post_spike_values
        )
        if any(not math.isfinite(value) for value in all_values):
            raise RuntimeErrorUray("stdp_step требует конечные значения")
        if any(value < 0.0 or value > 1.0 for value in pre_spike_values + post_spike_values):
            raise RuntimeErrorUray("stdp_step spikes должны находиться в [0,1]")
        if any(value < 0.0 for value in pre_trace_values + post_trace_values):
            raise RuntimeErrorUray("stdp_step traces должны быть >= 0")

        updated_weights = []
        for pre_index in range(pre_count):
            for post_index in range(post_count):
                index = pre_index * post_count + post_index
                delta = learning_rate * reward * (
                    potentiation
                    * pre_trace_values[pre_index]
                    * post_spike_values[post_index]
                    - depression
                    * pre_spike_values[pre_index]
                    * post_trace_values[post_index]
                )
                updated_weights.append(
                    min(
                        weight_max,
                        max(weight_min, weight_values[index] + delta),
                    )
                )
        updated_pre_trace = [
            trace_decay * pre_trace_values[index] + pre_spike_values[index]
            for index in range(pre_count)
        ]
        updated_post_trace = [
            trace_decay * post_trace_values[index] + post_spike_values[index]
            for index in range(post_count)
        ]
        if any(
            not math.isfinite(value)
            for value in updated_weights + updated_pre_trace + updated_post_trace
        ):
            raise RuntimeErrorUray("stdp_step output переполнен")
        return [
            as_grad_tensor(
                _from_flat(updated_weights, weight_shape),
                requires_grad=weights.requires_grad,
            ),
            as_grad_tensor(
                updated_pre_trace, requires_grad=pre_trace.requires_grad
            ),
            as_grad_tensor(
                updated_post_trace, requires_grad=post_trace.requires_grad
            ),
        ]

    @staticmethod
    def memory_read(memory, query, temperature=1.0):
        memory = as_grad_tensor(memory)
        query = as_grad_tensor(query)
        memory_shape = memory.shape()
        query_shape = query.shape()
        if (
            len(memory_shape) != 2
            or memory_shape[0] <= 0
            or memory_shape[1] <= 0
            or query_shape != [memory_shape[1]]
        ):
            raise RuntimeErrorUray(
                "memory_read ожидает memory [slots,features] и query [features]"
            )
        if (
            not isinstance(temperature, (int, float))
            or isinstance(temperature, bool)
            or not math.isfinite(temperature)
            or temperature <= 0.0
        ):
            raise RuntimeErrorUray("memory_read temperature должен быть > 0")
        slots, features = memory_shape
        memory_values = _flatten(memory.data)
        query_values = _flatten(query.data)
        if any(
            not math.isfinite(value)
            for value in memory_values + query_values
        ):
            raise RuntimeErrorUray("memory_read требует конечные значения")
        scores = [
            sum(
                memory_values[slot * features + feature]
                * query_values[feature]
                for feature in range(features)
            ) / temperature
            for slot in range(slots)
        ]
        maximum = max(scores)
        exponentials = [math.exp(score - maximum) for score in scores]
        denominator = sum(exponentials)
        attention = [value / denominator for value in exponentials]
        read = [
            sum(
                attention[slot]
                * memory_values[slot * features + feature]
                for slot in range(slots)
            )
            for feature in range(features)
        ]

        def read_backward(gradient):
            grad_read = _flatten(gradient)
            grad_attention = [
                sum(
                    grad_read[feature]
                    * memory_values[slot * features + feature]
                    for feature in range(features)
                )
                for slot in range(slots)
            ]
            weighted_grad = sum(
                attention[slot] * grad_attention[slot]
                for slot in range(slots)
            )
            grad_scores = [
                attention[slot]
                * (grad_attention[slot] - weighted_grad)
                for slot in range(slots)
            ]
            grad_memory = [0.0] * len(memory_values)
            grad_query = [0.0] * features
            for slot in range(slots):
                for feature in range(features):
                    index = slot * features + feature
                    grad_memory[index] = (
                        attention[slot] * grad_read[feature]
                        + grad_scores[slot]
                        * query_values[feature] / temperature
                    )
                    grad_query[feature] += (
                        grad_scores[slot]
                        * memory_values[index] / temperature
                    )
            return (
                _from_flat(grad_memory, memory_shape),
                grad_query,
            )

        def attention_backward(gradient):
            grad_attention = _flatten(gradient)
            weighted_grad = sum(
                attention[slot] * grad_attention[slot]
                for slot in range(slots)
            )
            grad_scores = [
                attention[slot]
                * (grad_attention[slot] - weighted_grad)
                for slot in range(slots)
            ]
            grad_memory = [0.0] * len(memory_values)
            grad_query = [0.0] * features
            for slot in range(slots):
                for feature in range(features):
                    index = slot * features + feature
                    grad_memory[index] = (
                        grad_scores[slot]
                        * query_values[feature] / temperature
                    )
                    grad_query[feature] += (
                        grad_scores[slot]
                        * memory_values[index] / temperature
                    )
            return (
                _from_flat(grad_memory, memory_shape),
                grad_query,
            )

        return [
            memory._result_owned(
                read, (memory, query), read_backward
            ),
            memory._result_owned(
                attention, (memory, query), attention_backward
            ),
        ]

    @staticmethod
    def memory_write(memory, key, value, rate=0.1, temperature=1.0):
        memory = as_grad_tensor(memory)
        key = as_grad_tensor(key)
        value = as_grad_tensor(value)
        memory_shape = memory.shape()
        if (
            len(memory_shape) != 2
            or memory_shape[0] <= 0
            or memory_shape[1] <= 0
            or key.shape() != [memory_shape[1]]
            or value.shape() != [memory_shape[1]]
        ):
            raise RuntimeErrorUray(
                "memory_write ожидает memory [slots,features] и key/value [features]"
            )
        if (
            not isinstance(rate, (int, float))
            or isinstance(rate, bool)
            or not math.isfinite(rate)
            or rate < 0.0
            or rate > 1.0
        ):
            raise RuntimeErrorUray("memory_write rate должен быть в [0,1]")
        if (
            not isinstance(temperature, (int, float))
            or isinstance(temperature, bool)
            or not math.isfinite(temperature)
            or temperature <= 0.0
        ):
            raise RuntimeErrorUray("memory_write temperature должен быть > 0")
        slots, features = memory_shape
        memory_values = _flatten(memory.data)
        key_values = _flatten(key.data)
        value_values = _flatten(value.data)
        if any(
            not math.isfinite(value)
            for value in memory_values + key_values + value_values
        ):
            raise RuntimeErrorUray("memory_write требует конечные значения")
        scores = [
            sum(
                memory_values[slot * features + feature]
                * key_values[feature]
                for feature in range(features)
            ) / temperature
            for slot in range(slots)
        ]
        maximum = max(scores)
        exponentials = [math.exp(score - maximum) for score in scores]
        denominator = sum(exponentials)
        attention = [value / denominator for value in exponentials]
        output = [
            memory_values[slot * features + feature]
            + rate * attention[slot]
            * (
                value_values[feature]
                - memory_values[slot * features + feature]
            )
            for slot in range(slots)
            for feature in range(features)
        ]

        def backward(gradient):
            grad_output = _flatten(gradient)
            grad_memory = [0.0] * len(memory_values)
            grad_key = [0.0] * features
            grad_value = [0.0] * features
            grad_attention = [0.0] * slots
            for slot in range(slots):
                for feature in range(features):
                    index = slot * features + feature
                    grad = grad_output[index]
                    memory_value = memory_values[index]
                    grad_memory[index] += (
                        grad * (1.0 - rate * attention[slot])
                    )
                    grad_value[feature] += (
                        grad * rate * attention[slot]
                    )
                    grad_attention[slot] += (
                        grad * rate * (value_values[feature] - memory_value)
                    )
            weighted_grad = sum(
                attention[slot] * grad_attention[slot]
                for slot in range(slots)
            )
            grad_scores = [
                attention[slot]
                * (grad_attention[slot] - weighted_grad)
                for slot in range(slots)
            ]
            for slot in range(slots):
                for feature in range(features):
                    index = slot * features + feature
                    grad_memory[index] += (
                        grad_scores[slot] * key_values[feature] / temperature
                    )
                    grad_key[feature] += (
                        grad_scores[slot] * memory_values[index] / temperature
                    )
            return (
                _from_flat(grad_memory, memory_shape),
                grad_key,
                grad_value,
            )

        return memory._result_owned(
            _from_flat(output, memory_shape),
            (memory, key, value),
            backward,
        )

    @staticmethod
    def memory_update(memory, attention, erase, add):
        memory = as_grad_tensor(memory)
        attention = as_grad_tensor(attention)
        erase = as_grad_tensor(erase)
        add = as_grad_tensor(add)
        memory_shape = memory.shape()
        if (
            len(memory_shape) != 2
            or memory_shape[0] <= 0
            or memory_shape[1] <= 0
            or attention.shape() != [memory_shape[0]]
            or erase.shape() != [memory_shape[1]]
            or add.shape() != [memory_shape[1]]
        ):
            raise RuntimeErrorUray(
                "memory_update ожидает memory [slots,features], "
                "attention [slots], erase/add [features]"
            )
        slots, features = memory_shape
        memory_values = _flatten(memory.data)
        attention_values = _flatten(attention.data)
        erase_values = _flatten(erase.data)
        add_values = _flatten(add.data)
        if any(
            not math.isfinite(value)
            for value in (
                memory_values + attention_values + erase_values + add_values
            )
        ):
            raise RuntimeErrorUray("memory_update требует конечные значения")
        if any(value < 0.0 or value > 1.0 for value in attention_values):
            raise RuntimeErrorUray(
                "memory_update attention должен быть в диапазоне [0,1]"
            )
        if any(value < 0.0 or value > 1.0 for value in erase_values):
            raise RuntimeErrorUray(
                "memory_update erase должен быть в диапазоне [0,1]"
            )
        output = [
            memory_values[slot * features + feature]
            * (1.0 - attention_values[slot] * erase_values[feature])
            + attention_values[slot] * add_values[feature]
            for slot in range(slots)
            for feature in range(features)
        ]
        if any(not math.isfinite(value) for value in output):
            raise RuntimeErrorUray("memory_update output переполнен")

        def backward(gradient):
            grad_output = _flatten(gradient)
            grad_memory = [0.0] * len(memory_values)
            grad_attention = [0.0] * slots
            grad_erase = [0.0] * features
            grad_add = [0.0] * features
            for slot in range(slots):
                for feature in range(features):
                    index = slot * features + feature
                    grad = grad_output[index]
                    memory_value = memory_values[index]
                    weight = attention_values[slot]
                    erase_value = erase_values[feature]
                    add_value = add_values[feature]
                    grad_memory[index] = (
                        grad * (1.0 - weight * erase_value)
                    )
                    grad_attention[slot] += grad * (
                        -memory_value * erase_value + add_value
                    )
                    grad_erase[feature] -= (
                        grad * weight * memory_value
                    )
                    grad_add[feature] += grad * weight
            return (
                _from_flat(grad_memory, memory_shape),
                grad_attention,
                grad_erase,
                grad_add,
            )

        return memory._result_owned(
            _from_flat(output, memory_shape),
            (memory, attention, erase, add),
            backward,
        )

    @staticmethod
    def memory_link_update(link, precedence, write_weights):
        link = as_grad_tensor(link)
        precedence = as_grad_tensor(precedence)
        write_weights = as_grad_tensor(write_weights)
        link_shape = link.shape()
        if (
            len(link_shape) != 2
            or link_shape[0] <= 0
            or link_shape[0] != link_shape[1]
            or precedence.shape() != [link_shape[0]]
            or write_weights.shape() != [link_shape[0]]
        ):
            raise RuntimeErrorUray(
                "memory_link_update ожидает link [slots,slots] "
                "и precedence/write_weights [slots]"
            )
        slots = link_shape[0]
        link_values = _flatten(link.data)
        precedence_values = _flatten(precedence.data)
        write_values = _flatten(write_weights.data)
        if any(
            not math.isfinite(value)
            for value in link_values + precedence_values + write_values
        ):
            raise RuntimeErrorUray(
                "memory_link_update требует конечные значения"
            )
        if any(value < 0.0 or value > 1.0 for value in link_values):
            raise RuntimeErrorUray("memory_link_update link должен быть в [0,1]")
        if any(value < 0.0 or value > 1.0 for value in write_values):
            raise RuntimeErrorUray(
                "memory_link_update write_weights должны быть в [0,1]"
            )
        if any(value < 0.0 or value > 1.0 for value in precedence_values):
            raise RuntimeErrorUray(
                "memory_link_update precedence должен быть в [0,1]"
            )
        write_total = sum(write_values)
        if write_total > 1.0 + 1e-12:
            raise RuntimeErrorUray(
                "memory_link_update сумма write_weights должна быть <= 1"
            )
        if sum(precedence_values) > 1.0 + 1e-12:
            raise RuntimeErrorUray(
                "memory_link_update сумма precedence должна быть <= 1"
            )
        output_link = []
        for source in range(slots):
            for target in range(slots):
                index = source * slots + target
                if source == target:
                    output_link.append(0.0)
                else:
                    output_link.append(
                        (1.0 - write_values[source] - write_values[target])
                        * link_values[index]
                        + write_values[source] * precedence_values[target]
                    )
        output_precedence = [
            (1.0 - write_total) * precedence_values[index]
            + write_values[index]
            for index in range(slots)
        ]
        if any(
            not math.isfinite(value)
            for value in output_link + output_precedence
        ):
            raise RuntimeErrorUray("memory_link_update output переполнен")

        def link_backward(gradient):
            grad_output = _flatten(gradient)
            grad_link = [0.0] * (slots * slots)
            grad_precedence = [0.0] * slots
            grad_write = [0.0] * slots
            for source in range(slots):
                for target in range(slots):
                    if source == target:
                        continue
                    index = source * slots + target
                    grad = grad_output[index]
                    old_link = link_values[index]
                    grad_link[index] = (
                        1.0 - write_values[source] - write_values[target]
                    ) * grad
                    grad_precedence[target] += (
                        write_values[source] * grad
                    )
                    grad_write[source] += (
                        -old_link + precedence_values[target]
                    ) * grad
                    grad_write[target] -= old_link * grad
            return (
                _from_flat(grad_link, link_shape),
                grad_precedence,
                grad_write,
            )

        def precedence_backward(gradient):
            grad_output = _flatten(gradient)
            grad_precedence = [
                (1.0 - write_total) * grad_output[index]
                for index in range(slots)
            ]
            weighted_sum = sum(
                grad_output[index] * precedence_values[index]
                for index in range(slots)
            )
            grad_write = [
                grad_output[index] - weighted_sum
                for index in range(slots)
            ]
            return (
                _from_flat([0.0] * (slots * slots), link_shape),
                grad_precedence,
                grad_write,
            )

        return [
            link._result_owned(
                _from_flat(output_link, link_shape),
                (link, precedence, write_weights),
                link_backward,
            ),
            link._result_owned(
                _from_flat(output_precedence, [slots]),
                (link, precedence, write_weights),
                precedence_backward,
            ),
        ]

    @staticmethod
    def memory_link_read(link, read_weights, reverse=False):
        link = as_grad_tensor(link)
        read_weights = as_grad_tensor(read_weights)
        link_shape = link.shape()
        if (
            len(link_shape) != 2
            or link_shape[0] <= 0
            or link_shape[0] != link_shape[1]
            or read_weights.shape() != [link_shape[0]]
        ):
            raise RuntimeErrorUray(
                "memory_link_read ожидает link [slots,slots] "
                "и read_weights [slots]"
            )
        if not isinstance(reverse, bool):
            raise RuntimeErrorUray("memory_link_read reverse должен быть bool")
        slots = link_shape[0]
        link_values = _flatten(link.data)
        read_values = _flatten(read_weights.data)
        if any(
            not math.isfinite(value)
            for value in link_values + read_values
        ):
            raise RuntimeErrorUray("memory_link_read требует конечные значения")
        if any(value < 0.0 or value > 1.0 for value in link_values):
            raise RuntimeErrorUray("memory_link_read link должен быть в [0,1]")
        if any(value < 0.0 or value > 1.0 for value in read_values):
            raise RuntimeErrorUray(
                "memory_link_read read_weights должны быть в [0,1]"
            )
        if reverse:
            output = [
                sum(
                    link_values[row * slots + column] * read_values[row]
                    for row in range(slots)
                )
                for column in range(slots)
            ]
        else:
            output = [
                sum(
                    link_values[row * slots + column] * read_values[column]
                    for column in range(slots)
                )
                for row in range(slots)
            ]

        def backward(gradient):
            grad_output = _flatten(gradient)
            grad_link = [0.0] * (slots * slots)
            grad_read = [0.0] * slots
            if reverse:
                for column in range(slots):
                    for row in range(slots):
                        index = row * slots + column
                        grad_link[index] = (
                            grad_output[column] * read_values[row]
                        )
                        grad_read[row] += (
                            link_values[index] * grad_output[column]
                        )
            else:
                for row in range(slots):
                    for column in range(slots):
                        index = row * slots + column
                        grad_link[index] = (
                            grad_output[row] * read_values[column]
                        )
                        grad_read[column] += (
                            link_values[index] * grad_output[row]
                        )
            return _from_flat(grad_link, link_shape), grad_read

        return link._result_owned(
            _from_flat(output, [slots]),
            (link, read_weights),
            backward,
        )

    @staticmethod
    def memory_read_weights(
        content_weights, forward_weights, backward_weights, mode_weights
    ):
        content_weights = as_grad_tensor(content_weights)
        forward_weights = as_grad_tensor(forward_weights)
        backward_weights = as_grad_tensor(backward_weights)
        mode_weights = as_grad_tensor(mode_weights)
        shape = content_weights.shape()
        if (
            len(shape) != 1
            or not shape[0]
            or forward_weights.shape() != shape
            or backward_weights.shape() != shape
            or mode_weights.shape() != [3]
        ):
            raise RuntimeErrorUray(
                "memory_read_weights ожидает три [slots] weight vectors "
                "и mode_weights [3]"
            )
        content_values = _flatten(content_weights.data)
        forward_values = _flatten(forward_weights.data)
        backward_values = _flatten(backward_weights.data)
        mode_values = _flatten(mode_weights.data)
        all_values = (
            content_values + forward_values + backward_values + mode_values
        )
        if any(not math.isfinite(value) for value in all_values):
            raise RuntimeErrorUray(
                "memory_read_weights требует конечные значения"
            )
        if any(value < 0.0 or value > 1.0 for value in all_values):
            raise RuntimeErrorUray(
                "memory_read_weights значения должны быть в [0,1]"
            )
        if abs(sum(mode_values) - 1.0) > 1e-6:
            raise RuntimeErrorUray(
                "memory_read_weights mode_weights должны суммироваться в 1"
            )
        output = [
            mode_values[0] * content_values[index]
            + mode_values[1] * forward_values[index]
            + mode_values[2] * backward_values[index]
            for index in range(shape[0])
        ]

        def backward(gradient):
            grad_output = _flatten(gradient)
            grad_content = [
                mode_values[0] * grad_output[index]
                for index in range(shape[0])
            ]
            grad_forward = [
                mode_values[1] * grad_output[index]
                for index in range(shape[0])
            ]
            grad_backward = [
                mode_values[2] * grad_output[index]
                for index in range(shape[0])
            ]
            grad_modes = [
                sum(
                    grad_output[index] * content_values[index]
                    for index in range(shape[0])
                ),
                sum(
                    grad_output[index] * forward_values[index]
                    for index in range(shape[0])
                ),
                sum(
                    grad_output[index] * backward_values[index]
                    for index in range(shape[0])
                ),
            ]
            return (
                grad_content,
                grad_forward,
                grad_backward,
                grad_modes,
            )

        return content_weights._result_owned(
            _from_flat(output, shape),
            (
                content_weights,
                forward_weights,
                backward_weights,
                mode_weights,
            ),
            backward,
        )

    @staticmethod
    def memory_usage_update(
        usage, read_weights, write_weights, free_gate=0.0
    ):
        usage = as_grad_tensor(usage)
        read_weights = as_grad_tensor(read_weights)
        write_weights = as_grad_tensor(write_weights)
        free_gate = as_grad_tensor(free_gate)
        shape = usage.shape()
        if (
            len(shape) != 1
            or not shape[0]
            or read_weights.shape() != shape
            or write_weights.shape() != shape
            or free_gate.shape() not in ([], [1])
        ):
            raise RuntimeErrorUray(
                "memory_usage_update ожидает usage/read/write [slots] "
                "и scalar free_gate"
            )
        usage_values = _flatten(usage.data)
        read_values = _flatten(read_weights.data)
        write_values = _flatten(write_weights.data)
        free_value = _flatten(free_gate.data)[0]
        all_values = usage_values + read_values + write_values + [free_value]
        if any(not math.isfinite(value) for value in all_values):
            raise RuntimeErrorUray(
                "memory_usage_update требует конечные значения"
            )
        if any(
            value < 0.0 or value > 1.0
            for value in usage_values + read_values + write_values + [free_value]
        ):
            raise RuntimeErrorUray(
                "memory_usage_update usage/read/write/free_gate должны быть в [0,1]"
            )
        occupied = [
            usage_values[index]
            + write_values[index]
            - usage_values[index] * write_values[index]
            for index in range(shape[0])
        ]
        free_factors = [
            1.0 - free_value * read_values[index]
            for index in range(shape[0])
        ]
        output = [
            occupied[index] * free_factors[index]
            for index in range(shape[0])
        ]

        def backward(gradient):
            grad_output = _flatten(gradient)
            grad_usage = [
                grad_output[index]
                * (1.0 - write_values[index])
                * free_factors[index]
                for index in range(shape[0])
            ]
            grad_read = [
                -grad_output[index]
                * free_value
                * occupied[index]
                for index in range(shape[0])
            ]
            grad_write = [
                grad_output[index]
                * (1.0 - usage_values[index])
                * free_factors[index]
                for index in range(shape[0])
            ]
            grad_free = -sum(
                grad_output[index]
                * read_values[index]
                * occupied[index]
                for index in range(shape[0])
            )
            return (
                grad_usage,
                grad_read,
                grad_write,
                grad_free if free_gate.shape() == [] else [grad_free],
            )

        return usage._result_owned(
            _from_flat(output, shape),
            (usage, read_weights, write_weights, free_gate),
            backward,
        )

    @staticmethod
    def memory_allocation(usage):
        usage = as_grad_tensor(usage)
        shape = usage.shape()
        if len(shape) != 1 or not shape[0]:
            raise RuntimeErrorUray(
                "memory_allocation ожидает непустой usage-вектор"
            )
        usage_values = _flatten(usage.data)
        if any(not math.isfinite(value) for value in usage_values):
            raise RuntimeErrorUray(
                "memory_allocation требует конечные значения"
            )
        if any(value < 0.0 or value > 1.0 for value in usage_values):
            raise RuntimeErrorUray(
                "memory_allocation usage должен быть в [0,1]"
            )
        order = sorted(
            range(len(usage_values)),
            key=lambda index: (usage_values[index], index),
        )
        sorted_usage = [usage_values[index] for index in order]
        prefix = [1.0]
        for value in sorted_usage:
            prefix.append(prefix[-1] * value)
        allocation = [0.0] * len(usage_values)
        for rank, original_index in enumerate(order):
            allocation[original_index] = (
                (1.0 - sorted_usage[rank]) * prefix[rank]
            )

        def backward(gradient):
            grad_output = _flatten(gradient)
            sorted_grad = [
                grad_output[order[rank]]
                for rank in range(len(order))
            ]
            grad_sorted_usage = [0.0] * len(order)
            for rank in range(len(order)):
                local_suffix = [1.0] * (rank + 1)
                for index in range(rank - 1, -1, -1):
                    local_suffix[index] = (
                        sorted_usage[index] * local_suffix[index + 1]
                    )
                grad_sorted_usage[rank] -= (
                    sorted_grad[rank] * prefix[rank]
                )
                for index in range(rank):
                    derivative = (
                        (1.0 - sorted_usage[rank])
                        * prefix[index]
                        * local_suffix[index + 1]
                    )
                    grad_sorted_usage[index] += (
                        sorted_grad[rank] * derivative
                    )
            grad_usage = [0.0] * len(order)
            for rank, original_index in enumerate(order):
                grad_usage[original_index] = grad_sorted_usage[rank]
            return (grad_usage,)

        return usage._result_owned(
            _from_flat(allocation, shape),
            (usage,),
            backward,
        )

    @staticmethod
    def memory_write_weights(
        content_weights, allocation_weights, allocation_gate
    ):
        content_weights = as_grad_tensor(content_weights)
        allocation_weights = as_grad_tensor(allocation_weights)
        allocation_gate = as_grad_tensor(allocation_gate)
        shape = content_weights.shape()
        if (
            len(shape) != 1
            or not shape[0]
            or allocation_weights.shape() != shape
            or allocation_gate.shape() not in ([], [1])
        ):
            raise RuntimeErrorUray(
                "memory_write_weights ожидает content/allocation [slots] "
                "и scalar allocation_gate"
            )
        content_values = _flatten(content_weights.data)
        allocation_values = _flatten(allocation_weights.data)
        gate_value = _flatten(allocation_gate.data)[0]
        all_values = content_values + allocation_values + [gate_value]
        if any(not math.isfinite(value) for value in all_values):
            raise RuntimeErrorUray(
                "memory_write_weights требует конечные значения"
            )
        if any(value < 0.0 or value > 1.0 for value in all_values):
            raise RuntimeErrorUray(
                "memory_write_weights значения должны быть в [0,1]"
            )
        output = [
            gate_value * allocation_values[index]
            + (1.0 - gate_value) * content_values[index]
            for index in range(shape[0])
        ]

        def backward(gradient):
            grad_output = _flatten(gradient)
            grad_content = [
                (1.0 - gate_value) * grad_output[index]
                for index in range(shape[0])
            ]
            grad_allocation = [
                gate_value * grad_output[index]
                for index in range(shape[0])
            ]
            grad_gate = sum(
                grad_output[index]
                * (allocation_values[index] - content_values[index])
                for index in range(shape[0])
            )
            return (
                grad_content,
                grad_allocation,
                grad_gate
                if allocation_gate.shape() == []
                else [grad_gate],
            )

        return content_weights._result_owned(
            _from_flat(output, shape),
            (content_weights, allocation_weights, allocation_gate),
            backward,
        )

    @staticmethod
    def ssm_scan(
        inputs, input_kernel, decay, output_kernel, initial_state=None
    ):
        inputs = as_grad_tensor(inputs)
        input_kernel = as_grad_tensor(input_kernel)
        decay = as_grad_tensor(decay)
        output_kernel = as_grad_tensor(output_kernel)
        inputs_shape = inputs.shape()
        input_kernel_shape = input_kernel.shape()
        output_kernel_shape = output_kernel.shape()
        if (
            len(inputs_shape) != 2
            or inputs_shape[0] <= 0
            or inputs_shape[1] <= 0
            or len(input_kernel_shape) != 2
            or input_kernel_shape[0] != inputs_shape[1]
            or input_kernel_shape[1] <= 0
        ):
            raise RuntimeErrorUray(
                "ssm_scan ожидает inputs [time,input] и input_kernel [input,state]"
            )
        steps, input_size = inputs_shape
        state_size = input_kernel_shape[1]
        if (
            decay.shape() != [state_size]
            or len(output_kernel_shape) != 2
            or output_kernel_shape[0] != state_size
            or output_kernel_shape[1] <= 0
        ):
            raise RuntimeErrorUray(
                "ssm_scan ожидает decay [state] и output_kernel [state,output]"
            )
        output_size = output_kernel_shape[1]
        if initial_state is None:
            initial_state = as_grad_tensor([0.0] * state_size)
        else:
            initial_state = as_grad_tensor(initial_state)
        if initial_state.shape() != [state_size]:
            raise RuntimeErrorUray(
                "ssm_scan initial_state должен иметь форму [state]"
            )
        input_values = _flatten(inputs.data)
        input_kernel_values = _flatten(input_kernel.data)
        decay_values = _flatten(decay.data)
        output_kernel_values = _flatten(output_kernel.data)
        initial_values = _flatten(initial_state.data)
        all_values = (
            input_values
            + input_kernel_values
            + decay_values
            + output_kernel_values
            + initial_values
        )
        if any(not math.isfinite(value) for value in all_values):
            raise RuntimeErrorUray("ssm_scan требует конечные значения")
        if any(value < 0.0 or value > 1.0 for value in decay_values):
            raise RuntimeErrorUray("ssm_scan decay должен быть в [0,1]")
        previous_states = []
        states = []
        output_values = []
        state = list(initial_values)
        for step in range(steps):
            previous_states.append(list(state))
            input_offset = step * input_size
            next_state = [
                decay_values[state_index] * state[state_index]
                + sum(
                    input_values[input_offset + input_index]
                    * input_kernel_values[
                        input_index * state_size + state_index
                    ]
                    for input_index in range(input_size)
                )
                for state_index in range(state_size)
            ]
            states.append(next_state)
            output_values.extend(
                sum(
                    next_state[state_index]
                    * output_kernel_values[
                        state_index * output_size + output_index
                    ]
                    for state_index in range(state_size)
                )
                for output_index in range(output_size)
            )
            state = next_state
        final_state = list(state)
        if any(
            not math.isfinite(value)
            for value in output_values + final_state
        ):
            raise RuntimeErrorUray("ssm_scan output переполнен")

        def backward(grad_output=None, grad_final=None):
            grad_outputs = (
                [0.0] * (steps * output_size)
                if grad_output is None
                else _flatten(grad_output)
            )
            grad_final_values = (
                [0.0] * state_size
                if grad_final is None
                else _flatten(grad_final)
            )
            grad_inputs = [0.0] * len(input_values)
            grad_input_kernel = [0.0] * len(input_kernel_values)
            grad_decay = [0.0] * state_size
            grad_output_kernel = [0.0] * len(output_kernel_values)
            grad_state = list(grad_final_values)
            for step in range(steps - 1, -1, -1):
                input_offset = step * input_size
                output_offset = step * output_size
                current_state = states[step]
                previous_state = previous_states[step]
                grad_pre_state = list(grad_state)
                for state_index in range(state_size):
                    for output_index in range(output_size):
                        grad = grad_outputs[output_offset + output_index]
                        kernel_index = (
                            state_index * output_size + output_index
                        )
                        grad_pre_state[state_index] += (
                            grad
                            * output_kernel_values[kernel_index]
                        )
                        grad_output_kernel[kernel_index] += (
                            current_state[state_index] * grad
                        )
                next_grad_state = [0.0] * state_size
                for state_index in range(state_size):
                    grad = grad_pre_state[state_index]
                    grad_decay[state_index] += (
                        grad * previous_state[state_index]
                    )
                    next_grad_state[state_index] = (
                        grad * decay_values[state_index]
                    )
                    for input_index in range(input_size):
                        input_index_flat = input_offset + input_index
                        kernel_index = (
                            input_index * state_size + state_index
                        )
                        grad_inputs[input_index_flat] += (
                            grad * input_kernel_values[kernel_index]
                        )
                        grad_input_kernel[kernel_index] += (
                            input_values[input_index_flat] * grad
                        )
                grad_state = next_grad_state
            return (
                _from_flat(grad_inputs, inputs_shape),
                _from_flat(grad_input_kernel, input_kernel_shape),
                _from_flat(grad_decay, [state_size]),
                _from_flat(grad_output_kernel, output_kernel_shape),
                _from_flat(grad_state, [state_size]),
            )

        return [
            inputs._result_owned(
                _from_flat(output_values, [steps, output_size]),
                (
                    inputs,
                    input_kernel,
                    decay,
                    output_kernel,
                    initial_state,
                ),
                lambda gradient: backward(grad_output=gradient),
            ),
            inputs._result_owned(
                _from_flat(final_state, [state_size]),
                (
                    inputs,
                    input_kernel,
                    decay,
                    output_kernel,
                    initial_state,
                ),
                lambda gradient: backward(grad_final=gradient),
            ),
        ]

    @staticmethod
    def ssm_associative_scan(
        inputs, input_kernel, decay, output_kernel, initial_state=None
    ):
        inputs = as_grad_tensor(inputs)
        input_kernel = as_grad_tensor(input_kernel)
        decay = as_grad_tensor(decay)
        output_kernel = as_grad_tensor(output_kernel)
        inputs_shape = inputs.shape()
        input_kernel_shape = input_kernel.shape()
        output_kernel_shape = output_kernel.shape()
        if (
            len(inputs_shape) != 2
            or inputs_shape[0] <= 0
            or inputs_shape[1] <= 0
            or len(input_kernel_shape) != 2
            or input_kernel_shape[0] != inputs_shape[1]
            or input_kernel_shape[1] <= 0
        ):
            raise RuntimeErrorUray(
                "ssm_associative_scan ожидает inputs [time,input] "
                "и input_kernel [input,state]"
            )
        steps, input_size = inputs_shape
        state_size = input_kernel_shape[1]
        if (
            decay.shape() != [state_size]
            or len(output_kernel_shape) != 2
            or output_kernel_shape[0] != state_size
            or output_kernel_shape[1] <= 0
        ):
            raise RuntimeErrorUray(
                "ssm_associative_scan ожидает decay [state] "
                "и output_kernel [state,output]"
            )
        output_size = output_kernel_shape[1]
        if initial_state is None:
            initial_state = as_grad_tensor([0.0] * state_size)
        else:
            initial_state = as_grad_tensor(initial_state)
        if initial_state.shape() != [state_size]:
            raise RuntimeErrorUray(
                "ssm_associative_scan initial_state должен иметь форму [state]"
            )
        input_values = _flatten(inputs.data)
        input_kernel_values = _flatten(input_kernel.data)
        decay_values = _flatten(decay.data)
        output_kernel_values = _flatten(output_kernel.data)
        initial_values = _flatten(initial_state.data)
        all_values = (
            input_values
            + input_kernel_values
            + decay_values
            + output_kernel_values
            + initial_values
        )
        if any(not math.isfinite(value) for value in all_values):
            raise RuntimeErrorUray(
                "ssm_associative_scan требует конечные значения"
            )
        if any(value < 0.0 or value > 1.0 for value in decay_values):
            raise RuntimeErrorUray(
                "ssm_associative_scan decay должен быть в [0,1]"
            )

        # Each time step is an affine map h -> decay * h + input_projection.
        # Prefix composition uses (a2,b2) o (a1,b1) = (a2*a1,a2*b1+b2).
        factors = [
            list(decay_values)
            for _ in range(steps)
        ]
        biases = [
            [
                sum(
                    input_values[step * input_size + input_index]
                    * input_kernel_values[
                        input_index * state_size + state_index
                    ]
                    for input_index in range(input_size)
                )
                for state_index in range(state_size)
            ]
            for step in range(steps)
        ]
        offset = 1
        while offset < steps:
            previous_factors = factors
            previous_biases = biases
            factors = [list(row) for row in previous_factors]
            biases = [list(row) for row in previous_biases]
            for step in range(offset, steps):
                for state_index in range(state_size):
                    current_factor = previous_factors[step][state_index]
                    factors[step][state_index] = (
                        current_factor
                        * previous_factors[step - offset][state_index]
                    )
                    biases[step][state_index] = (
                        previous_biases[step][state_index]
                        + current_factor
                        * previous_biases[step - offset][state_index]
                    )
            offset *= 2

        states = [
            [
                factors[step][state_index]
                * initial_values[state_index]
                + biases[step][state_index]
                for state_index in range(state_size)
            ]
            for step in range(steps)
        ]
        output_values = [
            sum(
                states[step][state_index]
                * output_kernel_values[
                    state_index * output_size + output_index
                ]
                for state_index in range(state_size)
            )
            for step in range(steps)
            for output_index in range(output_size)
        ]
        final_state = list(states[-1])
        if any(
            not math.isfinite(value)
            for value in output_values + final_state
        ):
            raise RuntimeErrorUray(
                "ssm_associative_scan output переполнен"
            )

        def backward(grad_output=None, grad_final=None):
            grad_outputs = (
                [0.0] * (steps * output_size)
                if grad_output is None
                else _flatten(grad_output)
            )
            grad_final_values = (
                [0.0] * state_size
                if grad_final is None
                else _flatten(grad_final)
            )
            grad_inputs = [0.0] * len(input_values)
            grad_input_kernel = [0.0] * len(input_kernel_values)
            grad_decay = [0.0] * state_size
            grad_output_kernel = [0.0] * len(output_kernel_values)
            grad_state = list(grad_final_values)
            for step in range(steps - 1, -1, -1):
                input_offset = step * input_size
                output_offset = step * output_size
                previous_state = (
                    initial_values if step == 0 else states[step - 1]
                )
                current_state = states[step]
                grad_pre_state = list(grad_state)
                for state_index in range(state_size):
                    for output_index in range(output_size):
                        grad = grad_outputs[output_offset + output_index]
                        kernel_index = (
                            state_index * output_size + output_index
                        )
                        grad_pre_state[state_index] += (
                            grad
                            * output_kernel_values[kernel_index]
                        )
                        grad_output_kernel[kernel_index] += (
                            current_state[state_index] * grad
                        )
                next_grad_state = [0.0] * state_size
                for state_index in range(state_size):
                    grad = grad_pre_state[state_index]
                    grad_decay[state_index] += (
                        grad * previous_state[state_index]
                    )
                    next_grad_state[state_index] = (
                        grad * decay_values[state_index]
                    )
                    for input_index in range(input_size):
                        input_index_flat = input_offset + input_index
                        kernel_index = (
                            input_index * state_size + state_index
                        )
                        grad_inputs[input_index_flat] += (
                            grad * input_kernel_values[kernel_index]
                        )
                        grad_input_kernel[kernel_index] += (
                            input_values[input_index_flat] * grad
                        )
                grad_state = next_grad_state
            return (
                _from_flat(grad_inputs, inputs_shape),
                _from_flat(grad_input_kernel, input_kernel_shape),
                _from_flat(grad_decay, [state_size]),
                _from_flat(grad_output_kernel, output_kernel_shape),
                _from_flat(grad_state, [state_size]),
            )

        parents = (inputs, input_kernel, decay, output_kernel, initial_state)
        return [
            inputs._result_owned(
                _from_flat(output_values, [steps, output_size]),
                parents,
                lambda gradient: backward(grad_output=gradient),
            ),
            inputs._result_owned(
                _from_flat(final_state, [state_size]),
                parents,
                lambda gradient: backward(grad_final=gradient),
            ),
        ]

    @staticmethod
    def selective_ssm_scan(
        inputs, input_kernel, decay_kernel, output_kernel, initial_state=None
    ):
        inputs = as_grad_tensor(inputs)
        input_kernel = as_grad_tensor(input_kernel)
        decay_kernel = as_grad_tensor(decay_kernel)
        output_kernel = as_grad_tensor(output_kernel)
        inputs_shape = inputs.shape()
        input_kernel_shape = input_kernel.shape()
        decay_kernel_shape = decay_kernel.shape()
        output_kernel_shape = output_kernel.shape()
        if (
            len(inputs_shape) != 2
            or inputs_shape[0] <= 0
            or inputs_shape[1] <= 0
            or len(input_kernel_shape) != 2
            or input_kernel_shape[0] != inputs_shape[1]
            or input_kernel_shape[1] <= 0
        ):
            raise RuntimeErrorUray(
                "selective_ssm_scan ожидает inputs [time,input] "
                "и input_kernel [input,state]"
            )
        steps, input_size = inputs_shape
        state_size = input_kernel_shape[1]
        if (
            decay_kernel_shape != [input_size, state_size]
            or len(output_kernel_shape) != 2
            or output_kernel_shape[0] != state_size
            or output_kernel_shape[1] <= 0
        ):
            raise RuntimeErrorUray(
                "selective_ssm_scan ожидает decay_kernel [input,state] "
                "и output_kernel [state,output]"
            )
        output_size = output_kernel_shape[1]
        if initial_state is None:
            initial_state = as_grad_tensor([0.0] * state_size)
        else:
            initial_state = as_grad_tensor(initial_state)
        if initial_state.shape() != [state_size]:
            raise RuntimeErrorUray(
                "selective_ssm_scan initial_state должен иметь форму [state]"
            )
        input_values = _flatten(inputs.data)
        input_kernel_values = _flatten(input_kernel.data)
        decay_kernel_values = _flatten(decay_kernel.data)
        output_kernel_values = _flatten(output_kernel.data)
        initial_values = _flatten(initial_state.data)
        all_values = (
            input_values
            + input_kernel_values
            + decay_kernel_values
            + output_kernel_values
            + initial_values
        )
        if any(not math.isfinite(value) for value in all_values):
            raise RuntimeErrorUray(
                "selective_ssm_scan требует конечные значения"
            )

        previous_states = []
        candidate_states = []
        gates = []
        states = []
        output_values = []
        state = list(initial_values)
        for step in range(steps):
            input_offset = step * input_size
            current_input = input_values[
                input_offset:input_offset + input_size
            ]
            candidate = [
                sum(
                    current_input[input_index]
                    * input_kernel_values[
                        input_index * state_size + state_index
                    ]
                    for input_index in range(input_size)
                )
                for state_index in range(state_size)
            ]
            logits = [
                sum(
                    current_input[input_index]
                    * decay_kernel_values[
                        input_index * state_size + state_index
                    ]
                    for input_index in range(input_size)
                )
                for state_index in range(state_size)
            ]
            gate = [
                (
                    1.0 / (1.0 + math.exp(-value))
                    if value >= 0.0
                    else math.exp(value) / (1.0 + math.exp(value))
                )
                for value in logits
            ]
            next_state = [
                gate[index] * state[index]
                + (1.0 - gate[index]) * candidate[index]
                for index in range(state_size)
            ]
            previous_states.append(list(state))
            candidate_states.append(candidate)
            gates.append(gate)
            states.append(next_state)
            output_values.extend(
                sum(
                    next_state[state_index]
                    * output_kernel_values[
                        state_index * output_size + output_index
                    ]
                    for state_index in range(state_size)
                )
                for output_index in range(output_size)
            )
            state = next_state
        final_state = list(state)
        if any(
            not math.isfinite(value)
            for value in output_values + final_state
        ):
            raise RuntimeErrorUray(
                "selective_ssm_scan output переполнен"
            )

        def backward(grad_output=None, grad_final=None):
            grad_outputs = (
                [0.0] * (steps * output_size)
                if grad_output is None
                else _flatten(grad_output)
            )
            grad_final_values = (
                [0.0] * state_size
                if grad_final is None
                else _flatten(grad_final)
            )
            grad_inputs = [0.0] * len(input_values)
            grad_input_kernel = [0.0] * len(input_kernel_values)
            grad_decay_kernel = [0.0] * len(decay_kernel_values)
            grad_output_kernel = [0.0] * len(output_kernel_values)
            grad_state = list(grad_final_values)
            for step in range(steps - 1, -1, -1):
                input_offset = step * input_size
                output_offset = step * output_size
                current_input = input_values[
                    input_offset:input_offset + input_size
                ]
                previous_state = previous_states[step]
                candidate = candidate_states[step]
                gate = gates[step]
                current_state = states[step]
                grad_pre_state = list(grad_state)
                for state_index in range(state_size):
                    for output_index in range(output_size):
                        grad = grad_outputs[output_offset + output_index]
                        kernel_index = (
                            state_index * output_size + output_index
                        )
                        grad_pre_state[state_index] += (
                            grad
                            * output_kernel_values[kernel_index]
                        )
                        grad_output_kernel[kernel_index] += (
                            current_state[state_index] * grad
                        )
                next_grad_state = [0.0] * state_size
                for state_index in range(state_size):
                    grad = grad_pre_state[state_index]
                    grad_gate = (
                        grad
                        * (
                            previous_state[state_index]
                            - candidate[state_index]
                        )
                    )
                    grad_candidate = (
                        grad * (1.0 - gate[state_index])
                    )
                    next_grad_state[state_index] = (
                        grad * gate[state_index]
                    )
                    grad_logit = (
                        grad_gate
                        * gate[state_index]
                        * (1.0 - gate[state_index])
                    )
                    for input_index in range(input_size):
                        input_index_flat = input_offset + input_index
                        input_kernel_index = (
                            input_index * state_size + state_index
                        )
                        grad_inputs[input_index_flat] += (
                            grad_candidate
                            * input_kernel_values[input_kernel_index]
                            + grad_logit
                            * decay_kernel_values[input_kernel_index]
                        )
                        grad_input_kernel[input_kernel_index] += (
                            current_input[input_index] * grad_candidate
                        )
                        grad_decay_kernel[input_kernel_index] += (
                            current_input[input_index] * grad_logit
                        )
                grad_state = next_grad_state
            return (
                _from_flat(grad_inputs, inputs_shape),
                _from_flat(grad_input_kernel, input_kernel_shape),
                _from_flat(grad_decay_kernel, decay_kernel_shape),
                _from_flat(grad_output_kernel, output_kernel_shape),
                _from_flat(grad_state, [state_size]),
            )

        parents = (
            inputs,
            input_kernel,
            decay_kernel,
            output_kernel,
            initial_state,
        )
        return [
            inputs._result_owned(
                _from_flat(output_values, [steps, output_size]),
                parents,
                lambda gradient: backward(grad_output=gradient),
            ),
            inputs._result_owned(
                _from_flat(final_state, [state_size]),
                parents,
                lambda gradient: backward(grad_final=gradient),
            ),
        ]

    @staticmethod
    def ssm_linear_scan(
        inputs, input_kernel, transition, output_kernel, initial_state=None
    ):
        inputs = as_grad_tensor(inputs)
        input_kernel = as_grad_tensor(input_kernel)
        transition = as_grad_tensor(transition)
        output_kernel = as_grad_tensor(output_kernel)
        inputs_shape = inputs.shape()
        input_kernel_shape = input_kernel.shape()
        transition_shape = transition.shape()
        output_kernel_shape = output_kernel.shape()
        if (
            len(inputs_shape) != 2
            or inputs_shape[0] <= 0
            or inputs_shape[1] <= 0
            or len(input_kernel_shape) != 2
            or input_kernel_shape[0] != inputs_shape[1]
            or input_kernel_shape[1] <= 0
        ):
            raise RuntimeErrorUray(
                "ssm_linear_scan ожидает inputs [time,input] "
                "и input_kernel [input,state]"
            )
        steps, input_size = inputs_shape
        state_size = input_kernel_shape[1]
        if (
            transition_shape != [state_size, state_size]
            or len(output_kernel_shape) != 2
            or output_kernel_shape[0] != state_size
            or output_kernel_shape[1] <= 0
        ):
            raise RuntimeErrorUray(
                "ssm_linear_scan ожидает transition [state,state] "
                "и output_kernel [state,output]"
            )
        output_size = output_kernel_shape[1]
        if initial_state is None:
            initial_state = as_grad_tensor([0.0] * state_size)
        else:
            initial_state = as_grad_tensor(initial_state)
        if initial_state.shape() != [state_size]:
            raise RuntimeErrorUray(
                "ssm_linear_scan initial_state должен иметь форму [state]"
            )
        input_values = _flatten(inputs.data)
        input_kernel_values = _flatten(input_kernel.data)
        transition_values = _flatten(transition.data)
        output_kernel_values = _flatten(output_kernel.data)
        initial_values = _flatten(initial_state.data)
        all_values = (
            input_values
            + input_kernel_values
            + transition_values
            + output_kernel_values
            + initial_values
        )
        if any(not math.isfinite(value) for value in all_values):
            raise RuntimeErrorUray("ssm_linear_scan требует конечные значения")

        previous_states = []
        states = []
        output_values = []
        state = list(initial_values)
        for step in range(steps):
            input_offset = step * input_size
            previous_states.append(list(state))
            next_state = [
                sum(
                    transition_values[
                        state_index * state_size + previous_index
                    ]
                    * state[previous_index]
                    for previous_index in range(state_size)
                )
                + sum(
                    input_values[input_offset + input_index]
                    * input_kernel_values[
                        input_index * state_size + state_index
                    ]
                    for input_index in range(input_size)
                )
                for state_index in range(state_size)
            ]
            states.append(next_state)
            output_values.extend(
                sum(
                    next_state[state_index]
                    * output_kernel_values[
                        state_index * output_size + output_index
                    ]
                    for state_index in range(state_size)
                )
                for output_index in range(output_size)
            )
            state = next_state
        final_state = list(state)
        if any(
            not math.isfinite(value)
            for value in output_values + final_state
        ):
            raise RuntimeErrorUray("ssm_linear_scan output переполнен")

        def backward(grad_output=None, grad_final=None):
            grad_outputs = (
                [0.0] * (steps * output_size)
                if grad_output is None
                else _flatten(grad_output)
            )
            grad_final_values = (
                [0.0] * state_size
                if grad_final is None
                else _flatten(grad_final)
            )
            grad_inputs = [0.0] * len(input_values)
            grad_input_kernel = [0.0] * len(input_kernel_values)
            grad_transition = [0.0] * len(transition_values)
            grad_output_kernel = [0.0] * len(output_kernel_values)
            grad_state = list(grad_final_values)
            for step in range(steps - 1, -1, -1):
                input_offset = step * input_size
                output_offset = step * output_size
                current_state = states[step]
                previous_state = previous_states[step]
                grad_pre_state = list(grad_state)
                for state_index in range(state_size):
                    for output_index in range(output_size):
                        grad = grad_outputs[output_offset + output_index]
                        kernel_index = (
                            state_index * output_size + output_index
                        )
                        grad_pre_state[state_index] += (
                            grad
                            * output_kernel_values[kernel_index]
                        )
                        grad_output_kernel[kernel_index] += (
                            current_state[state_index] * grad
                        )
                next_grad_state = [0.0] * state_size
                for state_index in range(state_size):
                    grad = grad_pre_state[state_index]
                    for previous_index in range(state_size):
                        transition_index = (
                            state_index * state_size + previous_index
                        )
                        grad_transition[transition_index] += (
                            grad * previous_state[previous_index]
                        )
                        next_grad_state[previous_index] += (
                            transition_values[transition_index] * grad
                        )
                    for input_index in range(input_size):
                        input_index_flat = input_offset + input_index
                        kernel_index = (
                            input_index * state_size + state_index
                        )
                        grad_inputs[input_index_flat] += (
                            grad * input_kernel_values[kernel_index]
                        )
                        grad_input_kernel[kernel_index] += (
                            input_values[input_index_flat] * grad
                        )
                grad_state = next_grad_state
            return (
                _from_flat(grad_inputs, inputs_shape),
                _from_flat(grad_input_kernel, input_kernel_shape),
                _from_flat(grad_transition, transition_shape),
                _from_flat(grad_output_kernel, output_kernel_shape),
                _from_flat(grad_state, [state_size]),
            )

        parents = (
            inputs,
            input_kernel,
            transition,
            output_kernel,
            initial_state,
        )
        return [
            inputs._result_owned(
                _from_flat(output_values, [steps, output_size]),
                parents,
                lambda gradient: backward(grad_output=gradient),
            ),
            inputs._result_owned(
                _from_flat(final_state, [state_size]),
                parents,
                lambda gradient: backward(grad_final=gradient),
            ),
        ]

    @staticmethod
    def neural_ode_rk4(initial_state, field_kernel, field_bias, dt, steps):
        initial_state = as_grad_tensor(initial_state)
        field_kernel = as_grad_tensor(field_kernel)
        field_bias = as_grad_tensor(field_bias)
        state_shape = initial_state.shape()
        kernel_shape = field_kernel.shape()
        if (
            len(state_shape) != 1
            or state_shape[0] <= 0
            or kernel_shape != [state_shape[0], state_shape[0]]
            or field_bias.shape() != state_shape
        ):
            raise RuntimeErrorUray(
                "neural_ode_rk4 ожидает state [hidden], "
                "field_kernel [hidden,hidden] и field_bias [hidden]"
            )
        if not isinstance(dt, (int, float)) or isinstance(dt, bool):
            raise RuntimeErrorUray("neural_ode_rk4 dt должен быть числом")
        if (
            not isinstance(steps, int)
            or isinstance(steps, bool)
            or steps < 1
            or steps > 4096
        ):
            raise RuntimeErrorUray(
                "neural_ode_rk4 steps должен быть целым числом от 1 до 4096"
            )
        dt = float(dt)
        if not math.isfinite(dt) or dt == 0.0:
            raise RuntimeErrorUray(
                "neural_ode_rk4 dt должен быть конечным ненулевым числом"
            )
        state_size = state_shape[0]
        state_values = _flatten(initial_state.data)
        kernel_values = _flatten(field_kernel.data)
        bias_values = _flatten(field_bias.data)
        if any(
            not math.isfinite(value)
            for value in state_values + kernel_values + bias_values
        ):
            raise RuntimeErrorUray(
                "neural_ode_rk4 требует конечные значения"
            )

        def vector_field(state):
            return [
                math.tanh(
                    sum(
                        kernel_values[row * state_size + column]
                        * state[column]
                        for column in range(state_size)
                    )
                    + bias_values[row]
                )
                for row in range(state_size)
            ]

        records = []
        state = list(state_values)
        half_dt = dt * 0.5
        for _ in range(steps):
            k1 = vector_field(state)
            state2 = [
                state[index] + half_dt * k1[index]
                for index in range(state_size)
            ]
            k2 = vector_field(state2)
            state3 = [
                state[index] + half_dt * k2[index]
                for index in range(state_size)
            ]
            k3 = vector_field(state3)
            state4 = [
                state[index] + dt * k3[index]
                for index in range(state_size)
            ]
            k4 = vector_field(state4)
            next_state = [
                state[index]
                + dt
                / 6.0
                * (
                    k1[index]
                    + 2.0 * k2[index]
                    + 2.0 * k3[index]
                    + k4[index]
                )
                for index in range(state_size)
            ]
            records.append(
                (
                    list(state),
                    k1,
                    state2,
                    k2,
                    state3,
                    k3,
                    state4,
                    k4,
                )
            )
            state = next_state
        if any(not math.isfinite(value) for value in state):
            raise RuntimeErrorUray("neural_ode_rk4 output переполнен")

        def backward(gradient):
            grad_kernel = [0.0] * len(kernel_values)
            grad_bias = [0.0] * len(bias_values)
            grad_state = _flatten(gradient)
            for record in reversed(records):
                (
                    state0,
                    k1,
                    state2,
                    k2,
                    state3,
                    k3,
                    state4,
                    k4,
                ) = record
                grad_state0 = list(grad_state)
                grad_k1 = [dt / 6.0 * value for value in grad_state]
                grad_k2 = [dt / 3.0 * value for value in grad_state]
                grad_k3 = [dt / 3.0 * value for value in grad_state]
                grad_k4 = [dt / 6.0 * value for value in grad_state]

                def backward_field(field_input, field_output, grad_field):
                    grad_pre_activation = [
                        grad_field[index]
                        * (1.0 - field_output[index] * field_output[index])
                        for index in range(state_size)
                    ]
                    grad_input = [0.0] * state_size
                    for row in range(state_size):
                        grad_bias[row] += grad_pre_activation[row]
                        for column in range(state_size):
                            kernel_index = row * state_size + column
                            grad_kernel[kernel_index] += (
                                grad_pre_activation[row]
                                * field_input[column]
                            )
                            grad_input[column] += (
                                kernel_values[kernel_index]
                                * grad_pre_activation[row]
                            )
                    return grad_input

                grad_state4 = backward_field(state4, k4, grad_k4)
                for index in range(state_size):
                    grad_state0[index] += grad_state4[index]
                    grad_k3[index] += dt * grad_state4[index]

                grad_state3 = backward_field(state3, k3, grad_k3)
                for index in range(state_size):
                    grad_state0[index] += grad_state3[index]
                    grad_k2[index] += half_dt * grad_state3[index]

                grad_state2 = backward_field(state2, k2, grad_k2)
                for index in range(state_size):
                    grad_state0[index] += grad_state2[index]
                    grad_k1[index] += half_dt * grad_state2[index]

                grad_state1 = backward_field(state0, k1, grad_k1)
                for index in range(state_size):
                    grad_state0[index] += grad_state1[index]
                grad_state = grad_state0
            return (
                _from_flat(grad_state, state_shape),
                _from_flat(grad_kernel, kernel_shape),
                _from_flat(grad_bias, state_shape),
            )

        return initial_state._result_owned(
            _from_flat(state, state_shape),
            (initial_state, field_kernel, field_bias),
            backward,
        )

    @staticmethod
    def rotary_embedding(value, base=10000.0):
        value = as_grad_tensor(value)
        shape = value.shape()
        if (
            len(shape) not in (2, 3)
            or shape[-2] <= 0
            or shape[-1] <= 0
            or shape[-1] % 2 != 0
        ):
            raise RuntimeErrorUray(
                "rotary_embedding ожидает [sequence, even_features] "
                "или [batch, sequence, even_features]"
            )
        if (
            not isinstance(base, (int, float))
            or isinstance(base, bool)
            or not math.isfinite(base)
            or base <= 1.0
        ):
            raise RuntimeErrorUray(
                "rotary_embedding base должен быть конечным числом > 1"
            )
        batch_size = shape[0] if len(shape) == 3 else 1
        sequence_length = shape[-2]
        features = shape[-1]
        pairs = features // 2
        values = _flatten(value.data)
        output = [0.0] * len(values)
        rotations = []
        for batch_index in range(batch_size):
            for position in range(sequence_length):
                for pair_index in range(pairs):
                    angle = position / (
                        float(base) ** (2.0 * pair_index / features)
                    )
                    cosine = math.cos(angle)
                    sine = math.sin(angle)
                    index = (
                        (batch_index * sequence_length + position)
                        * features
                        + pair_index * 2
                    )
                    first = values[index]
                    second = values[index + 1]
                    output[index] = first * cosine - second * sine
                    output[index + 1] = first * sine + second * cosine
                    rotations.append((index, cosine, sine))
        if any(not math.isfinite(number) for number in output):
            raise RuntimeErrorUray("rotary_embedding output переполнен")

        def backward(gradient):
            grad_values = _flatten(gradient)
            grad_input = [0.0] * len(values)
            for index, cosine, sine in rotations:
                grad_first = grad_values[index]
                grad_second = grad_values[index + 1]
                grad_input[index] = (
                    grad_first * cosine + grad_second * sine
                )
                grad_input[index + 1] = (
                    -grad_first * sine + grad_second * cosine
                )
            return (_from_flat(grad_input, shape),)

        return value._result_owned(
            _from_flat(output, shape),
            (value,),
            backward,
        )

    def multihead_attention(
        self,
        weights,
        biases,
        heads=1,
        causal=False,
        key_padding_mask=None,
        query_padding_mask=None,
        rotary=False,
    ):
        """Scaled dot-product self-attention for [sequence, features] inputs."""
        if key_padding_mask is not None or query_padding_mask is not None:
            return self.multihead_cross_attention(
                self,
                weights,
                biases,
                heads=heads,
                key_padding_mask=key_padding_mask,
                query_padding_mask=query_padding_mask,
                causal=causal,
                rotary=rotary,
            )
        if len(self.shape()) not in (2, 3):
            raise RuntimeErrorUray(
                "multihead_attention ожидает [sequence, features] "
                "или [batch, sequence, features]"
            )
        if not isinstance(heads, int) or isinstance(heads, bool) or heads <= 0:
            raise RuntimeErrorUray("multihead_attention: heads должен быть > 0")
        if not isinstance(causal, bool):
            raise RuntimeErrorUray("multihead_attention: causal должен быть bool")
        if not isinstance(rotary, bool):
            raise RuntimeErrorUray("multihead_attention: rotary должен быть bool")
        if len(weights) != 4 or len(biases) != 4:
            raise RuntimeErrorUray("multihead_attention ожидает 4 матрицы и 4 bias")
        weights = [as_grad_tensor(value) for value in weights]
        biases = [as_grad_tensor(value) for value in biases]
        original_shape = self.shape()
        squeeze_batch = len(original_shape) == 2
        batch_count, sequence, features = (
            [1] + original_shape if squeeze_batch else original_shape
        )
        if sequence <= 0 or features <= 0 or features % heads:
            raise RuntimeErrorUray(
                "multihead_attention: features должны делиться на heads"
            )
        for weight, bias in zip(weights, biases):
            if weight.shape() != [features, features] or bias.shape() != [features]:
                raise RuntimeErrorUray(
                    "multihead_attention: проекции должны иметь форму "
                    "[features, features] и [features]"
                )
        depth = features // heads
        if rotary and depth % 2:
            raise RuntimeErrorUray(
                "multihead_attention rotary требует чётную размерность head"
            )
        scale = 1.0 / math.sqrt(depth)
        parents = (self, *weights, *biases)
        native = get_native()
        if rotary:
            native = None
        if native is not None:
            output_data, cache = native.multihead_attention_forward(
                self._data,
                [weight._data for weight in weights],
                [bias._data for bias in biases],
                heads,
                causal,
                as_buffer=True,
            )

            def backward(gradient):
                return native.multihead_attention_backward(
                    gradient, cache, as_buffer=True
                )

            return self._result_owned(output_data, parents, backward)

        x_data = [self.data] if squeeze_batch else self.data
        np = get_numpy()

        if np is not None:
            x_array = np.asarray(x_data, dtype=float)
            weight_arrays = [
                np.asarray(value.data, dtype=float) for value in weights
            ]
            bias_arrays = [
                np.asarray(value.data, dtype=float) for value in biases
            ]
            gpu_backend = get_backend() == "gpu"
            if gpu_backend:
                qkv_weight = np.concatenate(weight_arrays[:3], axis=1)
                qkv_bias = np.concatenate(bias_arrays[:3], axis=0)
                qkv_projected = x_array @ qkv_weight + qkv_bias
                projected = list(np.split(qkv_projected, 3, axis=-1))
            else:
                projected = [
                    x_array @ weight_arrays[index] + bias_arrays[index]
                    for index in range(3)
                ]
            q, k, v = [
                value.reshape(batch_count, sequence, heads, depth).transpose(
                    0, 2, 1, 3
                )
                for value in projected
            ]
            if rotary:
                def rotate_array(value, inverse=False):
                    rotated = value.copy()
                    for position in range(sequence):
                        for pair_index in range(depth // 2):
                            angle = position / (
                                10000.0 ** (2.0 * pair_index / depth)
                            )
                            cosine = math.cos(angle)
                            sine = (
                                -math.sin(angle)
                                if inverse
                                else math.sin(angle)
                            )
                            first = value[:, :, position, 2 * pair_index]
                            second = value[
                                :, :, position, 2 * pair_index + 1
                            ]
                            rotated[:, :, position, 2 * pair_index] = (
                                first * cosine - second * sine
                            )
                            rotated[
                                :, :, position, 2 * pair_index + 1
                            ] = first * sine + second * cosine
                    return rotated

                q = rotate_array(q)
                k = rotate_array(k)
            future_mask = None
            attention_softmax_kernels = (
                _gpu_softmax_kernels(np)
                if gpu_backend
                and sequence <= 256
                and hasattr(np, "ElementwiseKernel")
                else None
            )
            attention_row_kernels = (
                _gpu_attention_row_kernels(np, q.dtype)
                if gpu_backend
                and sequence <= 32
                and hasattr(np, "RawKernel")
                else None
            )
            attention_score_softmax_kernel = (
                _gpu_attention_softmax_kernel(np)
                if gpu_backend
                and attention_row_kernels is None
                and sequence <= 32
                and hasattr(np, "ElementwiseKernel")
                else None
            )
            if attention_row_kernels is not None:
                scores = q @ k.transpose(0, 1, 3, 2)
                if not scores.flags.c_contiguous:
                    scores = np.ascontiguousarray(scores)
                probabilities = np.empty_like(scores)
                rows = scores.size // sequence
                attention_row_kernels[0](
                    (rows,),
                    (1,),
                    (
                        scores,
                        probabilities,
                        np.int64(sequence),
                        scores.dtype.type(scale),
                        np.int64(causal),
                    ),
                )
            elif attention_score_softmax_kernel is not None:
                scores = q @ k.transpose(0, 1, 3, 2)
                if not scores.flags.c_contiguous:
                    scores = np.ascontiguousarray(scores)
                probabilities = attention_score_softmax_kernel(
                    scores,
                    scores,
                    np.int64(sequence),
                    scores.dtype.type(scale),
                    np.int64(causal),
                )
            else:
                scores = (q @ k.transpose(0, 1, 3, 2)) * scale
                if causal:
                    future_mask = np.triu(
                        np.ones((sequence, sequence), dtype=bool), k=1
                    )
                    scores = np.where(
                        future_mask[None, None, :, :], -1e30, scores
                    )
                if attention_softmax_kernels is not None:
                    if not scores.flags.c_contiguous:
                        scores = np.ascontiguousarray(scores)
                    probabilities = attention_softmax_kernels[0](
                        scores,
                        scores,
                        np.int64(sequence),
                    )
                else:
                    scores -= scores.max(axis=-1, keepdims=True)
                    probabilities = np.exp(scores)
                    probabilities /= probabilities.sum(axis=-1, keepdims=True)
            context = probabilities @ v
            merged = context.transpose(0, 2, 1, 3).reshape(
                batch_count, sequence, features
            )
            output = merged @ weight_arrays[3] + bias_arrays[3]

            def backward(gradient):
                grad = np.asarray(
                    [gradient] if squeeze_batch else gradient, dtype=float
                )
                grad_weights = [None] * 4
                grad_biases = [None] * 4
                grad_weights[3] = np.einsum("bse,bsd->ed", merged, grad)
                grad_biases[3] = grad.sum(axis=(0, 1))
                grad_merged = grad @ weight_arrays[3].T
                grad_context = grad_merged.reshape(
                    batch_count, sequence, heads, depth
                ).transpose(0, 2, 1, 3)
                if gpu_backend:
                    grad_v = (
                        probabilities.transpose(0, 1, 3, 2) @ grad_context
                    )
                    grad_probability = (
                        grad_context @ v.transpose(0, 1, 3, 2)
                    )
                    if attention_row_kernels is not None:
                        grad_score = np.empty_like(grad_probability)
                        rows = grad_probability.size // sequence
                        attention_row_kernels[1](
                            (rows,),
                            (1,),
                            (
                                grad_probability,
                                probabilities,
                                grad_score,
                                np.int64(sequence),
                                probabilities.dtype.type(scale),
                            ),
                        )
                    elif attention_softmax_kernels is not None:
                        grad_score = _gpu_attention_softmax_backward_kernel(
                            np
                        )(
                            grad_probability,
                            grad_probability,
                            probabilities,
                            np.int64(sequence),
                            probabilities.dtype.type(scale),
                        )
                    else:
                        grad_score = probabilities * (
                            grad_probability
                            - (grad_probability * probabilities).sum(
                                axis=-1, keepdims=True
                            )
                        )
                    if (
                        future_mask is not None
                        and attention_softmax_kernels is None
                    ):
                        grad_score = np.where(
                            future_mask[None, None, :, :],
                            0.0,
                            grad_score,
                        )
                    if attention_softmax_kernels is None:
                        grad_score *= scale
                    grad_q = grad_score @ k
                    grad_k = (
                        grad_score.transpose(0, 1, 3, 2) @ q
                    )
                else:
                    grad_q = np.zeros_like(q)
                    grad_k = np.zeros_like(k)
                    grad_v = np.zeros_like(v)
                    for head in range(heads):
                        probability = probabilities[:, head]
                        grad_head = grad_context[:, head]
                        value_head = v[:, head]
                        query_head = q[:, head]
                        key_head = k[:, head]
                        grad_v[:, head] = (
                            probability.transpose(0, 2, 1) @ grad_head
                        )
                        grad_probability = (
                            grad_head @ value_head.transpose(0, 2, 1)
                        )
                        grad_score = probability * (
                            grad_probability
                            - (grad_probability * probability).sum(
                                axis=-1, keepdims=True
                            )
                        )
                        if future_mask is not None:
                            grad_score = np.where(
                                future_mask[None, :, :], 0.0, grad_score
                            )
                        grad_q[:, head] = (grad_score @ key_head) * scale
                        grad_k[:, head] = (
                            grad_score.transpose(0, 2, 1) @ query_head
                        ) * scale
                if rotary:
                    grad_q = rotate_array(grad_q, inverse=True)
                    grad_k = rotate_array(grad_k, inverse=True)
                grad_projected = [
                    value.transpose(0, 2, 1, 3).reshape(
                        batch_count, sequence, features
                    )
                    for value in (grad_q, grad_k, grad_v)
                ]
                if gpu_backend:
                    grad_projected_qkv = np.concatenate(
                        grad_projected, axis=-1
                    )
                    input_rows = x_array.reshape(-1, features)
                    projected_gradient_rows = grad_projected_qkv.reshape(
                        -1, 3 * features
                    )
                    qkv_weight_gradient = (
                        input_rows.transpose(1, 0)
                        @ projected_gradient_rows
                    )
                    grad_weights[:3] = list(
                        np.split(qkv_weight_gradient, 3, axis=1)
                    )
                    qkv_bias_gradient = projected_gradient_rows.sum(axis=0)
                    grad_biases[:3] = list(
                        np.split(qkv_bias_gradient, 3, axis=0)
                    )
                    grad_input = grad_projected_qkv @ qkv_weight.T
                else:
                    grad_input = np.zeros_like(x_array)
                    for index in range(3):
                        grad_weights[index] = np.einsum(
                            "bse,bsd->ed", x_array, grad_projected[index]
                        )
                        grad_biases[index] = grad_projected[index].sum(
                            axis=(0, 1)
                        )
                        grad_input += (
                            grad_projected[index] @ weight_arrays[index].T
                        )
                result = [
                    _array_to_data(grad_input[0] if squeeze_batch else grad_input)
                ]
                result.extend(_array_to_data(value) for value in grad_weights)
                result.extend(_array_to_data(value) for value in grad_biases)
                return tuple(result)

            return self._result(
                _array_to_data(output[0] if squeeze_batch else output),
                parents,
                backward,
            )

        projected_batches = []
        caches = []
        for sample in x_data:
            projected = [
                _broadcast_binary(_matmul(sample, weights[index].data),
                                  biases[index].data, lambda a, b: a + b)
                for index in range(3)
            ]
            query_heads = [
                [row[head * depth:(head + 1) * depth] for row in projected[0]]
                for head in range(heads)
            ]
            key_heads = [
                [row[head * depth:(head + 1) * depth] for row in projected[1]]
                for head in range(heads)
            ]
            if rotary:
                def rotate_sequence(sequence_values, inverse=False):
                    rotated = [list(row) for row in sequence_values]
                    for position in range(sequence):
                        for pair_index in range(depth // 2):
                            angle = position / (
                                10000.0 ** (2.0 * pair_index / depth)
                            )
                            cosine = math.cos(angle)
                            sine = (
                                -math.sin(angle)
                                if inverse
                                else math.sin(angle)
                            )
                            first = sequence_values[position][2 * pair_index]
                            second = sequence_values[position][
                                2 * pair_index + 1
                            ]
                            rotated[position][2 * pair_index] = (
                                first * cosine - second * sine
                            )
                            rotated[position][2 * pair_index + 1] = (
                                first * sine + second * cosine
                            )
                    return rotated

                query_heads = [
                    rotate_sequence(head_values)
                    for head_values in query_heads
                ]
                key_heads = [
                    rotate_sequence(head_values)
                    for head_values in key_heads
                ]
            value_heads = [
                [row[head * depth:(head + 1) * depth] for row in projected[2]]
                for head in range(heads)
            ]
            probabilities = []
            contexts = []
            for head in range(heads):
                score = _scale_data(
                    _matmul(query_heads[head], _transpose(key_heads[head])),
                    scale,
                )
                if causal:
                    for row in range(sequence):
                        for column in range(row + 1, sequence):
                            score[row][column] = -1e30
                probability = _softmax_rows(score)
                context = _matmul(probability, value_heads[head])
                probabilities.append(probability)
                contexts.append(context)
            merged = [
                [
                    contexts[head][position][feature]
                    for head in range(heads)
                    for feature in range(depth)
                ]
                for position in range(sequence)
            ]
            output = _broadcast_binary(
                _matmul(merged, weights[3].data),
                biases[3].data,
                lambda a, b: a + b,
            )
            projected_batches.append(output)
            caches.append((
                sample, query_heads, key_heads, value_heads, probabilities, merged
            ))

        def backward(gradient):
            if not isinstance(gradient, (list, tuple)) and hasattr(
                gradient, "to_nested"
            ):
                gradient = gradient.to_nested()
            grad_batches = [gradient] if squeeze_batch else gradient
            grad_input_batches = []
            grad_weights = [_zeros_like(value.data) for value in weights]
            grad_biases = [_zeros_like(value.data) for value in biases]
            for batch_index, grad_output in enumerate(grad_batches):
                sample, query_heads, key_heads, value_heads, probabilities, merged = (
                    caches[batch_index]
                )
                grad_weights[3] = _add_data(
                    grad_weights[3],
                    _matmul(_transpose(merged), grad_output),
                )
                grad_biases[3] = _add_data(
                    grad_biases[3], _sum_axis0(grad_output)
                )
                grad_merged = _matmul(
                    grad_output, _transpose(weights[3].data)
                )
                grad_query_heads, grad_key_heads, grad_value_heads = [], [], []
                for head in range(heads):
                    start = head * depth
                    end = start + depth
                    grad_context = [
                        row[start:end] for row in grad_merged
                    ]
                    probability = probabilities[head]
                    value_head = value_heads[head]
                    query_head = query_heads[head]
                    key_head = key_heads[head]
                    grad_value_heads.append(
                        _matmul(_transpose(probability), grad_context)
                    )
                    grad_probability = _matmul(
                        grad_context, _transpose(value_head)
                    )
                    grad_score = []
                    for row in range(sequence):
                        dot = sum(
                            grad_probability[row][column]
                            * probability[row][column]
                            for column in range(sequence)
                        )
                        grad_score.append([
                            0.0 if causal and column > row else
                            probability[row][column]
                            * (grad_probability[row][column] - dot)
                            for column in range(sequence)
                        ])
                    grad_query_heads.append(_scale_data(
                        _matmul(grad_score, key_head), scale
                    ))
                    grad_key_heads.append(_scale_data(
                        _matmul(_transpose(grad_score), query_head), scale
                    ))
                if rotary:
                    grad_query_heads = [
                        rotate_sequence(head_values, inverse=True)
                        for head_values in grad_query_heads
                    ]
                    grad_key_heads = [
                        rotate_sequence(head_values, inverse=True)
                        for head_values in grad_key_heads
                    ]
                grad_projected = []
                for head_groups in (
                    grad_query_heads, grad_key_heads, grad_value_heads
                ):
                    grad_projected.append([
                        [
                            head_groups[head][position][feature]
                            for head in range(heads)
                            for feature in range(depth)
                        ]
                        for position in range(sequence)
                    ])
                grad_input = _zeros_like(sample)
                for index in range(3):
                    grad_weights[index] = _add_data(
                        grad_weights[index],
                        _matmul(
                            _transpose(sample), grad_projected[index]
                        ),
                    )
                    grad_biases[index] = _add_data(
                        grad_biases[index], _sum_axis0(grad_projected[index])
                    )
                    grad_input = _add_data(
                        grad_input,
                        _matmul(
                            grad_projected[index],
                            _transpose(weights[index].data),
                        ),
                    )
                grad_input_batches.append(grad_input)
            result = [grad_input_batches[0] if squeeze_batch else grad_input_batches]
            result.extend(grad_weights)
            result.extend(grad_biases)
            return tuple(result)

        output_data = projected_batches[0] if squeeze_batch else projected_batches
        return self._result(output_data, parents, backward)

    def multihead_cross_attention(
        self,
        context,
        weights,
        biases,
        heads=1,
        key_padding_mask=None,
        query_padding_mask=None,
        causal=False,
        rotary=False,
    ):
        """Multi-head attention with separate query and key/value sequences.

        Boolean masks use True for padded/blocked positions. This path is
        intentionally correctness-first and currently uses the Python kernel.
        """
        context = as_grad_tensor(context)
        query_shape = self.shape()
        context_shape = context.shape()
        if len(query_shape) not in (2, 3) or len(context_shape) not in (2, 3):
            raise RuntimeErrorUray(
                "multihead_cross_attention ожидает [sequence, features] "
                "или [batch, sequence, features]"
            )
        if (len(query_shape) == 3) != (len(context_shape) == 3):
            raise RuntimeErrorUray(
                "multihead_cross_attention требует одинаковую batch-размерность"
            )
        if not isinstance(heads, int) or isinstance(heads, bool) or heads <= 0:
            raise RuntimeErrorUray(
                "multihead_cross_attention: heads должен быть > 0"
            )
        if not isinstance(causal, bool):
            raise RuntimeErrorUray(
                "multihead_cross_attention: causal должен быть bool"
            )
        if not isinstance(rotary, bool):
            raise RuntimeErrorUray(
                "multihead_cross_attention: rotary должен быть bool"
            )
        squeeze_batch = len(query_shape) == 2
        if squeeze_batch:
            query_batches = [self.data]
            context_batches = [context.data]
            batch_count = 1
            query_length, query_features = query_shape
            context_length, context_features = context_shape
        else:
            batch_count, query_length, query_features = query_shape
            context_batch, context_length, context_features = context_shape
            if batch_count != context_batch:
                raise RuntimeErrorUray(
                    "multihead_cross_attention: batch query/context не совпадают"
                )
            query_batches = self.data
            context_batches = context.data
        if (
            query_length <= 0
            or context_length <= 0
            or query_features <= 0
            or context_features <= 0
            or query_features % heads
        ):
            raise RuntimeErrorUray(
                "multihead_cross_attention: длины должны быть > 0, "
                "а query_dim должен делиться на heads"
            )
        if len(weights) != 4 or len(biases) != 4:
            raise RuntimeErrorUray(
                "multihead_cross_attention ожидает 4 матрицы и 4 bias"
            )
        weights = [as_grad_tensor(value) for value in weights]
        biases = [as_grad_tensor(value) for value in biases]
        expected_weights = [
            [query_features, query_features],
            [context_features, query_features],
            [context_features, query_features],
            [query_features, query_features],
        ]
        for index, (weight, bias) in enumerate(zip(weights, biases)):
            if (
                weight.shape() != expected_weights[index]
                or bias.shape() != [query_features]
            ):
                raise RuntimeErrorUray(
                    "multihead_cross_attention: формы проекций должны быть "
                    f"{expected_weights[index]} с bias [{query_features}]"
                )

        def normalize_mask(mask, length, name):
            if mask is None:
                return [[False] * length for _ in range(batch_count)]
            if isinstance(mask, GradTensor):
                mask = mask.data
            elif isinstance(mask, Tensor):
                mask = mask.to_list()
            try:
                shape = _shape(mask)
            except (TypeError, ValueError) as error:
                raise RuntimeErrorUray(
                    f"{name}: маска должна быть логическим вектором или матрицей"
                ) from error
            if shape == [length]:
                rows = [list(mask) for _ in range(batch_count)]
            elif shape == [batch_count, length]:
                rows = [list(row) for row in mask]
            elif squeeze_batch and shape == [1, length]:
                rows = [list(mask[0])]
            else:
                raise RuntimeErrorUray(
                    f"{name}: ожидается форма [{length}] или "
                    f"[{batch_count}, {length}]"
                )
            if any(type(value) is not bool for row in rows for value in row):
                raise RuntimeErrorUray(
                    f"{name}: True означает padding, нужны bool-элементы"
                )
            return rows

        key_masks = normalize_mask(
            key_padding_mask, context_length, "key_padding_mask"
        )
        query_masks = normalize_mask(
            query_padding_mask, query_length, "query_padding_mask"
        )
        depth = query_features // heads
        if rotary and depth % 2:
            raise RuntimeErrorUray(
                "multihead_cross_attention rotary требует чётную размерность head"
            )
        scale = 1.0 / math.sqrt(depth)
        weight_data = [weight.data for weight in weights]
        bias_data = [bias.data for bias in biases]
        parents = (self, context, *weights, *biases)
        np = get_numpy()
        if get_backend() == "gpu" and np is not None:
            query_array = np.asarray(self._data, dtype=float)
            context_array = np.asarray(context._data, dtype=float)
            if squeeze_batch:
                query_array = query_array[None, :, :]
                context_array = context_array[None, :, :]
            weight_arrays = [
                np.asarray(weight._data, dtype=float) for weight in weights
            ]
            bias_arrays = [
                np.asarray(bias._data, dtype=float) for bias in biases
            ]
            key_mask_array = np.asarray(key_masks, dtype=bool)
            query_mask_array = np.asarray(query_masks, dtype=bool)

            def rotate_heads(values, inverse=False):
                if not rotary:
                    return values
                length = values.shape[2]
                positions = np.arange(length, dtype=float)[:, None]
                frequencies = 1.0 / (
                    10000.0 ** (
                        np.arange(depth // 2, dtype=float) * 2.0 / depth
                    )
                )
                angles = positions * frequencies[None, :]
                cosine = np.cos(angles)[None, None, :, :]
                sine = np.sin(angles)[None, None, :, :]
                even = values[..., 0::2]
                odd = values[..., 1::2]
                rotated = np.empty_like(values)
                if inverse:
                    rotated[..., 0::2] = even * cosine + odd * sine
                    rotated[..., 1::2] = -even * sine + odd * cosine
                else:
                    rotated[..., 0::2] = even * cosine - odd * sine
                    rotated[..., 1::2] = even * sine + odd * cosine
                return rotated

            projected_query = query_array @ weight_arrays[0] + bias_arrays[0]
            projected_key = context_array @ weight_arrays[1] + bias_arrays[1]
            projected_value = context_array @ weight_arrays[2] + bias_arrays[2]
            query_heads = projected_query.reshape(
                batch_count, query_length, heads, depth
            ).transpose(0, 2, 1, 3)
            key_heads = projected_key.reshape(
                batch_count, context_length, heads, depth
            ).transpose(0, 2, 1, 3)
            value_heads = projected_value.reshape(
                batch_count, context_length, heads, depth
            ).transpose(0, 2, 1, 3)
            query_heads = rotate_heads(query_heads)
            key_heads = rotate_heads(key_heads)

            allowed = ~key_mask_array[:, None, None, :]
            if causal:
                causal_blocked = (
                    np.arange(context_length)[None, :]
                    > np.arange(query_length)[:, None]
                )
                allowed = allowed & ~causal_blocked[None, None, :, :]
            valid_rows = np.any(allowed, axis=-1)
            valid_rows = valid_rows | query_mask_array[:, None, :]
            if not bool(np.all(valid_rows)):
                raise RuntimeErrorUray(
                    "multihead attention: для query нет доступных key"
                )

            scores = (
                query_heads @ key_heads.transpose(0, 1, 3, 2)
            ) * scale
            scores = np.where(allowed, scores, -1e30)
            scores = scores - np.max(scores, axis=-1, keepdims=True)
            probabilities = np.exp(scores)
            probabilities = probabilities / np.sum(
                probabilities, axis=-1, keepdims=True
            )
            contexts = probabilities @ value_heads
            merged = contexts.transpose(0, 2, 1, 3).reshape(
                batch_count, query_length, query_features
            )
            output = merged @ weight_arrays[3] + bias_arrays[3]
            output = np.where(query_mask_array[:, :, None], 0.0, output)
            output_data = output[0] if squeeze_batch else output

            def backward(gradient):
                grad_output = np.asarray(
                    gradient if not squeeze_batch else gradient[None, :, :],
                    dtype=float,
                )
                grad_output = np.where(
                    query_mask_array[:, :, None], 0.0, grad_output
                )
                grad_weights = [None] * 4
                grad_biases = [None] * 4
                grad_weights[3] = np.einsum(
                    "bse,bsd->ed", merged, grad_output
                )
                grad_biases[3] = grad_output.sum(axis=(0, 1))
                grad_merged = grad_output @ weight_arrays[3].T
                grad_context_heads = grad_merged.reshape(
                    batch_count, query_length, heads, depth
                ).transpose(0, 2, 1, 3)
                grad_value_heads = (
                    probabilities.transpose(0, 1, 3, 2)
                    @ grad_context_heads
                )
                grad_probabilities = (
                    grad_context_heads
                    @ value_heads.transpose(0, 1, 3, 2)
                )
                grad_scores = probabilities * (
                    grad_probabilities
                    - np.sum(
                        grad_probabilities * probabilities,
                        axis=-1,
                        keepdims=True,
                    )
                )
                grad_scores = np.where(allowed, grad_scores, 0.0)
                grad_query_heads = (
                    grad_scores @ key_heads
                ) * scale
                grad_key_heads = (
                    grad_scores.transpose(0, 1, 3, 2) @ query_heads
                ) * scale
                grad_query_heads = rotate_heads(
                    grad_query_heads, inverse=True
                )
                grad_key_heads = rotate_heads(grad_key_heads, inverse=True)
                grad_projected_query = grad_query_heads.transpose(
                    0, 2, 1, 3
                ).reshape(batch_count, query_length, query_features)
                grad_projected_key = grad_key_heads.transpose(
                    0, 2, 1, 3
                ).reshape(batch_count, context_length, query_features)
                grad_projected_value = grad_value_heads.transpose(
                    0, 2, 1, 3
                ).reshape(batch_count, context_length, query_features)

                grad_weights[0] = np.einsum(
                    "bse,bsd->ed", query_array, grad_projected_query
                )
                grad_weights[1] = np.einsum(
                    "bse,bsd->ed", context_array, grad_projected_key
                )
                grad_weights[2] = np.einsum(
                    "bse,bsd->ed", context_array, grad_projected_value
                )
                grad_biases[0] = grad_projected_query.sum(axis=(0, 1))
                grad_biases[1] = grad_projected_key.sum(axis=(0, 1))
                grad_biases[2] = grad_projected_value.sum(axis=(0, 1))
                grad_query = (
                    grad_projected_query @ weight_arrays[0].T
                )
                grad_context = (
                    grad_projected_key @ weight_arrays[1].T
                    + grad_projected_value @ weight_arrays[2].T
                )
                if squeeze_batch:
                    grad_query = grad_query[0]
                    grad_context = grad_context[0]
                return (
                    _array_to_data(grad_query),
                    _array_to_data(grad_context),
                    *(_array_to_data(value) for value in grad_weights),
                    *(_array_to_data(value) for value in grad_biases),
                )

            return self._result(
                _array_to_data(output_data), parents, backward
            )

        def project(rows, weight, bias):
            return _broadcast_binary(
                _matmul(rows, weight), bias, lambda left, right: left + right
            )

        def rotate_rows(rows, inverse=False):
            if not rotary:
                return [list(row) for row in rows]
            rotated = [list(row) for row in rows]
            for position in range(len(rows)):
                for head in range(heads):
                    start = head * depth
                    for pair_index in range(depth // 2):
                        angle = position / (
                            10000.0 ** (2.0 * pair_index / depth)
                        )
                        cosine = math.cos(angle)
                        sine = (
                            -math.sin(angle)
                            if inverse
                            else math.sin(angle)
                        )
                        index = start + pair_index * 2
                        first = rows[position][index]
                        second = rows[position][index + 1]
                        rotated[position][index] = (
                            first * cosine - second * sine
                        )
                        rotated[position][index + 1] = (
                            first * sine + second * cosine
                        )
            return rotated

        outputs = []
        caches = []
        for batch_index in range(batch_count):
            query_rows = query_batches[batch_index]
            context_rows = context_batches[batch_index]
            projected_query = project(query_rows, weight_data[0], bias_data[0])
            projected_key = project(context_rows, weight_data[1], bias_data[1])
            projected_value = project(context_rows, weight_data[2], bias_data[2])
            projected_query = rotate_rows(projected_query)
            projected_key = rotate_rows(projected_key)
            query_heads = [
                [
                    row[head * depth:(head + 1) * depth]
                    for row in projected_query
                ]
                for head in range(heads)
            ]
            key_heads = [
                [
                    row[head * depth:(head + 1) * depth]
                    for row in projected_key
                ]
                for head in range(heads)
            ]
            value_heads = [
                [
                    row[head * depth:(head + 1) * depth]
                    for row in projected_value
                ]
                for head in range(heads)
            ]
            probabilities = []
            contexts = []
            for head in range(heads):
                head_probabilities = []
                for query_index in range(query_length):
                    if query_masks[batch_index][query_index]:
                        head_probabilities.append([0.0] * context_length)
                        continue
                    scores = [
                        sum(
                            query_heads[head][query_index][feature]
                            * key_heads[head][key_index][feature]
                            for feature in range(depth)
                        ) * scale
                        for key_index in range(context_length)
                    ]
                    allowed = [
                        not key_masks[batch_index][key_index]
                        and not (causal and key_index > query_index)
                        for key_index in range(context_length)
                    ]
                    if not any(allowed):
                        raise RuntimeErrorUray(
                            "multihead attention: для query нет доступных key"
                        )
                    for key_index, is_allowed in enumerate(allowed):
                        if not is_allowed:
                            scores[key_index] = -1e30
                    head_probabilities.append(_softmax_rows([scores])[0])
                contexts.append(
                    _matmul(head_probabilities, value_heads[head])
                )
                probabilities.append(head_probabilities)
            merged = [
                [
                    contexts[head][query_index][feature]
                    for head in range(heads)
                    for feature in range(depth)
                ]
                for query_index in range(query_length)
            ]
            output = project(merged, weight_data[3], bias_data[3])
            for query_index, is_padding in enumerate(query_masks[batch_index]):
                if is_padding:
                    output[query_index] = [0.0] * query_features
            outputs.append(output)
            caches.append((
                query_rows,
                context_rows,
                query_heads,
                key_heads,
                value_heads,
                probabilities,
                merged,
                key_masks[batch_index],
                query_masks[batch_index],
            ))

        def backward(gradient):
            if not isinstance(gradient, (list, tuple)) and hasattr(
                gradient, "to_nested"
            ):
                gradient = gradient.to_nested()
            grad_batches = [gradient] if squeeze_batch else gradient
            grad_query_batches = []
            grad_context_batches = []
            grad_weights = [_zeros_like(weight.data) for weight in weights]
            grad_biases = [_zeros_like(bias.data) for bias in biases]
            for batch_index, grad_output in enumerate(grad_batches):
                (
                    query_rows,
                    context_rows,
                    query_heads,
                    key_heads,
                    value_heads,
                    probabilities,
                    merged,
                    key_mask,
                    query_mask,
                ) = caches[batch_index]
                grad_output = [
                    [0.0] * query_features if query_mask[index] else row[:]
                    for index, row in enumerate(grad_output)
                ]
                grad_weights[3] = _add_data(
                    grad_weights[3], _matmul(_transpose(merged), grad_output)
                )
                grad_biases[3] = _add_data(
                    grad_biases[3], _sum_axis0(grad_output)
                )
                grad_merged = _matmul(
                    grad_output, _transpose(weight_data[3])
                )
                grad_projected_query = [
                    [0.0] * query_features for _ in range(query_length)
                ]
                grad_projected_key = [
                    [0.0] * query_features for _ in range(context_length)
                ]
                grad_projected_value = [
                    [0.0] * query_features for _ in range(context_length)
                ]
                for head in range(heads):
                    start = head * depth
                    end = start + depth
                    grad_context_head = [
                        row[start:end] for row in grad_merged
                    ]
                    head_probability = probabilities[head]
                    grad_value = _matmul(
                        _transpose(head_probability), grad_context_head
                    )
                    grad_probability = _matmul(
                        grad_context_head, _transpose(value_heads[head])
                    )
                    grad_score = []
                    for query_index in range(query_length):
                        if query_mask[query_index]:
                            grad_score.append([0.0] * context_length)
                            continue
                        probability_row = head_probability[query_index]
                        probability_gradient_row = grad_probability[query_index]
                        projection = sum(
                            probability_row[key_index]
                            * probability_gradient_row[key_index]
                            for key_index in range(context_length)
                        )
                        grad_score.append([
                            0.0
                            if key_mask[key_index]
                            or (causal and key_index > query_index)
                            else probability_row[key_index]
                            * (
                                probability_gradient_row[key_index]
                                - projection
                            )
                            for key_index in range(context_length)
                        ])
                    grad_query = _scale_data(
                        _matmul(grad_score, key_heads[head]), scale
                    )
                    grad_key = _scale_data(
                        _matmul(_transpose(grad_score), query_heads[head]),
                        scale,
                    )
                    for query_index in range(query_length):
                        grad_projected_query[query_index][start:end] = (
                            grad_query[query_index]
                        )
                    for key_index in range(context_length):
                        grad_projected_key[key_index][start:end] = (
                            grad_key[key_index]
                        )
                        grad_projected_value[key_index][start:end] = (
                            grad_value[key_index]
                        )
                grad_projected_query = rotate_rows(
                    grad_projected_query, inverse=True
                )
                grad_projected_key = rotate_rows(
                    grad_projected_key, inverse=True
                )
                grad_weights[0] = _add_data(
                    grad_weights[0],
                    _matmul(_transpose(query_rows), grad_projected_query),
                )
                grad_weights[1] = _add_data(
                    grad_weights[1],
                    _matmul(_transpose(context_rows), grad_projected_key),
                )
                grad_weights[2] = _add_data(
                    grad_weights[2],
                    _matmul(_transpose(context_rows), grad_projected_value),
                )
                grad_biases[0] = _add_data(
                    grad_biases[0], _sum_axis0(grad_projected_query)
                )
                grad_biases[1] = _add_data(
                    grad_biases[1], _sum_axis0(grad_projected_key)
                )
                grad_biases[2] = _add_data(
                    grad_biases[2], _sum_axis0(grad_projected_value)
                )
                grad_query_batches.append(
                    _matmul(grad_projected_query, _transpose(weight_data[0]))
                )
                grad_context_batches.append(_add_data(
                    _matmul(grad_projected_key, _transpose(weight_data[1])),
                    _matmul(grad_projected_value, _transpose(weight_data[2])),
                ))
            query_gradient = (
                grad_query_batches[0] if squeeze_batch else grad_query_batches
            )
            context_gradient = (
                grad_context_batches[0] if squeeze_batch else grad_context_batches
            )
            return (
                query_gradient,
                context_gradient,
                *grad_weights,
                *grad_biases,
            )

        return self._result(
            outputs[0] if squeeze_batch else outputs,
            parents,
            backward,
        )

    def backward(self, gradient=None):
        if not self.requires_grad:
            raise RuntimeErrorUray("Нельзя вызвать backward у тензора без градиента")
        if self._graph_consumed:
            raise RuntimeErrorUray(
                "Граф уже использован; выполните forward заново перед backward"
            )
        if gradient is None:
            if self.shape():
                raise RuntimeErrorUray(
                    "Для backward у нескалярного тензора нужно передать начальный градиент"
                )
            gradient = 1.0
        elif isinstance(gradient, (Tensor, GradTensor)):
            gradient = gradient.data
        elif (
            not isinstance(gradient, (int, float, list))
            and not hasattr(gradient, "shape")
        ):
            raise RuntimeErrorUray("Начальный градиент должен быть числом или тензором")
        if _shape(gradient) != self.shape():
            raise RuntimeErrorUray(
                f"Форма начального градиента {_shape(gradient)} не совпадает с {self.shape()}"
            )

        topology = []
        visited = set()
        stack = [(self, False)]
        while stack:
            node, expanded = stack.pop()
            node_id = id(node)
            if expanded:
                topology.append(node)
            elif node_id not in visited:
                visited.add(node_id)
                stack.append((node, True))
                for parent in reversed(node._parents):
                    if parent.requires_grad:
                        stack.append((parent, False))
        gradients = {id(self): gradient}
        for node in reversed(topology):
            node_gradient = gradients.get(id(node))
            if node_gradient is None or node._backward_fn is None:
                continue
            parent_gradients = node._backward_fn(node_gradient)
            for parent, parent_gradient in zip(node._parents, parent_gradients):
                if not parent.requires_grad or parent_gradient is None:
                    continue
                key = id(parent)
                gradients[key] = (
                    parent_gradient
                    if key not in gradients
                    else _add_data(gradients[key], parent_gradient)
                )
        for node in topology:
            next_gradient = gradients.get(id(node))
            if (
                next_gradient is not None
                and not node._parents
                and node.grad is not None
            ):
                next_gradient = _add_data(node.grad, next_gradient)
            node.grad = next_gradient
            if node._parents:
                node._graph_consumed = True
                node._parents = ()
                node._backward_fn = None
        return self

    def zero_grad(self):
        self.grad = None

    def apply_sgd(self, learning_rate):
        if not self.requires_grad:
            raise RuntimeErrorUray("SGD ожидает параметр с requires_grad=true")
        if self.grad is None:
            return self
        self._data = _zip_map(
            self.data,
            self.grad,
            lambda value, grad: value - learning_rate * grad,
        )
        return self

    def apply_adam(
        self, learning_rate, state, beta1=0.9, beta2=0.999, epsilon=1e-8
    ):
        if not self.requires_grad:
            raise RuntimeErrorUray("Adam ожидает параметр с requires_grad=true")
        if self._grad is None:
            return self
        native = get_native()
        np = get_numpy()
        if get_backend() == "gpu" and np is not None:
            state["step"] = (
                state["step"] if "step" in state else 0
            ) + 1
            value = np.asarray(self._data, dtype=float)
            gradient = np.asarray(self._grad, dtype=float)
            if tuple(value.shape) != tuple(gradient.shape):
                raise RuntimeErrorUray("Adam: форма градиента не совпадает с параметром")
            if "first" not in state:
                state["first"] = np.zeros_like(value)
                state["second"] = np.zeros_like(value)
            first_previous = np.asarray(state["first"], dtype=float)
            second_previous = np.asarray(state["second"], dtype=float)
            if (
                tuple(first_previous.shape) != tuple(value.shape)
                or tuple(second_previous.shape) != tuple(value.shape)
            ):
                raise RuntimeErrorUray(
                    "Adam: форма момента не совпадает с параметром"
                )
            if hasattr(np, "ElementwiseKernel"):
                step = state["step"]
                dtype = value.dtype.type
                self._data, state["first"], state["second"] = (
                    _gpu_adam_kernel(np)(
                        value,
                        gradient,
                        first_previous,
                        second_previous,
                        dtype(learning_rate),
                        dtype(beta1),
                        dtype(beta2),
                        dtype(1.0 - beta1 ** step),
                        dtype(1.0 - beta2 ** step),
                        dtype(epsilon),
                    )
                )
                return self
            first = beta1 * first_previous + (1.0 - beta1) * gradient
            second = beta2 * second_previous + (1.0 - beta2) * gradient * gradient
            step = state["step"]
            corrected_first = first / (1.0 - beta1 ** step)
            corrected_second = second / (1.0 - beta2 ** step)
            self._data = value - learning_rate * corrected_first / (
                np.sqrt(corrected_second) + epsilon
            )
            state["first"] = first
            state["second"] = second
            return self
        if native is not None:
            state["step"] = (
                state["step"] if "step" in state else 0
            ) + 1
            if "first" not in state:
                shape = self.shape()
                state["first"] = NativeTensorBuffer.zeros(shape)
                state["second"] = NativeTensorBuffer.zeros(shape)
            (
                self._data,
                state["first"],
                state["second"],
            ) = native.adam_update(
                self._data,
                self._grad,
                state["first"],
                state["second"],
                learning_rate,
                beta1,
                beta2,
                epsilon,
                state["step"],
            )
            return self
        state["step"] = (
            state["step"] if "step" in state else 0
        ) + 1
        if "first" not in state:
            state["first"] = _zeros_like(self.data)
            state["second"] = _zeros_like(self.data)
        step = state["step"]
        first, second = state["first"], state["second"]

        def update_tree(value, grad, moment1, moment2):
            if isinstance(value, list):
                updated, next1, next2 = [], [], []
                for v, g, m1, m2 in zip(value, grad, moment1, moment2):
                    if isinstance(v, list):
                        nv, nm1, nm2 = update_tree(v, g, m1, m2)
                    else:
                        nm1 = beta1 * m1 + (1.0 - beta1) * g
                        nm2 = beta2 * m2 + (1.0 - beta2) * g * g
                        corrected1 = nm1 / (1.0 - beta1 ** step)
                        corrected2 = nm2 / (1.0 - beta2 ** step)
                        nv = v - learning_rate * corrected1 / (
                            math.sqrt(corrected2) + epsilon
                        )
                    updated.append(nv)
                    next1.append(nm1)
                    next2.append(nm2)
                return updated, next1, next2
            m1 = beta1 * moment1 + (1.0 - beta1) * grad
            m2 = beta2 * moment2 + (1.0 - beta2) * grad * grad
            corrected1 = m1 / (1.0 - beta1 ** step)
            corrected2 = m2 / (1.0 - beta2 ** step)
            updated = value - learning_rate * corrected1 / (
                math.sqrt(corrected2) + epsilon
            )
            return updated, m1, m2

        self._data, state["first"], state["second"] = update_tree(
            self.data, self.grad, first, second
        )
        return self

    def item(self):
        if self.shape():
            raise RuntimeErrorUray("item ожидает скалярный тензор")
        return float(self.data)


def as_grad_tensor(value, requires_grad=False):
    if isinstance(value, GradTensor):
        return value
    if isinstance(value, Tensor):
        value = value.data
    return GradTensor(value, requires_grad=requires_grad)
