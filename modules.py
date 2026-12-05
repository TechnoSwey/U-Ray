# modules.py

import json
import os
import math as _pymath
import random as _pyrandom
import tempfile
import copy

import values
from errors import RuntimeErrorUray as R
from values import DictValue, Builtin, Module, Function
from data_loader import DataLoader, TransformedView
from tensor import Tensor, get_numpy, get_native
from autograd import GradTensor, as_grad_tensor
from mnist import MNISTView, load_mnist_directory
from datasets import download_mnist_directory, load_csv_dataset


class ModuleRegistry:
    def __init__(self):
        self.modules = self._build()

    def get(self, name):
        return self.modules.get(name)

    def _build(self):
        return {
            "math": self._build_math(),
            "linalg": self._build_linalg(),
            "nn": self._build_nn(),
        }

    # ---------- math ----------
    def _build_math(self):
        def unary(name, fn):
            def impl(args):
                if len(args) != 1:
                    raise R(f"math.{name} ожидает 1 аргумент")
                x = args[0]
                if not isinstance(x, (int, float)) or isinstance(x, bool):
                    raise R(f"math.{name} ожидает число")
                try:
                    return float(fn(x))
                except (ValueError, OverflowError) as e:
                    raise R(f"math.{name}: {e}")
            return Builtin(name, impl)

        def rand(args):
            if args:
                raise R("math.rand не принимает аргументов")
            return _pyrandom.random()

        return Module("math", {
            "pi": _pymath.pi,
            "e": _pymath.e,
            "sqrt": unary("sqrt", _pymath.sqrt),
            "exp": unary("exp", _pymath.exp),
            "log": unary("log", _pymath.log),
            "abs": unary("abs", abs),
            "sin": unary("sin", _pymath.sin),
            "cos": unary("cos", _pymath.cos),
            "rand": Builtin("rand", rand),
        })

    # ---------- linalg ----------
    def _build_linalg(self):
        def ensure_flat(name, v):
            if not isinstance(v, list):
                raise R(f"linalg.{name} ожидает список")
            for x in v:
                if not isinstance(x, (int, float)) or isinstance(x, bool):
                    raise R(f"linalg.{name}: элементы должны быть числами")

        def ensure_matrix(name, m):
            if not isinstance(m, list) or not m:
                raise R(f"linalg.{name} ожидает непустую матрицу")
            cols = None
            for row in m:
                if not isinstance(row, list):
                    raise R(f"linalg.{name}: строки должны быть списками")
                if cols is None:
                    cols = len(row)
                elif len(row) != cols:
                    raise R(f"linalg.{name}: строки разной длины")
                for x in row:
                    if not isinstance(x, (int, float)) or isinstance(x, bool):
                        raise R(f"linalg.{name}: элементы должны быть числами")

        def dot(args):
            if len(args) != 2:
                raise R("linalg.dot ожидает 2 аргумента")
            a, b = args
            ensure_flat("dot", a)
            ensure_flat("dot", b)
            if len(a) != len(b):
                raise R(f"linalg.dot: длины не совпадают ({len(a)} и {len(b)})")
            return sum(x * y for x, y in zip(a, b))

        def matmul(args):
            if len(args) != 2:
                raise R("linalg.matmul ожидает 2 аргумента")
            A, B = args
            ensure_matrix("matmul", A)
            ensure_matrix("matmul", B)
            if len(A[0]) != len(B):
                raise R(f"linalg.matmul: размерности несовместимы ({len(A[0])} != {len(B)})")
            tA = Tensor(A)
            tB = Tensor(B)
            res = tA.matmul(tB)
            return res.to_list()

        def transpose(args):
            if len(args) != 1:
                raise R("linalg.transpose ожидает 1 аргумент")
            A = args[0]
            ensure_matrix("transpose", A)
            return Tensor(A).T().to_list()

        def zeros(args):
            if len(args) != 1:
                raise R("linalg.zeros ожидает 1 аргумент")
            n = args[0]
            if not isinstance(n, int) or isinstance(n, bool) or n < 0:
                raise R("linalg.zeros ожидает неотрицательное целое")
            return [0.0] * n

        def ones(args):
            if len(args) != 1:
                raise R("linalg.ones ожидает 1 аргумент")
            n = args[0]
            if not isinstance(n, int) or isinstance(n, bool) or n < 0:
                raise R("linalg.ones ожидает неотрицательное целое")
            return [1.0] * n

        def lsum(args):
            if len(args) != 1:
                raise R("linalg.sum ожидает 1 аргумент")
            a = args[0]
            ensure_flat("sum", a)
            return sum(a)

        def lmax(args):
            if len(args) != 1:
                raise R("linalg.max ожидает 1 аргумент")
            a = args[0]
            ensure_flat("max", a)
            if not a:
                raise R("linalg.max от пустого списка")
            return max(a)

        def lmin(args):
            if len(args) != 1:
                raise R("linalg.min ожидает 1 аргумент")
            a = args[0]
            ensure_flat("min", a)
            if not a:
                raise R("linalg.min от пустого списка")
            return min(a)

        return Module("linalg", {
            "dot": Builtin("dot", dot),
            "matmul": Builtin("matmul", matmul),
            "transpose": Builtin("transpose", transpose),
            "zeros": Builtin("zeros", zeros),
            "ones": Builtin("ones", ones),
            "sum": Builtin("sum", lsum),
            "max": Builtin("max", lmax),
            "min": Builtin("min", lmin),
        })

    # ---------- nn ----------
    def _build_nn(self):
        LEAKY_SLOPE = 0.1

        def ensure_number(name, x):
            if not isinstance(x, (int, float)) or isinstance(x, bool):
                raise R(f"nn.{name} ожидает число")

        def ensure_vector(name, v):
            if not isinstance(v, list):
                raise R(f"nn.{name} ожидает список")
            for x in v:
                if not isinstance(x, (int, float)) or isinstance(x, bool):
                    raise R(f"nn.{name}: элементы должны быть числами")

        def as_vector(name, value):
            vector = value.to_list() if isinstance(value, Tensor) else value
            ensure_vector(name, vector)
            return vector

        def grad_tensor(args):
            if len(args) not in (1, 2):
                raise R("nn.tensor ожидает data и необязательный requires_grad")
            requires_grad = args[1] if len(args) == 2 else False
            if not isinstance(requires_grad, bool):
                raise R("nn.tensor: requires_grad должен быть bool")
            try:
                return as_grad_tensor(args[0], requires_grad=requires_grad)
            except (TypeError, ValueError, OverflowError) as e:
                raise R(f"nn.tensor: некорректные данные: {e}")

        def parameter(args):
            if len(args) != 1:
                raise R("nn.parameter ожидает данные")
            try:
                return as_grad_tensor(args[0], requires_grad=True)
            except (TypeError, ValueError, OverflowError) as e:
                raise R(f"nn.parameter: некорректные данные: {e}")

        def _grad_operand(name, value):
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return as_grad_tensor(float(value))
            if isinstance(value, (Tensor, list)):
                try:
                    return as_grad_tensor(value)
                except (TypeError, ValueError, OverflowError) as e:
                    raise R(f"nn.{name}: некорректный тензор: {e}")
            raise R(f"nn.{name}: ожидался тензор или число")

        def grad_add(args):
            if len(args) != 2: raise R("nn.add ожидает 2 аргумента")
            return _grad_operand("add", args[0]).add(args[1])

        def grad_sub(args):
            if len(args) != 2: raise R("nn.sub ожидает 2 аргумента")
            return _grad_operand("sub", args[0]).sub(args[1])

        def grad_mul(args):
            if len(args) != 2: raise R("nn.multiply ожидает 2 аргумента")
            return _grad_operand("multiply", args[0]).mul(args[1])

        def grad_div(args):
            if len(args) != 2: raise R("nn.divide ожидает 2 аргумента")
            return _grad_operand("divide", args[0]).div(args[1])

        def grad_matmul(args):
            if len(args) != 2: raise R("nn.matmul ожидает 2 аргумента")
            return _grad_operand("matmul", args[0]).matmul(args[1])

        def grad_reshape(args):
            if len(args) != 2: raise R("nn.reshape ожидает tensor и shape")
            if not isinstance(args[1], list):
                raise R("nn.reshape: shape должен быть списком")
            return _grad_operand("reshape", args[0]).reshape(args[1])

        def grad_sum(args):
            if len(args) != 1: raise R("nn.reduce_sum ожидает 1 аргумент")
            return _grad_operand("reduce_sum", args[0]).sum_all()

        def grad_mean(args):
            if len(args) != 1: raise R("nn.mean ожидает 1 аргумент")
            return _grad_operand("mean", args[0]).mean()

        def grad_cross_entropy(args):
            if len(args) != 2:
                raise R("nn.cross_entropy ожидает logits и labels")
            return _grad_operand("cross_entropy", args[0]).cross_entropy(args[1])

        def grad_binary_cross_entropy(args):
            if len(args) != 2:
                raise R("nn.binary_cross_entropy ожидает logits и labels")
            return _grad_operand("binary_cross_entropy", args[0]).binary_cross_entropy(args[1])

        def grad_backward(args):
            if len(args) not in (1, 2):
                raise R("nn.backward ожидает loss и необязательный градиент")
            value = args[0]
            if not isinstance(value, GradTensor):
                raise R("nn.backward ожидает тензор с графом градиентов")
            value.backward(args[1] if len(args) == 2 else None)
            return 0

        def grad_value(args):
            if len(args) != 1 or not isinstance(args[0], GradTensor):
                raise R("nn.grad ожидает параметр GradTensor")
            return Tensor(args[0].grad) if args[0].grad is not None else None

        def grad_item(args):
            if len(args) != 1 or not isinstance(args[0], GradTensor):
                raise R("nn.item ожидает скалярный GradTensor")
            return args[0].item()

        def _collect_parameters(value, result=None, seen=None):
            if result is None:
                result, seen = [], set()
            if isinstance(value, GradTensor):
                if value.requires_grad and id(value) not in seen:
                    seen.add(id(value))
                    result.append(value)
            elif isinstance(value, DictValue):
                for _, child in value.items():
                    _collect_parameters(child, result, seen)
            elif isinstance(value, (list, tuple)):
                for child in value:
                    _collect_parameters(child, result, seen)
            return result

        def grad_parameters(args):
            if len(args) != 1:
                raise R("nn.parameters ожидает модель или список параметров")
            return _collect_parameters(args[0])

        def grad_zero(args):
            if len(args) != 1:
                raise R("nn.zero_grad ожидает модель или список параметров")
            for param in _collect_parameters(args[0]):
                param.zero_grad()
            return 0

        def grad_sgd(args):
            if len(args) != 2:
                raise R("nn.sgd_update ожидает параметры и learning_rate")
            params, learning_rate = args
            ensure_number("sgd_update", learning_rate)
            if learning_rate <= 0:
                raise R("nn.sgd_update: learning_rate должен быть > 0")
            for param in _collect_parameters(params):
                param.apply_sgd(float(learning_rate))
            return params

        def grad_conv2d(args):
            if len(args) < 2 or len(args) > 5:
                raise R("nn.conv2d ожидает input, weight, bias?, stride?, padding?")
            source = _grad_operand("conv2d", args[0])
            bias = args[2] if len(args) >= 3 else None
            stride = args[3] if len(args) >= 4 else 1
            padding = args[4] if len(args) >= 5 else 0
            return source.conv2d(args[1], bias, stride, padding)

        def grad_max_pool2d(args):
            if len(args) not in (2, 3):
                raise R("nn.max_pool2d ожидает input, kernel_size и stride?")
            stride = args[2] if len(args) == 3 else None
            return _grad_operand("max_pool2d", args[0]).max_pool2d(args[1], stride)

        def _positive_int(name, value):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise R(f"nn.{name}: значение должно быть положительным целым")

        def linear_layer(args):
            if len(args) != 2:
                raise R("nn.linear_layer ожидает input_size и output_size")
            in_dim, out_dim = args
            _positive_int("linear_layer", in_dim)
            _positive_int("linear_layer", out_dim)
            initialized = _init_layer_weights(in_dim, out_dim, "relu")
            layer = DictValue()
            layer["kind"] = "linear"
            layer["W"] = as_grad_tensor(initialized["W"], requires_grad=True)
            layer["b"] = as_grad_tensor(initialized["b"], requires_grad=True)
            return layer

        def conv2d_layer(args):
            if len(args) not in (3, 4, 5):
                raise R("nn.conv2d_layer ожидает in_channels, out_channels, kernel, stride?, padding?")
            in_channels, out_channels, kernel = args[:3]
            _positive_int("conv2d_layer", in_channels)
            _positive_int("conv2d_layer", out_channels)
            if isinstance(kernel, int) and not isinstance(kernel, bool):
                kernel_h = kernel_w = kernel
            elif isinstance(kernel, list) and len(kernel) == 2:
                kernel_h, kernel_w = kernel
            else:
                raise R("nn.conv2d_layer: kernel должен быть числом или [height, width]")
            _positive_int("conv2d_layer", kernel_h)
            _positive_int("conv2d_layer", kernel_w)
            stride = args[3] if len(args) >= 4 else 1
            padding = args[4] if len(args) >= 5 else 0
            _positive_int("conv2d_layer stride", stride)
            if not isinstance(padding, int) or isinstance(padding, bool) or padding < 0:
                raise R("nn.conv2d_layer: padding должен быть целым >= 0")
            fan_in = in_channels * kernel_h * kernel_w
            limit = _pymath.sqrt(6.0 / fan_in)
            weights = [
                [
                    [
                        [(_pyrandom.random() * 2.0 - 1.0) * limit for _ in range(kernel_w)]
                        for _ in range(kernel_h)
                    ]
                    for _ in range(in_channels)
                ]
                for _ in range(out_channels)
            ]
            layer = DictValue()
            layer["kind"] = "conv2d"
            layer["W"] = as_grad_tensor(weights, requires_grad=True)
            layer["b"] = as_grad_tensor([0.0] * out_channels, requires_grad=True)
            layer["stride"] = stride
            layer["padding"] = padding
            return layer

        def batch_norm_layer(args):
            if len(args) < 1 or len(args) > 4:
                raise R(
                    "nn.batch_norm_layer ожидает features, momentum?, epsilon?, axis?"
                )
            features = args[0]
            _positive_int("batch_norm_layer", features)
            momentum = args[1] if len(args) >= 2 else 0.1
            epsilon = args[2] if len(args) >= 3 else 1e-5
            axis = args[3] if len(args) >= 4 else -1
            ensure_number("batch_norm_layer", momentum)
            ensure_number("batch_norm_layer", epsilon)
            if not 0.0 <= momentum <= 1.0:
                raise R("nn.batch_norm_layer: momentum должен быть в диапазоне [0, 1]")
            if epsilon <= 0.0:
                raise R("nn.batch_norm_layer: epsilon должен быть > 0")
            if not isinstance(axis, int) or isinstance(axis, bool):
                raise R("nn.batch_norm_layer: axis должен быть целым")
            layer = DictValue()
            layer["kind"] = "batch_norm"
            layer["gamma"] = as_grad_tensor([1.0] * features, requires_grad=True)
            layer["beta"] = as_grad_tensor([0.0] * features, requires_grad=True)
            layer["running_mean"] = [0.0] * features
            layer["running_var"] = [1.0] * features
            layer["momentum"] = float(momentum)
            layer["epsilon"] = float(epsilon)
            layer["axis"] = axis
            return layer

        def dropout_layer(args):
            if len(args) != 1:
                raise R("nn.dropout_layer ожидает rate")
            rate = args[0]
            ensure_number("dropout_layer", rate)
            if rate < 0.0 or rate >= 1.0:
                raise R("nn.dropout_layer: rate должен быть в диапазоне [0, 1)")
            layer = DictValue()
            layer["kind"] = "dropout"
            layer["rate"] = float(rate)
            return layer

        def residual_layer(args):
            if len(args) != 1 or not isinstance(args[0], list) or not args[0]:
                raise R("nn.residual_layer ожидает непустой список слоёв")
            for layer in args[0]:
                if not isinstance(layer, DictValue) or "kind" not in layer:
                    raise R("nn.residual_layer: каждый элемент должен быть слоем")
            layer = DictValue()
            layer["kind"] = "residual"
            layer["layers"] = args[0]
            return layer

        def layer_norm_layer(args):
            if len(args) not in (1, 2):
                raise R("nn.layer_norm_layer ожидает features и epsilon?")
            features = args[0]
            _positive_int("layer_norm_layer", features)
            epsilon = args[1] if len(args) == 2 else 1e-5
            ensure_number("layer_norm_layer", epsilon)
            if epsilon <= 0.0:
                raise R("nn.layer_norm_layer: epsilon должен быть > 0")
            layer = DictValue()
            layer["kind"] = "layer_norm"
            layer["gamma"] = as_grad_tensor([1.0] * features, requires_grad=True)
            layer["beta"] = as_grad_tensor([0.0] * features, requires_grad=True)
            layer["epsilon"] = float(epsilon)
            return layer

        def self_attention_layer(args):
            if len(args) not in (1, 2, 3):
                raise R(
                    "nn.self_attention_layer ожидает embed_dim, heads?, causal?"
                )
            features = args[0]
            heads = args[1] if len(args) >= 2 else 1
            causal = args[2] if len(args) >= 3 else False
            _positive_int("self_attention_layer", features)
            _positive_int("self_attention_layer heads", heads)
            if features % heads:
                raise R(
                    "nn.self_attention_layer: embed_dim должен делиться на heads"
                )
            if not isinstance(causal, bool):
                raise R("nn.self_attention_layer: causal должен быть bool")
            limit = _pymath.sqrt(3.0 / features)
            layer = DictValue()
            layer["kind"] = "self_attention"
            layer["heads"] = heads
            layer["causal"] = causal
            for projection in ("q", "k", "v", "o"):
                layer[f"W{projection}"] = as_grad_tensor([
                    [
                        (_pyrandom.random() * 2.0 - 1.0) * limit
                        for _ in range(features)
                    ]
                    for _ in range(features)
                ], requires_grad=True)
                layer[f"b{projection}"] = as_grad_tensor(
                    [0.0] * features, requires_grad=True
                )
            return layer

        def transformer_block_layer(args):
            if len(args) < 3 or len(args) > 5:
                raise R(
                    "nn.transformer_block ожидает embed_dim, heads, "
                    "hidden_dim, dropout?, causal?"
                )
            features, heads, hidden_dim = args[:3]
            dropout_rate = args[3] if len(args) >= 4 else 0.1
            causal = args[4] if len(args) >= 5 else False
            _positive_int("transformer_block", features)
            _positive_int("transformer_block heads", heads)
            _positive_int("transformer_block hidden_dim", hidden_dim)
            ensure_number("transformer_block dropout", dropout_rate)
            if not 0.0 <= dropout_rate < 1.0:
                raise R(
                    "nn.transformer_block: dropout должен быть в диапазоне [0, 1)"
                )
            if not isinstance(causal, bool):
                raise R("nn.transformer_block: causal должен быть bool")
            layer = DictValue()
            layer["kind"] = "transformer_block"
            layer["norm1"] = layer_norm_layer([features])
            layer["attention"] = self_attention_layer(
                [features, heads, causal]
            )
            layer["norm2"] = layer_norm_layer([features])
            layer["ff_layers"] = [
                linear_layer([features, hidden_dim]),
                activation_layer(["relu"]),
                linear_layer([hidden_dim, features]),
            ]
            layer["dropout"] = float(dropout_rate)
            return layer

        def activation_layer(args):
            if len(args) != 1 or args[0] not in ("relu", "sigmoid", "tanh", "softmax"):
                raise R("nn.activation_layer ожидает relu, sigmoid, tanh или softmax")
            layer = DictValue()
            layer["kind"] = "activation"
            layer["name"] = args[0]
            return layer

        def pool2d_layer(args):
            if len(args) not in (1, 2):
                raise R("nn.max_pool2d_layer ожидает kernel_size и stride?")
            kernel = args[0]
            stride = args[1] if len(args) == 2 else kernel
            _positive_int("max_pool2d_layer", kernel)
            _positive_int("max_pool2d_layer", stride)
            layer = DictValue()
            layer["kind"] = "max_pool2d"
            layer["kernel"] = kernel
            layer["stride"] = stride
            return layer

        def flatten_layer(args):
            if args:
                raise R("nn.flatten_layer не ожидает аргументов")
            layer = DictValue()
            layer["kind"] = "flatten"
            return layer

        def sequential(args):
            if len(args) != 1 or not isinstance(args[0], list):
                raise R("nn.sequential ожидает список слоёв")
            model = DictValue()
            model["kind"] = "sequential"
            model["layers"] = args[0]
            return model

        def _apply_dropout(output, rate, training):
            if not training or rate <= 0.0:
                return output
            scale = 1.0 / (1.0 - rate)

            def make_mask(value):
                if isinstance(value, list):
                    return [make_mask(item) for item in value]
                return 0.0 if _pyrandom.random() < rate else scale

            return output.mul(as_grad_tensor(make_mask(output.data)))

        def _forward_layer_list(layers, output, training):
            skip_until = 0
            for index, layer in enumerate(layers):
                if index < skip_until:
                    continue
                if not isinstance(layer, DictValue) or "kind" not in layer:
                    raise R("nn.forward_layers: каждый элемент должен быть слоем")
                kind = layer["kind"]
                if (
                    kind == "conv2d"
                    and get_native() is not None
                    and index + 2 < len(layers)
                    and isinstance(layers[index + 1], DictValue)
                    and "kind" in layers[index + 1]
                    and layers[index + 1]["kind"] == "activation"
                    and "name" in layers[index + 1]
                    and layers[index + 1]["name"] == "relu"
                    and isinstance(layers[index + 2], DictValue)
                    and "kind" in layers[index + 2]
                    and layers[index + 2]["kind"] == "max_pool2d"
                ):
                    pool = layers[index + 2]
                    output = output.conv2d_relu_max_pool2d(
                        layer["W"], layer["b"], layer["stride"],
                        layer["padding"], pool["kernel"], pool["stride"],
                    )
                    skip_until = index + 3
                    continue
                if kind == "linear":
                    weights = layer["W"]
                    if get_native() is not None:
                        activation = None
                        if (
                            index + 1 < len(layers)
                            and isinstance(layers[index + 1], DictValue)
                            and "kind" in layers[index + 1]
                            and layers[index + 1]["kind"] == "activation"
                            and "name" in layers[index + 1]
                            and layers[index + 1]["name"] == "relu"
                        ):
                            activation = "relu"
                            skip_until = index + 2
                        output = output.linear(
                            weights, layer["b"], activation=activation
                        )
                    else:
                        if len(output.shape()) == 1:
                            output = weights.matmul(output)
                        elif len(output.shape()) == 2:
                            output = output.matmul(weights.transpose())
                        elif len(output.shape()) > 2:
                            source_shape = output.shape()
                            output = output.reshape([-1, source_shape[-1]])
                            output = output.matmul(weights.transpose())
                            output = output.reshape(
                                source_shape[:-1] + [weights.shape()[0]]
                            )
                        else:
                            raise R(
                                "linear слой ожидает вектор или тензор "
                                "с последней осью признаков"
                            )
                        output = output.add(layer["b"])
                elif kind == "conv2d":
                    output = output.conv2d(
                        layer["W"], layer["b"], layer["stride"], layer["padding"]
                    )
                elif kind == "activation":
                    name = layer["name"]
                    output = {
                        "relu": output.relu,
                        "sigmoid": output.sigmoid,
                        "tanh": output.tanh,
                        "softmax": output.softmax,
                    }[name]()
                elif kind == "max_pool2d":
                    output = output.max_pool2d(layer["kernel"], layer["stride"])
                elif kind == "flatten":
                    output = output.flatten()
                elif kind == "batch_norm":
                    output = output.batch_norm(
                        layer["gamma"],
                        layer["beta"],
                        layer["running_mean"],
                        layer["running_var"],
                        training,
                        layer["momentum"],
                        layer["epsilon"],
                        layer["axis"],
                    )
                elif kind == "layer_norm":
                    output = output.layer_norm(
                        layer["gamma"], layer["beta"], layer["epsilon"]
                    )
                elif kind == "dropout":
                    output = _apply_dropout(output, layer["rate"], training)
                elif kind == "residual":
                    branch = _forward_layer_list(
                        layer["layers"], output, training
                    )
                    output = output.add(branch)
                elif kind == "self_attention":
                    output = output.multihead_attention(
                        [
                            layer["Wq"], layer["Wk"], layer["Wv"], layer["Wo"]
                        ],
                        [layer["bq"], layer["bk"], layer["bv"], layer["bo"]],
                        layer["heads"],
                        layer["causal"],
                    )
                elif kind == "transformer_block":
                    normalized = _forward_layer_list(
                        [layer["norm1"]], output, training
                    )
                    attended = _forward_layer_list(
                        [layer["attention"]], normalized, training
                    )
                    attended = _apply_dropout(
                        attended, layer["dropout"], training
                    )
                    residual = output.add(attended)
                    normalized = _forward_layer_list(
                        [layer["norm2"]], residual, training
                    )
                    feed_forward = _forward_layer_list(
                        layer["ff_layers"], normalized, training
                    )
                    feed_forward = _apply_dropout(
                        feed_forward, layer["dropout"], training
                    )
                    output = residual.add(feed_forward)
                else:
                    raise R(f"nn.forward_layers: неизвестный тип слоя {kind!r}")
            return output

        def forward_layers(args):
            if len(args) not in (2, 3):
                raise R("nn.forward_layers ожидает model, input и training?")
            model, source = args[:2]
            training = args[2] if len(args) == 3 else False
            if not isinstance(training, bool):
                raise R("nn.forward_layers: training должен быть bool")
            layers = model["layers"] if isinstance(model, DictValue) else model
            if not isinstance(layers, list):
                raise R("nn.forward_layers ожидает список слоёв или sequential-модель")
            return _forward_layer_list(
                layers, _grad_operand("forward_layers", source), training
            )

        def _autograd_batch(view, indices, name):
            if isinstance(view, (MNISTView, TransformedView)):
                numpy = get_numpy()
                if (
                    isinstance(view, TransformedView)
                    and view.uses_mnist_storage
                    and numpy is None
                    and len(view) >= 10000
                ):
                    raise R(
                        f"nn.{name}: преобразованный MNIST требует "
                        "--backend=numpy для крупного набора"
                    )
                if (
                    numpy is None
                    and get_native() is None
                    and isinstance(view, MNISTView)
                    and len(view) >= 10000
                ):
                    raise R(
                        f"nn.{name}: для полного MNIST набора выберите "
                        "--backend=native или --backend=numpy"
                    )
                if numpy is not None and hasattr(view, "batch"):
                    return view.batch(indices, numpy).tolist()
                return [
                    view.sample(index) if hasattr(view, "sample") else view[index]
                    for index in indices
                ]
            if isinstance(view, Tensor):
                return [view.get(index) for index in indices]
            if isinstance(view, list):
                return [view[index] for index in indices]
            raise R(f"nn.{name}: X и Y должны быть списками, тензорами или MNIST view")

        def _autograd_loss(logits, target, loss_name):
            if loss_name == "cce":
                return logits.cross_entropy(target)
            if loss_name == "bce":
                return logits.binary_cross_entropy(target)
            if loss_name == "mse":
                return logits.mse_loss(target)
            raise R(f"nn: неизвестная функция потерь {loss_name!r}")

        def _prepare_graph_input(batch, input_shape, owned=False):
            value = (
                GradTensor._from_owned(batch)
                if owned else as_grad_tensor(batch)
            )
            if input_shape is not None:
                if not isinstance(input_shape, list) or any(
                    not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0
                    for dim in input_shape
                ):
                    raise R("input_shape должен содержать положительные целые размеры")
                value = value.reshape([len(batch)] + input_shape)
            return value

        def _autograd_batch_tensor(view, batch):
            if isinstance(view, MNISTView):
                return GradTensor._from_owned(batch)
            return as_grad_tensor(batch)

        def train_layers(args):
            if len(args) < 6 or len(args) > 11:
                raise R(
                    "nn.train_layers ожидает model, X, Y, epochs, lr, batch_size, "
                    "loss?, optimizer?, show_progress?, input_shape?, options?"
                )
            model, X, Y, epochs, learning_rate, batch_size = args[:6]
            loss_name = args[6] if len(args) >= 7 else "cce"
            optimizer = args[7] if len(args) >= 8 else "adam"
            show_progress = args[8] if len(args) >= 9 else True
            input_shape = args[9] if len(args) >= 10 else None
            training_options = args[10] if len(args) >= 11 else None
            if (
                not isinstance(model, DictValue)
                or "kind" not in model
                or model["kind"] != "sequential"
            ):
                raise R("nn.train_layers ожидает модель nn.sequential")
            if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs <= 0:
                raise R("nn.train_layers: epochs должен быть положительным целым")
            if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
                raise R("nn.train_layers: batch_size должен быть положительным целым")
            ensure_number("train_layers", learning_rate)
            if learning_rate <= 0:
                raise R("nn.train_layers: lr должен быть > 0")
            if loss_name not in ("cce", "bce", "mse"):
                raise R("nn.train_layers: loss должен быть cce, bce или mse")
            if optimizer not in ("adam", "sgd"):
                raise R("nn.train_layers: optimizer должен быть adam или sgd")
            if not isinstance(show_progress, bool):
                raise R("nn.train_layers: show_progress должен быть bool")
            try:
                sample_count = len(X)
                if len(Y) != sample_count or sample_count == 0:
                    raise R("nn.train_layers: X и Y должны иметь одинаковую длину > 0")
            except TypeError as error:
                raise R("nn.train_layers: X и Y должны иметь длину") from error
            params = _collect_parameters(model)
            if not params:
                raise R("nn.train_layers: в модели нет обучаемых параметров")
            monitor = None
            if training_options is not None:
                if not isinstance(training_options, DictValue):
                    raise R("nn.train_layers: options должны быть словарём")
                if len(training_options):
                    monitor = _TrainingMonitor(
                        training_options,
                        model,
                        X,
                        Y,
                        loss_name,
                        learning_rate,
                        epochs,
                        input_shape=input_shape,
                    )
            adam_states = {id(param): {} for param in params}
            history = []
            order = list(range(sample_count))
            batches_per_epoch = _pymath.ceil(sample_count / batch_size)
            total_steps = epochs * batches_per_epoch
            for epoch in range(epochs):
                _pyrandom.shuffle(order)
                epoch_loss = 0.0
                for batch_index, start in enumerate(
                    range(0, sample_count, batch_size)
                ):
                    indices = order[start:start + batch_size]
                    x_batch = _autograd_batch(X, indices, "train_layers")
                    y_batch = _autograd_batch(Y, indices, "train_layers")
                    x_value = _prepare_graph_input(
                        x_batch, input_shape, isinstance(X, MNISTView)
                    )
                    y_value = _autograd_batch_tensor(Y, y_batch)
                    logits = forward_layers([model, x_value, True])
                    loss_value = _autograd_loss(logits, y_value, loss_name)
                    loss_value.backward()
                    for param in params:
                        if optimizer == "adam":
                            param.apply_adam(
                                float(learning_rate), adam_states[id(param)]
                            )
                        else:
                            param.apply_sgd(float(learning_rate))
                        param.zero_grad()
                    epoch_loss += loss_value.item() * len(indices)
                    if show_progress:
                        completed_steps = epoch * batches_per_epoch + batch_index + 1
                        width = 20
                        filled = int(width * completed_steps / total_steps)
                        bar = "█" * filled + "░" * (width - filled)
                        running_loss = epoch_loss / (start + len(indices))
                        print(
                            f"\r[{bar}] "
                            f"{int(100 * completed_steps / total_steps)}% "
                            f"loss: {running_loss:.6g}",
                            end="",
                            flush=True,
                        )
                mean_loss = epoch_loss / sample_count
                history.append(mean_loss)
                if monitor is not None:
                    learning_rate, should_stop = monitor.on_epoch(epoch + 1)
                    if should_stop:
                        break
            if show_progress:
                print()
            if monitor is not None:
                return monitor.finish(history)
            return history

        def evaluate_layers(args):
            if len(args) < 3 or len(args) > 5:
                raise R("nn.evaluate_layers ожидает model, X, Y, loss?, input_shape?")
            model, X, Y = args[:3]
            loss_name = args[3] if len(args) >= 4 else "cce"
            input_shape = args[4] if len(args) >= 5 else None
            try:
                sample_count = len(X)
                if len(Y) != sample_count or sample_count == 0:
                    raise R("nn.evaluate_layers: X и Y должны иметь одинаковую длину > 0")
            except TypeError as error:
                raise R("nn.evaluate_layers: X и Y должны иметь длину") from error
            total_loss = 0.0
            correct = 0
            for start in range(0, sample_count, 256):
                indices = list(range(start, min(start + 256, sample_count)))
                x_batch = _autograd_batch(X, indices, "evaluate_layers")
                y_batch = _autograd_batch(Y, indices, "evaluate_layers")
                logits = forward_layers([
                    model,
                    _prepare_graph_input(
                        x_batch, input_shape, isinstance(X, MNISTView)
                    ),
                    False,
                ])
                target = _autograd_batch_tensor(Y, y_batch)
                total_loss += _autograd_loss(logits, target, loss_name).item() * len(indices)
                output = logits.data
                if len(logits.shape()) == 2:
                    if logits.shape()[1] == 1:
                        for row, label in zip(output, y_batch):
                            target_value = label[0] if isinstance(label, list) else label
                            if (row[0] >= 0.0) == (target_value >= 0.5):
                                correct += 1
                    else:
                        for row, label in zip(output, y_batch):
                            if row.index(max(row)) == label.index(max(label)):
                                correct += 1
            return [total_loss / sample_count, correct / sample_count]

        def predict_layers(args):
            if len(args) < 2 or len(args) > 4:
                raise R("nn.predict_layers ожидает model, X, limit?, input_shape?")
            model, X = args[:2]
            limit = args[2] if len(args) >= 3 else None
            input_shape = args[3] if len(args) >= 4 else None
            if limit is not None and (
                not isinstance(limit, int) or isinstance(limit, bool) or limit < 0
            ):
                raise R("nn.predict_layers: limit должен быть целым >= 0")
            count = len(X)
            if limit is not None:
                count = min(count, limit)
            predictions = []
            for start in range(0, count, 256):
                indices = list(range(start, min(start + 256, count)))
                x_batch = _autograd_batch(X, indices, "predict_layers")
                logits = forward_layers([
                    model,
                    _prepare_graph_input(
                        x_batch, input_shape, isinstance(X, MNISTView)
                    ),
                    False,
                ])
                if len(logits.shape()) == 2 and logits.shape()[1] == 1:
                    probabilities = logits.sigmoid().data
                else:
                    probabilities = logits.softmax().data
                predictions.extend(probabilities)
            return predictions

        def layer_data(name, layer):
            if not isinstance(layer, DictValue) or "W" not in layer or "b" not in layer:
                raise R(f"nn.{name} ожидает слой")
            W = layer["W"]
            b = layer["b"]
            W_list = W.to_list() if isinstance(W, Tensor) else W
            b_list = b.to_list() if isinstance(b, Tensor) else b
            if not isinstance(W_list, list) or not W_list:
                raise R(f"nn.{name}: W должен быть непустой матрицей")
            for row in W_list:
                ensure_vector(name, row)
            width = len(W_list[0])
            if width == 0 or any(len(row) != width for row in W_list):
                raise R(f"nn.{name}: строки W должны иметь одинаковую ненулевую длину")
            ensure_vector(name, b_list)
            if len(b_list) != len(W_list):
                raise R(f"nn.{name}: длина b должна совпадать с числом строк W")
            return W_list, b_list

        def _stable_sigmoid(x):
            x = float(x)
            if x >= 0.0:
                return 1.0 / (1.0 + _pymath.exp(-x))
            e = _pymath.exp(x)
            return e / (1.0 + e)

        def _softmax_vec(z):
            if not z:
                raise R("nn.softmax от пустого вектора")
            mx = max(float(x) for x in z)
            exps = [_pymath.exp(float(x) - mx) for x in z]
            total = sum(exps)
            return [e / total for e in exps]

        def _act_forward(act, z):
            if act == "sigmoid":
                return [_stable_sigmoid(v) for v in z]
            if act == "relu":
                return [max(0.0, float(x)) for x in z]
            if act == "leaky_relu":
                return [float(x) if float(x) > 0.0 else LEAKY_SLOPE * float(x) for x in z]
            raise R(f"nn: неизвестная активация {act!r}")

        def _act_grad(act, z, grad_out):
            if act == "sigmoid":
                out = []
                for x, g in zip(z, grad_out):
                    s = _stable_sigmoid(x)
                    out.append(g * s * (1.0 - s))
                return out
            if act == "relu":
                return [g * (1.0 if float(x) > 0.0 else 0.0) for x, g in zip(z, grad_out)]
            if act == "leaky_relu":
                return [g * (1.0 if float(x) > 0.0 else LEAKY_SLOPE) for x, g in zip(z, grad_out)]
            raise R(f"nn: неизвестная активация {act!r}")

        def shape(args):
            if len(args) != 1:
                raise R("nn.shape ожидает 1 аргумент")
            t = args[0]
            if isinstance(t, Tensor):
                return t.shape()
            if isinstance(t, list):
                if not t:
                    return [0]
                if isinstance(t[0], list):
                    cols = len(t[0])
                    for row in t:
                        if not isinstance(row, list):
                            raise R("nn.shape: матрица должна быть списком списков")
                        if len(row) != cols:
                            raise R("nn.shape: строки матрицы разной длины")
                    return [len(t), cols]
                return [len(t)]
            raise R("nn.shape ожидает список или тензор")

        def relu(args):
            if len(args) != 1: raise R("nn.relu ожидает 1 аргумент")
            if isinstance(args[0], GradTensor):
                return args[0].relu()
            ensure_number("relu", args[0])
            return max(0.0, float(args[0]))

        def leaky_relu(args):
            if len(args) != 1: raise R("nn.leaky_relu ожидает 1 аргумент")
            ensure_number("leaky_relu", args[0])
            x = float(args[0])
            return x if x > 0.0 else LEAKY_SLOPE * x

        def sigmoid(args):
            if len(args) != 1: raise R("nn.sigmoid ожидает 1 аргумент")
            if isinstance(args[0], GradTensor):
                return args[0].sigmoid()
            ensure_number("sigmoid", args[0])
            return _stable_sigmoid(args[0])

        def tanh(args):
            if len(args) != 1: raise R("nn.tanh ожидает 1 аргумент")
            if isinstance(args[0], GradTensor):
                return args[0].tanh()
            ensure_number("tanh", args[0])
            return _pymath.tanh(args[0])

        def relu_vec(args):
            if len(args) != 1: raise R("nn.relu_vec ожидает 1 аргумент")
            v = args[0]
            ensure_vector("relu_vec", v)
            return [max(0.0, float(x)) for x in v]

        def leaky_relu_vec(args):
            if len(args) != 1: raise R("nn.leaky_relu_vec ожидает 1 аргумент")
            v = args[0]
            ensure_vector("leaky_relu_vec", v)
            return [float(x) if float(x) > 0.0 else LEAKY_SLOPE * float(x) for x in v]

        def sigmoid_vec(args):
            if len(args) != 1: raise R("nn.sigmoid_vec ожидает 1 аргумент")
            v = args[0]
            ensure_vector("sigmoid_vec", v)
            return [_stable_sigmoid(v) for v in v]

        def softmax(args):
            if len(args) != 1: raise R("nn.softmax ожидает 1 аргумент")
            if isinstance(args[0], GradTensor):
                return args[0].softmax()
            v = args[0]
            ensure_vector("softmax", v)
            return _softmax_vec(v)

        def mse(args):
            if len(args) != 2: raise R("nn.mse ожидает 2 аргумента")
            yhat, y = args
            if isinstance(yhat, GradTensor):
                return yhat.mse_loss(y)
            ensure_vector("mse", yhat)
            ensure_vector("mse", y)
            if len(yhat) != len(y): raise R("nn.mse: длины не совпадают")
            if not yhat: raise R("nn.mse от пустых векторов")
            s = 0.0
            for a, b in zip(yhat, y):
                d = float(a) - float(b)
                s += d * d
            return s / len(yhat)

        def bce(args):
            if len(args) != 2: raise R("nn.bce ожидает 2 аргумента")
            yhat, y = args
            if isinstance(yhat, GradTensor):
                return yhat.binary_cross_entropy_probabilities(y)
            ensure_vector("bce", yhat)
            ensure_vector("bce", y)
            if len(yhat) != len(y): raise R("nn.bce: длины не совпадают")
            if not yhat: raise R("nn.bce от пустых векторов")
            eps = 1e-12
            s = 0.0
            for a, b in zip(yhat, y):
                p = float(a)
                t = float(b)
                if p < eps: p = eps
                if p > 1.0 - eps: p = 1.0 - eps
                s += -(t * _pymath.log(p) + (1.0 - t) * _pymath.log(1.0 - p))
            return s / len(yhat)

        def categorical_cross_entropy(args):
            if len(args) != 2: raise R("nn.cce ожидает 2 аргумента")
            yhat, y = args
            if isinstance(yhat, GradTensor):
                return yhat.categorical_cross_entropy(y)
            ensure_vector("cce", yhat)
            ensure_vector("cce", y)
            if len(yhat) != len(y): raise R("nn.cce: длины не совпадают")
            if not yhat: raise R("nn.cce от пустых векторов")
            eps = 1e-12
            s = 0.0
            for a, b in zip(yhat, y):
                p = float(a)
                if p < eps: p = eps
                s += -float(b) * _pymath.log(p)
            return s / len(yhat)

        def _init_layer_weights(in_dim, out_dim, act):
            if act == "sigmoid" or act == "leaky_relu":
                limit = _pymath.sqrt(6.0 / (in_dim + out_dim))
            else:
                limit = _pymath.sqrt(6.0 / in_dim)
            W_data = []
            for _ in range(out_dim):
                row = []
                for _ in range(in_dim):
                    row.append((_pyrandom.random() * 2.0 - 1.0) * limit)
                W_data.append(row)
            W = Tensor(W_data)
            b = Tensor([0.0] * out_dim)
            d = DictValue()
            d["W"] = W
            d["b"] = b
            return d

        def dense(args):
            if len(args) != 2: raise R("nn.dense ожидает 2 аргумента")
            in_dim, out_dim = args
            if not isinstance(in_dim, int) or isinstance(in_dim, bool) or in_dim <= 0:
                raise R("nn.dense: in_dim должен быть положительным целым")
            if not isinstance(out_dim, int) or isinstance(out_dim, bool) or out_dim <= 0:
                raise R("nn.dense: out_dim должен быть положительным целым")
            return _init_layer_weights(in_dim, out_dim, "sigmoid")

        def forward(args):
            if len(args) != 2: raise R("nn.forward ожидает 2 аргумента")
            layer, x = args
            W_list, b_list = layer_data("forward", layer)
            x_list = as_vector("forward", x)
            if len(x_list) != len(W_list[0]):
                raise R(
                    f"nn.forward: размер входа {len(x_list)} не совпадает "
                    f"с ожидаемым {len(W_list[0])}"
                )
            out = []
            for i in range(len(W_list)):
                s = float(b_list[i])
                for j in range(len(x_list)):
                    s += W_list[i][j] * float(x_list[j])
                out.append(s)
            return out

        def forward_dense(args):
            if len(args) != 2: raise R("nn.forward_dense ожидает 2 аргумента")
            layer, x = args
            W_list, b_list = layer_data("forward_dense", layer)
            x_list = as_vector("forward_dense", x)
            if len(x_list) != len(W_list[0]):
                raise R(
                    f"nn.forward_dense: размер входа {len(x_list)} не совпадает "
                    f"с ожидаемым {len(W_list[0])}"
                )
            z = []
            for i in range(len(W_list)):
                s = float(b_list[i])
                for j in range(len(x_list)):
                    s += W_list[i][j] * float(x_list[j])
                z.append(s)
            return [z, list(x_list)]

        def backward_dense(args):
            if len(args) != 3: raise R("nn.backward_dense ожидает 3 аргумента")
            layer, x, grad_z = args
            W_list, _ = layer_data("backward_dense", layer)
            x_list = as_vector("backward_dense", x)
            gz = as_vector("backward_dense", grad_z)
            if len(x_list) != len(W_list[0]):
                raise R(
                    f"nn.backward_dense: размер входа {len(x_list)} не совпадает "
                    f"с ожидаемым {len(W_list[0])}"
                )
            if len(gz) != len(W_list):
                raise R(
                    f"nn.backward_dense: размер grad_z {len(gz)} не совпадает "
                    f"с ожидаемым {len(W_list)}"
                )
            grad_W = []
            for i in range(len(W_list)):
                row = []
                for j in range(len(x_list)):
                    row.append(float(gz[i]) * float(x_list[j]))
                grad_W.append(row)
            grad_b = [float(g) for g in gz]
            grad_x = []
            for j in range(len(x_list)):
                s = 0.0
                for i in range(len(W_list)):
                    s += W_list[i][j] * float(gz[i])
                grad_x.append(s)
            return [grad_W, grad_b, grad_x]

        def sigmoid_grad(args):
            if len(args) != 1: raise R("nn.sigmoid_grad ожидает 1 аргумент")
            ensure_number("sigmoid_grad", args[0])
            s = _stable_sigmoid(args[0])
            return s * (1.0 - s)

        def relu_grad(args):
            if len(args) != 1: raise R("nn.relu_grad ожидает 1 аргумент")
            ensure_number("relu_grad", args[0])
            return 1.0 if float(args[0]) > 0.0 else 0.0

        def mse_grad(args):
            if len(args) != 2: raise R("nn.mse_grad ожидает 2 аргумента")
            yhat, y = args
            ensure_vector("mse_grad", yhat)
            ensure_vector("mse_grad", y)
            if len(yhat) != len(y): raise R("nn.mse_grad: длины не совпадают")
            if not yhat: raise R("nn.mse_grad от пустых векторов")
            n = len(yhat)
            return [2.0 * (float(a) - float(b)) / n for a, b in zip(yhat, y)]

        def bce_grad(args):
            if len(args) != 2: raise R("nn.bce_grad ожидает 2 аргумента")
            yhat, y = args
            ensure_vector("bce_grad", yhat)
            ensure_vector("bce_grad", y)
            if len(yhat) != len(y): raise R("nn.bce_grad: длины не совпадают")
            if not yhat: raise R("nn.bce_grad от пустых векторов")
            n = len(yhat)
            return [(float(a) - float(b)) / n for a, b in zip(yhat, y)]

        def cce_grad(args):
            if len(args) != 2: raise R("nn.cce_grad ожидает 2 аргумента")
            yhat, y = args
            ensure_vector("cce_grad", yhat)
            ensure_vector("cce_grad", y)
            if len(yhat) != len(y): raise R("nn.cce_grad: длины не совпадают")
            if not yhat: raise R("nn.cce_grad от пустых векторов")
            n = len(yhat)
            return [(float(a) - float(b)) / n for a, b in zip(yhat, y)]

        def rand_seed(args):
            if len(args) != 1: raise R("nn.rand_seed ожидает 1 аргумент")
            seed = args[0]
            if not isinstance(seed, int) or isinstance(seed, bool):
                raise R("nn.rand_seed: seed должен быть целым")
            _pyrandom.seed(seed)
            return 0

        def accuracy(args):
            if len(args) != 2: raise R("nn.accuracy ожидает yhat и y")
            yhat, y = args
            ensure_vector("accuracy", yhat)
            ensure_vector("accuracy", y)
            if len(yhat) != len(y): raise R("nn.accuracy: длины не совпадают")
            if not yhat: raise R("nn.accuracy от пустых векторов")
            correct = 0
            for a, b in zip(yhat, y):
                pred = 1.0 if float(a) >= 0.5 else 0.0
                if pred == float(b):
                    correct += 1
            return correct / len(yhat)

        def mlp(args):
            if len(args) < 1 or len(args) > 3:
                raise R("nn.mlp ожидает sizes, опционально act и out_act")
            sizes = args[0]
            act = args[1] if len(args) >= 2 else "leaky_relu"
            out_act = args[2] if len(args) == 3 else "sigmoid"
            if not isinstance(sizes, list) or len(sizes) < 2:
                raise R("nn.mlp: sizes должен быть списком хотя бы из 2 чисел")
            for s in sizes:
                if not isinstance(s, int) or isinstance(s, bool) or s <= 0:
                    raise R("nn.mlp: все размеры должны быть положительными целыми")
            if not isinstance(act, str) or act not in ("sigmoid", "relu", "leaky_relu"):
                raise R(f"nn.mlp: неизвестная активация {act!r}")
            if not isinstance(out_act, str) or out_act not in ("sigmoid", "softmax", "linear"):
                raise R(f"nn.mlp: неизвестная выходная активация {out_act!r}")
            layers = []
            n = len(sizes) - 1
            for k in range(n):
                in_dim = sizes[k]
                out_dim = sizes[k + 1]
                layer_act = act if k < n - 1 else ("sigmoid" if out_act == "sigmoid" else "relu")
                layer = _init_layer_weights(in_dim, out_dim, layer_act)
                layers.append(layer)
            model = DictValue()
            model["layers"] = layers
            model["act"] = act
            model["out_act"] = out_act
            return model

        def forward_mlp(args):
            if len(args) != 2: raise R("nn.forward_mlp ожидает model и x")
            model, x = args
            if not isinstance(model, DictValue) or "layers" not in model:
                raise R("nn.forward_mlp ожидает модель")
            layers = model["layers"]
            act = model["act"]
            out_act = model["out_act"]
            x_list = as_vector("forward_mlp", x)
            cache = [list(x_list)]
            cur = list(x_list)
            n = len(layers)
            for k in range(n):
                layer = layers[k]
                W_list, b_list = layer_data("forward_mlp", layer)
                if len(cur) != len(W_list[0]):
                    raise R(
                        f"nn.forward_mlp: размер входа слоя {k} ({len(cur)}) "
                        f"не совпадает с ожидаемым {len(W_list[0])}"
                    )
                z = []
                for i in range(len(W_list)):
                    s = float(b_list[i])
                    for j in range(len(cur)):
                        s += W_list[i][j] * float(cur[j])
                    z.append(s)
                cache.append(z)
                if k == n - 1:
                    if out_act == "softmax":
                        h = _softmax_vec(z)
                    elif out_act == "linear":
                        h = list(z)
                    else:
                        h = [_stable_sigmoid(v) for v in z]
                else:
                    h = _act_forward(act, z)
                cache.append(h)
                cur = h
            return cache

        def backward_mlp(args):
            if len(args) != 3 and len(args) != 4:
                raise R("nn.backward_mlp ожидает model, cache, grad_out (опционально skip_last_act)")
            model, cache, grad_out = args[0], args[1], args[2]
            skip_last_act = args[3] if len(args) == 4 else False
            if not isinstance(skip_last_act, bool):
                raise R("nn.backward_mlp: skip_last_act должен быть bool")
            if not isinstance(model, DictValue) or "layers" not in model:
                raise R("nn.backward_mlp ожидает модель")
            layers = model["layers"]
            act = model["act"]
            out_act = model["out_act"]
            grad_list = as_vector("backward_mlp", grad_out)
            n = len(layers)
            expected = 1 + 2 * n
            if len(cache) != expected:
                raise R(f"nn.backward_mlp: cache должен быть длины {expected}")
            grads_rev = []
            grad = list(grad_list)
            for k in range(n - 1, -1, -1):
                x_in = cache[2 * k]
                z = cache[2 * k + 1]
                x_in = as_vector("backward_mlp", x_in)
                z = as_vector("backward_mlp", z)
                layer = layers[k]
                W_list, _ = layer_data("backward_mlp", layer)
                if len(x_in) != len(W_list[0]) or len(z) != len(W_list):
                    raise R(f"nn.backward_mlp: некорректная форма cache для слоя {k}")
                if len(grad) != len(z):
                    raise R(
                        f"nn.backward_mlp: размер градиента {len(grad)} "
                        f"не совпадает с размером слоя {len(z)}"
                    )
                if k == n - 1:
                    if skip_last_act or out_act == "linear":
                        grad_z = list(grad)
                    elif out_act == "sigmoid":
                        grad_z = []
                        for zi, gi in zip(z, grad):
                            s = _stable_sigmoid(zi)
                            grad_z.append(gi * s * (1.0 - s))
                    elif out_act == "softmax":
                        probabilities = as_vector(
                            "backward_mlp", cache[2 * k + 2]
                        )
                        dot = sum(g * p for g, p in zip(grad, probabilities))
                        grad_z = [
                            p * (g - dot) for g, p in zip(grad, probabilities)
                        ]
                    else:
                        raise R(f"nn.backward_mlp: неизвестная активация {out_act!r}")
                else:
                    grad_z = _act_grad(act, z, grad)
                grad_W = []
                for i in range(len(W_list)):
                    row = []
                    for j in range(len(x_in)):
                        row.append(float(grad_z[i]) * float(x_in[j]))
                    grad_W.append(row)
                grad_b = [float(g) for g in grad_z]
                grads_rev.append([grad_W, grad_b])
                grad_x = []
                for j in range(len(x_in)):
                    s = 0.0
                    for i in range(len(W_list)):
                        s += W_list[i][j] * float(grad_z[i])
                    grad_x.append(s)
                grad = grad_x
            grads_rev.reverse()
            return grads_rev

        def sgd_step(args):
            if len(args) != 3: raise R("nn.sgd_step ожидает model, grads, lr")
            model, grads, lr = args
            if not isinstance(model, DictValue) or "layers" not in model:
                raise R("nn.sgd_step ожидает модель")
            ensure_number("sgd_step", lr)
            layers = model["layers"]
            if not isinstance(grads, list) or len(grads) != len(layers):
                raise R("nn.sgd_step: grads должен быть списком по слоям")
            for k in range(len(layers)):
                layer = layers[k]
                W_list = layer["W"].to_list() if isinstance(layer["W"], Tensor) else layer["W"]
                b_list = layer["b"].to_list() if isinstance(layer["b"], Tensor) else layer["b"]
                grad_W = grads[k][0]
                grad_b = grads[k][1]
                for i in range(len(W_list)):
                    for j in range(len(W_list[i])):
                        W_list[i][j] = W_list[i][j] - float(lr) * grad_W[i][j]
                    b_list[i] = b_list[i] - float(lr) * grad_b[i]
                layer["W"] = Tensor(W_list)
                layer["b"] = Tensor(b_list)
            return model

        def _zero_like_matrix(W):
            if isinstance(W, Tensor):
                return Tensor.zeros(W.shape())
            return [[0.0 for _ in row] for row in W]

        def _zero_like_vec(v):
            if isinstance(v, Tensor):
                return Tensor.zeros(v.shape())
            return [0.0 for _ in v]

        def adam_init(args):
            if len(args) != 1: raise R("nn.adam_init ожидает model")
            model = args[0]
            if not isinstance(model, DictValue) or "layers" not in model:
                raise R("nn.adam_init ожидает модель")
            layers = model["layers"]
            state_layers = []
            for layer in layers:
                W = layer["W"]
                b = layer["b"]
                s = DictValue()
                s["m_W"] = _zero_like_matrix(W)
                s["v_W"] = _zero_like_matrix(W)
                s["m_b"] = _zero_like_vec(b)
                s["v_b"] = _zero_like_vec(b)
                state_layers.append(s)
            state = DictValue()
            state["layers"] = state_layers
            state["t"] = 0
            return state

        def adam_step(args):
            if len(args) != 4 and len(args) != 7:
                raise R("nn.adam_step ожидает model, grads, state, lr (опционально beta1, beta2, eps)")
            model, grads, state, lr = args[0], args[1], args[2], args[3]
            beta1 = args[4] if len(args) > 4 else 0.9
            beta2 = args[5] if len(args) > 5 else 0.999
            eps = args[6] if len(args) > 6 else 1e-8
            if not isinstance(model, DictValue) or "layers" not in model:
                raise R("nn.adam_step ожидает модель")
            if not isinstance(state, DictValue) or "layers" not in state:
                raise R("nn.adam_step ожидает состояние")
            ensure_number("adam_step", lr)
            layers = model["layers"]
            state_layers = state["layers"]
            if len(grads) != len(layers):
                raise R("nn.adam_step: grads не совпадает по числу слоёв")
            state["t"] = state["t"] + 1
            t = state["t"]
            bc1 = 1.0 - beta1 ** t
            bc2 = 1.0 - beta2 ** t
            for k in range(len(layers)):
                layer = layers[k]
                W_list = layer["W"].to_list() if isinstance(layer["W"], Tensor) else layer["W"]
                b_list = layer["b"].to_list() if isinstance(layer["b"], Tensor) else layer["b"]
                grad_W = grads[k][0]
                grad_b = grads[k][1]
                s = state_layers[k]
                m_W = s["m_W"].to_list() if isinstance(s["m_W"], Tensor) else s["m_W"]
                v_W = s["v_W"].to_list() if isinstance(s["v_W"], Tensor) else s["v_W"]
                m_b = s["m_b"].to_list() if isinstance(s["m_b"], Tensor) else s["m_b"]
                v_b = s["v_b"].to_list() if isinstance(s["v_b"], Tensor) else s["v_b"]
                for i in range(len(W_list)):
                    for j in range(len(W_list[i])):
                        g = float(grad_W[i][j])
                        m_W[i][j] = beta1 * m_W[i][j] + (1.0 - beta1) * g
                        v_W[i][j] = beta2 * v_W[i][j] + (1.0 - beta2) * (g * g)
                        mhat = m_W[i][j] / bc1
                        vhat = v_W[i][j] / bc2
                        W_list[i][j] = W_list[i][j] - float(lr) * mhat / (_pymath.sqrt(vhat) + eps)
                    g = float(grad_b[i])
                    m_b[i] = beta1 * m_b[i] + (1.0 - beta1) * g
                    v_b[i] = beta2 * v_b[i] + (1.0 - beta2) * (g * g)
                    mhat = m_b[i] / bc1
                    vhat = v_b[i] / bc2
                    b_list[i] = b_list[i] - float(lr) * mhat / (_pymath.sqrt(vhat) + eps)
                layer["W"] = Tensor(W_list)
                layer["b"] = Tensor(b_list)
                s["m_W"] = Tensor(m_W)
                s["v_W"] = Tensor(v_W)
                s["m_b"] = Tensor(m_b)
                s["v_b"] = Tensor(v_b)
            return model

        def momentum_init(args):
            if len(args) != 1: raise R("nn.momentum_init ожидает model")
            model = args[0]
            if not isinstance(model, DictValue) or "layers" not in model:
                raise R("nn.momentum_init ожидает модель")
            layers = model["layers"]
            state_layers = []
            for layer in layers:
                W = layer["W"]
                b = layer["b"]
                s = DictValue()
                s["v_W"] = _zero_like_matrix(W)
                s["v_b"] = _zero_like_vec(b)
                state_layers.append(s)
            state = DictValue()
            state["layers"] = state_layers
            return state

        def momentum_step(args):
            if len(args) != 5: raise R("nn.momentum_step ожидает model, grads, state, lr, momentum")
            model, grads, state, lr, momentum = args
            if not isinstance(model, DictValue) or "layers" not in model:
                raise R("nn.momentum_step ожидает модель")
            if not isinstance(state, DictValue) or "layers" not in state:
                raise R("nn.momentum_step ожидает состояние")
            ensure_number("momentum_step", lr)
            ensure_number("momentum_step", momentum)
            layers = model["layers"]
            state_layers = state["layers"]
            if len(grads) != len(layers):
                raise R("nn.momentum_step: grads не совпадает по числу слоёв")
            for k in range(len(layers)):
                layer = layers[k]
                W_list = layer["W"].to_list() if isinstance(layer["W"], Tensor) else layer["W"]
                b_list = layer["b"].to_list() if isinstance(layer["b"], Tensor) else layer["b"]
                grad_W = grads[k][0]
                grad_b = grads[k][1]
                s = state_layers[k]
                v_W = s["v_W"].to_list() if isinstance(s["v_W"], Tensor) else s["v_W"]
                v_b = s["v_b"].to_list() if isinstance(s["v_b"], Tensor) else s["v_b"]
                for i in range(len(W_list)):
                    for j in range(len(W_list[i])):
                        v_W[i][j] = float(momentum) * v_W[i][j] - float(lr) * float(grad_W[i][j])
                        W_list[i][j] = W_list[i][j] + v_W[i][j]
                    v_b[i] = float(momentum) * v_b[i] - float(lr) * float(grad_b[i])
                    b_list[i] = b_list[i] + v_b[i]
                layer["W"] = Tensor(W_list)
                layer["b"] = Tensor(b_list)
                s["v_W"] = Tensor(v_W)
                s["v_b"] = Tensor(v_b)
            return model

        def summary(args):
            if len(args) != 1: raise R("nn.summary ожидает model")
            model = args[0]
            if not isinstance(model, DictValue) or "layers" not in model:
                raise R("nn.summary ожидает модель")
            layers = model["layers"]
            act = model["act"]
            out_act = model["out_act"]
            total = 0
            print("Model summary:")
            print("  act:", act, "out_act:", out_act)
            for idx in range(len(layers)):
                layer = layers[idx]
                W = layer["W"]
                W_shape = W.shape() if isinstance(W, Tensor) else [len(W), len(W[0])]
                b = layer["b"]
                b_len = len(b) if not isinstance(b, Tensor) else b.shape()[0]
                params = W_shape[0] * W_shape[1] + b_len
                total = total + params
                print(f"  layer {idx} : in = {W_shape[1]} out = {W_shape[0]} params = {params}")
            print("  total params:", total)
            return 0

        def _model_to_plain(model):
            layers = model["layers"]
            act = model["act"]
            out_act = model["out_act"]
            plain_layers = []
            for layer in layers:
                W = layer["W"]
                b = layer["b"]
                W_list = W.to_list() if isinstance(W, Tensor) else W
                b_list = b.to_list() if isinstance(b, Tensor) else b
                plain_layers.append({
                    "W": [[float(x) for x in row] for row in W_list],
                    "b": [float(x) for x in b_list],
                })
            return {
                "version": 1,
                "act": act,
                "out_act": out_act,
                "layers": plain_layers,
            }

        def _plain_to_model(data):
            if not isinstance(data, dict) or "layers" not in data or "act" not in data:
                raise R("load: некорректный формат модели")
            version = data.get("version", 0)
            if version > 1:
                raise R(f"load: версия формата {version} не поддерживается")
            out_act = data.get("out_act", "sigmoid")
            if out_act not in ("sigmoid", "softmax", "linear"):
                raise R(f"load: неизвестный out_act {out_act!r}")
            layers = []
            for pl in data["layers"]:
                if "W" not in pl or "b" not in pl:
                    raise R("load: в слое нет W или b")
                layer = DictValue()
                layer["W"] = Tensor(pl["W"])
                layer["b"] = Tensor(pl["b"])
                layers.append(layer)
            model = DictValue()
            model["layers"] = layers
            model["act"] = data["act"]
            model["out_act"] = out_act
            return model

        def _resolve_path(path):
            if os.path.isabs(path):
                return path
            return os.path.join(values.URAY_BASE_DIR, path)

        def save(args):
            if len(args) != 2: raise R("nn.save ожидает model и path")
            model, path = args
            if not isinstance(model, DictValue) or "layers" not in model:
                raise R("nn.save ожидает модель")
            if not isinstance(path, str):
                raise R("nn.save: path должен быть строкой")
            data = _model_to_plain(model)
            full_path = _resolve_path(path)
            try:
                with open(full_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
            except OSError as e:
                raise R(f"nn.save: не удалось записать: {e}")
            return full_path

        def load(args):
            if len(args) != 1: raise R("nn.load ожидает path")
            path = args[0]
            if not isinstance(path, str):
                raise R("nn.load: path должен быть строкой")
            full_path = _resolve_path(path)
            try:
                with open(full_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except OSError as e:
                raise R(f"nn.load: не удалось прочитать: {e}")
            except ValueError as e:
                raise R(f"nn.load: некорректный JSON: {e}")
            return _plain_to_model(data)

        def save_layers(args):
            if len(args) != 2:
                raise R("nn.save_layers ожидает sequential-модель и path")
            model, path = args
            if (
                not isinstance(model, DictValue)
                or "kind" not in model
                or model["kind"] != "sequential"
            ):
                raise R("nn.save_layers ожидает модель nn.sequential")
            if not isinstance(path, str):
                raise R("nn.save_layers: path должен быть строкой")
            def serialize_layer(layer):
                if not isinstance(layer, DictValue) or "kind" not in layer:
                    raise R("nn.save_layers: некорректный слой")
                kind = layer["kind"]
                plain = {"kind": kind}
                if kind in ("linear", "conv2d"):
                    plain["W"] = layer["W"].to_list()
                    plain["b"] = layer["b"].to_list()
                if kind == "conv2d":
                    plain["stride"] = layer["stride"]
                    plain["padding"] = layer["padding"]
                elif kind == "activation":
                    plain["name"] = layer["name"]
                elif kind == "max_pool2d":
                    plain["kernel"] = layer["kernel"]
                    plain["stride"] = layer["stride"]
                elif kind == "batch_norm":
                    plain["gamma"] = layer["gamma"].to_list()
                    plain["beta"] = layer["beta"].to_list()
                    plain["running_mean"] = list(layer["running_mean"])
                    plain["running_var"] = list(layer["running_var"])
                    plain["momentum"] = layer["momentum"]
                    plain["epsilon"] = layer["epsilon"]
                    plain["axis"] = layer["axis"]
                elif kind == "layer_norm":
                    plain["gamma"] = layer["gamma"].to_list()
                    plain["beta"] = layer["beta"].to_list()
                    plain["epsilon"] = layer["epsilon"]
                elif kind == "self_attention":
                    plain["weights"] = {
                        name: layer[f"W{name}"].to_list()
                        for name in ("q", "k", "v", "o")
                    }
                    plain["biases"] = {
                        name: layer[f"b{name}"].to_list()
                        for name in ("q", "k", "v", "o")
                    }
                    plain["heads"] = layer["heads"]
                    plain["causal"] = layer["causal"]
                elif kind == "dropout":
                    plain["rate"] = layer["rate"]
                elif kind == "residual":
                    plain["layers"] = [
                        serialize_layer(child) for child in layer["layers"]
                    ]
                elif kind == "transformer_block":
                    plain["norm1"] = serialize_layer(layer["norm1"])
                    plain["attention"] = serialize_layer(layer["attention"])
                    plain["norm2"] = serialize_layer(layer["norm2"])
                    plain["ff_layers"] = [
                        serialize_layer(child)
                        for child in layer["ff_layers"]
                    ]
                    plain["dropout"] = layer["dropout"]
                elif kind not in ("linear", "conv2d", "flatten"):
                    raise R(f"nn.save_layers: неизвестный тип слоя {kind!r}")
                return plain

            plain_layers = [
                serialize_layer(layer) for layer in model["layers"]
            ]
            data = {"format": "uray-sequential", "version": 1, "layers": plain_layers}
            full_path = _resolve_path(path)
            try:
                with open(full_path, "w", encoding="utf-8") as output:
                    json.dump(data, output, ensure_ascii=False, indent=2)
            except OSError as error:
                raise R(f"nn.save_layers: не удалось записать: {error}")
            return full_path

        def load_layers(args):
            if len(args) != 1 or not isinstance(args[0], str):
                raise R("nn.load_layers ожидает path")
            full_path = _resolve_path(args[0])
            try:
                with open(full_path, "r", encoding="utf-8") as source:
                    data = json.load(source)
            except OSError as error:
                raise R(f"nn.load_layers: не удалось прочитать: {error}")
            except ValueError as error:
                raise R(f"nn.load_layers: некорректный JSON: {error}")
            if (
                not isinstance(data, dict)
                or data.get("format") != "uray-sequential"
                or data.get("version") != 1
                or not isinstance(data.get("layers"), list)
            ):
                raise R("nn.load_layers: неподдерживаемый формат модели")
            def deserialize_layer(plain):
                if not isinstance(plain, dict) or "kind" not in plain:
                    raise R("nn.load_layers: некорректный слой")
                kind = plain["kind"]
                layer = DictValue()
                layer["kind"] = kind
                if kind in ("linear", "conv2d"):
                    if "W" not in plain or "b" not in plain:
                        raise R("nn.load_layers: в слое отсутствуют веса или bias")
                    layer["W"] = as_grad_tensor(plain["W"], requires_grad=True)
                    layer["b"] = as_grad_tensor(plain["b"], requires_grad=True)
                if kind == "conv2d":
                    layer["stride"] = plain.get("stride", 1)
                    layer["padding"] = plain.get("padding", 0)
                elif kind == "activation":
                    if plain.get("name") not in ("relu", "sigmoid", "tanh", "softmax"):
                        raise R("nn.load_layers: неизвестная активация")
                    layer["name"] = plain["name"]
                elif kind == "max_pool2d":
                    layer["kernel"] = plain.get("kernel")
                    layer["stride"] = plain.get("stride")
                elif kind == "batch_norm":
                    required = (
                        "gamma", "beta", "running_mean", "running_var",
                        "momentum", "epsilon", "axis",
                    )
                    if any(name not in plain for name in required):
                        raise R("nn.load_layers: в batch_norm отсутствуют параметры")
                    gamma, beta = plain["gamma"], plain["beta"]
                    mean, variance = plain["running_mean"], plain["running_var"]
                    if (
                        not isinstance(gamma, list)
                        or not gamma
                        or not isinstance(beta, list)
                        or len(beta) != len(gamma)
                        or not isinstance(mean, list)
                        or len(mean) != len(gamma)
                        or not isinstance(variance, list)
                        or len(variance) != len(gamma)
                    ):
                        raise R("nn.load_layers: некорректные параметры batch_norm")
                    layer["gamma"] = as_grad_tensor(gamma, requires_grad=True)
                    layer["beta"] = as_grad_tensor(beta, requires_grad=True)
                    layer["running_mean"] = mean
                    layer["running_var"] = variance
                    layer["momentum"] = plain["momentum"]
                    layer["epsilon"] = plain["epsilon"]
                    layer["axis"] = plain["axis"]
                elif kind == "layer_norm":
                    gamma, beta = plain.get("gamma"), plain.get("beta")
                    epsilon = plain.get("epsilon")
                    if (
                        not isinstance(gamma, list)
                        or not gamma
                        or not isinstance(beta, list)
                        or len(beta) != len(gamma)
                        or not isinstance(epsilon, (int, float))
                        or isinstance(epsilon, bool)
                        or epsilon <= 0
                    ):
                        raise R("nn.load_layers: некорректные параметры layer_norm")
                    layer["gamma"] = as_grad_tensor(gamma, requires_grad=True)
                    layer["beta"] = as_grad_tensor(beta, requires_grad=True)
                    layer["epsilon"] = float(epsilon)
                elif kind == "self_attention":
                    stored_weights = plain.get("weights")
                    stored_biases = plain.get("biases")
                    heads = plain.get("heads")
                    causal = plain.get("causal")
                    if (
                        not isinstance(stored_weights, dict)
                        or not isinstance(stored_biases, dict)
                        or not isinstance(heads, int)
                        or isinstance(heads, bool)
                        or heads <= 0
                        or not isinstance(causal, bool)
                    ):
                        raise R("nn.load_layers: некорректные параметры attention")
                    for name in ("q", "k", "v", "o"):
                        if name not in stored_weights or name not in stored_biases:
                            raise R("nn.load_layers: отсутствует проекция attention")
                        layer[f"W{name}"] = as_grad_tensor(
                            stored_weights[name], requires_grad=True
                        )
                        layer[f"b{name}"] = as_grad_tensor(
                            stored_biases[name], requires_grad=True
                        )
                    layer["heads"] = heads
                    layer["causal"] = causal
                elif kind == "dropout":
                    rate = plain.get("rate")
                    if (
                        not isinstance(rate, (int, float))
                        or isinstance(rate, bool)
                        or rate < 0.0
                        or rate >= 1.0
                    ):
                        raise R("nn.load_layers: некорректный rate в dropout")
                    layer["rate"] = float(rate)
                elif kind == "residual":
                    children = plain.get("layers")
                    if not isinstance(children, list) or not children:
                        raise R("nn.load_layers: residual должен содержать слои")
                    layer["layers"] = [
                        deserialize_layer(child) for child in children
                    ]
                elif kind == "transformer_block":
                    required = (
                        "norm1", "attention", "norm2", "ff_layers", "dropout"
                    )
                    if any(name not in plain for name in required):
                        raise R("nn.load_layers: неполный transformer_block")
                    if not isinstance(plain["ff_layers"], list) or not plain["ff_layers"]:
                        raise R("nn.load_layers: некорректный feed-forward блок")
                    dropout = plain["dropout"]
                    if (
                        not isinstance(dropout, (int, float))
                        or isinstance(dropout, bool)
                        or dropout < 0.0
                        or dropout >= 1.0
                    ):
                        raise R("nn.load_layers: некорректный dropout в transformer")
                    layer["norm1"] = deserialize_layer(plain["norm1"])
                    layer["attention"] = deserialize_layer(plain["attention"])
                    layer["norm2"] = deserialize_layer(plain["norm2"])
                    if (
                        layer["norm1"]["kind"] != "layer_norm"
                        or layer["attention"]["kind"] != "self_attention"
                        or layer["norm2"]["kind"] != "layer_norm"
                    ):
                        raise R("nn.load_layers: неверные компоненты transformer")
                    layer["ff_layers"] = [
                        deserialize_layer(child)
                        for child in plain["ff_layers"]
                    ]
                    layer["dropout"] = float(dropout)
                elif kind not in ("linear", "conv2d", "flatten"):
                    raise R(f"nn.load_layers: неизвестный тип слоя {kind!r}")
                return layer

            layers = [
                deserialize_layer(plain) for plain in data["layers"]
            ]
            model = DictValue()
            model["kind"] = "sequential"
            model["layers"] = layers
            return model

        def export_pytorch(args):
            if len(args) != 2:
                raise R("nn.export_pytorch ожидает model и path")
            model, path = args
            if not isinstance(model, DictValue) or "layers" not in model:
                raise R("nn.export_pytorch ожидает модель")
            if not isinstance(path, str):
                raise R("nn.export_pytorch: path должен быть строкой")
            try:
                import torch
            except ImportError as e:
                raise R(
                    "nn.export_pytorch требует PyTorch. Установите его отдельно: "
                    "python3 -m pip install torch"
                ) from e

            plain = _model_to_plain(model)
            plain_layers = plain["layers"]
            if not plain_layers:
                raise R("nn.export_pytorch: модель должна содержать хотя бы один слой")
            sizes = [len(plain_layers[0]["W"][0])]
            state_dict = {}
            for index, layer in enumerate(plain_layers):
                weights = layer["W"]
                if not weights or any(len(row) != len(weights[0]) for row in weights):
                    raise R(f"nn.export_pytorch: некорректная матрица весов слоя {index}")
                if len(layer["b"]) != len(weights):
                    raise R(f"nn.export_pytorch: некорректный bias слоя {index}")
                if len(weights[0]) != sizes[-1]:
                    raise R(
                        f"nn.export_pytorch: размер входа слоя {index} "
                        "не совпадает с предыдущим слоем"
                    )
                sizes.append(len(weights))
                state_dict[f"layers.{index}.weight"] = torch.tensor(
                    weights, dtype=torch.float32
                )
                state_dict[f"layers.{index}.bias"] = torch.tensor(
                    layer["b"], dtype=torch.float32
                )
            checkpoint = {
                "format": "uray.pytorch",
                "version": 1,
                "sizes": sizes,
                "act": plain["act"],
                "out_act": plain["out_act"],
                "state_dict": state_dict,
            }
            full_path = _resolve_path(path)
            try:
                torch.save(checkpoint, full_path)
            except (OSError, RuntimeError, ValueError) as e:
                raise R(f"nn.export_pytorch: не удалось записать checkpoint: {e}")
            return full_path

        def _compute_loss(loss_name, yhat, y):
            if loss_name == "bce": return bce([yhat, y])
            if loss_name == "mse": return mse([yhat, y])
            if loss_name == "cce": return categorical_cross_entropy([yhat, y])
            raise R(f"nn.train: неизвестная функция потерь {loss_name!r}")

        def _compute_grad(loss_name, yhat, y):
            if loss_name == "bce": return bce_grad([yhat, y])
            if loss_name == "mse": return mse_grad([yhat, y])
            if loss_name == "cce": return cce_grad([yhat, y])
            raise R(f"nn.train: неизвестная функция потерь {loss_name!r}")

        def _to_dict_value(value):
            if isinstance(value, dict):
                result = DictValue()
                for key, item in value.items():
                    result[key] = _to_dict_value(item)
                return result
            if isinstance(value, list):
                return [_to_dict_value(item) for item in value]
            return value

        def load_mnist(args):
            if (len(args) not in (1, 2)
                    or not isinstance(args[0], str)
                    or (len(args) == 2 and not isinstance(args[1], bool))):
                raise R("nn.load_mnist ожидает путь и необязательный download=true/false")
            try:
                if len(args) == 2 and args[1]:
                    splits = download_mnist_directory(_resolve_path(args[0]))
                else:
                    splits = load_mnist_directory(_resolve_path(args[0]))
            except (OSError, ValueError) as error:
                raise R(f"nn.load_mnist: {error}")

            result = DictValue()
            for name, storage in splits.items():
                split = DictValue()
                split["X"] = MNISTView(storage, "images")
                split["Y"] = MNISTView(storage, "labels")
                split["count"] = storage.count
                split["rows"] = storage.rows
                split["columns"] = storage.columns
                result[name] = split
            return result

        def download_mnist(args):
            if len(args) != 1 or not isinstance(args[0], str):
                raise R("nn.download_mnist ожидает путь к каталогу")
            try:
                splits = download_mnist_directory(_resolve_path(args[0]))
            except (OSError, ValueError) as error:
                raise R(f"nn.download_mnist: {error}")
            result = DictValue()
            for name, storage in splits.items():
                split = DictValue()
                split["X"] = MNISTView(storage, "images")
                split["Y"] = MNISTView(storage, "labels")
                split["count"] = storage.count
                split["rows"] = storage.rows
                split["columns"] = storage.columns
                result[name] = split
            return result

        def load_csv(args):
            if len(args) < 2 or len(args) > 7:
                raise R(
                    "nn.load_csv ожидает path, label_column и необязательные "
                    "test_ratio, seed, normalize, one_hot, header"
                )
            if not isinstance(args[0], str):
                raise R("nn.load_csv: path должен быть строкой")
            options = [0.2, 42, False, False, True]
            options[:len(args) - 2] = args[2:]
            try:
                data = load_csv_dataset(
                    _resolve_path(args[0]),
                    args[1],
                    options[0],
                    options[1],
                    options[2],
                    options[3],
                    options[4],
                )
            except (OSError, ValueError) as error:
                raise R(f"nn.load_csv: {error}")
            return _to_dict_value(data)

        def dataloader(args):
            if len(args) < 3 or len(args) > 7:
                raise R(
                    "nn.dataloader ожидает X, Y, batch_size и необязательные "
                    "shuffle, seed, drop_last, transforms"
                )
            X, Y, batch_size = args[:3]
            shuffle = args[3] if len(args) > 3 else True
            seed = args[4] if len(args) > 4 else 42
            drop_last = args[5] if len(args) > 5 else False
            transforms = args[6] if len(args) > 6 else None
            if not isinstance(X, (list, MNISTView, TransformedView)) \
                    or not isinstance(Y, (list, MNISTView, TransformedView)):
                raise R("nn.dataloader: X и Y должны быть списками или dataset MNIST")
            if not isinstance(batch_size, int) or isinstance(batch_size, bool) \
                    or batch_size <= 0:
                raise R("nn.dataloader: batch_size должен быть целым числом > 0")
            if not isinstance(shuffle, bool) or not isinstance(drop_last, bool):
                raise R("nn.dataloader: shuffle и drop_last должны быть bool")
            if not isinstance(seed, int) or isinstance(seed, bool):
                raise R("nn.dataloader: seed должен быть целым числом")
            _validate_dataset_pair(X, Y, "nn.dataloader")
            return DataLoader(
                X, Y, batch_size, shuffle, seed, drop_last, transforms
            )

        def split_dataset(args):
            if len(args) < 2 or len(args) > 6:
                raise R(
                    "nn.split ожидает X, Y и необязательные validation_ratio, "
                    "test_ratio, seed, shuffle"
                )
            X, Y = args[:2]
            validation_ratio = args[2] if len(args) > 2 else 0.1
            test_ratio = args[3] if len(args) > 3 else 0.1
            seed = args[4] if len(args) > 4 else 42
            shuffle = args[5] if len(args) > 5 else True
            if not isinstance(X, (list, MNISTView)) \
                    or not isinstance(Y, (list, MNISTView)):
                raise R("nn.split: X и Y должны быть списками или dataset MNIST")
            count = _validate_dataset_pair(X, Y, "nn.split")
            for name, ratio in (
                ("validation_ratio", validation_ratio),
                ("test_ratio", test_ratio),
            ):
                if (
                    not isinstance(ratio, (int, float))
                    or isinstance(ratio, bool)
                    or not _pymath.isfinite(ratio)
                    or ratio < 0
                    or ratio >= 1
                ):
                    raise R(
                        f"nn.split: {name} должен быть конечным числом "
                        "из диапазона [0, 1)"
                    )
            if validation_ratio + test_ratio >= 1:
                raise R(
                    "nn.split: сумма validation_ratio и test_ratio должна быть < 1"
                )
            if not isinstance(seed, int) or isinstance(seed, bool):
                raise R("nn.split: seed должен быть целым числом")
            if not isinstance(shuffle, bool):
                raise R("nn.split: shuffle должен быть bool")
            if count < 2 and (validation_ratio or test_ratio):
                raise R("nn.split: для разделения нужно минимум 2 примера")

            indices = list(range(count))
            if shuffle:
                _pyrandom.Random(seed).shuffle(indices)
            validation_count = (
                max(1, int(count * validation_ratio))
                if validation_ratio > 0 else 0
            )
            test_count = (
                max(1, int(count * test_ratio)) if test_ratio > 0 else 0
            )
            if validation_count + test_count >= count:
                raise R(
                    "nn.split: выбранные доли оставляют пустую train-выборку"
                )
            test_indices = indices[:test_count]
            validation_indices = indices[test_count:test_count + validation_count]
            train_indices = indices[test_count + validation_count:]

            result = DictValue()
            for name, subset_indices in (
                ("train", train_indices),
                ("validation", validation_indices),
                ("test", test_indices),
            ):
                split_value = DictValue()
                if isinstance(X, MNISTView):
                    split_value["X"] = X.subset(subset_indices)
                    split_value["Y"] = Y.subset(subset_indices)
                else:
                    split_value["X"] = [X[index] for index in subset_indices]
                    split_value["Y"] = [Y[index] for index in subset_indices]
                split_value["indices"] = subset_indices
                split_value["count"] = len(subset_indices)
                result[name] = split_value
            return result

        def _dataset_length(data, operation):
            if isinstance(data, (list, MNISTView, TransformedView)):
                return len(data)
            raise R(f"{operation} ожидает список или набор MNIST")

        def _dataset_sample(data, index, operation):
            if isinstance(data, (MNISTView, TransformedView)):
                try:
                    return data.sample(index)
                except (IndexError, TypeError, ValueError) as error:
                    raise R(f"{operation}: {error}")
            return data[index]

        def _validate_dataset_pair(X, Y, operation):
            x_base = X.base if isinstance(X, TransformedView) else X
            y_base = Y.base if isinstance(Y, TransformedView) else Y
            if isinstance(x_base, MNISTView) or isinstance(y_base, MNISTView):
                if not isinstance(x_base, MNISTView) or not isinstance(y_base, MNISTView):
                    raise R(f"{operation}: X и Y должны быть одним типом данных")
                if x_base.kind != "images" or y_base.kind != "labels":
                    raise R(f"{operation}: MNIST ожидает X=изображения, Y=метки")
                if x_base.storage is not y_base.storage:
                    raise R(f"{operation}: X и Y должны относиться к одному split")
                if x_base.indices != y_base.indices:
                    raise R(f"{operation}: X и Y должны иметь одинаковые индексы")
            x_count = _dataset_length(X, operation)
            y_count = _dataset_length(Y, operation)
            if x_count != y_count:
                raise R(f"{operation}: X и Y разной длины")
            if x_count == 0:
                raise R(f"{operation}: набор данных не должен быть пустым")
            return x_count

        def _validate_mnist_model(model, X, Y, operation):
            if not isinstance(model, DictValue) or "layers" not in model:
                raise R(f"{operation} ожидает модель")
            if not model["layers"]:
                raise R(f"{operation}: модель должна содержать слои")
            if isinstance(X, MNISTView):
                first_W, _ = layer_data(operation, model["layers"][0])
                expected = X.storage.rows * X.storage.columns
                if len(first_W[0]) != expected:
                    raise R(
                        f"{operation}: модель ожидает {len(first_W[0])} входов, "
                        f"MNIST даёт {expected}"
                    )
            if isinstance(Y, MNISTView):
                last_W, _ = layer_data(operation, model["layers"][-1])
                if len(last_W) != 10:
                    raise R(
                        f"{operation}: выходной слой должен содержать 10 "
                        f"классов, получено {len(last_W)}"
                    )

        def _numpy_batch(data, indices, numpy, operation):
            try:
                if isinstance(data, (MNISTView, TransformedView)):
                    batch = data.batch(indices, numpy)
                else:
                    batch = numpy.asarray(
                        [data[index] for index in indices], dtype=numpy.float64
                    )
            except (TypeError, ValueError, IndexError) as error:
                raise R(f"{operation}: некорректный пакет данных: {error}")
            if batch.ndim != 2:
                raise R(f"{operation}: пакет должен быть двумерной матрицей")
            if not numpy.all(numpy.isfinite(batch)):
                raise R(f"{operation}: данные содержат NaN или бесконечность")
            return batch.astype(numpy.float64, copy=False)

        def _numpy_parameters(model, numpy, operation):
            weights = []
            biases = []
            for layer in model["layers"]:
                W, b = layer_data(operation, layer)
                weights.append(numpy.asarray(W, dtype=numpy.float64))
                biases.append(numpy.asarray(b, dtype=numpy.float64))
            return weights, biases

        def _sync_numpy_parameters(model, weights, biases):
            for index, layer in enumerate(model["layers"]):
                layer["W"] = Tensor(weights[index].tolist())
                layer["b"] = Tensor(biases[index].tolist())

        def _numpy_forward(model, x, weights, biases, numpy):
            activations = [x]
            pre_activations = []
            current = x
            last = len(weights) - 1
            for index in range(len(weights)):
                z = current @ weights[index].T + biases[index]
                pre_activations.append(z)
                if index == last:
                    out_act = model["out_act"]
                    if out_act == "softmax":
                        shifted = z - numpy.max(z, axis=1, keepdims=True)
                        exp_z = numpy.exp(shifted)
                        current = exp_z / numpy.sum(
                            exp_z, axis=1, keepdims=True
                        )
                    elif out_act == "sigmoid":
                        current = 1.0 / (
                            1.0 + numpy.exp(-numpy.clip(z, -709.0, 709.0))
                        )
                    else:
                        current = z
                else:
                    act = model["act"]
                    if act == "relu":
                        current = numpy.maximum(z, 0.0)
                    elif act == "leaky_relu":
                        current = numpy.where(z > 0.0, z, 0.1 * z)
                    else:
                        current = 1.0 / (
                            1.0 + numpy.exp(-numpy.clip(z, -709.0, 709.0))
                        )
                activations.append(current)
            return activations, pre_activations

        def _numpy_predict(model, X, numpy, batch_size=512):
            count = _dataset_length(X, "nn.predict")
            weights, biases = _numpy_parameters(model, numpy, "nn.predict")
            result = []
            for start in range(0, count, batch_size):
                indices = list(range(start, min(start + batch_size, count)))
                xb = _numpy_batch(X, indices, numpy, "nn.predict")
                if xb.shape[1] != weights[0].shape[1]:
                    raise R(
                        f"nn.predict: модель ожидает {weights[0].shape[1]} "
                        f"входов, получено {xb.shape[1]}"
                    )
                activations, _ = _numpy_forward(
                    model, xb, weights, biases, numpy
                )
                result.extend(activations[-1].tolist())
            return result

        def sample(args):
            if len(args) != 2:
                raise R("nn.sample ожидает набор MNIST и индекс")
            data, index = args
            if not isinstance(data, MNISTView):
                raise R("nn.sample ожидает набор из nn.load_mnist")
            try:
                return data.sample(index)
            except (IndexError, TypeError, ValueError) as error:
                raise R(f"nn.sample: {error}")

        def _numpy_loss_rows(loss_name, predictions, targets, numpy):
            eps = 1e-12
            clipped = numpy.clip(predictions, eps, 1.0 - eps)
            if loss_name == "cce":
                return -numpy.mean(
                    targets * numpy.log(numpy.clip(predictions, eps, 1.0)),
                    axis=1,
                )
            if loss_name == "bce":
                return -numpy.mean(
                    targets * numpy.log(clipped)
                    + (1.0 - targets) * numpy.log(1.0 - clipped),
                    axis=1,
                )
            return numpy.mean((predictions - targets) ** 2, axis=1)

        def _numpy_evaluate(model, X, Y, loss_name, numpy, batch_size=512):
            count = _validate_dataset_pair(X, Y, "nn.evaluate")
            _validate_mnist_model(model, X, Y, "nn.evaluate")
            weights, biases = _numpy_parameters(model, numpy, "nn.evaluate")
            total_loss = 0.0
            correct = 0
            for start in range(0, count, batch_size):
                indices = list(range(start, min(start + batch_size, count)))
                xb = _numpy_batch(X, indices, numpy, "nn.evaluate")
                yb = _numpy_batch(Y, indices, numpy, "nn.evaluate")
                if xb.shape[1] != weights[0].shape[1]:
                    raise R("nn.evaluate: ширина X не совпадает с входом модели")
                if yb.shape[1] != weights[-1].shape[0]:
                    raise R("nn.evaluate: ширина Y не совпадает с выходом модели")
                activations, _ = _numpy_forward(
                    model, xb, weights, biases, numpy
                )
                predictions = activations[-1]
                total_loss += float(numpy.sum(
                    _numpy_loss_rows(loss_name, predictions, yb, numpy)
                ))
                if predictions.shape[1] == 1:
                    predicted = predictions[:, 0] >= 0.5
                    actual = yb[:, 0] >= 0.5
                else:
                    predicted = numpy.argmax(predictions, axis=1)
                    actual = numpy.argmax(yb, axis=1)
                correct += int(numpy.sum(predicted == actual))
            return [total_loss / count, correct / count]

        def _numpy_train(
            model, X, Y, epochs, lr, batch_size, loss_name, opt_name,
            show_progress, numpy, count, shuffle=True, seed=None,
            drop_last=False, monitor=None
        ):
            weights, biases = _numpy_parameters(model, numpy, "nn.train")
            if not weights:
                raise R("nn.train: модель должна содержать слои")
            if loss_name == "cce" and model["out_act"] != "softmax":
                raise R("nn.train: cce требует out_act=\"softmax\"")
            if loss_name == "bce" and model["out_act"] != "sigmoid":
                raise R("nn.train: bce требует out_act=\"sigmoid\"")

            if opt_name == "adam":
                first_w = [numpy.zeros_like(value) for value in weights]
                second_w = [numpy.zeros_like(value) for value in weights]
                first_b = [numpy.zeros_like(value) for value in biases]
                second_b = [numpy.zeros_like(value) for value in biases]
                step = 0
            elif opt_name == "momentum":
                velocity_w = [numpy.zeros_like(value) for value in weights]
                velocity_b = [numpy.zeros_like(value) for value in biases]

            indices = list(range(count))
            rng = _pyrandom if seed is None else _pyrandom.Random(seed)
            history = []
            for epoch in range(epochs):
                if shuffle:
                    rng.shuffle(indices)
                epoch_indices = indices
                if drop_last:
                    epoch_indices = indices[:len(indices) - len(indices) % batch_size]
                processed_count = len(epoch_indices)
                epoch_loss = 0.0
                for start in range(0, processed_count, batch_size):
                    batch_indices = epoch_indices[start:start + batch_size]
                    xb = _numpy_batch(X, batch_indices, numpy, "nn.train")
                    yb = _numpy_batch(Y, batch_indices, numpy, "nn.train")
                    if xb.shape[1] != weights[0].shape[1]:
                        raise R(
                            f"nn.train: модель ожидает {weights[0].shape[1]} "
                            f"входов, получено {xb.shape[1]}"
                        )
                    if yb.shape[1] != weights[-1].shape[0]:
                        raise R(
                            f"nn.train: модель ожидает {weights[-1].shape[0]} "
                            f"выходов, получено {yb.shape[1]}"
                        )

                    activations, pre_activations = _numpy_forward(
                        model, xb, weights, biases, numpy
                    )
                    predictions = activations[-1]
                    row_losses = _numpy_loss_rows(
                        loss_name, predictions, yb, numpy
                    )
                    epoch_loss += float(numpy.sum(row_losses))
                    sample_count = len(batch_indices)
                    output_width = predictions.shape[1]

                    if loss_name == "cce":
                        grad = (predictions - yb) / (
                            sample_count * output_width
                        )
                    elif loss_name == "bce":
                        grad = (predictions - yb) / (
                            sample_count * output_width
                        )
                    else:
                        grad_a = 2.0 * (predictions - yb) / (
                            sample_count * output_width
                        )
                        out_act = model["out_act"]
                        if out_act == "sigmoid":
                            grad = grad_a * predictions * (1.0 - predictions)
                        elif out_act == "softmax":
                            projection = numpy.sum(
                                grad_a * predictions, axis=1, keepdims=True
                            )
                            grad = predictions * (grad_a - projection)
                        else:
                            grad = grad_a

                    grad_weights = [None] * len(weights)
                    grad_biases = [None] * len(biases)
                    for layer_index in range(len(weights) - 1, -1, -1):
                        grad_weights[layer_index] = (
                            grad.T @ activations[layer_index]
                        )
                        grad_biases[layer_index] = numpy.sum(grad, axis=0)
                        if layer_index == 0:
                            continue

                        grad_a = grad @ weights[layer_index]
                        z = pre_activations[layer_index - 1]
                        if model["act"] == "relu":
                            grad = grad_a * (z > 0.0)
                        elif model["act"] == "leaky_relu":
                            grad = grad_a * numpy.where(z > 0.0, 1.0, 0.1)
                        else:
                            hidden = activations[layer_index]
                            grad = grad_a * hidden * (1.0 - hidden)

                    if opt_name == "adam":
                        step += 1
                        beta1 = 0.9
                        beta2 = 0.999
                        for layer_index in range(len(weights)):
                            first_w[layer_index] = (
                                beta1 * first_w[layer_index]
                                + (1.0 - beta1) * grad_weights[layer_index]
                            )
                            second_w[layer_index] = (
                                beta2 * second_w[layer_index]
                                + (1.0 - beta2)
                                * grad_weights[layer_index] ** 2
                            )
                            first_b[layer_index] = (
                                beta1 * first_b[layer_index]
                                + (1.0 - beta1) * grad_biases[layer_index]
                            )
                            second_b[layer_index] = (
                                beta2 * second_b[layer_index]
                                + (1.0 - beta2)
                                * grad_biases[layer_index] ** 2
                            )
                            corrected_w = first_w[layer_index] / (
                                1.0 - beta1 ** step
                            )
                            corrected_vw = second_w[layer_index] / (
                                1.0 - beta2 ** step
                            )
                            corrected_b = first_b[layer_index] / (
                                1.0 - beta1 ** step
                            )
                            corrected_vb = second_b[layer_index] / (
                                1.0 - beta2 ** step
                            )
                            weights[layer_index] -= lr * corrected_w / (
                                numpy.sqrt(corrected_vw) + 1e-8
                            )
                            biases[layer_index] -= lr * corrected_b / (
                                numpy.sqrt(corrected_vb) + 1e-8
                            )
                    elif opt_name == "momentum":
                        for layer_index in range(len(weights)):
                            velocity_w[layer_index] = (
                                0.9 * velocity_w[layer_index]
                                - lr * grad_weights[layer_index]
                            )
                            velocity_b[layer_index] = (
                                0.9 * velocity_b[layer_index]
                                - lr * grad_biases[layer_index]
                            )
                            weights[layer_index] += velocity_w[layer_index]
                            biases[layer_index] += velocity_b[layer_index]
                    else:
                        for layer_index in range(len(weights)):
                            weights[layer_index] -= lr * grad_weights[layer_index]
                            biases[layer_index] -= lr * grad_biases[layer_index]

                mean_loss = epoch_loss / processed_count
                history.append(mean_loss)
                if show_progress:
                    width = 20
                    current = epoch + 1
                    filled = int(width * current / epochs)
                    bar = "█" * filled + "░" * (width - filled)
                    pct = int(100 * current / epochs)
                    print(
                        f"\r[{bar}] {pct}% loss: {mean_loss:.6g}",
                        end="",
                        flush=True,
                    )
                    if current == epochs:
                        print()

                if monitor is not None:
                    _sync_numpy_parameters(model, weights, biases)
                    lr, should_stop = monitor.on_epoch(epoch + 1)
                    if should_stop:
                        break

            _sync_numpy_parameters(model, weights, biases)
            if monitor is not None:
                if show_progress and monitor.stopped_early:
                    print()
                return monitor.finish(history)
            return history

        def predict(args):
            if len(args) not in (2, 3):
                raise R("nn.predict ожидает model, X и необязательный limit")
            model, X = args[0], args[1]
            count = _dataset_length(X, "nn.predict")
            limit = args[2] if len(args) == 3 else count
            if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
                raise R("nn.predict: limit должен быть неотрицательным целым")
            count = min(count, limit)
            if isinstance(X, MNISTView) and X.kind != "images":
                raise R("nn.predict: ожидаются изображения, а не метки")
            if count == 0:
                return []
            _validate_mnist_model(model, X, None, "nn.predict")
            numpy = get_numpy()
            if (
                isinstance(X, TransformedView)
                and X.uses_mnist_storage
                and numpy is None
                and count >= 10000
            ):
                raise R(
                    "nn.predict: преобразованный MNIST требует "
                    "--backend=numpy для крупного набора"
                )
            native = (
                get_native()
                if not isinstance(X, TransformedView) else None
            )
            if native is not None:
                return native.predict_mlp(model, X, count)
            if numpy is None and isinstance(X, MNISTView) and count >= 10000:
                raise R(
                    "nn.predict: полный MNIST требует --backend=native "
                    "или --backend=numpy"
                )
            if numpy is not None:
                if count == _dataset_length(X, "nn.predict"):
                    return _numpy_predict(model, X, numpy)
                weights, biases = _numpy_parameters(model, numpy, "nn.predict")
                indices = list(range(count))
                xb = _numpy_batch(X, indices, numpy, "nn.predict")
                if xb.shape[1] != weights[0].shape[1]:
                    raise R(
                        f"nn.predict: модель ожидает {weights[0].shape[1]} "
                        f"входов, получено {xb.shape[1]}"
                    )
                activations, _ = _numpy_forward(
                    model, xb, weights, biases, numpy
                )
                return activations[-1].tolist()
            res = []
            for index in range(count):
                x = _dataset_sample(X, index, "nn.predict")
                cache = forward_mlp([model, x])
                res.append(cache[-1])
            return res

        def evaluate(args):
            if len(args) == 3 and isinstance(args[1], DataLoader):
                model, loader, loss_name = args
                X, Y = loader.X, loader.Y
            elif len(args) == 4:
                model, X, Y, loss_name = args
            else:
                raise R(
                    "nn.evaluate ожидает model, X, Y, loss или model, loader, loss"
                )
            count = _validate_dataset_pair(X, Y, "nn.evaluate")
            if loss_name not in ("bce", "mse", "cce"):
                raise R(f"nn.evaluate: неизвестная функция потерь {loss_name!r}")
            _validate_mnist_model(model, X, Y, "nn.evaluate")
            numpy = get_numpy()
            if (
                isinstance(X, TransformedView)
                and X.uses_mnist_storage
                and numpy is None
                and count >= 10000
            ):
                raise R(
                    "nn.evaluate: преобразованный MNIST требует "
                    "--backend=numpy для крупного набора"
                )
            native = (
                get_native()
                if not isinstance(X, TransformedView)
                and not isinstance(Y, TransformedView)
                else None
            )
            if native is not None:
                return native.evaluate_mlp(model, X, Y, loss_name)
            if numpy is None and isinstance(X, MNISTView) and count >= 10000:
                raise R(
                    "nn.evaluate: полный MNIST требует --backend=native "
                    "или --backend=numpy"
                )
            if numpy is not None:
                return _numpy_evaluate(model, X, Y, loss_name, numpy)
            total_loss = 0.0
            correct = 0
            for i in range(count):
                x = _dataset_sample(X, i, "nn.evaluate")
                y = _dataset_sample(Y, i, "nn.evaluate")
                yhat = forward_mlp([model, x])[-1]
                total_loss += _compute_loss(loss_name, yhat, y)
                if len(yhat) == 1:
                    pred = 1.0 if yhat[0] >= 0.5 else 0.0
                    target = 1.0 if y[0] >= 0.5 else 0.0
                    if pred == target:
                        correct += 1
                else:
                    pred = 0
                    for k in range(1, len(yhat)):
                        if yhat[k] > yhat[pred]: pred = k
                    true_best = 0
                    for k in range(1, len(y)):
                        if y[k] > y[true_best]: true_best = k
                    if pred == true_best: correct += 1
            return [total_loss / len(X), correct / len(X)]

        def _snapshot_layer_training_state(model):
            batch_norm_state = []
            seen = set()

            def visit(value):
                if id(value) in seen:
                    return
                if isinstance(value, DictValue):
                    seen.add(id(value))
                    if "kind" in value and value["kind"] == "batch_norm":
                        batch_norm_state.append((
                            value,
                            copy.deepcopy(value["running_mean"]),
                            copy.deepcopy(value["running_var"]),
                        ))
                    for _, child in value.items():
                        visit(child)
                elif isinstance(value, (list, tuple)):
                    seen.add(id(value))
                    for child in value:
                        visit(child)

            visit(model)
            return {
                "parameters": [
                    (parameter, copy.deepcopy(parameter.data))
                    for parameter in _collect_parameters(model)
                ],
                "batch_norm": batch_norm_state,
            }

        def _restore_layer_training_state(model, snapshot):
            for parameter, data in snapshot["parameters"]:
                parameter._data = copy.deepcopy(data)
                parameter.zero_grad()
            for layer, running_mean, running_var in snapshot["batch_norm"]:
                layer["running_mean"] = copy.deepcopy(running_mean)
                layer["running_var"] = copy.deepcopy(running_var)

        class _TrainingMonitor:
            _OPTIONS = {
                "validation_X", "validation_Y", "patience", "min_delta",
                "lr_patience", "lr_factor", "min_lr", "checkpoint",
                "restore_best",
            }

            def __init__(
                self, options, model, X, Y, loss_name, learning_rate, epochs,
                evaluation_fn=None, input_shape=None,
            ):
                if not isinstance(options, DictValue):
                    raise R("nn.train: training options должны быть словарём")
                unknown = [key for key in options.keys() if key not in self._OPTIONS]
                if unknown:
                    raise R(
                        "nn.train: неизвестные training options: "
                        + ", ".join(repr(key) for key in unknown)
                    )
                has_validation_x = "validation_X" in options
                has_validation_y = "validation_Y" in options
                if has_validation_x != has_validation_y:
                    raise R(
                        "nn.train: validation_X и validation_Y нужно задавать вместе"
                    )
                if not has_validation_x:
                    raise R(
                        "nn.train: early stopping, scheduler и checkpoint "
                        "требуют validation_X и validation_Y"
                    )

                self.validation_X = options["validation_X"]
                self.validation_Y = options["validation_Y"]
                self.is_sequential = (
                    isinstance(model, DictValue)
                    and "kind" in model
                    and model["kind"] == "sequential"
                )
                self.input_shape = input_shape
                if self.is_sequential:
                    if not isinstance(
                    self.validation_X,
                    (list, Tensor, MNISTView, TransformedView),
                    ) or not isinstance(
                    self.validation_Y,
                    (list, Tensor, MNISTView, TransformedView),
                    ):
                        raise R(
                            "nn.train_layers: validation_X/Y должны быть "
                            "списками, тензорами или MNIST"
                        )
                    try:
                        validation_count = len(self.validation_X)
                        if len(self.validation_Y) != validation_count \
                                or validation_count == 0:
                            raise R(
                                "nn.train_layers: validation X/Y должны иметь "
                                "одинаковую длину > 0"
                            )
                    except TypeError as error:
                        raise R(
                            "nn.train_layers: validation X/Y должны иметь длину"
                        ) from error
                else:
                    if not isinstance(
                        self.validation_X, (list, MNISTView, TransformedView)
                    ) or not isinstance(
                        self.validation_Y, (list, MNISTView, TransformedView)
                    ):
                        raise R(
                            "nn.train: validation_X/Y должны быть списками или MNIST"
                        )
                    _validate_dataset_pair(
                        self.validation_X, self.validation_Y,
                        "nn.train validation",
                    )
                    _validate_mnist_model(
                        model, self.validation_X, self.validation_Y,
                        "nn.train validation",
                    )
                if not self.is_sequential \
                        and not isinstance(
                            self.validation_X, (MNISTView, TransformedView)
                        ):
                    first_weight, _ = layer_data(
                        "nn.train validation", model["layers"][0]
                    )
                    last_weight, _ = layer_data(
                        "nn.train validation", model["layers"][-1]
                    )
                    x_sample = _dataset_sample(
                        self.validation_X, 0, "nn.train validation"
                    )
                    y_sample = _dataset_sample(
                        self.validation_Y, 0, "nn.train validation"
                    )
                    if not isinstance(x_sample, list) \
                            or len(x_sample) != len(first_weight[0]):
                        raise R(
                            "nn.train validation: ширина X не совпадает "
                            "с входом модели"
                        )
                    if not isinstance(y_sample, list) \
                            or len(y_sample) != len(last_weight):
                        raise R(
                            "nn.train validation: ширина Y не совпадает "
                            "с выходом модели"
                        )

                self.patience = options["patience"] if "patience" in options else None
                if self.patience is not None and (
                    not isinstance(self.patience, int)
                    or isinstance(self.patience, bool)
                    or self.patience <= 0
                ):
                    raise R("nn.train: patience должен быть целым числом > 0")

                self.min_delta = options["min_delta"] if "min_delta" in options else 0.0
                if not isinstance(self.min_delta, (int, float)) \
                        or isinstance(self.min_delta, bool) \
                        or not _pymath.isfinite(self.min_delta) \
                        or self.min_delta < 0:
                    raise R("nn.train: min_delta должен быть конечным числом >= 0")

                self.lr_patience = (
                    options["lr_patience"] if "lr_patience" in options else None
                )
                if self.lr_patience is not None and (
                    not isinstance(self.lr_patience, int)
                    or isinstance(self.lr_patience, bool)
                    or self.lr_patience <= 0
                ):
                    raise R("nn.train: lr_patience должен быть целым числом > 0")

                self.lr_factor = (
                    options["lr_factor"] if "lr_factor" in options else 0.5
                )
                if not isinstance(self.lr_factor, (int, float)) \
                        or isinstance(self.lr_factor, bool) \
                        or not _pymath.isfinite(self.lr_factor) \
                        or not 0 < self.lr_factor < 1:
                    raise R("nn.train: lr_factor должен находиться между 0 и 1")

                self.min_lr = options["min_lr"] if "min_lr" in options else 0.0
                if not isinstance(self.min_lr, (int, float)) \
                        or isinstance(self.min_lr, bool) \
                        or not _pymath.isfinite(self.min_lr) \
                        or self.min_lr < 0:
                    raise R("nn.train: min_lr должен быть конечным числом >= 0")
                if self.lr_patience is not None and (
                    learning_rate <= 0 or self.min_lr > learning_rate
                ):
                    raise R(
                        "nn.train: scheduler требует lr > 0 и min_lr <= начального lr"
                    )

                self.checkpoint = (
                    options["checkpoint"] if "checkpoint" in options else None
                )
                if self.checkpoint is not None and (
                    not isinstance(self.checkpoint, str) or not self.checkpoint
                ):
                    raise R("nn.train: checkpoint должен быть непустым путём")
                self.restore_best = (
                    options["restore_best"] if "restore_best" in options else True
                )
                if not isinstance(self.restore_best, bool):
                    raise R("nn.train: restore_best должен быть bool")

                self.model = model
                self.loss_name = loss_name
                self.learning_rate = float(learning_rate)
                self.max_epochs = epochs
                if evaluation_fn is not None:
                    self.evaluation_fn = evaluation_fn
                elif self.is_sequential:
                    self.evaluation_fn = lambda: evaluate_layers([
                        self.model,
                        self.validation_X,
                        self.validation_Y,
                        self.loss_name,
                        self.input_shape,
                    ])
                else:
                    self.evaluation_fn = lambda: evaluate([
                        self.model,
                        self.validation_X,
                        self.validation_Y,
                        self.loss_name,
                    ])
                if self.is_sequential:
                    probe_x = _autograd_batch(
                        self.validation_X, [0], "train_layers validation"
                    )
                    probe_y = _autograd_batch(
                        self.validation_Y, [0], "train_layers validation"
                    )
                    logits = forward_layers([
                        self.model,
                        _prepare_graph_input(
                            probe_x,
                            self.input_shape,
                            isinstance(self.validation_X, MNISTView),
                        ),
                        False,
                    ])
                    probe_loss = _autograd_loss(
                        logits, _autograd_batch_tensor(self.validation_Y, probe_y),
                        self.loss_name,
                    )
                    if not _pymath.isfinite(probe_loss.item()):
                        raise R(
                            "nn.train_layers validation: loss должен быть конечным"
                        )
                self.best_loss = float("inf")
                self.best_epoch = 0
                self.best_model = None
                self.bad_epochs = 0
                self.bad_lr_epochs = 0
                self.validation_losses = []
                self.validation_accuracies = []
                self.learning_rates = []
                self.stopped_early = False

            def _write_checkpoint(self):
                full_path = _resolve_path(self.checkpoint)
                parent = os.path.dirname(full_path) or "."
                temporary_path = None
                try:
                    file_descriptor, temporary_path = tempfile.mkstemp(
                        prefix=".uray-checkpoint-",
                        suffix=".tmp",
                        dir=parent,
                    )
                    if self.is_sequential:
                        os.close(file_descriptor)
                        save_layers([self.model, temporary_path])
                    else:
                        with os.fdopen(
                            file_descriptor, "w", encoding="utf-8"
                        ) as checkpoint_file:
                            json.dump(
                                _model_to_plain(self.model),
                                checkpoint_file,
                                ensure_ascii=False,
                                indent=2,
                            )
                            checkpoint_file.flush()
                    os.replace(temporary_path, full_path)
                except (OSError, TypeError, ValueError, R) as error:
                    if temporary_path and os.path.exists(temporary_path):
                        try:
                            os.unlink(temporary_path)
                        except OSError:
                            pass
                    if isinstance(error, R):
                        raise
                    raise R(f"nn.train: checkpoint не удалось записать: {error}")

            def on_epoch(self, epoch):
                metrics = self.evaluation_fn()
                validation_loss, validation_accuracy = metrics
                if not _pymath.isfinite(validation_loss):
                    raise R("nn.train: validation loss стал NaN или бесконечностью")
                self.validation_losses.append(validation_loss)
                self.validation_accuracies.append(validation_accuracy)
                self.learning_rates.append(self.learning_rate)

                improved = validation_loss < self.best_loss - self.min_delta
                if improved:
                    self.best_loss = validation_loss
                    self.best_epoch = epoch
                    if self.restore_best:
                        if self.is_sequential:
                            self.best_model = _snapshot_layer_training_state(
                                self.model
                            )
                        else:
                            self.best_model = _plain_to_model(
                                _model_to_plain(self.model)
                            )
                    self.bad_epochs = 0
                    self.bad_lr_epochs = 0
                    if self.checkpoint:
                        self._write_checkpoint()
                else:
                    self.bad_epochs += 1
                    self.bad_lr_epochs += 1
                    if self.lr_patience is not None \
                            and self.bad_lr_epochs >= self.lr_patience:
                        self.learning_rate = max(
                            self.min_lr,
                            self.learning_rate * self.lr_factor,
                        )
                        self.bad_lr_epochs = 0

                self.stopped_early = (
                    self.patience is not None
                    and self.bad_epochs >= self.patience
                    and epoch < self.max_epochs
                )
                return self.learning_rate, self.stopped_early

            def finish(self, training_losses):
                if self.restore_best and self.best_model is not None:
                    if self.is_sequential:
                        _restore_layer_training_state(
                            self.model, self.best_model
                        )
                    else:
                        self.model["layers"] = self.best_model["layers"]
                        self.model["act"] = self.best_model["act"]
                        self.model["out_act"] = self.best_model["out_act"]

                result = DictValue()
                result["train_loss"] = training_losses
                result["validation_loss"] = self.validation_losses
                result["validation_accuracy"] = self.validation_accuracies
                result["learning_rates"] = self.learning_rates
                result["epochs_run"] = len(training_losses)
                result["best_epoch"] = self.best_epoch
                result["best_validation_loss"] = self.best_loss
                result["stopped_early"] = self.stopped_early
                return result

        def train(args):
            loader = (
                args[1] if len(args) > 1 and isinstance(args[1], DataLoader)
                else None
            )
            if loader is not None:
                if len(args) < 4 or len(args) > 8:
                    raise R(
                        "nn.train с DataLoader ожидает model, loader, epochs, lr "
                        "и необязательные loss, optimizer, show_progress, options"
                    )
                model, loader, epochs, lr = args[:4]
                X, Y = loader.X, loader.Y
                batch_size = loader.batch_size
                loss_name = args[4] if len(args) > 4 else "bce"
                opt_name = args[5] if len(args) > 5 else "adam"
                show_progress = args[6] if len(args) > 6 else False
                shuffle, seed, drop_last = (
                    loader.shuffle, loader.seed, loader.drop_last
                )
                training_options = args[7] if len(args) > 7 else None
            else:
                if len(args) < 5 or len(args) > 10:
                    raise R("nn.train ожидает model, X, Y, epochs, lr (опционально batch_size, loss, optimizer, show_progress, options)")
                model, X, Y, epochs, lr = (
                    args[0], args[1], args[2], args[3], args[4]
                )
                batch_size = args[5] if len(args) > 5 else 32
                loss_name = args[6] if len(args) > 6 else "bce"
                opt_name = args[7] if len(args) > 7 else "adam"
                show_progress = args[8] if len(args) > 8 else False
                shuffle, seed, drop_last = True, None, False
                training_options = args[9] if len(args) > 9 else None
            if not isinstance(X, (list, MNISTView, TransformedView)) \
                    or not isinstance(Y, (list, MNISTView, TransformedView)):
                raise R("nn.train ожидает списки X/Y, набор MNIST или DataLoader")
            count = _validate_dataset_pair(X, Y, "nn.train")
            if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs <= 0: raise R("nn.train: epochs > 0")
            if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0: raise R("nn.train: batch_size > 0")
            if not isinstance(show_progress, bool):
                raise R("nn.train: show_progress должен быть bool")
            if not isinstance(model, DictValue) or "layers" not in model:
                raise R("nn.train ожидает модель")
            if loss_name not in ("bce", "mse", "cce"):
                raise R(f"nn.train: неизвестная функция потерь {loss_name!r}")
            if loss_name == "bce" and model["out_act"] != "sigmoid":
                raise R("nn.train: bce требует out_act=\"sigmoid\"")
            if loss_name == "cce" and model["out_act"] != "softmax":
                raise R("nn.train: cce требует out_act=\"softmax\"")
            ensure_number("train", lr)
            _validate_mnist_model(model, X, Y, "nn.train")
            if opt_name not in ("sgd", "momentum", "adam"):
                raise R(f"nn.train: неизвестный оптимизатор {opt_name!r}")
            if not isinstance(shuffle, bool) or not isinstance(drop_last, bool):
                raise R("nn.train: shuffle и drop_last должны быть bool")
            if drop_last and count < batch_size:
                raise R("nn.train: drop_last удаляет все примеры")
            train_count = count
            monitor = None
            if training_options is not None:
                if not isinstance(training_options, DictValue):
                    raise R("nn.train: options должны быть словарём")
                if len(training_options):
                    monitor = _TrainingMonitor(
                        training_options, model, X, Y, loss_name, lr, epochs
                    )
            numpy = get_numpy()
            if (
                isinstance(X, TransformedView)
                and X.uses_mnist_storage
                and numpy is None
                and count >= 10000
            ):
                raise R(
                    "nn.train: преобразованный MNIST требует "
                    "--backend=numpy для крупного набора"
                )
            native = (
                get_native()
                if not isinstance(X, TransformedView)
                and not isinstance(Y, TransformedView)
                else None
            )
            if (
                numpy is None and native is None
                and isinstance(X, MNISTView) and count >= 10000
            ):
                raise R(
                    "nn.train: полный MNIST требует --backend=native "
                    "или --backend=numpy"
                )
            if numpy is not None:
                return _numpy_train(
                    model, X, Y, epochs, lr, batch_size, loss_name,
                    opt_name, show_progress, numpy, train_count,
                    shuffle=shuffle, seed=seed, drop_last=drop_last,
                    monitor=monitor
                )
            if native is not None:
                trainer = native.create_mlp_trainer(
                    model, X, Y, train_count, opt_name
                )
                history = []
                indices = list(range(train_count))
                rng = _pyrandom if seed is None else _pyrandom.Random(seed)
                for epoch in range(epochs):
                    if shuffle:
                        rng.shuffle(indices)
                    epoch_indices = indices
                    if drop_last:
                        epoch_indices = indices[
                            :len(indices) - len(indices) % batch_size
                        ]
                    mean_loss = trainer.train_epoch(
                        epoch_indices, batch_size, lr, loss_name
                    )
                    history.append(mean_loss)
                    if show_progress:
                        width = 20
                        current = epoch + 1
                        filled = int(width * current / epochs)
                        bar = "█" * filled + "░" * (width - filled)
                        pct = int(100 * current / epochs)
                        print(
                            f"\r[{bar}] {pct}% loss: {mean_loss:.6g}",
                            end="",
                            flush=True,
                        )
                        if current == epochs:
                            print()
                    if monitor is not None:
                        lr, should_stop = monitor.on_epoch(epoch + 1)
                        if should_stop:
                            break
                trainer.sync_model()
                if monitor is not None:
                    if show_progress and monitor.stopped_early:
                        print()
                    return monitor.finish(history)
                return history
            state = None
            if opt_name == "adam": state = adam_init([model])
            elif opt_name == "momentum": state = momentum_init([model])
            history = []
            n = train_count
            indices = list(range(n))
            rng = _pyrandom if seed is None else _pyrandom.Random(seed)
            for epoch in range(epochs):
                if shuffle:
                    rng.shuffle(indices)
                epoch_indices = indices
                if drop_last:
                    epoch_indices = indices[:len(indices) - len(indices) % batch_size]
                processed_count = len(epoch_indices)
                epoch_loss = 0.0
                for i in range(0, processed_count, batch_size):
                    batch_indices = epoch_indices[i:i+batch_size]
                    count = len(batch_indices)
                    accum_grads = None
                    batch_loss = 0.0
                    for idx in batch_indices:
                        x = _dataset_sample(X, idx, "nn.train")
                        y = _dataset_sample(Y, idx, "nn.train")
                        cache = forward_mlp([model, x])
                        yhat = cache[-1]
                        batch_loss += _compute_loss(loss_name, yhat, y)
                        grad_out = _compute_grad(loss_name, yhat, y)
                        # BCE+sigmoid and CCE+softmax have a fused dL/dz.
                        # Other loss/activation pairs need the activation's Jacobian.
                        skip_last_act = (
                            (loss_name == "bce" and model["out_act"] == "sigmoid")
                            or (loss_name == "cce" and model["out_act"] == "softmax")
                        )
                        grads = backward_mlp([model, cache, grad_out, skip_last_act])
                        if accum_grads is None:
                            accum_grads = grads
                        else:
                            for k in range(len(grads)):
                                for a in range(len(grads[k][0])):
                                    for b in range(len(grads[k][0][a])):
                                        accum_grads[k][0][a][b] += grads[k][0][a][b]
                                for b in range(len(grads[k][1])):
                                    accum_grads[k][1][b] += grads[k][1][b]
                    for k in range(len(accum_grads)):
                        for a in range(len(accum_grads[k][0])):
                            for b in range(len(accum_grads[k][0][a])):
                                accum_grads[k][0][a][b] /= count
                        for b in range(len(accum_grads[k][1])):
                            accum_grads[k][1][b] /= count
                    if opt_name == "adam": adam_step([model, accum_grads, state, lr])
                    elif opt_name == "momentum": momentum_step([model, accum_grads, state, lr, 0.9])
                    else: sgd_step([model, accum_grads, lr])
                    epoch_loss += batch_loss
                mean_loss = epoch_loss / processed_count
                history.append(mean_loss)
                if show_progress:
                    width = 20
                    current = epoch + 1
                    filled = int(width * current / epochs)
                    bar = "█" * filled + "░" * (width - filled)
                    pct = int(100 * current / epochs)
                    print(
                        f"\r[{bar}] {pct}% loss: {mean_loss:.6g}",
                        end="",
                        flush=True,
                    )
                    if current == epochs:
                        print()
                if monitor is not None:
                    lr, should_stop = monitor.on_epoch(epoch + 1)
                    if should_stop:
                        break
            if monitor is not None:
                if show_progress and monitor.stopped_early:
                    print()
                return monitor.finish(history)
            return history

        return Module("nn", {
            "shape": Builtin("shape", shape),
            "tensor": Builtin("tensor", grad_tensor),
            "parameter": Builtin("parameter", parameter),
            "add": Builtin("add", grad_add),
            "sub": Builtin("sub", grad_sub),
            "multiply": Builtin("multiply", grad_mul),
            "divide": Builtin("divide", grad_div),
            "matmul": Builtin("matmul", grad_matmul),
            "reshape": Builtin("reshape", grad_reshape),
            "reduce_sum": Builtin("reduce_sum", grad_sum),
            "mean": Builtin("mean", grad_mean),
            "cross_entropy": Builtin("cross_entropy", grad_cross_entropy),
            "binary_cross_entropy": Builtin("binary_cross_entropy", grad_binary_cross_entropy),
            "backward": Builtin("backward", grad_backward),
            "grad": Builtin("grad", grad_value),
            "item": Builtin("item", grad_item),
            "parameters": Builtin("parameters", grad_parameters),
            "zero_grad": Builtin("zero_grad", grad_zero),
            "sgd_update": Builtin("sgd_update", grad_sgd),
            "conv2d": Builtin("conv2d", grad_conv2d),
            "max_pool2d": Builtin("max_pool2d", grad_max_pool2d),
            "linear_layer": Builtin("linear_layer", linear_layer),
            "conv2d_layer": Builtin("conv2d_layer", conv2d_layer),
            "batch_norm_layer": Builtin("batch_norm_layer", batch_norm_layer),
            "dropout_layer": Builtin("dropout_layer", dropout_layer),
            "residual_layer": Builtin("residual_layer", residual_layer),
            "layer_norm_layer": Builtin("layer_norm_layer", layer_norm_layer),
            "self_attention_layer": Builtin(
                "self_attention_layer", self_attention_layer
            ),
            "transformer_block": Builtin(
                "transformer_block", transformer_block_layer
            ),
            "activation_layer": Builtin("activation_layer", activation_layer),
            "max_pool2d_layer": Builtin("max_pool2d_layer", pool2d_layer),
            "flatten_layer": Builtin("flatten_layer", flatten_layer),
            "sequential": Builtin("sequential", sequential),
            "forward_layers": Builtin("forward_layers", forward_layers),
            "train_layers": Builtin("train_layers", train_layers),
            "evaluate_layers": Builtin("evaluate_layers", evaluate_layers),
            "predict_layers": Builtin("predict_layers", predict_layers),
            "save_layers": Builtin("save_layers", save_layers),
            "load_layers": Builtin("load_layers", load_layers),
            "relu": Builtin("relu", relu),
            "leaky_relu": Builtin("leaky_relu", leaky_relu),
            "sigmoid": Builtin("sigmoid", sigmoid),
            "tanh": Builtin("tanh", tanh),
            "relu_vec": Builtin("relu_vec", relu_vec),
            "leaky_relu_vec": Builtin("leaky_relu_vec", leaky_relu_vec),
            "sigmoid_vec": Builtin("sigmoid_vec", sigmoid_vec),
            "softmax": Builtin("softmax", softmax),
            "mse": Builtin("mse", mse),
            "bce": Builtin("bce", bce),
            "categorical_cross_entropy": Builtin("categorical_cross_entropy", categorical_cross_entropy),
            "dense": Builtin("dense", dense),
            "forward": Builtin("forward", forward),
            "forward_dense": Builtin("forward_dense", forward_dense),
            "backward_dense": Builtin("backward_dense", backward_dense),
            "sigmoid_grad": Builtin("sigmoid_grad", sigmoid_grad),
            "relu_grad": Builtin("relu_grad", relu_grad),
            "mse_grad": Builtin("mse_grad", mse_grad),
            "bce_grad": Builtin("bce_grad", bce_grad),
            "cce_grad": Builtin("cce_grad", cce_grad),
            "rand_seed": Builtin("rand_seed", rand_seed),
            "accuracy": Builtin("accuracy", accuracy),
            "mlp": Builtin("mlp", mlp),
            "forward_mlp": Builtin("forward_mlp", forward_mlp),
            "backward_mlp": Builtin("backward_mlp", backward_mlp),
            "sgd_step": Builtin("sgd_step", sgd_step),
            "adam_init": Builtin("adam_init", adam_init),
            "adam_step": Builtin("adam_step", adam_step),
            "momentum_init": Builtin("momentum_init", momentum_init),
            "momentum_step": Builtin("momentum_step", momentum_step),
            "summary": Builtin("summary", summary),
            "save": Builtin("save", save),
            "load": Builtin("load", load),
            "load_mnist": Builtin("load_mnist", load_mnist),
            "download_mnist": Builtin("download_mnist", download_mnist),
            "load_csv": Builtin("load_csv", load_csv),
            "split": Builtin("split", split_dataset),
            "dataloader": Builtin("dataloader", dataloader),
            "export_pytorch": Builtin("export_pytorch", export_pytorch),
            "predict": Builtin("predict", predict),
            "sample": Builtin("sample", sample),
            "evaluate": Builtin("evaluate", evaluate),
            "train": Builtin("train", train),
        })
