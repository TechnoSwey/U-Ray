# modules.py

import json
import os
import math as _pymath
import random as _pyrandom
import tempfile
import copy
from collections import Counter

import values
from errors import RuntimeErrorUray as R
from values import DictValue, Builtin, Module, Function
from data_loader import (
    DataLoader,
    StreamingCausalLMDataset,
    TransformedView,
)
from tensor import (
    NativeTensorBuffer,
    Tensor,
    get_backend,
    get_numpy,
    get_native,
)
from autograd import (
    GradTensor,
    as_grad_tensor,
    _flatten as _autograd_flatten,
    _from_flat as _autograd_unflatten,
    _matrix_inverse_logdet,
    mixed_precision_context,
)
from mnist import MNISTView, load_mnist_directory
from datasets import download_mnist_directory, load_csv_dataset


def _adam_moments_match_dtype(optimizer_state, expected_dtype):
    """Check initialized Adam moments; a fresh state has no moments yet."""
    return all(
        getattr(parameter_state[moment_name], "dtype", None)
        == expected_dtype
        for parameter_state in optimizer_state["states"]
        for moment_name in ("first", "second")
        if moment_name in parameter_state
    )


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

        def _cupy_gpu_module():
            if get_backend() != "gpu":
                return None
            array_module = get_numpy()
            raw_module = getattr(array_module, "_module", array_module)
            if getattr(raw_module, "__name__", None) == "cupy":
                return array_module
            return None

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

        def memory_read(args):
            if len(args) not in (2, 3):
                raise R("nn.memory_read ожидает memory, query и temperature?")
            memory = _grad_operand("memory_read", args[0])
            query = _grad_operand("memory_read", args[1])
            temperature = args[2] if len(args) == 3 else 1.0
            return GradTensor.memory_read(memory, query, temperature)

        def lif_step(args):
            if len(args) < 2 or len(args) > 5:
                raise R(
                    "nn.lif_step ожидает membrane, current, decay?, "
                    "threshold?, surrogate_slope?"
                )
            membrane = _grad_operand("lif_step", args[0])
            current = _grad_operand("lif_step", args[1])
            decay = args[2] if len(args) >= 3 else 0.9
            threshold = args[3] if len(args) >= 4 else 1.0
            surrogate_slope = args[4] if len(args) >= 5 else 1.0
            return GradTensor.lif_step(
                membrane, current, decay, threshold, surrogate_slope
            )

        def stdp_step(args):
            if len(args) < 5 or len(args) > 12:
                raise R(
                    "nn.stdp_step ожидает weights, traces, spikes и до 7 параметров"
                )
            tensors = [
                _grad_operand("stdp_step", value)
                for value in args[:5]
            ]
            defaults = [0.01, 0.01, 0.012, 0.9, 0.0, 1.0, 1.0]
            parameters = [
                args[index + 5] if len(args) > index + 5 else defaults[index]
                for index in range(7)
            ]
            return GradTensor.stdp_step(*tensors, *parameters)

        def memory_write(args):
            if len(args) < 3 or len(args) > 5:
                raise R(
                    "nn.memory_write ожидает memory, key, value, rate?, temperature?"
                )
            memory = _grad_operand("memory_write", args[0])
            key = _grad_operand("memory_write", args[1])
            value = _grad_operand("memory_write", args[2])
            rate = args[3] if len(args) >= 4 else 0.1
            temperature = args[4] if len(args) >= 5 else 1.0
            return GradTensor.memory_write(
                memory, key, value, rate, temperature
            )

        def memory_update(args):
            if len(args) != 4:
                raise R(
                    "nn.memory_update ожидает memory, attention, erase, add"
                )
            memory = _grad_operand("memory_update", args[0])
            attention = _grad_operand("memory_update", args[1])
            erase = _grad_operand("memory_update", args[2])
            add = _grad_operand("memory_update", args[3])
            return GradTensor.memory_update(
                memory, attention, erase, add
            )

        def memory_link_update(args):
            if len(args) != 3:
                raise R(
                    "nn.memory_link_update ожидает link, precedence, write_weights"
                )
            link, precedence, write_weights = [
                _grad_operand("memory_link_update", value)
                for value in args
            ]
            return GradTensor.memory_link_update(
                link, precedence, write_weights
            )

        def memory_link_read(args):
            if len(args) not in (2, 3):
                raise R(
                    "nn.memory_link_read ожидает link, read_weights, reverse?"
                )
            link = _grad_operand("memory_link_read", args[0])
            read_weights = _grad_operand("memory_link_read", args[1])
            reverse = args[2] if len(args) == 3 else False
            return GradTensor.memory_link_read(
                link, read_weights, reverse
            )

        def memory_read_weights(args):
            if len(args) != 4:
                raise R(
                    "nn.memory_read_weights ожидает content, forward, "
                    "backward, mode weights"
                )
            tensors = [
                _grad_operand("memory_read_weights", value)
                for value in args
            ]
            return GradTensor.memory_read_weights(*tensors)

        def ssm_scan(args):
            if len(args) not in (4, 5):
                raise R(
                    "nn.ssm_scan ожидает inputs, input_kernel, decay, "
                    "output_kernel, initial_state?"
                )
            inputs, input_kernel, decay, output_kernel = [
                _grad_operand("ssm_scan", value)
                for value in args[:4]
            ]
            initial_state = (
                _grad_operand("ssm_scan", args[4])
                if len(args) == 5
                else None
            )
            return GradTensor.ssm_scan(
                inputs,
                input_kernel,
                decay,
                output_kernel,
                initial_state,
            )

        def ssm_associative_scan(args):
            if len(args) not in (4, 5):
                raise R(
                    "nn.ssm_associative_scan ожидает inputs, input_kernel, "
                    "decay, output_kernel, initial_state?"
                )
            inputs, input_kernel, decay, output_kernel = [
                _grad_operand("ssm_associative_scan", value)
                for value in args[:4]
            ]
            initial_state = (
                _grad_operand("ssm_associative_scan", args[4])
                if len(args) == 5
                else None
            )
            return GradTensor.ssm_associative_scan(
                inputs,
                input_kernel,
                decay,
                output_kernel,
                initial_state,
            )

        def selective_ssm_scan(args):
            if len(args) not in (4, 5):
                raise R(
                    "nn.selective_ssm_scan ожидает inputs, input_kernel, "
                    "decay_kernel, output_kernel, initial_state?"
                )
            inputs, input_kernel, decay_kernel, output_kernel = [
                _grad_operand("selective_ssm_scan", value)
                for value in args[:4]
            ]
            initial_state = (
                _grad_operand("selective_ssm_scan", args[4])
                if len(args) == 5
                else None
            )
            return GradTensor.selective_ssm_scan(
                inputs,
                input_kernel,
                decay_kernel,
                output_kernel,
                initial_state,
            )

        def ssm_linear_scan(args):
            if len(args) not in (4, 5):
                raise R(
                    "nn.ssm_linear_scan ожидает inputs, input_kernel, "
                    "transition, output_kernel, initial_state?"
                )
            inputs, input_kernel, transition, output_kernel = [
                _grad_operand("ssm_linear_scan", value)
                for value in args[:4]
            ]
            initial_state = (
                _grad_operand("ssm_linear_scan", args[4])
                if len(args) == 5
                else None
            )
            return GradTensor.ssm_linear_scan(
                inputs,
                input_kernel,
                transition,
                output_kernel,
                initial_state,
            )

        def neural_ode_rk4(args):
            if len(args) != 5:
                raise R(
                    "nn.neural_ode_rk4 ожидает initial_state, "
                    "field_kernel, field_bias, dt, steps"
                )
            state, kernel, bias = [
                _grad_operand("neural_ode_rk4", value)
                for value in args[:3]
            ]
            dt = som_number(args[3], "nn.neural_ode_rk4: dt")
            steps = args[4]
            if not isinstance(steps, int) or isinstance(steps, bool):
                raise R("nn.neural_ode_rk4: steps должен быть целым числом")
            try:
                return GradTensor.neural_ode_rk4(
                    state, kernel, bias, dt, steps
                )
            except RuntimeErrorUray as error:
                raise R(str(error))

        def rotary_embedding(args):
            if len(args) not in (1, 2):
                raise R(
                    "nn.rotary_embedding ожидает value и optional base"
                )
            value = _grad_operand("rotary_embedding", args[0])
            base = (
                som_number(args[1], "nn.rotary_embedding: base")
                if len(args) == 2
                else 10000.0
            )
            try:
                return GradTensor.rotary_embedding(value, base)
            except RuntimeErrorUray as error:
                raise R(str(error))

        def memory_usage_update(args):
            if len(args) not in (3, 4):
                raise R(
                    "nn.memory_usage_update ожидает usage, read_weights, "
                    "write_weights, free_gate?"
                )
            usage = _grad_operand("memory_usage_update", args[0])
            read_weights = _grad_operand("memory_usage_update", args[1])
            write_weights = _grad_operand("memory_usage_update", args[2])
            free_gate = (
                _grad_operand("memory_usage_update", args[3])
                if len(args) == 4
                else 0.0
            )
            return GradTensor.memory_usage_update(
                usage, read_weights, write_weights, free_gate
            )

        def memory_allocation(args):
            if len(args) != 1:
                raise R("nn.memory_allocation ожидает usage")
            usage = _grad_operand("memory_allocation", args[0])
            return GradTensor.memory_allocation(usage)

        def memory_write_weights(args):
            if len(args) != 3:
                raise R(
                    "nn.memory_write_weights ожидает content, allocation, gate"
                )
            content = _grad_operand("memory_write_weights", args[0])
            allocation = _grad_operand("memory_write_weights", args[1])
            gate = _grad_operand("memory_write_weights", args[2])
            return GradTensor.memory_write_weights(
                content, allocation, gate
            )

        def grad_reshape(args):
            if len(args) != 2: raise R("nn.reshape ожидает tensor и shape")
            if not isinstance(args[1], list):
                raise R("nn.reshape: shape должен быть списком")
            return _grad_operand("reshape", args[0]).reshape(args[1])

        def grad_permute(args):
            if len(args) != 2:
                raise R("nn.permute ожидает tensor и axes")
            if not isinstance(args[1], list):
                raise R("nn.permute: axes должен быть списком")
            return _grad_operand("permute", args[0]).permute(args[1])

        def grad_index_select(args):
            if len(args) not in (2, 3):
                raise R("nn.index_select ожидает tensor, indices и необязательную axis")
            axis = args[2] if len(args) == 3 else 0
            return _grad_operand("index_select", args[0]).index_select(
                args[1], axis=axis
            )

        def grad_index_add(args):
            if len(args) not in (3, 4):
                raise R(
                    "nn.index_add ожидает tensor, indices, updates "
                    "и необязательную axis"
                )
            axis = args[3] if len(args) == 4 else 0
            return _grad_operand("index_add", args[0]).index_add(
                args[1], args[2], axis=axis
            )

        def grad_sum(args):
            if len(args) != 1: raise R("nn.reduce_sum ожидает 1 аргумент")
            return _grad_operand("reduce_sum", args[0]).sum_all()

        def grad_mean(args):
            if len(args) != 1: raise R("nn.mean ожидает 1 аргумент")
            return _grad_operand("mean", args[0]).mean()

        def grad_reparameterize(args):
            if len(args) not in (2, 3):
                raise R(
                    "nn.reparameterize ожидает mean, log_variance "
                    "и необязательный epsilon"
                )
            mean = _grad_operand("reparameterize", args[0])
            log_variance = _grad_operand("reparameterize", args[1])
            if len(args) == 3:
                epsilon = _grad_operand("reparameterize", args[2])
            else:
                shape = mean.shape()

                def random_normal(shape):
                    if not shape:
                        return _pyrandom.gauss(0.0, 1.0)
                    return [
                        random_normal(shape[1:])
                        for _ in range(shape[0])
                    ]

                epsilon = random_normal(shape)
            return mean.reparameterize(log_variance, epsilon)

        def grad_kl_divergence_standard_normal(args):
            if len(args) != 2:
                raise R(
                    "nn.kl_divergence_standard_normal ожидает mean и log_variance"
                )
            mean = _grad_operand("kl_divergence_standard_normal", args[0])
            log_variance = _grad_operand(
                "kl_divergence_standard_normal", args[1]
            )
            return mean.kl_divergence_standard_normal(log_variance)

        def diffusion_schedule(args):
            if len(args) not in (1, 2, 3):
                raise R(
                    "nn.diffusion_schedule ожидает timesteps, beta_start?, "
                    "beta_end?"
                )
            timesteps = args[0]
            beta_start = args[1] if len(args) >= 2 else 0.0001
            beta_end = args[2] if len(args) >= 3 else 0.02
            _positive_int("diffusion_schedule timesteps", timesteps)
            for name, beta in (
                ("beta_start", beta_start), ("beta_end", beta_end)
            ):
                if (
                    not isinstance(beta, (int, float))
                    or isinstance(beta, bool)
                    or not _pymath.isfinite(beta)
                    or beta <= 0.0
                    or beta >= 1.0
                ):
                    raise R(
                        f"nn.diffusion_schedule: {name} должен быть числом в (0, 1)"
                    )
            if beta_start > beta_end:
                raise R(
                    "nn.diffusion_schedule: beta_start не может быть больше beta_end"
                )
            if timesteps == 1:
                betas = [float(beta_start)]
            else:
                betas = [
                    float(beta_start)
                    + (float(beta_end) - float(beta_start))
                    * index / (timesteps - 1)
                    for index in range(timesteps)
                ]
            alpha_bars = []
            cumulative = 1.0
            for beta in betas:
                cumulative *= 1.0 - beta
                alpha_bars.append(cumulative)
            schedule = DictValue()
            schedule["kind"] = "diffusion_schedule"
            schedule["timesteps"] = timesteps
            schedule["beta_start"] = float(beta_start)
            schedule["beta_end"] = float(beta_end)
            schedule["betas"] = betas
            schedule["alpha_bars"] = alpha_bars
            return schedule

        def diffusion_cosine_schedule(args):
            if len(args) not in (1, 2):
                raise R(
                    "nn.diffusion_cosine_schedule ожидает timesteps и "
                    "необязательный offset"
                )
            timesteps = args[0]
            offset = args[1] if len(args) == 2 else 0.008
            _positive_int("diffusion_cosine_schedule timesteps", timesteps)
            if (
                not isinstance(offset, (int, float))
                or isinstance(offset, bool)
                or not _pymath.isfinite(offset)
                or offset < 0.0
                or offset >= 1.0
            ):
                raise R(
                    "nn.diffusion_cosine_schedule: offset должен быть "
                    "конечным числом в [0, 1)"
                )

            def cosine_alpha_bar(progress):
                angle = (
                    (progress + float(offset))
                    / (1.0 + float(offset))
                    * _pymath.pi / 2.0
                )
                return _pymath.cos(angle) ** 2

            initial = cosine_alpha_bar(0.0)
            betas = []
            alpha_bars = []
            cumulative = 1.0
            previous = initial
            for index in range(1, timesteps + 1):
                current = cosine_alpha_bar(index / timesteps)
                beta = 1.0 - current / previous
                beta = min(0.999, max(1e-12, beta))
                betas.append(beta)
                cumulative *= 1.0 - beta
                alpha_bars.append(cumulative)
                previous = current

            schedule = DictValue()
            schedule["kind"] = "diffusion_schedule"
            schedule["schedule_type"] = "cosine"
            schedule["timesteps"] = timesteps
            schedule["offset"] = float(offset)
            schedule["betas"] = betas
            schedule["alpha_bars"] = alpha_bars
            return schedule

        def diffusion_q_sample(args):
            if len(args) != 4:
                raise R(
                    "nn.diffusion_q_sample ожидает schedule, clean, timesteps, noise"
                )
            schedule, clean_source, timesteps, noise_source = args
            if (
                not isinstance(schedule, DictValue)
                or "kind" not in schedule
                or schedule["kind"] != "diffusion_schedule"
                or "alpha_bars" not in schedule
            ):
                raise R("nn.diffusion_q_sample: требуется diffusion_schedule")
            clean = _grad_operand("diffusion_q_sample", clean_source)
            noise = _grad_operand("diffusion_q_sample", noise_source)
            return clean.diffusion_q_sample(
                noise, schedule["alpha_bars"], timesteps
            )

        def diffusion_p_sample(args):
            if len(args) not in (4, 5):
                raise R(
                    "nn.diffusion_p_sample ожидает schedule, noisy, timesteps, "
                    "predicted_noise и необязательный noise"
                )
            schedule, noisy_source, timesteps, predicted_source = args[:4]
            if (
                not isinstance(schedule, DictValue)
                or "kind" not in schedule
                or schedule["kind"] != "diffusion_schedule"
                or "betas" not in schedule
                or "alpha_bars" not in schedule
            ):
                raise R("nn.diffusion_p_sample: требуется diffusion_schedule")
            noisy = _grad_operand("diffusion_p_sample", noisy_source)
            predicted_noise = _grad_operand(
                "diffusion_p_sample", predicted_source
            )
            if len(args) == 5:
                noise = _grad_operand("diffusion_p_sample", args[4])
            else:
                def random_normal(shape):
                    if not shape:
                        return _pyrandom.gauss(0.0, 1.0)
                    return [
                        random_normal(shape[1:])
                        for _ in range(shape[0])
                    ]

                noise = random_normal(noisy.shape())
            return noisy.diffusion_p_sample(
                predicted_noise,
                schedule["betas"],
                schedule["alpha_bars"],
                timesteps,
                noise,
            )

        def rbf_features(args):
            if len(args) not in (2, 3):
                raise R(
                    "nn.rbf_features ожидает x, centers и необязательный gamma"
                )
            x = _grad_operand("rbf_features", args[0])
            centers = _grad_operand("rbf_features", args[1])
            gamma = args[2] if len(args) == 3 else 1.0
            return x.rbf_features(centers, gamma)

        def som_plain_data(value):
            if isinstance(value, GradTensor):
                value = value.data
            if isinstance(value, NativeTensorBuffer):
                return value.to_nested()
            if isinstance(value, Tensor):
                return value.to_list()
            return value

        def som_number(value, name):
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not _pymath.isfinite(value)
            ):
                raise R(f"{name}: ожидалось конечное число")
            return float(value)

        def som_inputs(sample_source, codebook_source, operation):
            sample = som_plain_data(sample_source)
            codebook = som_plain_data(codebook_source)
            if not isinstance(sample, (list, tuple)) or not sample:
                raise R(f"nn.{operation}: sample должен иметь форму [D]")
            if (
                not isinstance(codebook, (list, tuple))
                or not codebook
                or not isinstance(codebook[0], (list, tuple))
                or not codebook[0]
                or not isinstance(codebook[0][0], (list, tuple))
                or not codebook[0][0]
            ):
                raise R(f"nn.{operation}: codebook должен иметь форму [H,W,D]")
            height = len(codebook)
            width = len(codebook[0])
            dimensions = len(codebook[0][0])
            if len(sample) != dimensions:
                raise R(
                    f"nn.{operation}: размер sample не совпадает с codebook"
                )
            clean_sample = [som_number(value, f"nn.{operation}: sample") for value in sample]
            clean_codebook = []
            for row in codebook:
                if not isinstance(row, (list, tuple)) or len(row) != width:
                    raise R(f"nn.{operation}: codebook должен быть прямоугольным")
                clean_row = []
                for neuron in row:
                    if (
                        not isinstance(neuron, (list, tuple))
                        or len(neuron) != dimensions
                    ):
                        raise R(f"nn.{operation}: некорректная форма codebook")
                    clean_row.append([
                        som_number(value, f"nn.{operation}: codebook")
                        for value in neuron
                    ])
                clean_codebook.append(clean_row)
            return clean_sample, clean_codebook, height, width, dimensions

        def som_bmu(args):
            if len(args) != 2:
                raise R("nn.som_bmu ожидает sample и codebook")
            sample, codebook, height, width, dimensions = som_inputs(
                args[0], args[1], "som_bmu"
            )
            best_row, best_column = 0, 0
            best_distance = float("inf")
            for row in range(height):
                for column in range(width):
                    distance = sum(
                        (sample[dimension] - codebook[row][column][dimension]) ** 2
                        for dimension in range(dimensions)
                    )
                    if distance < best_distance:
                        best_distance = distance
                        best_row, best_column = row, column
            return [best_row, best_column]

        def som_update(args):
            if len(args) != 4:
                raise R(
                    "nn.som_update ожидает codebook, sample, learning_rate и radius"
                )
            codebook_source, sample_source, learning_rate, radius = args
            sample, codebook, height, width, dimensions = som_inputs(
                sample_source, codebook_source, "som_update"
            )
            learning_rate = som_number(
                learning_rate, "nn.som_update: learning_rate"
            )
            radius = som_number(radius, "nn.som_update: radius")
            if learning_rate <= 0.0 or learning_rate > 1.0:
                raise R("nn.som_update: learning_rate должен быть в (0, 1]")
            denominator = 2.0 * radius * radius
            if radius <= 0.0 or not _pymath.isfinite(denominator) or denominator <= 0.0:
                raise R("nn.som_update: radius должен давать конечную дисперсию")
            bmu_row, bmu_column = som_bmu([sample_source, codebook_source])
            updated = []
            for row in range(height):
                updated_row = []
                for column in range(width):
                    grid_distance = (
                        (row - bmu_row) ** 2 + (column - bmu_column) ** 2
                    )
                    influence = _pymath.exp(-grid_distance / denominator)
                    updated_row.append([
                        codebook[row][column][dimension]
                        + learning_rate * influence
                        * (
                            sample[dimension]
                            - codebook[row][column][dimension]
                        )
                        for dimension in range(dimensions)
                    ])
                updated.append(updated_row)
            return updated

        def pnn_predict(args):
            if len(args) != 5:
                raise R(
                    "nn.pnn_predict ожидает sample, prototypes, labels, sigma "
                    "и num_classes"
                )
            sample = som_plain_data(args[0])
            prototypes = som_plain_data(args[1])
            labels = som_plain_data(args[2])
            sigma = som_number(args[3], "nn.pnn_predict: sigma")
            num_classes = args[4]
            if sigma <= 0.0:
                raise R("nn.pnn_predict: sigma должен быть больше нуля")
            _positive_int("pnn_predict num_classes", num_classes)
            denominator = 2.0 * sigma * sigma
            if not _pymath.isfinite(denominator) or denominator <= 0.0:
                raise R("nn.pnn_predict: sigma должен давать конечную дисперсию")
            if (
                not isinstance(sample, (list, tuple))
                or not sample
                or not isinstance(prototypes, (list, tuple))
                or not prototypes
                or not isinstance(labels, (list, tuple))
                or len(labels) != len(prototypes)
            ):
                raise R(
                    "nn.pnn_predict: ожидаются sample [D], prototypes [N,D] "
                    "и labels [N]"
                )
            sample = [
                som_number(value, "nn.pnn_predict: sample")
                for value in sample
            ]
            clean_labels = []
            log_kernels = []
            for prototype_index, (prototype, label) in enumerate(
                zip(prototypes, labels)
            ):
                if not isinstance(prototype, (list, tuple)) or len(prototype) != len(sample):
                    raise R("nn.pnn_predict: размер prototype не совпадает с sample")
                if (
                    not isinstance(label, int)
                    or isinstance(label, bool)
                    or label < 0
                    or label >= num_classes
                ):
                    raise R(
                        f"nn.pnn_predict: label[{prototype_index}] вне диапазона классов"
                    )
                prototype = [
                    som_number(value, "nn.pnn_predict: prototype")
                    for value in prototype
                ]
                distance = sum(
                    (sample[dimension] - prototype[dimension]) ** 2
                    for dimension in range(len(sample))
                )
                if not _pymath.isfinite(distance):
                    raise R("nn.pnn_predict: squared distance переполнена")
                clean_labels.append(label)
                log_kernel = -distance / denominator
                if not _pymath.isfinite(log_kernel):
                    raise R("nn.pnn_predict: kernel log-value переполнено")
                log_kernels.append(log_kernel)

            maximum = max(log_kernels)
            class_scores = [0.0] * num_classes
            for label, log_kernel in zip(clean_labels, log_kernels):
                class_scores[label] += _pymath.exp(log_kernel - maximum)
            score_sum = sum(class_scores)
            return [score / score_sum for score in class_scores]

        def gng_state(nodes_source, edges_source, errors_source, operation):
            nodes = som_plain_data(nodes_source)
            edges = som_plain_data(edges_source)
            errors = som_plain_data(errors_source)
            if not isinstance(nodes, (list, tuple)) or len(nodes) < 2:
                raise R(f"nn.{operation}: nodes должен содержать хотя бы 2 узла")
            if not isinstance(edges, (list, tuple)):
                raise R(f"nn.{operation}: edges должен иметь форму [E,3]")
            if not isinstance(errors, (list, tuple)) or len(errors) != len(nodes):
                raise R(f"nn.{operation}: errors должен иметь форму [N]")
            dimensions = None
            clean_nodes = []
            for node in nodes:
                if not isinstance(node, (list, tuple)) or not node:
                    raise R(f"nn.{operation}: каждый узел должен иметь форму [D]")
                if dimensions is None:
                    dimensions = len(node)
                if len(node) != dimensions:
                    raise R(f"nn.{operation}: все узлы должны иметь одинаковую размерность")
                clean_nodes.append([
                    som_number(value, f"nn.{operation}: node")
                    for value in node
                ])
            clean_edges = []
            seen_edges = set()
            for edge in edges:
                if not isinstance(edge, (list, tuple)) or len(edge) != 3:
                    raise R(f"nn.{operation}: каждое ребро должно быть [i,j,age]")
                left, right, age = edge
                if (
                    not isinstance(left, int) or isinstance(left, bool)
                    or not isinstance(right, int) or isinstance(right, bool)
                    or left < 0 or right < 0
                    or left >= len(nodes) or right >= len(nodes)
                    or left == right
                ):
                    raise R(f"nn.{operation}: индексы ребра вне диапазона")
                if not isinstance(age, int) or isinstance(age, bool) or age < 0:
                    raise R(f"nn.{operation}: возраст ребра должен быть целым >= 0")
                key = (min(left, right), max(left, right))
                if key in seen_edges:
                    raise R(f"nn.{operation}: дублирующееся ребро")
                seen_edges.add(key)
                clean_edges.append([key[0], key[1], age])
            clean_errors = [
                som_number(value, f"nn.{operation}: error")
                for value in errors
            ]
            if any(value < 0.0 for value in clean_errors):
                raise R(f"nn.{operation}: errors не могут быть отрицательными")
            return clean_nodes, clean_edges, clean_errors, dimensions

        def gng_step(args):
            if len(args) != 7:
                raise R(
                    "nn.gng_step ожидает nodes, edges, errors, sample, "
                    "winner_rate, neighbor_rate и max_edge_age"
                )
            nodes, edges, errors, dimensions = gng_state(
                args[0], args[1], args[2], "gng_step"
            )
            sample = som_plain_data(args[3])
            if not isinstance(sample, (list, tuple)) or len(sample) != dimensions:
                raise R("nn.gng_step: sample должен иметь форму [D]")
            sample = [
                som_number(value, "nn.gng_step: sample")
                for value in sample
            ]
            winner_rate = som_number(args[4], "nn.gng_step: winner_rate")
            neighbor_rate = som_number(args[5], "nn.gng_step: neighbor_rate")
            max_edge_age = args[6]
            if not 0.0 < winner_rate <= 1.0:
                raise R("nn.gng_step: winner_rate должен быть в (0, 1]")
            if not 0.0 <= neighbor_rate <= 1.0:
                raise R("nn.gng_step: neighbor_rate должен быть в [0, 1]")
            if (
                not isinstance(max_edge_age, int)
                or isinstance(max_edge_age, bool)
                or max_edge_age < 0
            ):
                raise R("nn.gng_step: max_edge_age должен быть целым >= 0")
            distances = [
                sum((sample[d] - node[d]) ** 2 for d in range(dimensions))
                for node in nodes
            ]
            if any(not _pymath.isfinite(value) for value in distances):
                raise R("nn.gng_step: squared distance переполнена")
            order = sorted(range(len(nodes)), key=lambda index: (distances[index], index))
            winner, runner_up = order[0], order[1]
            updated_edges = []
            neighbors = set()
            for left, right, age in edges:
                if left == winner or right == winner:
                    age += 1
                if age <= max_edge_age:
                    updated_edges.append([left, right, age])
                    if left == winner:
                        neighbors.add(right)
                    elif right == winner:
                        neighbors.add(left)
            updated_nodes = [node[:] for node in nodes]
            for dimension in range(dimensions):
                updated_nodes[winner][dimension] += winner_rate * (
                    sample[dimension] - nodes[winner][dimension]
                )
                for neighbor in neighbors:
                    updated_nodes[neighbor][dimension] += neighbor_rate * (
                        sample[dimension] - nodes[neighbor][dimension]
                    )
            updated_errors = errors[:]
            updated_errors[winner] += distances[winner]
            if not _pymath.isfinite(updated_errors[winner]):
                raise R("nn.gng_step: накопленная ошибка переполнена")
            pair = (min(winner, runner_up), max(winner, runner_up))
            pair_index = next(
                (
                    index for index, edge in enumerate(updated_edges)
                    if (edge[0], edge[1]) == pair
                ),
                None,
            )
            if pair_index is None:
                updated_edges.append([pair[0], pair[1], 0])
            else:
                updated_edges[pair_index][2] = 0
            updated_edges.sort(key=lambda edge: (edge[0], edge[1]))
            return [updated_nodes, updated_edges, updated_errors, [winner, runner_up]]

        def gng_insert(args):
            if len(args) != 4:
                raise R("nn.gng_insert ожидает nodes, edges, errors и alpha")
            nodes, edges, errors, dimensions = gng_state(
                args[0], args[1], args[2], "gng_insert"
            )
            alpha = som_number(args[3], "nn.gng_insert: alpha")
            if not 0.0 <= alpha <= 1.0:
                raise R("nn.gng_insert: alpha должен быть в [0, 1]")
            winner = max(range(len(nodes)), key=lambda index: (errors[index], -index))
            neighbors = sorted(
                edge[1] if edge[0] == winner else edge[0]
                for edge in edges
                if edge[0] == winner or edge[1] == winner
            )
            if not neighbors:
                raise R("nn.gng_insert: узел с максимальной ошибкой не имеет соседей")
            neighbor = max(neighbors, key=lambda index: (errors[index], -index))
            new_index = len(nodes)
            new_node = [
                (nodes[winner][dimension] + nodes[neighbor][dimension]) * 0.5
                for dimension in range(dimensions)
            ]
            updated_edges = [
                edge for edge in edges
                if (edge[0], edge[1]) != (min(winner, neighbor), max(winner, neighbor))
            ]
            updated_edges.extend([
                [min(winner, new_index), max(winner, new_index), 0],
                [min(neighbor, new_index), max(neighbor, new_index), 0],
            ])
            updated_edges.sort(key=lambda edge: (edge[0], edge[1]))
            updated_nodes = [node[:] for node in nodes] + [new_node]
            updated_errors = errors[:]
            updated_errors[winner] *= alpha
            updated_errors[neighbor] *= alpha
            updated_errors.append(updated_errors[winner])
            return [updated_nodes, updated_edges, updated_errors, [winner, neighbor, new_index]]

        def elm_features(args):
            if len(args) != 3:
                raise R("nn.elm_features ожидает inputs, weights и biases")
            inputs = som_plain_data(args[0])
            weights = som_plain_data(args[1])
            biases = som_plain_data(args[2])
            if (
                not isinstance(inputs, (list, tuple)) or not inputs
                or not isinstance(weights, (list, tuple)) or not weights
                or not isinstance(biases, (list, tuple))
                or len(biases) != len(weights)
            ):
                raise R("nn.elm_features: ожидаются inputs, weights [H,D] и biases [H]")
            single_input = not isinstance(inputs[0], (list, tuple))
            samples = [inputs] if single_input else inputs
            dimensions = len(weights[0]) if isinstance(weights[0], (list, tuple)) else 0
            if dimensions == 0 or any(
                not isinstance(row, (list, tuple)) or len(row) != dimensions
                for row in weights
            ):
                raise R("nn.elm_features: weights должен быть прямоугольным [H,D]")
            clean_weights = [
                [som_number(value, "nn.elm_features: weight") for value in row]
                for row in weights
            ]
            clean_biases = [
                som_number(value, "nn.elm_features: bias") for value in biases
            ]
            features = []
            for sample in samples:
                if not isinstance(sample, (list, tuple)) or len(sample) != dimensions:
                    raise R("nn.elm_features: размер входа не совпадает с weights")
                clean_sample = [
                    som_number(value, "nn.elm_features: input") for value in sample
                ]
                row = []
                for weights_row, bias in zip(clean_weights, clean_biases):
                    activation = bias + sum(
                        weight * value
                        for weight, value in zip(weights_row, clean_sample)
                    )
                    if not _pymath.isfinite(activation):
                        raise R("nn.elm_features: hidden activation переполнена")
                    row.append(_pymath.tanh(activation))
                features.append(row)
            return features[0] if single_input else features

        def elm_solve(args):
            if len(args) != 3:
                raise R("nn.elm_solve ожидает features, targets и ridge")
            features = som_plain_data(args[0])
            targets = som_plain_data(args[1])
            ridge = som_number(args[2], "nn.elm_solve: ridge")
            if ridge <= 0.0:
                raise R("nn.elm_solve: ridge должен быть больше нуля")
            if (
                not isinstance(features, (list, tuple)) or not features
                or not isinstance(targets, (list, tuple))
                or len(targets) != len(features)
            ):
                raise R("nn.elm_solve: features [N,H] и targets [N,O] обязательны")
            hidden = len(features[0]) if isinstance(features[0], (list, tuple)) else 0
            outputs = len(targets[0]) if isinstance(targets[0], (list, tuple)) else 0
            if hidden == 0 or outputs == 0:
                raise R("nn.elm_solve: обе матрицы должны быть непустыми")
            clean_features = []
            for row in features:
                if not isinstance(row, (list, tuple)) or len(row) != hidden:
                    raise R("nn.elm_solve: features должен быть прямоугольным [N,H]")
                clean_features.append([
                    som_number(value, "nn.elm_solve: feature") for value in row
                ])
            clean_targets = []
            for row in targets:
                if not isinstance(row, (list, tuple)) or len(row) != outputs:
                    raise R("nn.elm_solve: targets должен быть прямоугольным [N,O]")
                clean_targets.append([
                    som_number(value, "nn.elm_solve: target") for value in row
                ])
            # Ridge normal equations: (HᵀH + λI)β = HᵀY.
            system = [[0.0] * hidden for _ in range(hidden)]
            solution = [[0.0] * outputs for _ in range(hidden)]
            for left in range(hidden):
                for right in range(hidden):
                    system[left][right] = sum(
                        row[left] * row[right] for row in clean_features
                    )
                system[left][left] += ridge
                for output in range(outputs):
                    solution[left][output] = sum(
                        feature_row[left] * target_row[output]
                        for feature_row, target_row in zip(clean_features, clean_targets)
                    )
            if any(
                not _pymath.isfinite(value)
                for row in system + solution for value in row
            ):
                raise R("nn.elm_solve: нормальные уравнения переполнены")
            # Gauss-Jordan elimination with partial pivoting; ridge keeps the
            # Gram matrix nonsingular for ordinary finite inputs.
            for column in range(hidden):
                pivot = max(
                    range(column, hidden),
                    key=lambda row: abs(system[row][column]),
                )
                pivot_value = system[pivot][column]
                if pivot_value == 0.0 or not _pymath.isfinite(pivot_value):
                    raise R("nn.elm_solve: сингулярная система")
                if pivot != column:
                    system[column], system[pivot] = system[pivot], system[column]
                    solution[column], solution[pivot] = solution[pivot], solution[column]
                divisor = system[column][column]
                system[column] = [value / divisor for value in system[column]]
                solution[column] = [value / divisor for value in solution[column]]
                for row in range(hidden):
                    if row == column:
                        continue
                    factor = system[row][column]
                    if factor != 0.0:
                        system[row] = [
                            value - factor * pivot_value
                            for value, pivot_value in zip(system[row], system[column])
                        ]
                        solution[row] = [
                            value - factor * pivot_value
                            for value, pivot_value in zip(solution[row], solution[column])
                        ]
            if any(
                not _pymath.isfinite(value)
                for row in solution for value in row
            ):
                raise R("nn.elm_solve: результат переполнен")
            return solution

        def art1_step(args):
            if len(args) not in (3, 4):
                raise R(
                    "nn.art1_step ожидает sample, prototypes, vigilance "
                    "и необязательный choice_bias"
                )
            sample = som_plain_data(args[0])
            prototypes = som_plain_data(args[1])
            vigilance = som_number(args[2], "nn.art1_step: vigilance")
            choice_bias = (
                som_number(args[3], "nn.art1_step: choice_bias")
                if len(args) == 4 else 0.001
            )
            if not isinstance(sample, (list, tuple)) or not sample:
                raise R("nn.art1_step: sample должен иметь форму [D]")
            if not isinstance(prototypes, (list, tuple)):
                raise R("nn.art1_step: prototypes должен иметь форму [K,D]")
            if not 0.0 <= vigilance <= 1.0:
                raise R("nn.art1_step: vigilance должен быть в [0, 1]")
            if choice_bias <= 0.0:
                raise R("nn.art1_step: choice_bias должен быть больше нуля")

            def binary_pattern(values, name, dimensions=None):
                if not isinstance(values, (list, tuple)) or not values:
                    raise R(f"{name}: ожидается непустой бинарный вектор")
                if dimensions is not None and len(values) != dimensions:
                    raise R(f"{name}: размерность не совпадает с sample")
                pattern = []
                for value in values:
                    if isinstance(value, bool):
                        pattern.append(1 if value else 0)
                    elif isinstance(value, (int, float)) and value in (0, 1):
                        pattern.append(int(value))
                    else:
                        raise R(f"{name}: значения должны быть только 0 или 1")
                return pattern

            clean_sample = binary_pattern(sample, "nn.art1_step: sample")
            if sum(clean_sample) == 0:
                raise R("nn.art1_step: sample должен содержать хотя бы одну единицу")
            clean_prototypes = [
                binary_pattern(
                    prototype, "nn.art1_step: prototype", len(clean_sample)
                )
                for prototype in prototypes
            ]
            ranked = []
            for index, prototype in enumerate(clean_prototypes):
                overlap = sum(
                    sample_bit & prototype_bit
                    for sample_bit, prototype_bit in zip(clean_sample, prototype)
                )
                choice = overlap / (choice_bias + sum(prototype))
                ranked.append((choice, index, overlap))
            ranked.sort(key=lambda item: (-item[0], item[1]))
            for _, index, overlap in ranked:
                match = overlap / sum(clean_sample)
                if match >= vigilance:
                    updated = [prototype[:] for prototype in clean_prototypes]
                    updated[index] = [
                        sample_bit & prototype_bit
                        for sample_bit, prototype_bit in zip(
                            clean_sample, updated[index]
                        )
                    ]
                    return [updated, index]
            return [clean_prototypes + [clean_sample], len(clean_prototypes)]

        def hopfield_store(args):
            if len(args) != 1:
                raise R("nn.hopfield_store ожидает patterns [P,N]")
            patterns = som_plain_data(args[0])
            if not isinstance(patterns, (list, tuple)) or not patterns:
                raise R("nn.hopfield_store: требуется хотя бы один pattern")
            if not isinstance(patterns[0], (list, tuple)) or not patterns[0]:
                raise R("nn.hopfield_store: patterns должен иметь форму [P,N]")
            width = len(patterns[0])
            clean_patterns = []
            for pattern in patterns:
                if not isinstance(pattern, (list, tuple)) or len(pattern) != width:
                    raise R("nn.hopfield_store: patterns должен быть прямоугольным")
                clean_pattern = []
                for value in pattern:
                    if (
                        isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        or value not in (-1, 1)
                    ):
                        raise R("nn.hopfield_store: значения должны быть -1 или 1")
                    clean_pattern.append(int(value))
                clean_patterns.append(clean_pattern)
            weights = [[0.0] * width for _ in range(width)]
            for left in range(width):
                for right in range(width):
                    if left == right:
                        continue
                    weights[left][right] = sum(
                        pattern[left] * pattern[right]
                        for pattern in clean_patterns
                    ) / width
            return weights

        def hopfield_inputs(state_source, weights_source, operation):
            state = som_plain_data(state_source)
            weights = som_plain_data(weights_source)
            if not isinstance(state, (list, tuple)) or not state:
                raise R(f"nn.{operation}: state должен быть вектором [N]")
            size = len(state)
            clean_state = []
            for value in state:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or value not in (-1, 1)
                ):
                    raise R(f"nn.{operation}: state содержит только -1 и 1")
                clean_state.append(int(value))
            if not isinstance(weights, (list, tuple)) or len(weights) != size:
                raise R(f"nn.{operation}: weights должен иметь форму [N,N]")
            clean_weights = []
            for row in weights:
                if not isinstance(row, (list, tuple)) or len(row) != size:
                    raise R(f"nn.{operation}: weights должен быть квадратной матрицей")
                clean_weights.append([
                    som_number(value, f"nn.{operation}: weight")
                    for value in row
                ])
            for left in range(size):
                if abs(clean_weights[left][left]) > 1e-12:
                    raise R(f"nn.{operation}: диагональ weights должна быть нулевой")
                for right in range(left + 1, size):
                    if abs(clean_weights[left][right] - clean_weights[right][left]) > 1e-12:
                        raise R(f"nn.{operation}: weights должна быть симметричной")
            return clean_state, clean_weights

        def hopfield_energy_value(state, weights):
            return -0.5 * sum(
                state[left] * weights[left][right] * state[right]
                for left in range(len(state))
                for right in range(len(state))
            )

        def hopfield_energy(args):
            if len(args) != 2:
                raise R("nn.hopfield_energy ожидает state и weights")
            state, weights = hopfield_inputs(args[0], args[1], "hopfield_energy")
            return hopfield_energy_value(state, weights)

        def hopfield_recall(args):
            if len(args) != 3:
                raise R("nn.hopfield_recall ожидает state, weights и max_sweeps")
            state, weights = hopfield_inputs(args[0], args[1], "hopfield_recall")
            max_sweeps = args[2]
            if (
                not isinstance(max_sweeps, int)
                or isinstance(max_sweeps, bool)
                or max_sweeps <= 0
            ):
                raise R("nn.hopfield_recall: max_sweeps должен быть целым > 0")
            for _ in range(max_sweeps):
                changed = False
                for neuron in range(len(state)):
                    field = sum(
                        weights[neuron][other] * state[other]
                        for other in range(len(state))
                    )
                    updated = 1 if field > 0.0 else -1 if field < 0.0 else state[neuron]
                    if updated != state[neuron]:
                        state[neuron] = updated
                        changed = True
                if not changed:
                    break
            energy = hopfield_energy_value(state, weights)
            return [state, energy]

        def affine_coupling(args, inverse=False):
            operation = (
                "affine_coupling_inverse" if inverse else "affine_coupling"
            )
            if len(args) != 4:
                raise R(
                    f"nn.{operation} ожидает values, shift, log_scale и mask"
                )
            if any(
                isinstance(args[index], GradTensor)
                for index in range(3)
            ):
                return _grad_operand(
                    operation, args[0]
                ).affine_coupling(
                    args[1], args[2], args[3], inverse=inverse
                )
            values = som_plain_data(args[0])
            shifts = som_plain_data(args[1])
            log_scales = som_plain_data(args[2])
            mask = som_plain_data(args[3])
            if (
                not isinstance(values, (list, tuple)) or not values
                or not isinstance(shifts, (list, tuple))
                or not isinstance(log_scales, (list, tuple))
                or not isinstance(mask, (list, tuple))
            ):
                raise R(f"nn.{operation}: ожидаются векторы [D]")
            dimensions = len(values)
            if (
                len(shifts) != dimensions
                or len(log_scales) != dimensions
                or len(mask) != dimensions
            ):
                raise R(f"nn.{operation}: размеры векторов должны совпадать")
            clean_values = [
                som_number(value, f"nn.{operation}: value") for value in values
            ]
            clean_shifts = [
                som_number(value, f"nn.{operation}: shift") for value in shifts
            ]
            clean_log_scales = [
                som_number(value, f"nn.{operation}: log_scale")
                for value in log_scales
            ]
            clean_mask = []
            for value in mask:
                if isinstance(value, bool):
                    clean_mask.append(1 if value else 0)
                elif isinstance(value, (int, float)) and value in (0, 1):
                    clean_mask.append(int(value))
                else:
                    raise R(f"nn.{operation}: mask должен содержать только 0 или 1")
            if 0 not in clean_mask or 1 not in clean_mask:
                raise R(f"nn.{operation}: mask должен разделять unchanged/transform")
            if any(abs(value) > 700.0 for value in clean_log_scales):
                raise R(f"nn.{operation}: |log_scale| должен быть не больше 700")
            output = []
            log_determinant = 0.0
            for index, value in enumerate(clean_values):
                if clean_mask[index] == 1:
                    output.append(value)
                    continue
                scale = _pymath.exp(clean_log_scales[index])
                if inverse:
                    transformed = (
                        (value - clean_shifts[index]) / scale
                    )
                    log_determinant -= clean_log_scales[index]
                else:
                    transformed = value * scale + clean_shifts[index]
                    log_determinant += clean_log_scales[index]
                if not _pymath.isfinite(transformed):
                    raise R(f"nn.{operation}: transformed value переполнено")
                output.append(transformed)
            if not _pymath.isfinite(log_determinant):
                raise R(f"nn.{operation}: log-determinant переполнен")
            return [output, log_determinant]

        def affine_coupling_forward(args):
            return affine_coupling(args, inverse=False)

        def affine_coupling_backward(args):
            return affine_coupling(args, inverse=True)

        def normal_log_prob(args):
            if len(args) != 1:
                raise R("nn.normal_log_prob ожидает один вектор")
            values = _grad_operand("normal_log_prob", args[0])
            shape = values.shape()
            if len(shape) != 1 or not shape[0]:
                raise R("nn.normal_log_prob: ожидается непустой вектор [D]")
            quadratic = values.mul(values).sum_all().scalar_mul(-0.5)
            constant = -0.5 * shape[0] * _pymath.log(2.0 * _pymath.pi)
            return quadratic.add(as_grad_tensor(constant))

        def realnvp_coupling(args, inverse=False):
            operation = (
                "realnvp_coupling_inverse" if inverse else "realnvp_coupling"
            )
            if len(args) not in (4, 5):
                raise R(
                    f"nn.{operation} ожидает values, conditioner_weights, "
                    "conditioner_bias, mask и необязательный scale_limit"
                )
            values = _grad_operand(operation, args[0])
            weights = _grad_operand(operation, args[1])
            bias = _grad_operand(operation, args[2])
            mask = args[3]
            scale_limit = (
                som_number(args[4], f"nn.{operation}: scale_limit")
                if len(args) == 5 else 1.0
            )
            dimensions = values.shape()
            if not dimensions or dimensions[-1] < 2:
                raise R(
                    f"nn.{operation}: values должен иметь форму [...,D], D >= 2"
                )
            width = dimensions[-1]
            if weights.shape() != [width, 2 * width]:
                raise R(
                    f"nn.{operation}: conditioner_weights должен иметь форму [D,2D]"
                )
            if bias.shape() != [2 * width]:
                raise R(f"nn.{operation}: conditioner_bias должен иметь форму [2D]")
            if not 0.0 < scale_limit <= 20.0:
                raise R(f"nn.{operation}: scale_limit должен быть в (0, 20]")
            if not isinstance(mask, (list, tuple)) or len(mask) != width:
                raise R(f"nn.{operation}: mask должен иметь форму [D]")
            clean_mask = []
            for bit in mask:
                if isinstance(bit, bool):
                    clean_mask.append(1 if bit else 0)
                elif isinstance(bit, (int, float)) and bit in (0, 1):
                    clean_mask.append(int(bit))
                else:
                    raise R(f"nn.{operation}: mask должен содержать только 0/1")
            if 0 not in clean_mask or 1 not in clean_mask:
                raise R(f"nn.{operation}: mask должен делить координаты")
            masked_values = values.mul(as_grad_tensor(clean_mask))
            sites = _pymath.prod(dimensions[:-1]) if len(dimensions) > 1 else 1
            conditioner_shape = list(dimensions[:-1]) + [2 * width]
            conditioner = (
                masked_values.reshape([sites, width])
                .matmul(weights)
                .reshape(conditioner_shape)
                .add(bias)
                .tanh()
            )
            axis = len(conditioner_shape) - 1
            shift = conditioner.index_select(list(range(width)), axis=axis)
            log_scale = conditioner.index_select(
                list(range(width, 2 * width)), axis=axis
            ).scalar_mul(scale_limit)
            return values.affine_coupling(
                shift, log_scale, clean_mask, inverse=inverse
            )

        def realnvp_coupling_forward(args):
            return realnvp_coupling(args, inverse=False)

        def realnvp_coupling_backward(args):
            return realnvp_coupling(args, inverse=True)

        def maf_forward(args):
            if len(args) not in (3, 4):
                raise R(
                    "nn.maf_forward ожидает values, conditioner_weights, "
                    "conditioner_bias и необязательный scale_limit"
                )
            values = _grad_operand("maf_forward", args[0])
            weights = _grad_operand("maf_forward", args[1])
            bias = _grad_operand("maf_forward", args[2])
            shape = values.shape()
            if len(shape) != 1 or shape[0] < 1:
                raise R("nn.maf_forward: values должен иметь форму [D]")
            width = shape[0]
            if weights.shape() != [width, 2 * width]:
                raise R(
                    "nn.maf_forward: conditioner_weights должен иметь форму [D,2D]"
                )
            if bias.shape() != [2 * width]:
                raise R("nn.maf_forward: conditioner_bias должен иметь форму [2D]")
            scale_limit = (
                som_number(args[3], "nn.maf_forward: scale_limit")
                if len(args) == 4 else 1.0
            )
            if not 0.0 < scale_limit <= 20.0:
                raise R("nn.maf_forward: scale_limit должен быть в (0, 20]")
            causal_mask = [
                [
                    1.0 if input_index < output_index else 0.0
                    for output_index in range(width)
                ] + [
                    1.0 if input_index < output_index else 0.0
                    for output_index in range(width)
                ]
                for input_index in range(width)
            ]
            causal_weights = weights.mul(as_grad_tensor(causal_mask))
            conditioner = (
                values.reshape([1, width])
                .matmul(causal_weights)
                .reshape([2 * width])
                .add(bias)
                .tanh()
            )
            shift = conditioner.index_select(list(range(width)), axis=0)
            log_scale = conditioner.index_select(
                list(range(width, 2 * width)), axis=0
            ).scalar_mul(scale_limit)
            return values.autoregressive_affine(shift, log_scale)

        def maf_inverse(args):
            if len(args) not in (3, 4):
                raise R(
                    "nn.maf_inverse ожидает values, conditioner_weights, "
                    "conditioner_bias и необязательный scale_limit"
                )
            values = _grad_operand("maf_inverse", args[0])
            weights = _grad_operand("maf_inverse", args[1])
            bias = _grad_operand("maf_inverse", args[2])
            shape = values.shape()
            if len(shape) != 1 or shape[0] < 1:
                raise R("nn.maf_inverse: values должен иметь форму [D]")
            width = shape[0]
            if weights.shape() != [width, 2 * width]:
                raise R(
                    "nn.maf_inverse: conditioner_weights должен иметь форму [D,2D]"
                )
            if bias.shape() != [2 * width]:
                raise R("nn.maf_inverse: conditioner_bias должен иметь форму [2D]")
            scale_limit = (
                som_number(args[3], "nn.maf_inverse: scale_limit")
                if len(args) == 4 else 1.0
            )
            if not 0.0 < scale_limit <= 20.0:
                raise R("nn.maf_inverse: scale_limit должен быть в (0, 20]")
            source = values.data
            matrix = weights.data
            bias_values = bias.data
            decoded = []
            inverse_logdet = 0.0
            for output_index in range(width):
                shift_raw = bias_values[output_index]
                scale_raw = bias_values[width + output_index]
                for input_index in range(output_index):
                    shift_raw += (
                        decoded[input_index] * matrix[input_index][output_index]
                    )
                    scale_raw += (
                        decoded[input_index]
                        * matrix[input_index][width + output_index]
                    )
                shift_value = _pymath.tanh(shift_raw)
                log_scale = scale_limit * _pymath.tanh(scale_raw)
                decoded_value = (
                    source[output_index] - shift_value
                ) * _pymath.exp(-log_scale)
                if not _pymath.isfinite(decoded_value):
                    raise R("nn.maf_inverse: output переполнен")
                decoded.append(decoded_value)
                inverse_logdet -= log_scale
            return [decoded, inverse_logdet]

        def glow_mix(args):
            if len(args) != 2:
                raise R("nn.glow_mix ожидает values и invertible_matrix")
            values = _grad_operand("glow_mix", args[0])
            matrix = _grad_operand("glow_mix", args[1])
            try:
                return values.glow_mix(matrix)
            except R as error:
                raise R(f"nn.glow_mix: {error}")

        def glow_mix_inverse(args):
            if len(args) != 2:
                raise R("nn.glow_mix_inverse ожидает values и invertible_matrix")
            values = _grad_operand("glow_mix_inverse", args[0])
            matrix = _grad_operand("glow_mix_inverse", args[1])
            shape = values.shape()
            if not shape:
                raise R("nn.glow_mix_inverse: values должен иметь форму [...,D]")
            width = shape[-1]
            if matrix.shape() != [width, width]:
                raise R("nn.glow_mix_inverse: matrix должен иметь форму [D,D]")
            try:
                inverse, log_abs_det = _matrix_inverse_logdet(matrix.data)
            except R as error:
                raise R(f"nn.glow_mix_inverse: {error}")
            source = values.data
            source_flat = source if len(shape) == 1 else None
            if source_flat is None:
                def flatten_items(item):
                    if isinstance(item, list):
                        result = []
                        for child in item:
                            result.extend(flatten_items(child))
                        return result
                    return [item]
                source_flat = flatten_items(source)
            row_count = len(source_flat) // width
            restored_flat = [0.0] * len(source_flat)
            for row in range(row_count):
                offset = row * width
                for column in range(width):
                    restored_flat[offset + column] = sum(
                        source_flat[offset + index] * inverse[index][column]
                        for index in range(width)
                    )
            if len(shape) == 1:
                restored = restored_flat
            else:
                def rebuild(items, dimensions):
                    if len(dimensions) == 1:
                        return items[:dimensions[0]]
                    block = _pymath.prod(dimensions[1:])
                    return [
                        rebuild(items[index * block:(index + 1) * block],
                                dimensions[1:])
                        for index in range(dimensions[0])
                    ]
                restored = rebuild(restored_flat, shape)
            return [restored, -log_abs_det * row_count]

        def glow_squeeze(args):
            if len(args) != 1:
                raise R("nn.glow_squeeze ожидает image [H,W,C]")
            try:
                return _grad_operand("glow_squeeze", args[0]).glow_squeeze()
            except R as error:
                raise R(f"nn.glow_squeeze: {error}")

        def glow_unsqueeze(args):
            if len(args) != 1:
                raise R("nn.glow_unsqueeze ожидает tensor [H,W,4C]")
            try:
                return _grad_operand("glow_unsqueeze", args[0]).glow_unsqueeze()
            except R as error:
                raise R(f"nn.glow_unsqueeze: {error}")

        def glow_split(args):
            if len(args) not in (1, 2):
                raise R("nn.glow_split ожидает values и необязательный split_index")
            values = _grad_operand("glow_split", args[0])
            if not values.shape() or values.shape()[-1] < 2:
                raise R("nn.glow_split: последний dimension должен быть >= 2")
            split_index = (
                args[1]
                if len(args) == 2 else values.shape()[-1] // 2
            )
            try:
                return values.glow_split(split_index)
            except R as error:
                raise R(f"nn.glow_split: {error}")

        def glow_merge(args):
            if len(args) != 2:
                raise R("nn.glow_merge ожидает retained и factored tensors")
            left = _grad_operand("glow_merge", args[0])
            right = _grad_operand("glow_merge", args[1])
            try:
                return GradTensor.glow_merge(left, right)
            except R as error:
                raise R(f"nn.glow_merge: {error}")

        def actnorm_init(args):
            if len(args) not in (1, 2):
                raise R("nn.actnorm_init ожидает batch и необязательный epsilon")
            batch = som_plain_data(args[0])
            epsilon = (
                som_number(args[1], "nn.actnorm_init: epsilon")
                if len(args) == 2 else 1e-6
            )
            if epsilon <= 0.0:
                raise R("nn.actnorm_init: epsilon должен быть > 0")
            shape = Tensor._shape_list(batch)
            if len(shape) != 2 or shape[0] == 0 or shape[1] == 0:
                raise R("nn.actnorm_init: batch должен иметь форму [N,D]")
            width = shape[1]
            shifts = []
            log_scales = []
            for column in range(width):
                values = [batch[row][column] for row in range(shape[0])]
                if any(
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                    or not _pymath.isfinite(value)
                    for value in values
                ):
                    raise R("nn.actnorm_init: значения должны быть конечными")
                mean = sum(values) / len(values)
                variance = sum((value - mean) ** 2 for value in values) / len(values)
                standard_deviation = max(_pymath.sqrt(variance), epsilon)
                log_scale = -_pymath.log(standard_deviation)
                log_scales.append(log_scale)
                shifts.append(-mean * _pymath.exp(log_scale))
            return [shifts, log_scales]

        def actnorm_forward(args):
            if len(args) != 3:
                raise R("nn.actnorm_forward ожидает values, shift, log_scale")
            values = _grad_operand("actnorm_forward", args[0])
            shift = _grad_operand("actnorm_forward", args[1])
            log_scale = _grad_operand("actnorm_forward", args[2])
            try:
                return values.autoregressive_affine(shift, log_scale)
            except R as error:
                raise R(f"nn.actnorm_forward: {error}")

        def actnorm_inverse(args):
            if len(args) != 3:
                raise R("nn.actnorm_inverse ожидает values, shift, log_scale")
            values = _grad_operand("actnorm_inverse", args[0])
            shift = _grad_operand("actnorm_inverse", args[1])
            log_scale = _grad_operand("actnorm_inverse", args[2])
            shape = values.shape()
            if not shape:
                raise R("nn.actnorm_inverse: values должен иметь форму [...,D]")
            width = shape[-1]
            shared_shift = shift.shape() == [width]
            shared_scale = log_scale.shape() == [width]
            if not shared_shift and shift.shape() != shape:
                raise R("nn.actnorm_inverse: shift должен иметь форму [D] или [...,D]")
            if not shared_scale and log_scale.shape() != shape:
                raise R(
                    "nn.actnorm_inverse: log_scale должен иметь форму [D] или [...,D]"
                )
            value_data = _autograd_flatten(values.data)
            shift_data = _autograd_flatten(shift.data)
            scale_data = _autograd_flatten(log_scale.data)
            row_count = (
                _pymath.prod(shape[:-1]) if len(shape) > 1 else 1
            )
            if shared_shift:
                shift_data = shift_data * row_count
            if shared_scale:
                scale_data = scale_data * row_count
            if any(
                not _pymath.isfinite(value)
                for value in value_data + shift_data + scale_data
            ):
                raise R("nn.actnorm_inverse: значения должны быть конечными")
            if any(abs(value) > 700.0 for value in scale_data):
                raise R("nn.actnorm_inverse: |log_scale| больше 700")
            restored = [
                (value_data[index] - shift_data[index])
                * _pymath.exp(-scale_data[index])
                for index in range(len(value_data))
            ]
            restored = _autograd_unflatten(restored, shape)
            return [restored, -sum(scale_data)]

        def rbm_cd1_meanfield(args):
            if len(args) != 5:
                raise R(
                    "nn.rbm_cd1_meanfield ожидает visible, weights, "
                    "visible_bias, hidden_bias и learning_rate"
                )
            visible = som_plain_data(args[0])
            weights = som_plain_data(args[1])
            visible_bias = som_plain_data(args[2])
            hidden_bias = som_plain_data(args[3])
            learning_rate = som_number(args[4], "nn.rbm_cd1_meanfield: learning_rate")
            if learning_rate <= 0.0:
                raise R("nn.rbm_cd1_meanfield: learning_rate должен быть > 0")
            if (
                not isinstance(visible, (list, tuple)) or not visible
                or not isinstance(weights, (list, tuple)) or not weights
                or not isinstance(visible_bias, (list, tuple))
                or not isinstance(hidden_bias, (list, tuple))
            ):
                raise R("nn.rbm_cd1_meanfield: неверная форма входных данных")
            visible_units = len(visible)
            hidden_units = len(hidden_bias)
            if (
                len(weights) != visible_units
                or len(visible_bias) != visible_units
                or hidden_units == 0
            ):
                raise R("nn.rbm_cd1_meanfield: размеры RBM не совпадают")
            clean_visible = []
            for value in visible:
                number = som_number(value, "nn.rbm_cd1_meanfield: visible")
                if not 0.0 <= number <= 1.0:
                    raise R("nn.rbm_cd1_meanfield: visible должен быть в [0, 1]")
                clean_visible.append(number)
            clean_weights = []
            for row in weights:
                if not isinstance(row, (list, tuple)) or len(row) != hidden_units:
                    raise R("nn.rbm_cd1_meanfield: weights должен иметь форму [V,H]")
                clean_weights.append([
                    som_number(value, "nn.rbm_cd1_meanfield: weight")
                    for value in row
                ])
            clean_visible_bias = [
                som_number(value, "nn.rbm_cd1_meanfield: visible_bias")
                for value in visible_bias
            ]
            clean_hidden_bias = [
                som_number(value, "nn.rbm_cd1_meanfield: hidden_bias")
                for value in hidden_bias
            ]

            def sigmoid(value):
                if not _pymath.isfinite(value):
                    raise R("nn.rbm_cd1_meanfield: activation переполнена")
                if value >= 0.0:
                    return 1.0 / (1.0 + _pymath.exp(-value))
                exponential = _pymath.exp(value)
                return exponential / (1.0 + exponential)

            positive_hidden = [
                sigmoid(
                    clean_hidden_bias[hidden]
                    + sum(
                        clean_visible[visible_index]
                        * clean_weights[visible_index][hidden]
                        for visible_index in range(visible_units)
                    )
                )
                for hidden in range(hidden_units)
            ]
            reconstruction = [
                sigmoid(
                    clean_visible_bias[visible_index]
                    + sum(
                        positive_hidden[hidden]
                        * clean_weights[visible_index][hidden]
                        for hidden in range(hidden_units)
                    )
                )
                for visible_index in range(visible_units)
            ]
            negative_hidden = [
                sigmoid(
                    clean_hidden_bias[hidden]
                    + sum(
                        reconstruction[visible_index]
                        * clean_weights[visible_index][hidden]
                        for visible_index in range(visible_units)
                    )
                )
                for hidden in range(hidden_units)
            ]
            updated_weights = [
                [
                    clean_weights[visible_index][hidden]
                    + learning_rate * (
                        clean_visible[visible_index] * positive_hidden[hidden]
                        - reconstruction[visible_index] * negative_hidden[hidden]
                    )
                    for hidden in range(hidden_units)
                ]
                for visible_index in range(visible_units)
            ]
            updated_visible_bias = [
                clean_visible_bias[visible_index]
                + learning_rate * (
                    clean_visible[visible_index] - reconstruction[visible_index]
                )
                for visible_index in range(visible_units)
            ]
            updated_hidden_bias = [
                clean_hidden_bias[hidden]
                + learning_rate * (
                    positive_hidden[hidden] - negative_hidden[hidden]
                )
                for hidden in range(hidden_units)
            ]
            if any(
                not _pymath.isfinite(value)
                for row in updated_weights for value in row
            ) or any(
                not _pymath.isfinite(value)
                for value in updated_visible_bias + updated_hidden_bias
            ):
                raise R("nn.rbm_cd1_meanfield: обновление параметров переполнено")
            return [
                updated_weights, updated_visible_bias, updated_hidden_bias,
                reconstruction,
            ]

        def rbm_cd(args):
            if len(args) != 7:
                raise R(
                    "nn.rbm_cd ожидает visible, weights, visible_bias, "
                    "hidden_bias, learning_rate, gibbs_steps и seed"
                )
            visible = som_plain_data(args[0])
            weights = som_plain_data(args[1])
            visible_bias = som_plain_data(args[2])
            hidden_bias = som_plain_data(args[3])
            learning_rate = som_number(args[4], "nn.rbm_cd: learning_rate")
            gibbs_steps = args[5]
            seed = args[6]
            if learning_rate <= 0.0:
                raise R("nn.rbm_cd: learning_rate должен быть > 0")
            if (
                not isinstance(gibbs_steps, int)
                or isinstance(gibbs_steps, bool)
                or gibbs_steps <= 0
            ):
                raise R("nn.rbm_cd: gibbs_steps должен быть целым > 0")
            if not isinstance(seed, int) or isinstance(seed, bool):
                raise R("nn.rbm_cd: seed должен быть целым")
            if not isinstance(visible, (list, tuple)) or not visible:
                raise R("nn.rbm_cd: visible должен иметь форму [V]")
            if (
                not isinstance(weights, (list, tuple)) or not weights
                or not isinstance(visible_bias, (list, tuple))
                or not isinstance(hidden_bias, (list, tuple))
            ):
                raise R("nn.rbm_cd: неверная форма RBM-параметров")
            visible_units = len(visible)
            hidden_units = len(hidden_bias)
            if (
                len(weights) != visible_units
                or len(visible_bias) != visible_units
                or hidden_units == 0
            ):
                raise R("nn.rbm_cd: размеры RBM не совпадают")

            def bernoulli_vector(values, name):
                clean = []
                for value in values:
                    number = som_number(value, name)
                    if not 0.0 <= number <= 1.0:
                        raise R(f"{name}: вероятности должны лежать в [0, 1]")
                    clean.append(number)
                return clean

            clean_visible = bernoulli_vector(visible, "nn.rbm_cd: visible")
            clean_weights = []
            for row in weights:
                if not isinstance(row, (list, tuple)) or len(row) != hidden_units:
                    raise R("nn.rbm_cd: weights должен иметь форму [V,H]")
                clean_weights.append([
                    som_number(value, "nn.rbm_cd: weight") for value in row
                ])
            clean_visible_bias = [
                som_number(value, "nn.rbm_cd: visible_bias")
                for value in visible_bias
            ]
            clean_hidden_bias = [
                som_number(value, "nn.rbm_cd: hidden_bias")
                for value in hidden_bias
            ]
            rng = _pyrandom.Random(seed)

            def sigmoid(value):
                if not _pymath.isfinite(value):
                    raise R("nn.rbm_cd: activation переполнена")
                if value >= 0.0:
                    return 1.0 / (1.0 + _pymath.exp(-value))
                exponential = _pymath.exp(value)
                return exponential / (1.0 + exponential)

            def sample_bernoulli(probabilities):
                return [
                    1.0 if rng.random() < probability else 0.0
                    for probability in probabilities
                ]

            positive_hidden_probabilities = [
                sigmoid(
                    clean_hidden_bias[hidden]
                    + sum(
                        clean_visible[visible_index]
                        * clean_weights[visible_index][hidden]
                        for visible_index in range(visible_units)
                    )
                )
                for hidden in range(hidden_units)
            ]
            hidden_state = sample_bernoulli(positive_hidden_probabilities)
            negative_visible_probabilities = []
            negative_visible_state = []
            negative_hidden_probabilities = []
            for _ in range(gibbs_steps):
                negative_visible_probabilities = [
                    sigmoid(
                        clean_visible_bias[visible_index]
                        + sum(
                            hidden_state[hidden]
                            * clean_weights[visible_index][hidden]
                            for hidden in range(hidden_units)
                        )
                    )
                    for visible_index in range(visible_units)
                ]
                negative_visible_state = sample_bernoulli(
                    negative_visible_probabilities
                )
                negative_hidden_probabilities = [
                    sigmoid(
                        clean_hidden_bias[hidden]
                        + sum(
                            negative_visible_state[visible_index]
                            * clean_weights[visible_index][hidden]
                            for visible_index in range(visible_units)
                        )
                    )
                    for hidden in range(hidden_units)
                ]
                hidden_state = sample_bernoulli(negative_hidden_probabilities)

            updated_weights = [
                [
                    clean_weights[visible_index][hidden]
                    + learning_rate * (
                        clean_visible[visible_index]
                        * positive_hidden_probabilities[hidden]
                        - negative_visible_state[visible_index]
                        * negative_hidden_probabilities[hidden]
                    )
                    for hidden in range(hidden_units)
                ]
                for visible_index in range(visible_units)
            ]
            updated_visible_bias = [
                clean_visible_bias[visible_index]
                + learning_rate * (
                    clean_visible[visible_index]
                    - negative_visible_state[visible_index]
                )
                for visible_index in range(visible_units)
            ]
            updated_hidden_bias = [
                clean_hidden_bias[hidden]
                + learning_rate * (
                    positive_hidden_probabilities[hidden]
                    - negative_hidden_probabilities[hidden]
                )
                for hidden in range(hidden_units)
            ]
            if any(
                not _pymath.isfinite(value)
                for row in updated_weights for value in row
            ) or any(
                not _pymath.isfinite(value)
                for value in updated_visible_bias + updated_hidden_bias
            ):
                raise R("nn.rbm_cd: обновление параметров переполнено")
            return [
                updated_weights, updated_visible_bias, updated_hidden_bias,
                negative_visible_probabilities, negative_visible_state,
            ]

        def grad_cross_entropy(args):
            if len(args) != 2:
                raise R("nn.cross_entropy ожидает logits и labels")
            return _grad_operand("cross_entropy", args[0]).cross_entropy(args[1])

        def grad_cross_entropy_indices(args):
            if len(args) != 2:
                raise R("nn.cross_entropy_indices ожидает logits и class indices")
            return _grad_operand(
                "cross_entropy_indices", args[0]
            ).cross_entropy_indices(args[1])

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

        def model_parameter_count(args):
            if len(args) != 1:
                raise R("nn.parameter_count ожидает модель")
            model = args[0]
            if (
                not isinstance(model, DictValue)
                or "kind" not in model
                or model["kind"] != "sequential"
            ):
                raise R("nn.parameter_count ожидает nn.sequential model")
            return sum(
                _pymath.prod(parameter.shape())
                for parameter in _collect_parameters(model)
            )

        def _adam_parameter_shapes(params):
            return [parameter.shape() for parameter in params]

        def _new_adam_optimizer_state(
            params, kind="adam", weight_decay=0.0
        ):
            state = DictValue()
            state["kind"] = kind
            state["weight_decay"] = float(weight_decay)
            state["step"] = 0
            state["parameter_shapes"] = _adam_parameter_shapes(params)
            state["states"] = []
            for _ in params:
                parameter_state = DictValue()
                parameter_state["step"] = 0
                state["states"].append(parameter_state)
            return state

        def _validate_adam_optimizer_state(
            state, params, caller, expected_kind=None,
            expected_weight_decay=None,
        ):
            if (
                not isinstance(state, DictValue)
                or "kind" not in state
                or state["kind"] not in ("adam", "adamw")
                or (
                    expected_kind is not None
                    and state["kind"] != expected_kind
                )
                or "states" not in state
                or not isinstance(state["states"], list)
                or len(state["states"]) != len(params)
                or "parameter_shapes" not in state
                or state["parameter_shapes"] != _adam_parameter_shapes(params)
            ):
                raise R(
                    f"{caller}: optimizer state не соответствует параметрам модели"
                )
            weight_decay = (
                state["weight_decay"] if "weight_decay" in state
                else 0.0
            )
            if (
                not isinstance(weight_decay, (int, float))
                or isinstance(weight_decay, bool)
                or not _pymath.isfinite(weight_decay)
                or weight_decay < 0.0
                or (state["kind"] == "adam" and weight_decay != 0.0)
                or (
                    expected_weight_decay is not None
                    and weight_decay != expected_weight_decay
                )
            ):
                raise R(f"{caller}: некорректный optimizer weight_decay")
            if (
                "step" not in state
                or not isinstance(state["step"], int)
                or isinstance(state["step"], bool)
                or state["step"] < 0
            ):
                raise R(f"{caller}: некорректный global Adam step")
            for parameter, parameter_state in zip(params, state["states"]):
                if (
                    not isinstance(parameter_state, DictValue)
                    or "step" not in parameter_state
                    or not isinstance(parameter_state["step"], int)
                    or isinstance(parameter_state["step"], bool)
                    or parameter_state["step"] < 0
                ):
                    raise R(f"{caller}: некорректное состояние параметра Adam")
                if ("first" in parameter_state) != ("second" in parameter_state):
                    raise R(
                        f"{caller}: first/second moments Adam должны "
                        "присутствовать вместе"
                    )
                for moment_name in ("first", "second"):
                    moment = (
                        parameter_state[moment_name]
                        if moment_name in parameter_state else None
                    )
                    if moment is not None and Tensor._shape_list(moment) != parameter.shape():
                        raise R(
                            f"{caller}: форма {moment_name} Adam не совпадает "
                            "с формой параметра"
                        )

        def adam_optimizer_init(args):
            if len(args) < 1 or len(args) > 3:
                raise R(
                    "nn.adam_state_init ожидает модель или параметры, "
                    "optimizer? и weight_decay?"
                )
            params = _collect_parameters(args[0])
            if not params:
                raise R("nn.adam_state_init: обучаемые параметры не найдены")
            kind = args[1] if len(args) > 1 else "adam"
            if kind not in ("adam", "adamw"):
                raise R("nn.adam_state_init: optimizer должен быть adam или adamw")
            default_weight_decay = 0.01 if kind == "adamw" else 0.0
            weight_decay = (
                args[2] if len(args) > 2 else default_weight_decay
            )
            if (
                not isinstance(weight_decay, (int, float))
                or isinstance(weight_decay, bool)
                or not _pymath.isfinite(weight_decay)
                or weight_decay < 0.0
                or (kind == "adam" and weight_decay != 0.0)
            ):
                raise R("nn.adam_state_init: некорректный weight_decay")
            return _new_adam_optimizer_state(
                params, kind, weight_decay
            )

        def grad_clip_norm(args):
            if len(args) != 2:
                raise R("nn.clip_grad_norm ожидает параметры и max_norm")
            parameters, max_norm = args
            if (
                not isinstance(max_norm, (int, float))
                or isinstance(max_norm, bool)
                or not _pymath.isfinite(max_norm)
                or max_norm < 0
            ):
                raise R("nn.clip_grad_norm: max_norm должен быть конечным >= 0")
            params = _collect_parameters(parameters)
            if not params:
                raise R("nn.clip_grad_norm: обучаемые параметры не найдены")
            total_norm = 0.0
            gradients = []

            def add_values(value):
                nonlocal total_norm
                if isinstance(value, NativeTensorBuffer):
                    value = value.to_nested()
                if hasattr(value, "shape") and get_numpy() is not None:
                    array_value = get_numpy().asarray(value, dtype=float)
                    if not bool(get_numpy().all(get_numpy().isfinite(array_value))):
                        raise R(
                            "nn.clip_grad_norm: градиенты должны быть конечными"
                        )
                    total_norm = _pymath.hypot(
                        total_norm,
                        float(get_numpy().sum(array_value * array_value)) ** 0.5,
                    )
                    return
                if isinstance(value, list):
                    for child in value:
                        add_values(child)
                    return
                if (
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                    or not _pymath.isfinite(value)
                ):
                    raise R("nn.clip_grad_norm: градиенты должны быть конечными")
                total_norm = _pymath.hypot(total_norm, float(value))

            for parameter in params:
                gradient = parameter.grad
                gradients.append(gradient)
                if gradient is not None:
                    add_values(gradient)
            if total_norm > max_norm and total_norm > 0.0:
                scale = float(max_norm) / total_norm

                def scale_tree(value):
                    if hasattr(value, "shape") and get_numpy() is not None:
                        return get_numpy().asarray(value, dtype=float) * scale
                    if isinstance(value, list):
                        return [scale_tree(child) for child in value]
                    return float(value) * scale

                for parameter, gradient in zip(params, gradients):
                    if gradient is None:
                        continue
                    scaled = scale_tree(gradient)
                    if isinstance(parameter._grad, NativeTensorBuffer):
                        scaled = NativeTensorBuffer.from_nested(
                            scaled, parameter.shape()
                        )
                    parameter.grad = scaled
            return total_norm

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
            if len(args) < 2 or len(args) > 6:
                raise R(
                    "nn.conv2d ожидает input, weight, bias?, stride?, "
                    "padding?, groups?"
                )
            source = _grad_operand("conv2d", args[0])
            bias = args[2] if len(args) >= 3 else None
            stride = args[3] if len(args) >= 4 else 1
            padding = args[4] if len(args) >= 5 else 0
            groups = args[5] if len(args) >= 6 else 1
            return source.conv2d(args[1], bias, stride, padding, groups)

        def grad_conv_transpose2d(args):
            if len(args) < 2 or len(args) > 6:
                raise R(
                    "nn.conv_transpose2d ожидает input, weight, bias?, "
                    "stride?, padding?, output_padding?"
                )
            source = _grad_operand("conv_transpose2d", args[0])
            bias = args[2] if len(args) >= 3 else None
            stride = args[3] if len(args) >= 4 else 1
            padding = args[4] if len(args) >= 5 else 0
            output_padding = args[5] if len(args) >= 6 else 0
            return source.conv_transpose2d(
                args[1], bias, stride, padding, output_padding
            )

        def grad_conv_transpose1d(args):
            if len(args) < 2 or len(args) > 6:
                raise R(
                    "nn.conv_transpose1d ожидает input, weight, bias?, "
                    "stride?, padding?, output_padding?"
                )
            source = _grad_operand("conv_transpose1d", args[0])
            bias = args[2] if len(args) >= 3 else None
            stride = args[3] if len(args) >= 4 else 1
            padding = args[4] if len(args) >= 5 else 0
            output_padding = args[5] if len(args) >= 6 else 0
            return source.conv_transpose1d(
                args[1], bias, stride, padding, output_padding
            )

        def grad_conv_transpose3d(args):
            if len(args) < 2 or len(args) > 6:
                raise R(
                    "nn.conv_transpose3d ожидает input, weight, bias?, "
                    "stride?, padding?, output_padding?"
                )
            source = _grad_operand("conv_transpose3d", args[0])
            bias = args[2] if len(args) >= 3 else None
            stride = args[3] if len(args) >= 4 else 1
            padding = args[4] if len(args) >= 5 else 0
            output_padding = args[5] if len(args) >= 6 else 0
            return source.conv_transpose3d(
                args[1], bias, stride, padding, output_padding
            )

        def grad_conv3d(args):
            if len(args) < 2 or len(args) > 5:
                raise R(
                    "nn.conv3d ожидает input, weight, bias?, stride?, padding?"
                )
            source = _grad_operand("conv3d", args[0])
            bias = args[2] if len(args) >= 3 else None
            stride = args[3] if len(args) >= 4 else 1
            padding = args[4] if len(args) >= 5 else 0
            return source.conv3d(args[1], bias, stride, padding)

        def grad_conv1d(args):
            if len(args) < 2 or len(args) > 6:
                raise R(
                    "nn.conv1d ожидает input, weight, bias?, stride?, "
                    "padding?, dilation?"
                )
            source = _grad_operand("conv1d", args[0])
            bias = args[2] if len(args) >= 3 else None
            stride = args[3] if len(args) >= 4 else 1
            padding = args[4] if len(args) >= 5 else 0
            dilation = args[5] if len(args) >= 6 else 1
            return source.conv1d(args[1], bias, stride, padding, dilation)

        def grad_max_pool2d(args):
            if len(args) not in (2, 3):
                raise R("nn.max_pool2d ожидает input, kernel_size и stride?")
            stride = args[2] if len(args) == 3 else None
            return _grad_operand("max_pool2d", args[0]).max_pool2d(args[1], stride)

        def grad_avg_pool2d(args):
            if len(args) not in (2, 3):
                raise R("nn.avg_pool2d ожидает input, kernel_size и stride?")
            stride = args[2] if len(args) == 3 else None
            return _grad_operand("avg_pool2d", args[0]).avg_pool2d(
                args[1], stride
            )

        def grad_upsample_nearest2d(args):
            if len(args) != 2:
                raise R(
                    "nn.upsample_nearest2d ожидает input и scale_factor"
                )
            return _grad_operand(
                "upsample_nearest2d", args[0]
            ).upsample_nearest2d(args[1])

        def grad_upsample_nearest1d(args):
            if len(args) != 2:
                raise R(
                    "nn.upsample_nearest1d ожидает input и scale_factor"
                )
            return _grad_operand(
                "upsample_nearest1d", args[0]
            ).upsample_nearest1d(args[1])

        def grad_upsample_nearest3d(args):
            if len(args) != 2:
                raise R(
                    "nn.upsample_nearest3d ожидает input и scale_factor"
                )
            return _grad_operand(
                "upsample_nearest3d", args[0]
            ).upsample_nearest3d(args[1])

        def grad_upsample_bilinear2d(args):
            if len(args) not in (2, 3):
                raise R(
                    "nn.upsample_bilinear2d ожидает input, scale_factor, "
                    "align_corners?"
                )
            align_corners = args[2] if len(args) == 3 else False
            if not isinstance(align_corners, bool):
                raise R("nn.upsample_bilinear2d: align_corners должен быть bool")
            return _grad_operand(
                "upsample_bilinear2d", args[0]
            ).upsample_bilinear2d(args[1], align_corners)

        def grad_upsample_trilinear3d(args):
            if len(args) not in (2, 3):
                raise R(
                    "nn.upsample_trilinear3d ожидает input, scale_factor, "
                    "align_corners?"
                )
            align_corners = args[2] if len(args) == 3 else False
            if not isinstance(align_corners, bool):
                raise R("nn.upsample_trilinear3d: align_corners должен быть bool")
            return _grad_operand(
                "upsample_trilinear3d", args[0]
            ).upsample_trilinear3d(args[1], align_corners)

        def grad_max_pool3d(args):
            if len(args) not in (2, 3):
                raise R("nn.max_pool3d ожидает input, kernel_size и stride?")
            stride = args[2] if len(args) == 3 else None
            return _grad_operand("max_pool3d", args[0]).max_pool3d(
                args[1], stride
            )

        def grad_avg_pool3d(args):
            if len(args) not in (2, 3):
                raise R("nn.avg_pool3d ожидает input, kernel_size и stride?")
            stride = args[2] if len(args) == 3 else None
            return _grad_operand("avg_pool3d", args[0]).avg_pool3d(
                args[1], stride
            )

        def grad_max_pool1d(args):
            if len(args) not in (2, 3):
                raise R("nn.max_pool1d ожидает input, kernel_size и stride?")
            stride = args[2] if len(args) == 3 else None
            return _grad_operand("max_pool1d", args[0]).max_pool1d(
                args[1], stride
            )

        def grad_avg_pool1d(args):
            if len(args) not in (2, 3):
                raise R("nn.avg_pool1d ожидает input, kernel_size и stride?")
            stride = args[2] if len(args) == 3 else None
            return _grad_operand("avg_pool1d", args[0]).avg_pool1d(
                args[1], stride
            )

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

        def graph_conv_layer(args):
            if len(args) != 4:
                raise R(
                    "nn.graph_conv_layer ожидает input_size, output_size, "
                    "edge_sources и edge_targets"
                )
            in_dim, out_dim, edge_sources, edge_targets = args
            _positive_int("graph_conv_layer input_size", in_dim)
            _positive_int("graph_conv_layer output_size", out_dim)
            if (
                not isinstance(edge_sources, (list, tuple))
                or not isinstance(edge_targets, (list, tuple))
                or not edge_sources
                or len(edge_sources) != len(edge_targets)
            ):
                raise R(
                    "nn.graph_conv_layer: списки source/target рёбер "
                    "должны быть непустыми и одинаковой длины"
                )
            for node in list(edge_sources) + list(edge_targets):
                if (
                    not isinstance(node, int)
                    or isinstance(node, bool)
                    or node < 0
                ):
                    raise R(
                        "nn.graph_conv_layer: индексы узлов должны быть "
                        "неотрицательными целыми"
                    )
            layer = linear_layer([in_dim, out_dim])
            layer["kind"] = "graph_conv"
            layer["edge_sources"] = list(edge_sources)
            layer["edge_targets"] = list(edge_targets)
            return layer

        def embedding_layer(args):
            if len(args) != 2:
                raise R(
                    "nn.embedding_layer ожидает vocabulary_size и embedding_dim"
                )
            vocabulary_size, embedding_dim = args
            _positive_int("embedding_layer vocabulary_size", vocabulary_size)
            _positive_int("embedding_layer embedding_dim", embedding_dim)
            limit = _pymath.sqrt(3.0 / embedding_dim)
            array_module = _cupy_gpu_module()
            if array_module is not None:
                dtype = array_module.asarray(0.0).dtype
                weights = array_module.random.uniform(
                    -limit,
                    limit,
                    size=(vocabulary_size, embedding_dim),
                ).astype(dtype, copy=False)
            else:
                weights = [
                    [
                        (_pyrandom.random() * 2.0 - 1.0) * limit
                        for _ in range(embedding_dim)
                    ]
                    for _ in range(vocabulary_size)
                ]
            layer = DictValue()
            layer["kind"] = "embedding"
            layer["W"] = as_grad_tensor(weights, requires_grad=True)
            return layer

        def positional_encoding_layer(args):
            if len(args) != 2:
                raise R(
                    "nn.positional_encoding_layer ожидает max_length и embedding_dim"
                )
            max_length, embedding_dim = args
            _positive_int("positional_encoding_layer max_length", max_length)
            _positive_int(
                "positional_encoding_layer embedding_dim", embedding_dim
            )
            weights = []
            for position in range(max_length):
                row = []
                for feature in range(embedding_dim):
                    frequency = 10000.0 ** (
                        2.0 * (feature // 2) / embedding_dim
                    )
                    angle = position / frequency
                    row.append(
                        _pymath.sin(angle)
                        if feature % 2 == 0
                        else _pymath.cos(angle)
                    )
                weights.append(row)
            layer = DictValue()
            layer["kind"] = "positional_encoding"
            layer["W"] = as_grad_tensor(weights, requires_grad=False)
            return layer

        def _recurrent_parameter_names(kind):
            if kind == "rnn":
                return ("Wx", "Wh", "b")
            gates = ("i", "f", "g", "o") if kind == "lstm" else ("r", "z", "n")
            return tuple(
                name
                for gate in gates
                for name in (f"Wx_{gate}", f"Wh_{gate}", f"b_{gate}")
            )

        def _make_recurrent_cell(kind, input_size, hidden_size):
            layer = DictValue()
            layer["kind"] = kind
            layer["input_size"] = input_size
            layer["hidden_size"] = hidden_size
            gates = (None,) if kind == "rnn" else (
                ("i", "f", "g", "o") if kind == "lstm" else ("r", "z", "n")
            )
            for gate in gates:
                suffix = "" if gate is None else f"_{gate}"
                input_weights = _init_layer_weights(
                    input_size, hidden_size, "tanh"
                )
                recurrent_weights = _init_layer_weights(
                    hidden_size, hidden_size, "tanh"
                )
                layer[f"Wx{suffix}"] = as_grad_tensor(
                    input_weights["W"], requires_grad=True
                )
                layer[f"Wh{suffix}"] = as_grad_tensor(
                    recurrent_weights["W"], requires_grad=True
                )
                bias = input_weights["b"].data
                if kind == "lstm" and gate == "f":
                    bias = [1.0] * hidden_size
                layer[f"b{suffix}"] = as_grad_tensor(
                    bias, requires_grad=True
                )
            return layer

        def _make_recurrent_layer(args, kind):
            if len(args) not in (2, 3, 4, 5):
                raise R(
                    f"nn.{kind}_layer ожидает input_size, hidden_size, "
                    "num_layers?, bidirectional? и dropout?"
                )
            input_size, hidden_size = args[:2]
            num_layers = args[2] if len(args) >= 3 else 1
            bidirectional = args[3] if len(args) >= 4 else False
            dropout = args[4] if len(args) == 5 else 0.0
            _positive_int(f"{kind}_layer input_size", input_size)
            _positive_int(f"{kind}_layer hidden_size", hidden_size)
            _positive_int(f"{kind}_layer num_layers", num_layers)
            if not isinstance(bidirectional, bool):
                raise R(f"nn.{kind}_layer bidirectional должен быть bool")
            ensure_number(f"{kind}_layer dropout", dropout)
            if not _pymath.isfinite(float(dropout)) or dropout < 0.0 or dropout >= 1.0:
                raise R(f"nn.{kind}_layer dropout должен быть в диапазоне [0, 1)")
            direction_count = 2 if bidirectional else 1
            layer = DictValue()
            layer["kind"] = kind
            layer["input_size"] = input_size
            layer["hidden_size"] = hidden_size
            layer["num_layers"] = num_layers
            layer["bidirectional"] = bidirectional
            layer["dropout"] = float(dropout)
            layer["layers"] = []
            current_size = input_size
            for _ in range(num_layers):
                stage = DictValue()
                stage["directions"] = [
                    _make_recurrent_cell(kind, current_size, hidden_size)
                    for _ in range(direction_count)
                ]
                layer["layers"].append(stage)
                current_size = hidden_size * direction_count
            return layer

        def rnn_layer(args):
            return _make_recurrent_layer(args, "rnn")

        def lstm_layer(args):
            return _make_recurrent_layer(args, "lstm")

        def gru_layer(args):
            return _make_recurrent_layer(args, "gru")

        def conv2d_layer(args):
            if len(args) not in (3, 4, 5, 6):
                raise R(
                    "nn.conv2d_layer ожидает in_channels, out_channels, "
                    "kernel, stride?, padding?, groups?"
                )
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
            groups = args[5] if len(args) >= 6 else 1
            _positive_int("conv2d_layer stride", stride)
            _positive_int("conv2d_layer groups", groups)
            if not isinstance(padding, int) or isinstance(padding, bool) or padding < 0:
                raise R("nn.conv2d_layer: padding должен быть целым >= 0")
            if in_channels % groups != 0 or out_channels % groups != 0:
                raise R(
                    "nn.conv2d_layer: groups должны делить in_channels "
                    "и out_channels"
                )
            channels_per_group = in_channels // groups
            fan_in = channels_per_group * kernel_h * kernel_w
            limit = _pymath.sqrt(6.0 / fan_in)
            weights = [
                [
                    [
                        [(_pyrandom.random() * 2.0 - 1.0) * limit for _ in range(kernel_w)]
                        for _ in range(kernel_h)
                    ]
                    for _ in range(channels_per_group)
                ]
                for _ in range(out_channels)
            ]
            layer = DictValue()
            layer["kind"] = "conv2d"
            layer["W"] = as_grad_tensor(weights, requires_grad=True)
            layer["b"] = as_grad_tensor([0.0] * out_channels, requires_grad=True)
            layer["stride"] = stride
            layer["padding"] = padding
            layer["groups"] = groups
            return layer

        def conv_transpose2d_layer(args):
            if len(args) not in (3, 4, 5, 6):
                raise R(
                    "nn.conv_transpose2d_layer ожидает in_channels, "
                    "out_channels, kernel, stride?, padding?, output_padding?"
                )
            in_channels, out_channels, kernel = args[:3]
            _positive_int("conv_transpose2d_layer in_channels", in_channels)
            _positive_int("conv_transpose2d_layer out_channels", out_channels)
            if isinstance(kernel, int) and not isinstance(kernel, bool):
                kernel_h = kernel_w = kernel
            elif isinstance(kernel, list) and len(kernel) == 2:
                kernel_h, kernel_w = kernel
            else:
                raise R(
                    "nn.conv_transpose2d_layer: kernel должен быть числом "
                    "или [height, width]"
                )
            _positive_int("conv_transpose2d_layer kernel_h", kernel_h)
            _positive_int("conv_transpose2d_layer kernel_w", kernel_w)
            stride = args[3] if len(args) >= 4 else 1
            padding = args[4] if len(args) >= 5 else 0
            output_padding = args[5] if len(args) >= 6 else 0
            _positive_int("conv_transpose2d_layer stride", stride)
            if (
                not isinstance(padding, int) or isinstance(padding, bool)
                or padding < 0
            ):
                raise R(
                    "nn.conv_transpose2d_layer: padding должен быть целым >= 0"
                )
            if (
                not isinstance(output_padding, int)
                or isinstance(output_padding, bool)
                or output_padding < 0 or output_padding >= stride
            ):
                raise R(
                    "nn.conv_transpose2d_layer: output_padding должен быть "
                    "в диапазоне [0, stride)"
                )
            limit = _pymath.sqrt(
                6.0 / (in_channels * kernel_h * kernel_w)
            )
            weights = [
                [
                    [
                        [(_pyrandom.random() * 2.0 - 1.0) * limit
                         for _ in range(kernel_w)]
                        for _ in range(kernel_h)
                    ]
                    for _ in range(out_channels)
                ]
                for _ in range(in_channels)
            ]
            layer = DictValue()
            layer["kind"] = "conv_transpose2d"
            layer["W"] = as_grad_tensor(weights, requires_grad=True)
            layer["b"] = as_grad_tensor(
                [0.0] * out_channels, requires_grad=True
            )
            layer["stride"] = stride
            layer["padding"] = padding
            layer["output_padding"] = output_padding
            return layer

        def conv_transpose1d_layer(args):
            if len(args) not in (3, 4, 5, 6):
                raise R(
                    "nn.conv_transpose1d_layer ожидает in_channels, "
                    "out_channels, kernel, stride?, padding?, output_padding?"
                )
            in_channels, out_channels, kernel = args[:3]
            _positive_int("conv_transpose1d_layer in_channels", in_channels)
            _positive_int("conv_transpose1d_layer out_channels", out_channels)
            _positive_int("conv_transpose1d_layer kernel", kernel)
            stride = args[3] if len(args) >= 4 else 1
            padding = args[4] if len(args) >= 5 else 0
            output_padding = args[5] if len(args) >= 6 else 0
            _positive_int("conv_transpose1d_layer stride", stride)
            if (
                not isinstance(padding, int) or isinstance(padding, bool)
                or padding < 0
            ):
                raise R(
                    "nn.conv_transpose1d_layer: padding должен быть целым >= 0"
                )
            if (
                not isinstance(output_padding, int)
                or isinstance(output_padding, bool)
                or output_padding < 0 or output_padding >= stride
            ):
                raise R(
                    "nn.conv_transpose1d_layer: output_padding должен быть "
                    "в диапазоне [0, stride)"
                )
            limit = _pymath.sqrt(6.0 / (in_channels * kernel))
            weights = [
                [
                    [(_pyrandom.random() * 2.0 - 1.0) * limit
                     for _ in range(kernel)]
                    for _ in range(out_channels)
                ]
                for _ in range(in_channels)
            ]
            layer = DictValue()
            layer["kind"] = "conv_transpose1d"
            layer["W"] = as_grad_tensor(weights, requires_grad=True)
            layer["b"] = as_grad_tensor(
                [0.0] * out_channels, requires_grad=True
            )
            layer["stride"] = stride
            layer["padding"] = padding
            layer["output_padding"] = output_padding
            return layer

        def conv_transpose3d_layer(args):
            if len(args) not in (3, 4, 5, 6):
                raise R(
                    "nn.conv_transpose3d_layer ожидает in_channels, "
                    "out_channels, kernel, stride?, padding?, output_padding?"
                )
            in_channels, out_channels, kernel = args[:3]
            _positive_int("conv_transpose3d_layer in_channels", in_channels)
            _positive_int("conv_transpose3d_layer out_channels", out_channels)
            if isinstance(kernel, int) and not isinstance(kernel, bool):
                kernel_d = kernel_h = kernel_w = kernel
            elif isinstance(kernel, list) and len(kernel) == 3:
                kernel_d, kernel_h, kernel_w = kernel
            else:
                raise R(
                    "nn.conv_transpose3d_layer: kernel должен быть числом "
                    "или [depth, height, width]"
                )
            _positive_int("conv_transpose3d_layer kernel_d", kernel_d)
            _positive_int("conv_transpose3d_layer kernel_h", kernel_h)
            _positive_int("conv_transpose3d_layer kernel_w", kernel_w)
            stride = args[3] if len(args) >= 4 else 1
            padding = args[4] if len(args) >= 5 else 0
            output_padding = args[5] if len(args) >= 6 else 0
            _positive_int("conv_transpose3d_layer stride", stride)
            if (
                not isinstance(padding, int) or isinstance(padding, bool)
                or padding < 0
            ):
                raise R(
                    "nn.conv_transpose3d_layer: padding должен быть целым >= 0"
                )
            if (
                not isinstance(output_padding, int)
                or isinstance(output_padding, bool)
                or output_padding < 0 or output_padding >= stride
            ):
                raise R(
                    "nn.conv_transpose3d_layer: output_padding должен быть "
                    "в диапазоне [0, stride)"
                )
            fan_in = in_channels * kernel_d * kernel_h * kernel_w
            limit = _pymath.sqrt(6.0 / fan_in)
            weights = [
                [
                    [
                        [
                            [(_pyrandom.random() * 2.0 - 1.0) * limit
                             for _ in range(kernel_w)]
                            for _ in range(kernel_h)
                        ]
                        for _ in range(kernel_d)
                    ]
                    for _ in range(out_channels)
                ]
                for _ in range(in_channels)
            ]
            layer = DictValue()
            layer["kind"] = "conv_transpose3d"
            layer["W"] = as_grad_tensor(weights, requires_grad=True)
            layer["b"] = as_grad_tensor(
                [0.0] * out_channels, requires_grad=True
            )
            layer["stride"] = stride
            layer["padding"] = padding
            layer["output_padding"] = output_padding
            return layer

        def conv1d_layer(args):
            if len(args) not in (3, 4, 5, 6):
                raise R(
                    "nn.conv1d_layer ожидает in_channels, out_channels, "
                    "kernel, stride?, padding?, dilation?"
                )
            in_channels, out_channels, kernel_size = args[:3]
            _positive_int("conv1d_layer in_channels", in_channels)
            _positive_int("conv1d_layer out_channels", out_channels)
            _positive_int("conv1d_layer kernel", kernel_size)
            stride = args[3] if len(args) >= 4 else 1
            padding = args[4] if len(args) >= 5 else 0
            dilation = args[5] if len(args) >= 6 else 1
            _positive_int("conv1d_layer stride", stride)
            _positive_int("conv1d_layer dilation", dilation)
            if (
                not isinstance(padding, int) or isinstance(padding, bool)
                or padding < 0
            ):
                raise R("nn.conv1d_layer: padding должен быть целым >= 0")
            fan_in = in_channels * kernel_size
            limit = _pymath.sqrt(6.0 / fan_in)
            weights = [
                [
                    [(_pyrandom.random() * 2.0 - 1.0) * limit
                     for _ in range(kernel_size)]
                    for _ in range(in_channels)
                ]
                for _ in range(out_channels)
            ]
            layer = DictValue()
            layer["kind"] = "conv1d"
            layer["W"] = as_grad_tensor(weights, requires_grad=True)
            layer["b"] = as_grad_tensor([0.0] * out_channels, requires_grad=True)
            layer["stride"] = stride
            layer["padding"] = padding
            layer["dilation"] = dilation
            return layer

        def conv3d_layer(args):
            if len(args) not in (3, 4, 5):
                raise R(
                    "nn.conv3d_layer ожидает in_channels, out_channels, "
                    "kernel, stride?, padding?"
                )
            in_channels, out_channels, kernel = args[:3]
            _positive_int("conv3d_layer in_channels", in_channels)
            _positive_int("conv3d_layer out_channels", out_channels)
            if isinstance(kernel, int) and not isinstance(kernel, bool):
                kernel_d = kernel_h = kernel_w = kernel
            elif isinstance(kernel, list) and len(kernel) == 3:
                kernel_d, kernel_h, kernel_w = kernel
            else:
                raise R(
                    "nn.conv3d_layer: kernel должен быть числом или "
                    "[depth, height, width]"
                )
            _positive_int("conv3d_layer kernel_depth", kernel_d)
            _positive_int("conv3d_layer kernel_height", kernel_h)
            _positive_int("conv3d_layer kernel_width", kernel_w)
            stride = args[3] if len(args) >= 4 else 1
            padding = args[4] if len(args) >= 5 else 0
            _positive_int("conv3d_layer stride", stride)
            if (
                not isinstance(padding, int) or isinstance(padding, bool)
                or padding < 0
            ):
                raise R("nn.conv3d_layer: padding должен быть целым >= 0")
            fan_in = in_channels * kernel_d * kernel_h * kernel_w
            limit = _pymath.sqrt(6.0 / fan_in)
            weights = [
                [
                    [
                        [
                            [(_pyrandom.random() * 2.0 - 1.0) * limit
                             for _ in range(kernel_w)]
                            for _ in range(kernel_h)
                        ]
                        for _ in range(kernel_d)
                    ]
                    for _ in range(in_channels)
                ]
                for _ in range(out_channels)
            ]
            layer = DictValue()
            layer["kind"] = "conv3d"
            layer["W"] = as_grad_tensor(weights, requires_grad=True)
            layer["b"] = as_grad_tensor(
                [0.0] * out_channels, requires_grad=True
            )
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
            if len(args) not in (1, 2, 3, 4):
                raise R(
                    "nn.self_attention_layer ожидает embed_dim, heads?, "
                    "causal?, rotary?"
                )
            features = args[0]
            heads = args[1] if len(args) >= 2 else 1
            causal = args[2] if len(args) >= 3 else False
            rotary = args[3] if len(args) >= 4 else False
            _positive_int("self_attention_layer", features)
            _positive_int("self_attention_layer heads", heads)
            if features % heads:
                raise R(
                    "nn.self_attention_layer: embed_dim должен делиться на heads"
                )
            if not isinstance(causal, bool):
                raise R("nn.self_attention_layer: causal должен быть bool")
            if not isinstance(rotary, bool):
                raise R("nn.self_attention_layer: rotary должен быть bool")
            if rotary and (features // heads) % 2:
                raise R(
                    "nn.self_attention_layer: rotary требует чётную "
                    "размерность каждого head"
                )
            limit = _pymath.sqrt(3.0 / features)
            layer = DictValue()
            layer["kind"] = "self_attention"
            layer["heads"] = heads
            layer["causal"] = causal
            layer["rotary"] = rotary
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

        def cross_attention_layer(args):
            if len(args) not in (2, 3, 4):
                raise R(
                    "nn.cross_attention_layer ожидает query_dim, context_dim, "
                    "heads?, causal?"
                )
            query_features, context_features = args[:2]
            heads = args[2] if len(args) >= 3 else 1
            causal = args[3] if len(args) >= 4 else False
            _positive_int("cross_attention_layer query_dim", query_features)
            _positive_int("cross_attention_layer context_dim", context_features)
            _positive_int("cross_attention_layer heads", heads)
            if query_features % heads:
                raise R(
                    "nn.cross_attention_layer: query_dim должен делиться на heads"
                )
            if not isinstance(causal, bool):
                raise R("nn.cross_attention_layer: causal должен быть bool")
            limit = _pymath.sqrt(3.0 / max(query_features, context_features))
            layer = DictValue()
            layer["kind"] = "cross_attention"
            layer["query_dim"] = query_features
            layer["context_dim"] = context_features
            layer["heads"] = heads
            layer["causal"] = causal
            projection_shapes = {
                "q": query_features,
                "k": context_features,
                "v": context_features,
                "o": query_features,
            }
            for projection, input_features in projection_shapes.items():
                layer[f"W{projection}"] = as_grad_tensor([
                    [
                        (_pyrandom.random() * 2.0 - 1.0) * limit
                        for _ in range(query_features)
                    ]
                    for _ in range(input_features)
                ], requires_grad=True)
                layer[f"b{projection}"] = as_grad_tensor(
                    [0.0] * query_features, requires_grad=True
                )
            return layer

        def self_attention_forward(args):
            if len(args) not in (2, 3):
                raise R(
                    "nn.self_attention_forward ожидает layer, sequence, "
                    "padding_mask?"
                )
            layer, source = args[:2]
            if (
                not isinstance(layer, DictValue)
                or "kind" not in layer
                or layer["kind"] != "self_attention"
            ):
                raise R("nn.self_attention_forward ожидает self-attention layer")
            sequence = _grad_operand("self_attention_forward", source)
            padding_mask = args[2] if len(args) == 3 else None
            weights = [layer[f"W{name}"] for name in ("q", "k", "v", "o")]
            biases = [layer[f"b{name}"] for name in ("q", "k", "v", "o")]
            if padding_mask is None:
                return sequence.multihead_attention(
                    weights,
                    biases,
                    layer["heads"],
                    layer["causal"],
                    rotary=(
                        layer["rotary"] if "rotary" in layer else False
                    ),
                )
            return sequence.multihead_attention(
                weights,
                biases,
                layer["heads"],
                layer["causal"],
                key_padding_mask=padding_mask,
                query_padding_mask=padding_mask,
                rotary=(
                    layer["rotary"] if "rotary" in layer else False
                ),
            )

        def cross_attention_forward(args):
            if len(args) < 3 or len(args) > 5:
                raise R(
                    "nn.cross_attention_forward ожидает layer, query, context, "
                    "key_padding_mask?, query_padding_mask?"
                )
            layer, query_source, context_source = args[:3]
            if (
                not isinstance(layer, DictValue)
                or "kind" not in layer
                or layer["kind"] != "cross_attention"
            ):
                raise R("nn.cross_attention_forward ожидает cross-attention layer")
            query = _grad_operand("cross_attention_forward", query_source)
            context = _grad_operand("cross_attention_forward", context_source)
            key_padding_mask = args[3] if len(args) >= 4 else None
            query_padding_mask = args[4] if len(args) >= 5 else None
            weights = [layer[f"W{name}"] for name in ("q", "k", "v", "o")]
            biases = [layer[f"b{name}"] for name in ("q", "k", "v", "o")]
            if query.shape()[-1] != layer["query_dim"]:
                raise R(
                    "nn.cross_attention_forward: query feature size не совпадает"
                )
            if context.shape()[-1] != layer["context_dim"]:
                raise R(
                    "nn.cross_attention_forward: context feature size не совпадает"
                )
            return query.multihead_cross_attention(
                context,
                weights,
                biases,
                heads=layer["heads"],
                key_padding_mask=key_padding_mask,
                query_padding_mask=query_padding_mask,
                causal=layer["causal"],
            )

        def _self_attention_step(layer, token, cache=None, active_mask=None):
            if (
                not isinstance(layer, DictValue)
                or "kind" not in layer
                or layer["kind"] != "self_attention"
                or not layer["causal"]
            ):
                raise R(
                    "KV-cache требует causal self-attention layer"
                )
            value = _grad_operand("self_attention_step", token)
            shape = value.shape()
            if len(shape) == 1:
                batch_size = 1
                input_rank = 1
                token_rows = [value.data]
            elif len(shape) == 2:
                batch_size, features = shape
                input_rank = 2
                token_rows = value.data
            elif len(shape) == 3 and shape[1] == 1:
                batch_size, _, features = shape
                input_rank = 3
                token_rows = [row[0] for row in value.data]
            else:
                raise R(
                    "nn.self_attention_step ожидает [features], [batch, features] "
                    "или [batch, 1, features]"
                )
            if active_mask is None:
                active_rows = [True] * batch_size
            elif isinstance(active_mask, bool):
                if batch_size != 1:
                    raise R(
                        "nn.self_attention_step: bool active_mask допустим "
                        "только для batch=1"
                    )
                active_rows = [active_mask]
            else:
                if isinstance(active_mask, Tensor):
                    active_mask = active_mask.to_list()
                if (
                    not isinstance(active_mask, list)
                    or len(active_mask) != batch_size
                    or any(type(value) is not bool for value in active_mask)
                ):
                    raise R(
                        "nn.self_attention_step: active_mask должен быть "
                        "bool или bool-вектором [batch]"
                    )
                active_rows = list(active_mask)
            token_count = len(token_rows)
            features = len(token_rows[0]) if token_count else 0
            heads = layer["heads"]
            rotary = layer["rotary"] if "rotary" in layer else False
            if not isinstance(rotary, bool):
                raise R("nn.self_attention_step: rotary должен быть bool")
            if (
                not token_count
                or features <= 0
                or features % heads
                or layer["Wq"].shape() != [features, features]
            ):
                raise R(
                    "nn.self_attention_step: размер token не совпадает с "
                    "embed_dim attention layer"
                )
            if any(
                layer[f"W{name}"].shape() != [features, features]
                or layer[f"b{name}"].shape() != [features]
                for name in ("q", "k", "v", "o")
            ):
                raise R("nn.self_attention_step: некорректные проекции attention")
            if cache is None:
                key_sequences = [[] for _ in range(batch_size)]
                value_sequences = [[] for _ in range(batch_size)]
                lengths = [0] * batch_size
                previous_native_keys = None
                previous_native_values = None
            else:
                if (
                    not isinstance(cache, DictValue)
                    or any(
                        key not in cache
                        for key in (
                            "kind", "layer_id", "heads", "features",
                            "batch_size", "length", "keys", "values",
                        )
                    )
                    or cache["kind"] != "uray-kv-cache-v1"
                    or cache["layer_id"] != id(layer)
                    or cache["heads"] != heads
                    or cache["features"] != features
                    or cache["batch_size"] != batch_size
                    or not isinstance(cache["length"], int)
                    or isinstance(cache["length"], bool)
                    or cache["length"] < 0
                ):
                    raise R(
                        "nn.self_attention_step: cache несовместим с layer/token"
                    )
                key_sequences = [sequence[:] for sequence in cache["keys"]]
                value_sequences = [sequence[:] for sequence in cache["values"]]
                lengths = (
                    list(cache["lengths"])
                    if "lengths" in cache
                    else [cache["length"]] * batch_size
                )
                previous_native_keys = (
                    cache["native_keys"] if "native_keys" in cache else None
                )
                previous_native_values = (
                    cache["native_values"] if "native_values" in cache else None
                )
                if (
                    len(key_sequences) != batch_size
                    or len(value_sequences) != batch_size
                    or len(lengths) != batch_size
                    or any(
                        not isinstance(length, int)
                        or isinstance(length, bool)
                        or length < 0
                        for length in lengths
                    )
                ):
                    raise R("nn.self_attention_step: повреждён KV-cache")
                for batch_index in range(batch_size):
                    key_shape = Tensor._shape_list(key_sequences[batch_index])
                    value_shape = Tensor._shape_list(value_sequences[batch_index])
                    if (
                        len(key_sequences[batch_index])
                        != len(value_sequences[batch_index])
                        or len(key_sequences[batch_index])
                        != lengths[batch_index]
                        or (
                            lengths[batch_index] > 0
                            and (
                                key_shape
                                != [lengths[batch_index], features]
                                or value_shape
                                != [lengths[batch_index], features]
                            )
                        )
                    ):
                        raise R("nn.self_attention_step: повреждён KV-cache")

            if get_backend() == "gpu" and get_numpy() is not None:
                array_module = get_numpy()
                token_array = array_module.asarray(value._data, dtype=float)
                if input_rank == 1:
                    token_array = token_array[None, :]
                elif input_rank == 3:
                    token_array = token_array[:, 0, :]
                weight_arrays = {
                    name: array_module.asarray(
                        layer[f"W{name}"]._data, dtype=float
                    )
                    for name in ("q", "k", "v", "o")
                }
                bias_arrays = {
                    name: array_module.asarray(
                        layer[f"b{name}"]._data, dtype=float
                    )
                    for name in ("q", "k", "v", "o")
                }
                old_lengths = list(lengths)
                key_sequences = [
                    (
                        array_module.asarray(sequence, dtype=float).reshape(
                            (-1, features)
                        )
                        if len(sequence)
                        else array_module.empty((0, features), dtype=float)
                    )
                    for sequence in key_sequences
                ]
                value_sequences = [
                    (
                        array_module.asarray(sequence, dtype=float).reshape(
                            (-1, features)
                        )
                        if len(sequence)
                        else array_module.empty((0, features), dtype=float)
                    )
                    for sequence in value_sequences
                ]
                projected = {
                    name: token_array @ weight_arrays[name] + bias_arrays[name]
                    for name in ("q", "k", "v")
                }
                depth = features // heads
                if rotary and depth % 2:
                    raise R(
                        "nn.self_attention_step: rotary требует чётную "
                        "размерность каждого head"
                    )

                def rotate_step_rows(rows):
                    if not rotary:
                        return rows
                    values = rows.reshape(batch_size, heads, depth)
                    positions = array_module.asarray(
                        old_lengths, dtype=float
                    )[:, None]
                    frequencies = 1.0 / (
                        10000.0 ** (
                            array_module.arange(depth // 2, dtype=float)
                            * 2.0 / depth
                        )
                    )
                    angles = positions * frequencies[None, :]
                    cosine = array_module.cos(angles)[:, None, :]
                    sine = array_module.sin(angles)[:, None, :]
                    even = values[..., 0::2]
                    odd = values[..., 1::2]
                    rotated = array_module.empty_like(values)
                    rotated[..., 0::2] = even * cosine - odd * sine
                    rotated[..., 1::2] = even * sine + odd * cosine
                    return rotated.reshape(batch_size, features)

                projected["q"] = rotate_step_rows(projected["q"])
                projected["k"] = rotate_step_rows(projected["k"])
                key_sequences = [
                    array_module.concatenate(
                        (sequence, projected["k"][batch_index:batch_index + 1]),
                        axis=0,
                    )
                    if active_rows[batch_index] else sequence
                    for batch_index, sequence in enumerate(key_sequences)
                ]
                value_sequences = [
                    array_module.concatenate(
                        (sequence, projected["v"][batch_index:batch_index + 1]),
                        axis=0,
                    )
                    if active_rows[batch_index] else sequence
                    for batch_index, sequence in enumerate(value_sequences)
                ]
                new_lengths = [
                    old_lengths[index] + (1 if active_rows[index] else 0)
                    for index in range(batch_size)
                ]
                scale = 1.0 / _pymath.sqrt(depth)
                max_length = max(new_lengths) if new_lengths else 0
                if max_length == 0:
                    output_array = array_module.zeros(
                        (batch_size, features), dtype=float
                    )
                else:
                    key_array = array_module.zeros(
                        (batch_size, max_length, features), dtype=float
                    )
                    value_array = array_module.zeros_like(key_array)
                    for batch_index, sequence_length in enumerate(
                        new_lengths
                    ):
                        if sequence_length:
                            key_array[batch_index, :sequence_length] = (
                                key_sequences[batch_index]
                            )
                            value_array[batch_index, :sequence_length] = (
                                value_sequences[batch_index]
                            )
                    key_heads = key_array.reshape(
                        batch_size, max_length, heads, depth
                    ).transpose(0, 2, 1, 3)
                    value_heads = value_array.reshape(
                        batch_size, max_length, heads, depth
                    ).transpose(0, 2, 1, 3)
                    query_heads = projected["q"].reshape(
                        batch_size, heads, 1, depth
                    )
                    scores = (
                        query_heads
                        @ key_heads.transpose(0, 1, 3, 2)
                    ) * scale
                    key_is_valid = (
                        array_module.arange(max_length)[None, :]
                        < array_module.asarray(new_lengths)[:, None]
                    )
                    key_mask = key_is_valid[:, None, None, :]
                    scores = array_module.where(
                        key_mask, scores, -array_module.inf
                    )
                    maximum = array_module.max(
                        scores, axis=-1, keepdims=True
                    )
                    maximum = array_module.where(
                        array_module.isfinite(maximum), maximum, 0.0
                    )
                    exponentials = array_module.where(
                        key_mask, array_module.exp(scores - maximum), 0.0
                    )
                    probabilities = exponentials / array_module.maximum(
                        array_module.sum(
                            exponentials, axis=-1, keepdims=True
                        ),
                        1e-30,
                    )
                    context_rows = probabilities @ value_heads
                    merged = context_rows.transpose(
                        0, 2, 1, 3
                    ).reshape(batch_size, 1, features)
                    output_array = (
                        merged @ weight_arrays["o"] + bias_arrays["o"]
                    )[:, 0, :]
                active_array = array_module.asarray(
                    active_rows, dtype=bool
                )[:, None]
                output_array = array_module.where(
                    active_array, output_array, 0.0
                )
                if input_rank == 1:
                    output_data = output_array[0]
                elif input_rank == 2:
                    output_data = output_array
                else:
                    output_data = output_array[:, None, :]
                new_cache = DictValue()
                new_cache["kind"] = "uray-kv-cache-v1"
                new_cache["layer_id"] = id(layer)
                new_cache["heads"] = heads
                new_cache["features"] = features
                new_cache["batch_size"] = batch_size
                new_cache["length"] = max(new_lengths) if new_lengths else 0
                new_cache["lengths"] = new_lengths
                new_cache["keys"] = key_sequences
                new_cache["values"] = value_sequences
                return Tensor(output_data), new_cache

            native = get_native()
            if (
                not all(active_rows)
                or len(set(lengths)) > 1
            ):
                native = None
            projected = {}
            if native is not None:
                projection_input = [
                    [token_rows[batch_index]]
                    for batch_index in range(batch_size)
                ]
                for name in ("q", "k", "v"):
                    projected_buffer = native.linear_project_rows(
                        projection_input,
                        layer[f"W{name}"].data,
                        layer[f"b{name}"].data,
                    )
                    projected[name] = [
                        batch[0] for batch in projected_buffer.to_nested()
                    ]
            else:
                for name in ("q", "k", "v"):
                    weights = layer[f"W{name}"].data
                    biases = layer[f"b{name}"].data
                    projected[name] = [
                        [
                            sum(token_rows[batch_index][row]
                                * weights[row][column]
                                for row in range(features))
                            + biases[column]
                            for column in range(features)
                        ]
                        for batch_index in range(batch_size)
                    ]
            past_key_sequences = key_sequences
            past_value_sequences = value_sequences
            old_lengths = list(lengths)
            key_sequences = [
                (
                    sequence + [projected["k"][batch_index]]
                    if active_rows[batch_index]
                    else sequence
                )
                for batch_index, sequence in enumerate(past_key_sequences)
            ]
            value_sequences = [
                (
                    sequence + [projected["v"][batch_index]]
                    if active_rows[batch_index]
                    else sequence
                )
                for batch_index, sequence in enumerate(past_value_sequences)
            ]
            lengths = [
                old_lengths[index] + (1 if active_rows[index] else 0)
                for index in range(batch_size)
            ]
            depth = features // heads
            if rotary and depth % 2:
                raise R(
                    "nn.self_attention_step: rotary требует чётную "
                    "размерность каждого head"
                )
            if rotary:
                for batch_index in range(batch_size):
                    if not active_rows[batch_index]:
                        continue
                    position = old_lengths[batch_index]
                    for head in range(heads):
                        start = head * depth
                        for pair_index in range(depth // 2):
                            angle = position / (
                                10000.0 ** (2.0 * pair_index / depth)
                            )
                            cosine = _pymath.cos(angle)
                            sine = _pymath.sin(angle)
                            index = start + 2 * pair_index
                            for name in ("q", "k"):
                                row = projected[name][batch_index]
                                first = row[index]
                                second = row[index + 1]
                                row[index] = (
                                    first * cosine - second * sine
                                )
                                row[index + 1] = (
                                    first * sine + second * cosine
                                )
            scale = 1.0 / _pymath.sqrt(depth)
            native_keys = None
            native_values = None
            if native is not None:
                old_length = old_lengths[0]
                sequence_length = lengths[0]
                past_native_keys = (
                    previous_native_keys
                    if isinstance(previous_native_keys, NativeTensorBuffer)
                    and previous_native_keys.shape
                    == (batch_size, old_length, features)
                    else past_key_sequences if old_length else None
                )
                past_native_values = (
                    previous_native_values
                    if isinstance(previous_native_values, NativeTensorBuffer)
                    and previous_native_values.shape
                    == (batch_size, old_length, features)
                    else past_value_sequences if old_length else None
                )
                native_keys = native.append_attention_cache(
                    past_native_keys,
                    projected["k"],
                    batch_size,
                    old_length,
                    features,
                )
                native_values = native.append_attention_cache(
                    past_native_values,
                    projected["v"],
                    batch_size,
                    old_length,
                    features,
                )
                output_rows = native.incremental_attention_forward(
                    projected["q"],
                    native_keys,
                    native_values,
                    [[False] * sequence_length for _ in range(batch_size)],
                    layer["Wo"].data,
                    layer["bo"].data,
                    heads,
                )
            else:
                output_rows = []
                for batch_index in range(batch_size):
                    if not active_rows[batch_index]:
                        output_rows.append([0.0] * features)
                        continue
                    context_row = [0.0] * features
                    for head in range(heads):
                        start = head * depth
                        query_head = projected["q"][batch_index][start:start + depth]
                        key_heads = [
                            key[start:start + depth]
                            for key in key_sequences[batch_index]
                        ]
                        value_heads = [
                            row[start:start + depth]
                            for row in value_sequences[batch_index]
                        ]
                        scores = [
                            sum(query_head[index] * key[index] for index in range(depth))
                            * scale
                            for key in key_heads
                        ]
                        maximum = max(scores)
                        probabilities = [
                            _pymath.exp(score - maximum) for score in scores
                        ]
                        probability_sum = sum(probabilities)
                        if not probability_sum or not _pymath.isfinite(probability_sum):
                            raise R("nn.self_attention_step: softmax стал неустойчивым")
                        probabilities = [
                            probability / probability_sum
                            for probability in probabilities
                        ]
                        for feature_index in range(depth):
                            context_row[start + feature_index] = sum(
                                probabilities[position]
                                * value_heads[position][feature_index]
                                for position in range(len(probabilities))
                            )
                    output_weights = layer["Wo"].data
                    output_bias = layer["bo"].data
                    output_rows.append([
                        sum(
                            context_row[row] * output_weights[row][column]
                            for row in range(features)
                        ) + output_bias[column]
                        for column in range(features)
                    ])

            new_cache = DictValue()
            new_cache["kind"] = "uray-kv-cache-v1"
            new_cache["layer_id"] = id(layer)
            new_cache["heads"] = heads
            new_cache["features"] = features
            new_cache["batch_size"] = batch_size
            new_cache["length"] = max(lengths) if lengths else 0
            new_cache["lengths"] = lengths
            new_cache["keys"] = key_sequences
            new_cache["values"] = value_sequences
            if native_keys is not None:
                new_cache["native_keys"] = native_keys
                new_cache["native_values"] = native_values
            if input_rank == 1:
                output_data = output_rows[0]
            elif input_rank == 2:
                output_data = output_rows
            else:
                output_data = [[row] for row in output_rows]
            return Tensor(output_data), new_cache

        def self_attention_step(args):
            if len(args) < 2 or len(args) > 4:
                raise R(
                    "nn.self_attention_step ожидает layer, token, cache? "
                    "и active_mask?"
                )
            cache = None
            active_mask = None
            for optional in args[2:]:
                if isinstance(optional, DictValue):
                    if cache is not None:
                        raise R("nn.self_attention_step: cache передан дважды")
                    cache = optional
                elif active_mask is None:
                    active_mask = optional
                else:
                    raise R(
                        "nn.self_attention_step: active_mask передан дважды"
                    )
            output, cache = _self_attention_step(
                args[0], args[1], cache, active_mask
            )
            result = DictValue()
            result["output"] = output
            result["cache"] = cache
            return result

        def transformer_block_step(args):
            if len(args) < 2 or len(args) > 4:
                raise R(
                    "nn.transformer_block_step ожидает block, token, cache? "
                    "и active_mask?"
                )
            block = args[0]
            if (
                not isinstance(block, DictValue)
                or "kind" not in block
                or block["kind"] != "transformer_block"
            ):
                raise R("nn.transformer_block_step ожидает transformer_block")
            if not block["attention"]["causal"]:
                raise R(
                    "nn.transformer_block_step требует causal=true"
                )
            token = _grad_operand("transformer_block_step", args[1])
            cache = None
            active_mask = None
            for optional in args[2:]:
                if isinstance(optional, DictValue):
                    if cache is not None:
                        raise R(
                            "nn.transformer_block_step: cache передан дважды"
                        )
                    cache = optional
                elif active_mask is None:
                    active_mask = optional
                else:
                    raise R(
                        "nn.transformer_block_step: active_mask передан дважды"
                    )
            normalized = token.layer_norm(
                block["norm1"]["gamma"],
                block["norm1"]["beta"],
                block["norm1"]["epsilon"],
            )
            attended, cache = _self_attention_step(
                block["attention"],
                normalized,
                cache,
                active_mask,
            )
            residual = token.add(as_grad_tensor(attended))
            normalized = residual.layer_norm(
                block["norm2"]["gamma"],
                block["norm2"]["beta"],
                block["norm2"]["epsilon"],
            )
            feed_forward = _forward_layer_list(
                block["ff_layers"], normalized, training=False
            )
            output = residual.add(feed_forward)
            result = DictValue()
            result["output"] = Tensor(output.data)
            result["cache"] = cache
            return result

        def _cross_attention_step(
            layer, query_sequence, context_source, key_padding_mask=None,
            cache=None,
        ):
            if (
                not isinstance(layer, DictValue)
                or "kind" not in layer
                or layer["kind"] != "cross_attention"
            ):
                raise R("cross-attention step ожидает cross_attention layer")
            query = _grad_operand("cross_attention_step query", query_sequence)
            context = _grad_operand(
                "cross_attention_step context", context_source
            )
            query_shape = query.shape()
            context_shape = context.shape()
            if len(query_shape) not in (2, 3) or len(context_shape) not in (2, 3):
                raise R(
                    "cross_attention_step ожидает query/context ранга 2 или 3"
                )
            if (len(query_shape) == 3) != (len(context_shape) == 3):
                raise R(
                    "cross_attention_step требует одинаковый batch rank"
                )
            if len(query_shape) == 2:
                query_length, query_dim = query_shape
                batch_size = 1
                query_batches = [query.data]
                context_length, context_dim = context_shape
                context_batches = [context.data]
                output_rank = 2
            else:
                batch_size, query_length, query_dim = query_shape
                context_batch, context_length, context_dim = context_shape
                if batch_size != context_batch:
                    raise R(
                        "cross_attention_step: batch query/context не совпадают"
                    )
                query_batches = query.data
                context_batches = context.data
                output_rank = 3
            if (
                query_length != 1
                or query_dim != layer["query_dim"]
                or context_dim != layer["context_dim"]
                or context_length <= 0
            ):
                raise R(
                    "cross_attention_step: размер token/context не совпадает "
                    "с cross-attention layer"
                )
            heads = layer["heads"]
            if query_dim % heads:
                raise R("cross_attention_step: query_dim не делится на heads")
            for name, input_dim in (
                ("q", query_dim), ("k", context_dim), ("v", context_dim),
                ("o", query_dim),
            ):
                if (
                    layer[f"W{name}"].shape() != [input_dim, query_dim]
                    or layer[f"b{name}"].shape() != [query_dim]
                ):
                    raise R(
                        f"cross_attention_step: некорректные проекции {name}"
                    )

            array_backend = (
                get_numpy() if get_backend() == "gpu" else None
            )
            native = None if array_backend is not None else get_native()
            if cache is None:
                key_sequences = [[] for _ in range(batch_size)]
                value_sequences = [[] for _ in range(batch_size)]
                native_keys = None
                native_values = None
                if array_backend is not None:
                    pass
                elif native is not None:
                    native_keys = native.linear_project_rows(
                        context_batches, layer["Wk"].data, layer["bk"].data
                    )
                    native_values = native.linear_project_rows(
                        context_batches, layer["Wv"].data, layer["bv"].data
                    )
                    key_sequences = native_keys.to_nested()
                    value_sequences = native_values.to_nested()
                else:
                    for batch_index in range(batch_size):
                        for name, sequences in (
                            ("k", key_sequences), ("v", value_sequences)
                        ):
                            weight = layer[f"W{name}"].data
                            bias = layer[f"b{name}"].data
                            sequences[batch_index] = [
                                [
                                    sum(
                                        context_batches[batch_index][row][feature]
                                        * weight[feature][column]
                                        for feature in range(context_dim)
                                    ) + bias[column]
                                    for column in range(query_dim)
                                ]
                                for row in range(context_length)
                            ]
            else:
                if (
                    not isinstance(cache, DictValue)
                    or any(
                        key not in cache
                        for key in (
                            "kind", "layer_id", "context_ref", "heads",
                            "query_dim", "context_dim", "batch_size",
                            "length", "keys", "values",
                        )
                    )
                    or cache["kind"] != "uray-cross-kv-cache-v1"
                    or cache["layer_id"] != id(layer)
                    or cache["context_ref"] is not context_source
                    or cache["heads"] != heads
                    or cache["query_dim"] != query_dim
                    or cache["context_dim"] != context_dim
                    or cache["batch_size"] != batch_size
                    or not isinstance(cache["length"], int)
                    or isinstance(cache["length"], bool)
                    or cache["length"] != context_length
                ):
                    raise R(
                        "cross_attention_step: cache несовместим с layer/context"
                    )
                # Cached encoder projections are immutable across decoder steps.
                key_sequences = cache["keys"]
                value_sequences = cache["values"]
                native_keys = (
                    cache["native_keys"] if "native_keys" in cache else None
                )
                native_values = (
                    cache["native_values"] if "native_values" in cache else None
                )
                if (
                    len(key_sequences) != batch_size
                    or len(value_sequences) != batch_size
                    or any(
                        Tensor._shape_list(key_sequences[index])
                        != [context_length, query_dim]
                        or Tensor._shape_list(value_sequences[index])
                        != [context_length, query_dim]
                        for index in range(batch_size)
                    )
                ):
                    raise R("cross_attention_step: повреждён K/V cache")

            mask_rows = _padding_mask_rows(
                key_padding_mask,
                batch_size,
                context_length,
                "context_key_padding_mask",
            )
            if mask_rows is None:
                mask_rows = [
                    [False] * context_length for _ in range(batch_size)
                ]
            depth = query_dim // heads
            scale = 1.0 / _pymath.sqrt(depth)
            if array_backend is not None:
                array_module = array_backend
                if any(all(mask_row) for mask_row in mask_rows):
                    raise R(
                        "cross_attention_step: для query нет доступных key"
                    )
                query_array = array_module.asarray(
                    query._data, dtype=float
                )
                context_array = array_module.asarray(
                    context._data, dtype=float
                )
                if output_rank == 2:
                    query_array = query_array[None, :, :]
                    context_array = context_array[None, :, :]
                weight_arrays = {
                    name: array_module.asarray(
                        layer[f"W{name}"]._data, dtype=float
                    )
                    for name in ("q", "k", "v", "o")
                }
                bias_arrays = {
                    name: array_module.asarray(
                        layer[f"b{name}"]._data, dtype=float
                    )
                    for name in ("q", "k", "v", "o")
                }
                if cache is None:
                    key_array = (
                        context_array @ weight_arrays["k"]
                        + bias_arrays["k"]
                    )
                    value_array = (
                        context_array @ weight_arrays["v"]
                        + bias_arrays["v"]
                    )
                else:
                    key_array = array_module.stack([
                        array_module.asarray(sequence, dtype=float)
                        for sequence in cache["keys"]
                    ])
                    value_array = array_module.stack([
                        array_module.asarray(sequence, dtype=float)
                        for sequence in cache["values"]
                    ])
                query_array = (
                    query_array @ weight_arrays["q"] + bias_arrays["q"]
                )
                query_heads = query_array.reshape(
                    batch_size, 1, heads, depth
                ).transpose(0, 2, 1, 3)
                key_heads = key_array.reshape(
                    batch_size, context_length, heads, depth
                ).transpose(0, 2, 1, 3)
                value_heads = value_array.reshape(
                    batch_size, context_length, heads, depth
                ).transpose(0, 2, 1, 3)
                scores = (
                    query_heads @ key_heads.transpose(0, 1, 3, 2)
                ) * scale
                mask_array = array_module.asarray(
                    mask_rows, dtype=bool
                )[:, None, None, :]
                scores = array_module.where(
                    mask_array, -array_module.inf, scores
                )
                scores = scores - array_module.max(
                    scores, axis=-1, keepdims=True
                )
                probabilities = array_module.exp(scores)
                probabilities = probabilities / array_module.sum(
                    probabilities, axis=-1, keepdims=True
                )
                context_heads = probabilities @ value_heads
                merged = context_heads.transpose(
                    0, 2, 1, 3
                ).reshape(batch_size, 1, query_dim)
                output_array = (
                    merged @ weight_arrays["o"] + bias_arrays["o"]
                )
                new_cache = DictValue()
                new_cache["kind"] = "uray-cross-kv-cache-v1"
                new_cache["layer_id"] = id(layer)
                new_cache["context_ref"] = context_source
                new_cache["heads"] = heads
                new_cache["query_dim"] = query_dim
                new_cache["context_dim"] = context_dim
                new_cache["batch_size"] = batch_size
                new_cache["length"] = context_length
                new_cache["keys"] = [
                    key_array[index] for index in range(batch_size)
                ]
                new_cache["values"] = [
                    value_array[index] for index in range(batch_size)
                ]
                output_data = (
                    output_array[0] if output_rank == 2 else output_array
                )
                return Tensor(output_data), new_cache

            q_weight = layer["Wq"].data
            q_bias = layer["bq"].data
            output_weight = layer["Wo"].data
            output_bias = layer["bo"].data
            if native is not None:
                query_buffer = native.linear_project_rows(
                    [
                        [query_batches[batch_index][0]]
                        for batch_index in range(batch_size)
                    ],
                    q_weight,
                    q_bias,
                )
                projected_queries = [
                    rows[0] for rows in query_buffer.to_nested()
                ]
                if native_keys is None:
                    native_keys = NativeTensorBuffer.from_nested(
                        key_sequences,
                        [batch_size, context_length, query_dim],
                    )
                if native_values is None:
                    native_values = NativeTensorBuffer.from_nested(
                        value_sequences,
                        [batch_size, context_length, query_dim],
                    )
                output_batches = native.incremental_attention_forward(
                    projected_queries,
                    native_keys,
                    native_values,
                    mask_rows,
                    output_weight,
                    output_bias,
                    heads,
                )
            else:
                projected_queries = []
                for batch_index in range(batch_size):
                    projected_queries.append([
                        sum(
                            query_batches[batch_index][0][feature]
                            * q_weight[feature][column]
                            for feature in range(query_dim)
                        ) + q_bias[column]
                        for column in range(query_dim)
                    ])
                output_batches = []
                for batch_index in range(batch_size):
                    projected_query = projected_queries[batch_index]
                    merged = [0.0] * query_dim
                    for head in range(heads):
                        offset = head * depth
                        scores = [
                            sum(
                                projected_query[offset + feature]
                                * key[offset + feature]
                                for feature in range(depth)
                            ) * scale
                            for key in key_sequences[batch_index]
                        ]
                        allowed = [
                            not mask_rows[batch_index][key_index]
                            for key_index in range(context_length)
                        ]
                        if not any(allowed):
                            raise R(
                                "cross_attention_step: для query нет доступных key"
                            )
                        for key_index, is_allowed in enumerate(allowed):
                            if not is_allowed:
                                scores[key_index] = -1e30
                        maximum = max(scores)
                        probabilities = [
                            _pymath.exp(score - maximum) for score in scores
                        ]
                        total = sum(probabilities)
                        if not total or not _pymath.isfinite(total):
                            raise R(
                                "cross_attention_step: softmax стал неустойчивым"
                            )
                        probabilities = [
                            value / total for value in probabilities
                        ]
                        for feature in range(depth):
                            merged[offset + feature] = sum(
                                probabilities[key_index]
                                * value_sequences[batch_index][key_index][offset + feature]
                                for key_index in range(context_length)
                            )
                    output_batches.append([
                        sum(
                            merged[row] * output_weight[row][column]
                            for row in range(query_dim)
                        ) + output_bias[column]
                        for column in range(query_dim)
                    ])

            new_cache = DictValue()
            new_cache["kind"] = "uray-cross-kv-cache-v1"
            new_cache["layer_id"] = id(layer)
            new_cache["context_ref"] = context_source
            new_cache["heads"] = heads
            new_cache["query_dim"] = query_dim
            new_cache["context_dim"] = context_dim
            new_cache["batch_size"] = batch_size
            new_cache["length"] = context_length
            new_cache["keys"] = key_sequences
            new_cache["values"] = value_sequences
            if native_keys is not None:
                new_cache["native_keys"] = native_keys
                new_cache["native_values"] = native_values
            output_data = (
                [output_batches[0]]
                if output_rank == 2 else [[row] for row in output_batches]
            )
            return Tensor(output_data), new_cache

        def _run_transformer_decoder_block_step(
            block, token, context, context_key_padding_mask=None, cache=None,
            active_mask=None,
        ):
            if (
                not isinstance(block, DictValue)
                or "kind" not in block
                or block["kind"] != "transformer_decoder_block"
            ):
                raise R(
                    "transformer_decoder_block_step ожидает "
                    "transformer_decoder_block"
                )
            if not block["self_attention"]["causal"]:
                raise R(
                    "transformer_decoder_block_step требует causal=true"
                )
            source = _grad_operand("transformer_decoder_block_step", token)
            shape = source.shape()
            if len(shape) == 1:
                input_rank = 1
                token_sequence = source.reshape([1, shape[0]])
            elif len(shape) == 2:
                input_rank = 2
                token_sequence = source.reshape([shape[0], 1, shape[1]])
            elif len(shape) == 3 and shape[1] == 1:
                input_rank = 3
                token_sequence = source
            else:
                raise R(
                    "transformer_decoder_block_step ожидает token [features], "
                    "[batch, features] или [batch, 1, features]"
                )

            normalized = token_sequence.layer_norm(
                block["norm1"]["gamma"],
                block["norm1"]["beta"],
                block["norm1"]["epsilon"],
            )
            self_cache = None
            cross_cache = None
            if cache is not None:
                if (
                    not isinstance(cache, DictValue)
                    or any(
                        key not in cache
                        for key in (
                            "kind", "layer_id", "length",
                            "self_cache", "cross_cache",
                        )
                    )
                    or cache["kind"] != "uray-encoder-decoder-block-cache-v1"
                    or cache["layer_id"] != id(block)
                ):
                    raise R(
                        "transformer_decoder_block_step: cache несовместим с block"
                    )
                self_cache = cache["self_cache"]
                cross_cache = cache["cross_cache"]
            self_attended, next_cache = _self_attention_step(
                block["self_attention"], normalized, self_cache, active_mask
            )
            residual = token_sequence.add(as_grad_tensor(self_attended))
            normalized = residual.layer_norm(
                block["norm2"]["gamma"],
                block["norm2"]["beta"],
                block["norm2"]["epsilon"],
            )
            cross_attended, next_cross_cache = _cross_attention_step(
                block["cross_attention"],
                normalized,
                context,
                context_key_padding_mask,
                cross_cache,
            )
            residual = residual.add(as_grad_tensor(cross_attended))
            normalized = residual.layer_norm(
                block["norm3"]["gamma"],
                block["norm3"]["beta"],
                block["norm3"]["epsilon"],
            )
            feed_forward = _forward_layer_list(
                block["ff_layers"], normalized, training=False
            )
            output = residual.add(feed_forward)
            if input_rank == 1:
                output_data = output.select(0, axis=0).data
            elif input_rank == 2:
                output_data = output.select(0, axis=1).data
            else:
                output_data = output.data
            block_cache = DictValue()
            block_cache["kind"] = "uray-encoder-decoder-block-cache-v1"
            block_cache["layer_id"] = id(block)
            block_cache["length"] = next_cache["length"]
            block_cache["self_cache"] = next_cache
            block_cache["cross_cache"] = next_cross_cache
            return Tensor(output_data), block_cache

        def transformer_decoder_block_step(args):
            if len(args) < 3 or len(args) > 6:
                raise R(
                    "nn.transformer_decoder_block_step ожидает block, token, "
                    "context, context_key_padding_mask?, cache? и active_mask?"
                )
            block, token, context = args[:3]
            token_shape = _grad_operand(
                "transformer_decoder_block_step", token
            ).shape()
            batch_size = token_shape[0] if len(token_shape) >= 2 else 1
            context_shape = _grad_operand(
                "transformer_decoder_block_step context", context
            ).shape()
            context_length = (
                context_shape[1] if len(context_shape) == 3
                else context_shape[0] if len(context_shape) == 2
                else None
            )
            context_mask = None
            cache = None
            active_mask = None
            optionals = args[3:]
            if optionals:
                if isinstance(optionals[0], DictValue):
                    cache = optionals[0]
                else:
                    optional_mask = optionals[0]
                    mask_values = (
                        optional_mask.to_list()
                        if isinstance(optional_mask, Tensor)
                        else optional_mask
                    )
                    if isinstance(mask_values, bool):
                        active_mask = mask_values
                    elif (
                        isinstance(mask_values, list)
                        and mask_values
                        and all(type(value) is bool for value in mask_values)
                        and len(mask_values) == batch_size
                        and context_length != batch_size
                    ):
                        active_mask = list(mask_values)
                    else:
                        context_mask = optional_mask
            if len(optionals) >= 2:
                if isinstance(optionals[1], DictValue):
                    if cache is not None:
                        raise R("decoder block step: cache передан дважды")
                    cache = optionals[1]
                elif optionals[1] is not None and active_mask is None:
                    active_mask = optionals[1]
                elif optionals[1] is not None:
                    raise R(
                        "decoder block step: active_mask передан дважды"
                    )
            if len(optionals) == 3:
                if optionals[2] is None:
                    raise R("decoder block step: active_mask не может быть None")
                active_mask = optionals[2]
            output, next_cache = _run_transformer_decoder_block_step(
                block, token, context, context_mask, cache, active_mask
            )
            result = DictValue()
            result["output"] = output
            result["cache"] = next_cache
            return result

        def encoder_decoder_step(args):
            if len(args) < 3 or len(args) > 6:
                raise R(
                    "nn.encoder_decoder_step ожидает model, token, context, "
                    "context_key_padding_mask?, cache? и active_mask?"
                )
            model, token_source, context = args[:3]
            if (
                not isinstance(model, DictValue)
                or "kind" not in model
                or model["kind"] != "sequential"
                or not isinstance(model["layers"], list)
            ):
                raise R("nn.encoder_decoder_step ожидает nn.sequential модель")
            layers = model["layers"]
            token_value = _grad_operand(
                "encoder_decoder_step", token_source
            )
            token_shape = token_value.shape()
            if layers and layers[0]["kind"] == "embedding" and len(token_shape) == 1:
                batch_size = token_shape[0]
            elif len(token_shape) >= 2:
                batch_size = token_shape[0]
            else:
                batch_size = 1
            context_shape = _grad_operand(
                "encoder_decoder_step context", context
            ).shape()
            context_length = (
                context_shape[1] if len(context_shape) == 3
                else context_shape[0] if len(context_shape) == 2
                else None
            )
            context_mask = None
            cache = None
            active_mask = None
            optionals = args[3:]
            if optionals:
                if isinstance(optionals[0], DictValue):
                    cache = optionals[0]
                else:
                    optional_mask = optionals[0]
                    mask_values = (
                        optional_mask.to_list()
                        if isinstance(optional_mask, Tensor)
                        else optional_mask
                    )
                    if isinstance(mask_values, bool):
                        active_mask = mask_values
                    elif (
                        isinstance(mask_values, list)
                        and mask_values
                        and all(type(value) is bool for value in mask_values)
                        and len(mask_values) == batch_size
                        and context_length != batch_size
                    ):
                        active_mask = list(mask_values)
                    else:
                        context_mask = optional_mask
            if len(optionals) >= 2:
                if isinstance(optionals[1], DictValue):
                    if cache is not None:
                        raise R("nn.encoder_decoder_step: cache передан дважды")
                    cache = optionals[1]
                elif optionals[1] is not None:
                    active_mask = optionals[1]
            if len(optionals) == 3:
                if optionals[2] is None:
                    raise R(
                        "nn.encoder_decoder_step: active_mask не может быть None"
                    )
                active_mask = optionals[2]
            block_count = 0
            for layer in layers:
                if not isinstance(layer, DictValue) or "kind" not in layer:
                    raise R("nn.encoder_decoder_step: некорректный слой")
                kind = layer["kind"]
                if kind == "transformer_decoder_block":
                    if not layer["self_attention"]["causal"]:
                        raise R(
                            "nn.encoder_decoder_step требует causal decoder blocks"
                        )
                    block_count += 1
                elif kind not in (
                    "embedding", "positional_encoding", "linear",
                    "activation", "layer_norm", "dropout",
                ):
                    raise R(
                        "nn.encoder_decoder_step не поддерживает "
                        f"layer kind {kind!r}"
                    )
            if block_count == 0:
                raise R(
                    "nn.encoder_decoder_step требует хотя бы один "
                    "transformer_decoder_block"
                )
            output = token_value
            if active_mask is None:
                active_rows = [True] * batch_size
            elif isinstance(active_mask, bool):
                if batch_size != 1:
                    raise R(
                        "nn.encoder_decoder_step: bool active_mask допустим "
                        "только для batch=1"
                    )
                active_rows = [active_mask]
            else:
                if isinstance(active_mask, Tensor):
                    active_mask = active_mask.to_list()
                if (
                    not isinstance(active_mask, list)
                    or len(active_mask) != batch_size
                    or any(type(value) is not bool for value in active_mask)
                ):
                    raise R(
                        "nn.encoder_decoder_step: active_mask должен быть "
                        "bool-вектором [batch]"
                    )
                active_rows = list(active_mask)
            if cache is None:
                positions = [0] * batch_size
                block_caches = [None] * block_count
            else:
                if (
                    not isinstance(cache, DictValue)
                    or any(
                        key not in cache
                        for key in (
                            "kind", "model_id", "position", "block_caches"
                        )
                    )
                    or cache["kind"] != "uray-encoder-decoder-cache-v1"
                    or cache["model_id"] != id(model)
                    or not isinstance(cache["position"], int)
                    or isinstance(cache["position"], bool)
                    or cache["position"] < 0
                    or not isinstance(cache["block_caches"], list)
                    or len(cache["block_caches"]) != block_count
                ):
                    raise R(
                        "nn.encoder_decoder_step: cache несовместим с model"
                    )
                positions = (
                    list(cache["positions"])
                    if "positions" in cache
                    else [cache["position"]] * batch_size
                )
                if (
                    len(positions) != batch_size
                    or any(
                        not isinstance(position, int)
                        or isinstance(position, bool)
                        or position < 0
                        for position in positions
                    )
                ):
                    raise R(
                        "nn.encoder_decoder_step: positions повреждены"
                    )
                block_caches = cache["block_caches"]

            updated_caches = []
            block_index = 0
            for layer in layers:
                kind = layer["kind"]
                if kind == "embedding":
                    output = layer["W"].embedding(output)
                elif kind == "positional_encoding":
                    table = layer["W"]
                    if any(
                        position >= table.shape()[0]
                        for position in positions
                    ):
                        raise R(
                            "nn.encoder_decoder_step: position превысила "
                            "max_length positional_encoding"
                        )
                    if len(output.shape()) == 1:
                        position_values = table.select(
                            positions[0], axis=0
                        )
                    elif get_backend() == "gpu" and get_numpy() is not None:
                        position_indices = get_numpy().asarray(
                            positions, dtype=int
                        )
                        position_values = as_grad_tensor(
                            get_numpy().take(
                                table._data, position_indices, axis=0
                            )
                        )
                    else:
                        position_values = as_grad_tensor([
                            table.select(position, axis=0).data
                            for position in positions
                        ])
                    output = output.add(position_values)
                elif kind == "transformer_decoder_block":
                    block_cache = block_caches[block_index]
                    block_output, next_cache = _run_transformer_decoder_block_step(
                        layer,
                        output,
                        context,
                        context_mask,
                        block_cache,
                        active_rows,
                    )
                    block_index += 1
                    updated_caches.append(next_cache)
                    output = as_grad_tensor(block_output)
                else:
                    output = _forward_layer_list(
                        [layer], output, training=False
                    )
            new_cache = DictValue()
            new_cache["kind"] = "uray-encoder-decoder-cache-v1"
            new_cache["model_id"] = id(model)
            next_positions = [
                positions[index] + (1 if active_rows[index] else 0)
                for index in range(batch_size)
            ]
            new_cache["position"] = max(next_positions) if next_positions else 0
            new_cache["positions"] = next_positions
            new_cache["block_caches"] = updated_caches
            result = DictValue()
            result["output"] = Tensor(output.data)
            result["cache"] = new_cache
            return result

        def transformer_decoder_step(args):
            if len(args) < 2 or len(args) > 4:
                raise R(
                    "nn.transformer_decoder_step ожидает model, token, "
                    "cache? и active_mask?"
                )
            model, token_source = args[:2]
            cache = None
            active_mask = None
            for optional in args[2:]:
                if isinstance(optional, DictValue):
                    if cache is not None:
                        raise R(
                            "nn.transformer_decoder_step: cache передан дважды"
                        )
                    cache = optional
                elif active_mask is None:
                    active_mask = optional
                else:
                    raise R(
                        "nn.transformer_decoder_step: active_mask передан дважды"
                    )
            if (
                not isinstance(model, DictValue)
                or "kind" not in model
                or model["kind"] != "sequential"
                or not isinstance(model["layers"], list)
            ):
                raise R(
                    "nn.transformer_decoder_step ожидает nn.sequential модель"
                )
            layers = model["layers"]
            attention_count = 0
            for layer in layers:
                if not isinstance(layer, DictValue) or "kind" not in layer:
                    raise R("nn.transformer_decoder_step: некорректный слой")
                kind = layer["kind"]
                if kind == "self_attention":
                    if not layer["causal"]:
                        raise R(
                            "transformer_decoder_step требует causal "
                            "self-attention"
                        )
                    attention_count += 1
                elif kind == "transformer_block":
                    if not layer["attention"]["causal"]:
                        raise R(
                            "transformer_decoder_step требует causal "
                            "Transformer-блоки"
                        )
                    attention_count += 1
                elif kind == "transformer_decoder_block":
                    raise R(
                        "transformer_decoder_step пока не поддерживает "
                        "encoder-decoder block с context; используй "
                        "nn.forward_layers или multi-input trainer"
                    )
                elif kind not in (
                    "embedding", "positional_encoding", "linear",
                    "activation", "layer_norm", "dropout",
                ):
                    raise R(
                        "nn.transformer_decoder_step пока не поддерживает "
                        f"layer kind {kind!r}"
                    )
            if attention_count == 0:
                raise R(
                    "nn.transformer_decoder_step требует хотя бы один "
                    "causal attention layer"
                )

            token_value = _grad_operand(
                "transformer_decoder_step", token_source
            )
            token_shape = token_value.shape()
            first_kind = layers[0]["kind"] if layers else None
            if first_kind == "embedding" and len(token_shape) == 1:
                batch_size = token_shape[0]
            elif len(token_shape) >= 2:
                batch_size = token_shape[0]
            else:
                batch_size = 1
            if active_mask is None:
                active_rows = [True] * batch_size
            elif isinstance(active_mask, bool):
                if batch_size != 1:
                    raise R(
                        "nn.transformer_decoder_step: bool active_mask "
                        "допустим только для batch=1"
                    )
                active_rows = [active_mask]
            else:
                if isinstance(active_mask, Tensor):
                    active_mask = active_mask.to_list()
                if (
                    not isinstance(active_mask, list)
                    or len(active_mask) != batch_size
                    or any(type(value) is not bool for value in active_mask)
                ):
                    raise R(
                        "nn.transformer_decoder_step: active_mask должен "
                        "быть bool-вектором [batch]"
                    )
                active_rows = list(active_mask)

            if cache is None:
                positions = [0] * batch_size
                attention_caches = [None] * attention_count
            else:
                if (
                    not isinstance(cache, DictValue)
                    or any(
                        key not in cache
                        for key in (
                            "kind", "model_id", "position", "attention_caches"
                        )
                    )
                    or cache["kind"] != "uray-transformer-cache-v1"
                    or cache["model_id"] != id(model)
                    or not isinstance(cache["position"], int)
                    or isinstance(cache["position"], bool)
                    or cache["position"] < 0
                    or not isinstance(cache["attention_caches"], list)
                    or len(cache["attention_caches"]) != attention_count
                ):
                    raise R(
                        "nn.transformer_decoder_step: cache несовместим с model"
                    )
                positions = (
                    list(cache["positions"])
                    if "positions" in cache
                    else [cache["position"]] * batch_size
                )
                if (
                    len(positions) != batch_size
                    or any(
                        not isinstance(position, int)
                        or isinstance(position, bool)
                        or position < 0
                        for position in positions
                    )
                ):
                    raise R(
                        "nn.transformer_decoder_step: positions повреждены"
                    )
                attention_caches = cache["attention_caches"]

            output = token_value
            updated_caches = []
            attention_index = 0
            for layer in layers:
                kind = layer["kind"]
                if kind == "embedding":
                    output = layer["W"].embedding(output)
                elif kind == "positional_encoding":
                    table = layer["W"]
                    if any(
                        position >= table.shape()[0]
                        for position in positions
                    ):
                        raise R(
                            "nn.transformer_decoder_step: position превысила "
                            "max_length positional_encoding"
                        )
                    if len(output.shape()) == 1:
                        position_values = table.select(
                            positions[0], axis=0
                        )
                    elif get_backend() == "gpu" and get_numpy() is not None:
                        position_indices = get_numpy().asarray(
                            positions, dtype=int
                        )
                        position_values = as_grad_tensor(
                            get_numpy().take(
                                table._data, position_indices, axis=0
                            )
                        )
                    else:
                        position_values = as_grad_tensor([
                            table.select(position, axis=0).data
                            for position in positions
                        ])
                    output = output.add(position_values)
                elif kind == "self_attention":
                    result, next_cache = _self_attention_step(
                        layer,
                        output,
                        attention_caches[attention_index],
                        active_rows,
                    )
                    attention_index += 1
                    updated_caches.append(next_cache)
                    output = as_grad_tensor(result)
                elif kind == "transformer_block":
                    block_cache = attention_caches[attention_index]
                    step_result = transformer_block_step(
                        [layer, output, block_cache, active_rows]
                    )
                    attention_index += 1
                    updated_caches.append(step_result["cache"])
                    output = as_grad_tensor(step_result["output"])
                else:
                    output = _forward_layer_list(
                        [layer], output, training=False
                    )

            new_cache = DictValue()
            new_cache["kind"] = "uray-transformer-cache-v1"
            new_cache["model_id"] = id(model)
            next_positions = [
                positions[index] + (1 if active_rows[index] else 0)
                for index in range(batch_size)
            ]
            new_cache["position"] = max(next_positions) if next_positions else 0
            new_cache["positions"] = next_positions
            new_cache["attention_caches"] = updated_caches
            result = DictValue()
            result["output"] = Tensor(output.data)
            result["cache"] = new_cache
            return result

        def generate_tokens(args):
            if len(args) < 3 or len(args) > 7:
                raise R(
                    "nn.generate_tokens ожидает model, prompt, "
                    "max_new_tokens, eos_token?, temperature?, top_k? и top_p?"
                )
            model, prompt, max_new_tokens = args[:3]
            eos_token = args[3] if len(args) >= 4 else None
            temperature = args[4] if len(args) >= 5 else 0.0
            top_k = args[5] if len(args) >= 6 else 0
            top_p = args[6] if len(args) >= 7 else 1.0
            if (
                not isinstance(model, DictValue)
                or "kind" not in model
                or model["kind"] != "sequential"
                or "layers" not in model
                or not model["layers"]
                or not isinstance(model["layers"][0], DictValue)
                or "kind" not in model["layers"][0]
                or model["layers"][0]["kind"] != "embedding"
            ):
                raise R(
                    "nn.generate_tokens требует sequential decoder, "
                    "начинающийся с embedding_layer"
                )
            if (
                not isinstance(max_new_tokens, int)
                or isinstance(max_new_tokens, bool)
                or max_new_tokens < 0
            ):
                raise R(
                    "nn.generate_tokens: max_new_tokens должен быть "
                    "неотрицательным целым числом"
                )
            if eos_token is not None and (
                not isinstance(eos_token, int)
                or isinstance(eos_token, bool)
                or eos_token < 0
            ):
                raise R(
                    "nn.generate_tokens: eos_token должен быть "
                    "неотрицательным целым числом"
                )
            if (
                not isinstance(temperature, (int, float))
                or isinstance(temperature, bool)
                or not _pymath.isfinite(temperature)
                or temperature < 0
            ):
                raise R(
                    "nn.generate_tokens: temperature должен быть "
                    "неотрицательным конечным числом"
                )
            if (
                not isinstance(top_k, int)
                or isinstance(top_k, bool)
                or top_k < 0
            ):
                raise R(
                    "nn.generate_tokens: top_k должен быть "
                    "неотрицательным целым числом"
                )
            if (
                not isinstance(top_p, (int, float))
                or isinstance(top_p, bool)
                or not _pymath.isfinite(top_p)
                or not 0 < top_p <= 1
            ):
                raise R(
                    "nn.generate_tokens: top_p должен быть в интервале (0, 1]"
                )
            if isinstance(prompt, Tensor):
                prompt = prompt.to_list()
            if not isinstance(prompt, list) or not prompt:
                raise R(
                    "nn.generate_tokens: prompt должен быть непустым "
                    "token-вектором или batch token-векторов"
                )
            if isinstance(prompt[0], list):
                prompts = [list(sequence) for sequence in prompt]
            else:
                prompts = [list(prompt)]
            if not prompts or any(not sequence for sequence in prompts):
                raise R("nn.generate_tokens: каждый prompt должен быть непустым")
            for sequence in prompts:
                if any(
                    not isinstance(token, int)
                    or isinstance(token, bool)
                    or token < 0
                    for token in sequence
                ):
                    raise R(
                        "nn.generate_tokens: prompt содержит некорректный "
                        "token id"
                    )

            batch_size = len(prompts)
            cache = None
            gpu_sampling = (
                get_backend() == "gpu" and get_numpy() is not None
            )
            array_module = get_numpy() if gpu_sampling else None
            last_logits = None if gpu_sampling else [None] * batch_size
            for position in range(max(len(sequence) for sequence in prompts)):
                active = [
                    position < len(sequence) for sequence in prompts
                ]
                tokens = [
                    sequence[position] if active[index] else 0
                    for index, sequence in enumerate(prompts)
                ]
                result = transformer_decoder_step(
                    [model, tokens, cache, active]
                )
                cache = result["cache"]
                if gpu_sampling:
                    rows = array_module.asarray(
                        result["output"]._data, dtype=float
                    )
                    if (
                        rows.ndim != 2
                        or rows.shape[0] != batch_size
                        or rows.shape[1] <= 0
                    ):
                        raise R(
                            "nn.generate_tokens: decoder должен вернуть logits "
                            "с формой [batch, vocabulary]"
                        )
                    if last_logits is None:
                        last_logits = array_module.zeros_like(rows)
                    active_array = array_module.asarray(
                        active, dtype=bool
                    )[:, None]
                    last_logits = array_module.where(
                        active_array, rows, last_logits
                    )
                else:
                    rows = result["output"].to_list()
                    if (
                        len(rows) != batch_size
                        or any(not isinstance(row, list) or not row for row in rows)
                        or (
                            rows
                            and any(len(row) != len(rows[0]) for row in rows)
                        )
                    ):
                        raise R(
                            "nn.generate_tokens: decoder должен вернуть logits "
                            "с формой [batch, vocabulary]"
                        )
                    for index, is_active in enumerate(active):
                        if is_active:
                            last_logits[index] = rows[index]
            vocabulary_size = (
                int(last_logits.shape[1])
                if gpu_sampling else len(last_logits[0])
            )
            if eos_token is not None and eos_token >= vocabulary_size:
                raise R(
                    "nn.generate_tokens: eos_token превышает размер словаря "
                    "выходной модели"
                )

            def select_token(row):
                if temperature == 0:
                    return max(
                        range(len(row)), key=lambda token_id: row[token_id]
                    )
                maximum = max(row)
                try:
                    scores = [
                        (value - maximum) / temperature for value in row
                    ]
                except OverflowError:
                    raise R(
                        "nn.generate_tokens: temperature слишком мала для logits"
                    )
                if any(_pymath.isnan(score) for score in scores):
                    raise R(
                        "nn.generate_tokens: temperature создала "
                        "некорректные sampling logits"
                    )
                candidates = sorted(
                    range(len(scores)),
                    key=lambda token_id: scores[token_id],
                    reverse=True,
                )
                if top_k:
                    candidates = candidates[:top_k]
                candidate_max = max(
                    scores[token_id] for token_id in candidates
                )
                probabilities = [
                    _pymath.exp(scores[token_id] - candidate_max)
                    for token_id in candidates
                ]
                total = sum(probabilities)
                if not total or not _pymath.isfinite(total):
                    raise R(
                        "nn.generate_tokens: sampling softmax неустойчив"
                    )
                probabilities = [
                    probability / total for probability in probabilities
                ]
                if top_p < 1:
                    kept_candidates = []
                    kept_probabilities = []
                    cumulative = 0.0
                    for token_id, probability in zip(
                        candidates, probabilities
                    ):
                        kept_candidates.append(token_id)
                        kept_probabilities.append(probability)
                        cumulative += probability
                        if cumulative >= top_p:
                            break
                    candidates = kept_candidates
                    probabilities = kept_probabilities
                draw = _pyrandom.random() * sum(probabilities)
                cumulative = 0.0
                for token_id, probability in zip(candidates, probabilities):
                    cumulative += probability
                    if draw < cumulative:
                        return token_id
                return candidates[-1]

            def select_gpu_tokens(logits):
                finite_logits = array_module.all(
                    array_module.isfinite(logits), axis=1
                )
                if temperature == 0:
                    selected = array_module.argmax(logits, axis=1)
                    packet = array_module.stack((
                        selected.astype(array_module.int64),
                        finite_logits.astype(array_module.int64),
                    ), axis=1).tolist()
                    if any(not row[1] for row in packet):
                        raise R(
                            "nn.generate_tokens: logits содержат "
                            "некорректные значения"
                        )
                    return [row[0] for row in packet]
                scores = (
                    logits - array_module.max(logits, axis=1, keepdims=True)
                ) / temperature
                finite_scores = array_module.all(
                    array_module.isfinite(scores), axis=1
                )
                scores = scores - array_module.max(
                    scores, axis=1, keepdims=True
                )
                probabilities = array_module.exp(scores)
                probabilities = probabilities / array_module.sum(
                    probabilities, axis=1, keepdims=True
                )
                if top_k:
                    count = min(top_k, vocabulary_size)
                    top_indices = array_module.argpartition(
                        scores, -count, axis=1
                    )[:, -count:]
                    top_mask = array_module.zeros_like(
                        probabilities, dtype=bool
                    )
                    rows_index = array_module.arange(batch_size)[:, None]
                    top_mask[rows_index, top_indices] = True
                    probabilities = array_module.where(
                        top_mask, probabilities, 0.0
                    )
                if top_p < 1:
                    order = array_module.argsort(
                        probabilities, axis=1
                    )[:, ::-1]
                    sorted_probabilities = array_module.take_along_axis(
                        probabilities, order, axis=1
                    )
                    cumulative = array_module.cumsum(
                        sorted_probabilities, axis=1
                    )
                    keep_sorted = (
                        cumulative - sorted_probabilities
                    ) < top_p
                    keep_mask = array_module.zeros_like(
                        probabilities, dtype=bool
                    )
                    rows_index = array_module.arange(batch_size)[:, None]
                    keep_mask[rows_index, order] = keep_sorted
                    probabilities = array_module.where(
                        keep_mask, probabilities, 0.0
                    )
                totals = array_module.sum(
                    probabilities, axis=1, keepdims=True
                )
                stable_totals = (
                    array_module.isfinite(totals[:, 0])
                    & (totals[:, 0] > 0.0)
                )
                probabilities = probabilities / array_module.where(
                    totals > 0.0, totals, 1.0
                )
                draws = array_module.random.random((batch_size, 1))
                cumulative = array_module.cumsum(probabilities, axis=1)
                cumulative[:, -1] = 1.0
                selected = array_module.argmax(
                    draws <= cumulative, axis=1
                )
                packet = array_module.stack((
                    selected.astype(array_module.int64),
                    finite_logits.astype(array_module.int64),
                    finite_scores.astype(array_module.int64),
                    stable_totals.astype(array_module.int64),
                ), axis=1).tolist()
                for row in packet:
                    if not row[1]:
                        raise R(
                            "nn.generate_tokens: logits содержат "
                            "некорректные значения"
                        )
                    if not row[2]:
                        raise R(
                            "nn.generate_tokens: temperature слишком мала "
                            "для logits"
                        )
                    if not row[3]:
                        raise R(
                            "nn.generate_tokens: sampling softmax неустойчив"
                        )
                return [row[0] for row in packet]

            generated = [[] for _ in prompts]
            finished = [False] * batch_size
            for _ in range(max_new_tokens):
                active = [not value for value in finished]
                if not any(active):
                    break
                if gpu_sampling:
                    sampled = select_gpu_tokens(last_logits)
                    next_tokens = [
                        sampled[index] if is_active else 0
                        for index, is_active in enumerate(active)
                    ]
                else:
                    next_tokens = []
                    for index, is_active in enumerate(active):
                        if not is_active:
                            next_tokens.append(0)
                            continue
                        row = last_logits[index]
                        if (
                            not isinstance(row, list)
                            or not row
                            or any(
                                not isinstance(value, (int, float))
                                or isinstance(value, bool)
                                or not _pymath.isfinite(value)
                                for value in row
                            )
                        ):
                            raise R(
                                "nn.generate_tokens: logits содержат некорректные "
                                "значения"
                            )
                        next_tokens.append(select_token(row))
                result = transformer_decoder_step(
                    [model, next_tokens, cache, active]
                )
                cache = result["cache"]
                if gpu_sampling:
                    next_rows = array_module.asarray(
                        result["output"]._data, dtype=float
                    )
                    active_array = array_module.asarray(
                        active, dtype=bool
                    )[:, None]
                    last_logits = array_module.where(
                        active_array, next_rows, last_logits
                    )
                else:
                    next_rows = result["output"].to_list()
                for index, is_active in enumerate(active):
                    if not is_active:
                        continue
                    token_id = next_tokens[index]
                    generated[index].append(token_id)
                    if eos_token is not None and token_id == eos_token:
                        finished[index] = True
                    elif not gpu_sampling:
                        last_logits[index] = next_rows[index]

            output = DictValue()
            output["tokens"] = generated
            output["finished"] = finished
            output["cache"] = cache
            return output

        def generate_beam_tokens(args):
            if len(args) < 4 or len(args) > 6:
                raise R(
                    "nn.generate_beam_tokens ожидает model, prompt, "
                    "max_new_tokens, beam_width, eos_token? и length_penalty?"
                )
            model, prompt, max_new_tokens, beam_width = args[:4]
            eos_token = args[4] if len(args) >= 5 else None
            length_penalty = args[5] if len(args) >= 6 else 0.0
            if (
                not isinstance(max_new_tokens, int)
                or isinstance(max_new_tokens, bool)
                or max_new_tokens < 0
            ):
                raise R(
                    "nn.generate_beam_tokens: max_new_tokens должен быть "
                    "неотрицательным целым числом"
                )
            if (
                not isinstance(beam_width, int)
                or isinstance(beam_width, bool)
                or beam_width <= 0
            ):
                raise R(
                    "nn.generate_beam_tokens: beam_width должен быть "
                    "положительным целым числом"
                )
            if eos_token is not None and (
                not isinstance(eos_token, int)
                or isinstance(eos_token, bool)
                or eos_token < 0
            ):
                raise R(
                    "nn.generate_beam_tokens: eos_token должен быть "
                    "неотрицательным целым числом"
                )
            if (
                not isinstance(length_penalty, (int, float))
                or isinstance(length_penalty, bool)
                or not _pymath.isfinite(length_penalty)
                or length_penalty < 0
            ):
                raise R(
                    "nn.generate_beam_tokens: length_penalty должен быть "
                    "неотрицательным конечным числом"
                )
            if (
                not isinstance(model, DictValue)
                or "kind" not in model
                or model["kind"] != "sequential"
                or "layers" not in model
                or not model["layers"]
                or not isinstance(model["layers"][0], DictValue)
                or "kind" not in model["layers"][0]
                or model["layers"][0]["kind"] != "embedding"
            ):
                raise R(
                    "nn.generate_beam_tokens требует sequential decoder, "
                    "начинающийся с embedding_layer"
                )
            if isinstance(prompt, Tensor):
                prompt = prompt.to_list()
            if (
                not isinstance(prompt, list)
                or not prompt
                or any(
                    not isinstance(token, int)
                    or isinstance(token, bool)
                    or token < 0
                    for token in prompt
                )
            ):
                raise R(
                    "nn.generate_beam_tokens: prompt должен быть "
                    "непустым вектором token ID"
                )

            def clone_cache(value):
                if isinstance(value, DictValue):
                    cloned = DictValue()
                    for key, nested in value.items():
                        cloned[key] = clone_cache(nested)
                    return cloned
                if isinstance(value, list):
                    return [clone_cache(nested) for nested in value]
                if isinstance(value, NativeTensorBuffer):
                    return NativeTensorBuffer.from_nested(
                        value.to_nested(), value.shape
                    )
                return value

            def logits_row(output):
                if get_backend() == "gpu" and get_numpy() is not None:
                    row = get_numpy().asarray(output._data, dtype=float)
                    if row.ndim == 2 and row.shape[0] == 1:
                        row = row[0]
                    if row.ndim != 1 or row.shape[0] <= 0:
                        raise R(
                            "nn.generate_beam_tokens: decoder должен вернуть "
                            "logits-вектор"
                        )
                    return row
                row = output.to_list()
                if (
                    isinstance(row, list)
                    and row
                    and isinstance(row[0], list)
                ):
                    if len(row) != 1:
                        raise R(
                            "nn.generate_beam_tokens ожидает prompt одного "
                            "примера"
                        )
                    row = row[0]
                if (
                    not isinstance(row, list)
                    or not row
                    or any(
                        not isinstance(value, (int, float))
                        or isinstance(value, bool)
                        or not _pymath.isfinite(value)
                        for value in row
                    )
                ):
                    raise R(
                        "nn.generate_beam_tokens: decoder должен вернуть "
                        "конечные logits"
                    )
                return row

            cache = None
            logits = None
            for token in prompt:
                result = transformer_decoder_step(
                    [model, token, cache]
                    if cache is not None
                    else [model, token]
                )
                cache = result["cache"]
                logits = logits_row(result["output"])
            gpu_beam = get_backend() == "gpu" and get_numpy() is not None
            array_module = get_numpy() if gpu_beam else None
            vocabulary_size = (
                int(logits.shape[0]) if gpu_beam else len(logits)
            )
            if gpu_beam and not bool(array_module.all(
                array_module.isfinite(logits)
            )):
                raise R(
                    "nn.generate_beam_tokens: decoder должен вернуть "
                    "конечные logits"
                )
            if eos_token is not None and eos_token >= vocabulary_size:
                raise R(
                    "nn.generate_beam_tokens: eos_token превышает размер "
                    "словаря выходной модели"
                )
            beams = [{
                "tokens": [],
                "score": 0.0,
                "cache": cache,
                "logits": logits,
                "finished": False,
            }]

            def rank_score(beam):
                length = max(1, len(beam["tokens"]))
                return beam["score"] / (length ** length_penalty)

            for _ in range(max_new_tokens):
                candidates = []
                for beam in beams:
                    if beam["finished"]:
                        candidates.append(beam)
                        continue
                    row = beam["logits"]
                    if gpu_beam:
                        finite = array_module.all(
                            array_module.isfinite(row)
                        )
                        maximum = array_module.max(row)
                        exp_sum = array_module.sum(
                            array_module.exp(row - maximum)
                        )
                        token_scores = (
                            row - maximum - array_module.log(exp_sum)
                        )
                        count = min(beam_width, vocabulary_size)
                        token_ids = array_module.argpartition(
                            token_scores, -count
                        )[-count:]
                        selected_scores = array_module.take(
                            token_scores, token_ids
                        )
                        packet = array_module.stack((
                            token_ids.astype(array_module.int64),
                            selected_scores,
                            array_module.broadcast_to(
                                finite, (count,)
                            ).astype(array_module.int64),
                        ), axis=1).tolist()
                        if any(not candidate[2] for candidate in packet):
                            raise R(
                                "nn.generate_beam_tokens: softmax logits "
                                "неустойчивы"
                            )
                        token_candidates = sorted(
                            (
                                (int(candidate[0]), float(candidate[1]))
                                for candidate in packet
                            ),
                            key=lambda candidate: (
                                candidate[1], -candidate[0]
                            ),
                            reverse=True,
                        )
                    else:
                        maximum = max(row)
                        exp_sum = sum(
                            _pymath.exp(value - maximum) for value in row
                        )
                        if not exp_sum or not _pymath.isfinite(exp_sum):
                            raise R(
                                "nn.generate_beam_tokens: softmax logits "
                                "неустойчивы"
                            )
                        log_normalizer = maximum + _pymath.log(exp_sum)
                        token_scores = [
                            value - log_normalizer for value in row
                        ]
                        token_ids = sorted(
                            range(len(row)),
                            key=lambda token_id: token_scores[token_id],
                            reverse=True,
                        )[:beam_width]
                        token_candidates = [
                            (token_id, token_scores[token_id])
                            for token_id in token_ids
                        ]
                    for token_id, token_score in token_candidates:
                        token_sequence = beam["tokens"] + [token_id]
                        finished = (
                            eos_token is not None and token_id == eos_token
                        )
                        branch_cache = clone_cache(beam["cache"])
                        step = transformer_decoder_step([
                            model, token_id, branch_cache,
                        ])
                        candidates.append({
                            "tokens": token_sequence,
                            "score": beam["score"] + token_score,
                            "cache": step["cache"],
                            "logits": logits_row(step["output"]),
                            "finished": finished,
                        })
                beams = sorted(
                    candidates, key=rank_score, reverse=True
                )[:beam_width]
                if beams and all(beam["finished"] for beam in beams):
                    break

            best = beams[0]
            output = DictValue()
            output["tokens"] = best["tokens"]
            output["sequence"] = list(prompt) + best["tokens"]
            output["score"] = best["score"]
            output["rank_score"] = rank_score(best)
            output["finished"] = best["finished"]
            output["cache"] = best["cache"]
            output["beams"] = []
            for beam in beams:
                view = DictValue()
                view["tokens"] = beam["tokens"]
                view["score"] = beam["score"]
                view["finished"] = beam["finished"]
                output["beams"].append(view)
            return output

        def transformer_block_layer(args):
            if len(args) < 3 or len(args) > 6:
                raise R(
                    "nn.transformer_block ожидает embed_dim, heads, "
                    "hidden_dim, dropout?, causal?, rotary?"
                )
            features, heads, hidden_dim = args[:3]
            dropout_rate = args[3] if len(args) >= 4 else 0.1
            causal = args[4] if len(args) >= 5 else False
            rotary = args[5] if len(args) >= 6 else False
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
            if not isinstance(rotary, bool):
                raise R("nn.transformer_block: rotary должен быть bool")
            if rotary and (features // heads) % 2:
                raise R(
                    "nn.transformer_block: rotary требует чётную "
                    "размерность каждого head"
                )
            layer = DictValue()
            layer["kind"] = "transformer_block"
            layer["norm1"] = layer_norm_layer([features])
            layer["attention"] = self_attention_layer(
                [features, heads, causal, rotary]
            )
            layer["norm2"] = layer_norm_layer([features])
            layer["ff_layers"] = [
                linear_layer([features, hidden_dim]),
                activation_layer(["relu"]),
                linear_layer([hidden_dim, features]),
            ]
            layer["dropout"] = float(dropout_rate)
            return layer

        def transformer_decoder_block(args):
            if len(args) < 4 or len(args) > 7:
                raise R(
                    "nn.transformer_decoder_block ожидает query_dim, "
                    "context_dim, heads, hidden_dim, dropout?, causal?, rotary?"
                )
            query_dim, context_dim, heads, hidden_dim = args[:4]
            dropout_rate = args[4] if len(args) >= 5 else 0.1
            causal = args[5] if len(args) >= 6 else True
            rotary = args[6] if len(args) >= 7 else False
            _positive_int("transformer_decoder_block query_dim", query_dim)
            _positive_int("transformer_decoder_block context_dim", context_dim)
            _positive_int("transformer_decoder_block heads", heads)
            _positive_int("transformer_decoder_block hidden_dim", hidden_dim)
            if query_dim % heads:
                raise R(
                    "nn.transformer_decoder_block: query_dim должен делиться на heads"
                )
            ensure_number("transformer_decoder_block dropout", dropout_rate)
            if not 0.0 <= dropout_rate < 1.0:
                raise R(
                    "nn.transformer_decoder_block: dropout должен быть "
                    "в диапазоне [0, 1)"
                )
            if not isinstance(causal, bool):
                raise R("nn.transformer_decoder_block: causal должен быть bool")
            if not isinstance(rotary, bool):
                raise R("nn.transformer_decoder_block: rotary должен быть bool")
            if rotary and (query_dim // heads) % 2:
                raise R(
                    "nn.transformer_decoder_block: rotary требует чётную "
                    "размерность каждого head"
                )
            layer = DictValue()
            layer["kind"] = "transformer_decoder_block"
            layer["norm1"] = layer_norm_layer([query_dim])
            layer["self_attention"] = self_attention_layer(
                [query_dim, heads, causal, rotary]
            )
            layer["norm2"] = layer_norm_layer([query_dim])
            layer["cross_attention"] = cross_attention_layer(
                [query_dim, context_dim, heads, False]
            )
            layer["norm3"] = layer_norm_layer([query_dim])
            layer["ff_layers"] = [
                linear_layer([query_dim, hidden_dim]),
                activation_layer(["relu"]),
                linear_layer([hidden_dim, query_dim]),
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

        def avg_pool2d_layer(args):
            if len(args) not in (1, 2):
                raise R("nn.avg_pool2d_layer ожидает kernel_size и stride?")
            kernel = args[0]
            stride = args[1] if len(args) == 2 else kernel
            _positive_int("avg_pool2d_layer", kernel)
            _positive_int("avg_pool2d_layer", stride)
            layer = DictValue()
            layer["kind"] = "avg_pool2d"
            layer["kernel"] = kernel
            layer["stride"] = stride
            return layer

        def upsample_nearest2d_layer(args):
            if len(args) != 1:
                raise R(
                    "nn.upsample_nearest2d_layer ожидает scale_factor"
                )
            scale = args[0]
            if isinstance(scale, int) and not isinstance(scale, bool):
                scale_h = scale_w = scale
            elif isinstance(scale, list) and len(scale) == 2:
                scale_h, scale_w = scale
            else:
                raise R(
                    "nn.upsample_nearest2d_layer: scale_factor должен быть "
                    "целым числом или парой [scale_h, scale_w]"
                )
            _positive_int("upsample_nearest2d_layer scale_h", scale_h)
            _positive_int("upsample_nearest2d_layer scale_w", scale_w)
            layer = DictValue()
            layer["kind"] = "upsample_nearest2d"
            layer["scale_h"] = scale_h
            layer["scale_w"] = scale_w
            return layer

        def upsample_nearest1d_layer(args):
            if len(args) != 1:
                raise R(
                    "nn.upsample_nearest1d_layer ожидает scale_factor"
                )
            scale = args[0]
            _positive_int("upsample_nearest1d_layer scale_factor", scale)
            layer = DictValue()
            layer["kind"] = "upsample_nearest1d"
            layer["scale"] = scale
            return layer

        def upsample_nearest3d_layer(args):
            if len(args) != 1:
                raise R(
                    "nn.upsample_nearest3d_layer ожидает scale_factor"
                )
            scale = args[0]
            if isinstance(scale, int) and not isinstance(scale, bool):
                scale_d = scale_h = scale_w = scale
            elif isinstance(scale, list) and len(scale) == 3:
                scale_d, scale_h, scale_w = scale
            else:
                raise R(
                    "nn.upsample_nearest3d_layer: scale_factor должен быть "
                    "целым числом или тройкой [scale_d, scale_h, scale_w]"
                )
            _positive_int("upsample_nearest3d_layer scale_d", scale_d)
            _positive_int("upsample_nearest3d_layer scale_h", scale_h)
            _positive_int("upsample_nearest3d_layer scale_w", scale_w)
            layer = DictValue()
            layer["kind"] = "upsample_nearest3d"
            layer["scale_d"] = scale_d
            layer["scale_h"] = scale_h
            layer["scale_w"] = scale_w
            return layer

        def upsample_bilinear2d_layer(args):
            if len(args) not in (1, 2):
                raise R(
                    "nn.upsample_bilinear2d_layer ожидает scale_factor "
                    "и align_corners?"
                )
            scale = args[0]
            align_corners = args[1] if len(args) == 2 else False
            if isinstance(scale, int) and not isinstance(scale, bool):
                scale_h = scale_w = scale
            elif isinstance(scale, list) and len(scale) == 2:
                scale_h, scale_w = scale
            else:
                raise R(
                    "nn.upsample_bilinear2d_layer: scale_factor должен быть "
                    "целым числом или парой"
                )
            _positive_int("upsample_bilinear2d_layer scale_h", scale_h)
            _positive_int("upsample_bilinear2d_layer scale_w", scale_w)
            if not isinstance(align_corners, bool):
                raise R(
                    "nn.upsample_bilinear2d_layer: align_corners должен быть bool"
                )
            layer = DictValue()
            layer["kind"] = "upsample_bilinear2d"
            layer["scale_h"] = scale_h
            layer["scale_w"] = scale_w
            layer["align_corners"] = align_corners
            return layer

        def upsample_trilinear3d_layer(args):
            if len(args) not in (1, 2):
                raise R(
                    "nn.upsample_trilinear3d_layer ожидает scale_factor "
                    "и align_corners?"
                )
            scale = args[0]
            align_corners = args[1] if len(args) == 2 else False
            if isinstance(scale, int) and not isinstance(scale, bool):
                scale_d = scale_h = scale_w = scale
            elif isinstance(scale, list) and len(scale) == 3:
                scale_d, scale_h, scale_w = scale
            else:
                raise R(
                    "nn.upsample_trilinear3d_layer: scale_factor должен быть "
                    "целым числом или тройкой"
                )
            for name, value in (
                ("scale_d", scale_d), ("scale_h", scale_h), ("scale_w", scale_w)
            ):
                _positive_int(f"upsample_trilinear3d_layer {name}", value)
            if not isinstance(align_corners, bool):
                raise R(
                    "nn.upsample_trilinear3d_layer: align_corners должен быть bool"
                )
            layer = DictValue()
            layer["kind"] = "upsample_trilinear3d"
            layer["scale_d"] = scale_d
            layer["scale_h"] = scale_h
            layer["scale_w"] = scale_w
            layer["align_corners"] = align_corners
            return layer

        def pool3d_layer(args, kind):
            if len(args) not in (1, 2):
                raise R(f"nn.{kind}_layer ожидает kernel_size и stride?")
            kernel = args[0]
            stride = args[1] if len(args) == 2 else kernel
            _positive_int(f"{kind}_layer", kernel)
            _positive_int(f"{kind}_layer", stride)
            layer = DictValue()
            layer["kind"] = kind
            layer["kernel"] = kernel
            layer["stride"] = stride
            return layer

        def max_pool3d_layer(args):
            return pool3d_layer(args, "max_pool3d")

        def avg_pool3d_layer(args):
            return pool3d_layer(args, "avg_pool3d")

        def pool1d_layer(args):
            if len(args) not in (1, 2):
                raise R("nn.max_pool1d_layer ожидает kernel_size и stride?")
            kernel = args[0]
            stride = args[1] if len(args) == 2 else kernel
            _positive_int("max_pool1d_layer", kernel)
            _positive_int("max_pool1d_layer", stride)
            layer = DictValue()
            layer["kind"] = "max_pool1d"
            layer["kernel"] = kernel
            layer["stride"] = stride
            return layer

        def avg_pool1d_layer(args):
            if len(args) not in (1, 2):
                raise R("nn.avg_pool1d_layer ожидает kernel_size и stride?")
            kernel = args[0]
            stride = args[1] if len(args) == 2 else kernel
            _positive_int("avg_pool1d_layer", kernel)
            _positive_int("avg_pool1d_layer", stride)
            layer = DictValue()
            layer["kind"] = "avg_pool1d"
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
            if get_backend() == "gpu":
                array_module = get_numpy()
                mask = (
                    array_module.random.random(output.shape()) >= rate
                ).astype(float) * scale
                return output.mul(as_grad_tensor(mask))

            def make_mask(value):
                if isinstance(value, list):
                    return [make_mask(item) for item in value]
                return 0.0 if _pyrandom.random() < rate else scale

            return output.mul(as_grad_tensor(make_mask(output.data)))

        def _run_recurrent_cell(
            layer, sequence, reverse=False,
            initial_hidden=None, initial_cell=None,
        ):
            shape = sequence.shape()
            if (
                len(shape) not in (2, 3)
                or any(dimension <= 0 for dimension in shape)
                or shape[-1] != layer["input_size"]
            ):
                raise R(
                    f"nn.{layer['kind']}_layer ожидает [sequence, input_size] "
                    "или [batch, sequence, input_size] с совместимым input_size"
                )
            sequence_axis = 0 if len(shape) == 2 else 1
            sequence_length = shape[sequence_axis]
            hidden_size = layer["hidden_size"]
            state_shape = (
                [hidden_size]
                if len(shape) == 2
                else [shape[0], hidden_size]
            )
            zero_state = (
                [0.0] * hidden_size
                if len(shape) == 2
                else [[0.0] * hidden_size for _ in range(shape[0])]
            )
            hidden = (
                as_grad_tensor(zero_state)
                if initial_hidden is None
                else as_grad_tensor(initial_hidden)
            )
            if hidden.shape() != state_shape:
                raise R(
                    f"nn.{layer['kind']}: initial hidden должен иметь форму "
                    f"{state_shape}"
                )
            if layer["kind"] == "lstm":
                cell = (
                    as_grad_tensor(zero_state)
                    if initial_cell is None
                    else as_grad_tensor(initial_cell)
                )
                if cell.shape() != state_shape:
                    raise R(
                        "nn.lstm: initial cell должен иметь форму "
                        f"{state_shape}"
                    )
            else:
                if initial_cell is not None:
                    raise R("initial cell поддерживается только для LSTM")
                cell = None
            kind = layer["kind"]
            gates = (
                ("i", "f", "g", "o") if kind == "lstm"
                else ("r", "z", "n") if kind == "gru"
                else ()
            )
            transposed_recurrent = {
                gate: layer[f"Wh_{gate}"].transpose() for gate in gates
            }
            if kind == "rnn":
                transposed_recurrent[""] = layer["Wh"].transpose()
            states = [None] * sequence_length
            time_indices = (
                range(sequence_length - 1, -1, -1)
                if reverse else range(sequence_length)
            )
            for time_index in time_indices:
                current = sequence.select(time_index, axis=sequence_axis)
                if kind == "rnn":
                    hidden = current.linear(layer["Wx"], layer["b"]).add(
                        hidden.matmul(transposed_recurrent[""])
                    ).tanh()
                elif kind == "lstm":
                    gate_values = {}
                    for gate in gates:
                        gate_values[gate] = current.linear(
                            layer[f"Wx_{gate}"], layer[f"b_{gate}"]
                        ).add(
                            hidden.matmul(transposed_recurrent[gate])
                        )
                    input_gate = gate_values["i"].sigmoid()
                    forget_gate = gate_values["f"].sigmoid()
                    candidate = gate_values["g"].tanh()
                    output_gate = gate_values["o"].sigmoid()
                    cell = forget_gate.mul(cell).add(
                        input_gate.mul(candidate)
                    )
                    hidden = output_gate.mul(cell.tanh())
                else:
                    reset = current.linear(
                        layer["Wx_r"], layer["b_r"]
                    ).add(hidden.matmul(transposed_recurrent["r"])).sigmoid()
                    update = current.linear(
                        layer["Wx_z"], layer["b_z"]
                    ).add(hidden.matmul(transposed_recurrent["z"])).sigmoid()
                    candidate = current.linear(
                        layer["Wx_n"], layer["b_n"]
                    ).add(
                        reset.mul(
                            hidden.matmul(transposed_recurrent["n"])
                        )
                    ).tanh()
                    hidden = update.mul(hidden).add(
                        update.scalar_mul(-1.0).add(1.0).mul(candidate)
                    )
                states[time_index] = hidden
            output = GradTensor.stack(states, axis=sequence_axis)
            if kind == "lstm":
                final_state = DictValue()
                final_state["hidden"] = hidden
                final_state["cell"] = cell
            else:
                final_state = hidden
            return output, final_state

        def _run_recurrent_layer(
            layer, sequence, initial_states=None, return_states=False,
            training=False, lengths=None,
        ):
            if "layers" not in layer:
                raise R("nn.recurrent_forward ожидает recurrent layer")
            expected_state_count = sum(
                len(stage["directions"]) for stage in layer["layers"]
            )
            if isinstance(initial_states, list) and not initial_states:
                initial_states = None
            if initial_states is None:
                initial_states = [None] * expected_state_count
            elif (
                not isinstance(initial_states, list)
                or len(initial_states) != expected_state_count
            ):
                raise R(
                    "nn.recurrent_forward: нужно передать по одному "
                    "initial state на каждое направление и слой"
                )
            if lengths is not None:
                sequence_shape = sequence.shape()
                if len(sequence_shape) == 2:
                    if (
                        not isinstance(lengths, int)
                        or isinstance(lengths, bool)
                        or lengths <= 0
                        or lengths > sequence_shape[0]
                    ):
                        raise R(
                            "nn.recurrent_forward: unbatched length должен "
                            "быть целым в диапазоне [1, sequence_length]"
                        )
                    valid_steps = [
                        sequence.select(index, axis=0)
                        for index in range(lengths)
                    ]
                    valid_sequence = GradTensor.stack(valid_steps, axis=0)
                    valid_output, final_states = _run_recurrent_layer(
                        layer,
                        valid_sequence,
                        initial_states,
                        return_states=True,
                        training=training,
                    )
                    output_features = layer["hidden_size"] * (
                        2 if layer["bidirectional"] else 1
                    )
                    padded_steps = [
                        valid_output.select(index, axis=0)
                        for index in range(lengths)
                    ]
                    padded_steps.extend(
                        as_grad_tensor([0.0] * output_features)
                        for _ in range(sequence_shape[0] - lengths)
                    )
                    padded_output = GradTensor.stack(padded_steps, axis=0)
                    if return_states:
                        return padded_output, final_states
                    return padded_output
                if len(sequence_shape) != 3 or not isinstance(lengths, list):
                    raise R(
                        "nn.recurrent_forward: lengths должны быть одним "
                        "целым или списком длин для batch"
                    )
                if len(lengths) != sequence_shape[0]:
                    raise R(
                        "nn.recurrent_forward: число lengths должно совпадать "
                        "с размером batch"
                    )
                if any(
                    not isinstance(length, int)
                    or isinstance(length, bool)
                    or length <= 0
                    or length > sequence_shape[1]
                    for length in lengths
                ):
                    raise R(
                        "nn.recurrent_forward: каждая длина должна быть "
                        "целым числом в диапазоне [1, sequence_length]"
                    )
                sample_outputs = []
                sample_states = [
                    [] for _ in range(expected_state_count)
                ]
                output_features = layer["hidden_size"] * (
                    2 if layer["bidirectional"] else 1
                )
                for batch_index, length in enumerate(lengths):
                    sample_sequence = sequence.select(batch_index, axis=0)
                    valid_steps = [
                        sample_sequence.select(index, axis=0)
                        for index in range(length)
                    ]
                    valid_sequence = GradTensor.stack(valid_steps, axis=0)
                    sample_initial_states = []
                    for state in initial_states:
                        if state is None:
                            sample_initial_states.append(None)
                        elif layer["kind"] == "lstm":
                            if not isinstance(state, (dict, DictValue)):
                                raise R(
                                    "LSTM initial state должен быть "
                                    "{hidden, cell}"
                                )
                            hidden_state = as_grad_tensor(state["hidden"])
                            cell_state = as_grad_tensor(state["cell"])
                            expected_shape = [
                                sequence_shape[0], layer["hidden_size"]
                            ]
                            if (
                                hidden_state.shape() != expected_shape
                                or cell_state.shape() != expected_shape
                            ):
                                raise R(
                                    "LSTM batch initial states должны иметь "
                                    f"форму {expected_shape}"
                                )
                            sample_state = DictValue()
                            sample_state["hidden"] = hidden_state.select(
                                batch_index, axis=0
                            )
                            sample_state["cell"] = cell_state.select(
                                batch_index, axis=0
                            )
                            sample_initial_states.append(sample_state)
                        else:
                            hidden_state = as_grad_tensor(state)
                            expected_shape = [
                                sequence_shape[0], layer["hidden_size"]
                            ]
                            if hidden_state.shape() != expected_shape:
                                raise R(
                                    "Batch initial states должны иметь "
                                    f"форму {expected_shape}"
                                )
                            sample_initial_states.append(
                                hidden_state.select(batch_index, axis=0)
                            )
                    valid_output, final = _run_recurrent_layer(
                        layer,
                        valid_sequence,
                        sample_initial_states,
                        return_states=True,
                        training=training,
                    )
                    padded_steps = [
                        valid_output.select(index, axis=0)
                        for index in range(length)
                    ]
                    padded_steps.extend(
                        as_grad_tensor([0.0] * output_features)
                        for _ in range(sequence_shape[1] - length)
                    )
                    sample_outputs.append(
                        GradTensor.stack(padded_steps, axis=0)
                    )
                    for state_index, state in enumerate(final):
                        sample_states[state_index].append(state)
                output = GradTensor.stack(sample_outputs, axis=0)
                combined_states = []
                for states in sample_states:
                    if layer["kind"] == "lstm":
                        combined_state = DictValue()
                        combined_state["hidden"] = GradTensor.stack(
                            [state["hidden"] for state in states], axis=0
                        )
                        combined_state["cell"] = GradTensor.stack(
                            [state["cell"] for state in states], axis=0
                        )
                        combined_states.append(combined_state)
                    else:
                        combined_states.append(GradTensor.stack(states, axis=0))
                if return_states:
                    return output, combined_states
                return output
            output = sequence
            final_states = []
            state_index = 0
            for stage_index, stage in enumerate(layer["layers"]):
                directions = stage["directions"]
                direction_outputs = []
                for direction_index, cell_layer in enumerate(directions):
                    initial_state = initial_states[state_index]
                    state_index += 1
                    if layer["kind"] == "lstm":
                        if initial_state is None:
                            initial_hidden = initial_cell = None
                        elif isinstance(initial_state, (dict, DictValue)):
                            if (
                                "hidden" not in initial_state
                                or "cell" not in initial_state
                            ):
                                raise R(
                                    "LSTM initial state должен содержать "
                                    "hidden и cell"
                                )
                            initial_hidden = initial_state["hidden"]
                            initial_cell = initial_state["cell"]
                        else:
                            raise R(
                                "LSTM initial state должен быть "
                                "{hidden, cell}"
                            )
                    else:
                        initial_hidden = initial_state
                        initial_cell = None
                    direction_output, final_state = _run_recurrent_cell(
                        cell_layer,
                        output,
                        reverse=(direction_index == 1),
                        initial_hidden=initial_hidden,
                        initial_cell=initial_cell,
                    )
                    direction_outputs.append(direction_output)
                    final_states.append(final_state)
                if len(direction_outputs) == 1:
                    output = direction_outputs[0]
                else:
                    sequence_shape = output.shape()
                    direction_axis = len(sequence_shape) - 1
                    merged = GradTensor.stack(
                        direction_outputs, axis=direction_axis
                    )
                    output = merged.reshape(
                        sequence_shape[:-1] + [layer["hidden_size"] * 2]
                    )
                if (
                    len(layer["layers"]) > 1
                    and layer["dropout"] > 0.0
                    and training
                    and stage_index < len(layer["layers"]) - 1
                ):
                    output = _apply_dropout(
                        output, layer["dropout"], training=True
                    )
            if return_states:
                return output, final_states
            return output

        def recurrent_forward(args):
            if len(args) < 2 or len(args) > 5:
                raise R(
                    "nn.recurrent_forward ожидает layer, sequence, "
                    "initial_states?, lengths?, training?"
                )
            layer, source = args[:2]
            if (
                not isinstance(layer, DictValue)
                or "kind" not in layer
                or layer["kind"] not in ("rnn", "lstm", "gru")
            ):
                raise R("nn.recurrent_forward ожидает RNN/LSTM/GRU layer")
            sequence = _grad_operand("recurrent_forward", source)
            initial_states = None
            lengths = None
            if len(args) == 3:
                optional = args[2]
                shape = sequence.shape()
                if (
                    len(shape) == 2
                    and isinstance(optional, (int, float))
                    and not isinstance(optional, bool)
                ) or (
                    len(shape) == 3
                    and isinstance(optional, list)
                    and len(optional) == shape[0]
                    and all(
                        not isinstance(value, (list, tuple, dict, DictValue,
                                                Tensor, GradTensor))
                        for value in optional
                    )
                ):
                    lengths = optional
                else:
                    initial_states = optional
            elif len(args) >= 4:
                initial_states = args[2]
                lengths = args[3]
            training = args[4] if len(args) >= 5 else False
            if not isinstance(training, bool):
                raise R("nn.recurrent_forward: training должен быть bool")
            output, states = _run_recurrent_layer(
                layer, sequence, initial_states,
                return_states=True, training=training, lengths=lengths
            )
            result = DictValue()
            result["output"] = output
            result["states"] = states
            return result

        def _forward_layer_list(
            layers,
            output,
            training,
            sequence_lengths=None,
            attention_context=None,
            key_padding_mask=None,
            query_padding_mask=None,
        ):
            skip_until = 0
            for index, layer in enumerate(layers):
                if index < skip_until:
                    continue
                if not isinstance(layer, DictValue) or "kind" not in layer:
                    raise R("nn.forward_layers: каждый элемент должен быть слоем")
                kind = layer["kind"]
                if (
                    kind == "conv2d"
                    and ("groups" not in layer or layer["groups"] == 1)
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
                if kind == "graph_conv":
                    shape = output.shape()
                    if (
                        len(shape) != 2
                        or shape[0] <= 0
                        or shape[1] != layer["W"].shape()[1]
                    ):
                        raise R(
                            "graph_conv ожидает узловые признаки формы "
                            "[num_nodes, input_size]"
                        )
                    messages = output.index_select(
                        layer["edge_sources"], axis=0
                    )
                    zero_nodes = as_grad_tensor(
                        [[0.0] * shape[1] for _ in range(shape[0])]
                    )
                    aggregated = zero_nodes.index_add(
                        layer["edge_targets"], messages, axis=0
                    )
                    degrees = [0] * shape[0]
                    for target in layer["edge_targets"]:
                        if target >= shape[0]:
                            raise R(
                                "graph_conv: target node вне диапазона входных узлов"
                            )
                        degrees[target] += 1
                    normalization = as_grad_tensor(
                        [
                            [1.0 / max(1, degree)] * shape[1]
                            for degree in degrees
                        ]
                    )
                    output = aggregated.mul(normalization).linear(
                        layer["W"], layer["b"]
                    )
                elif kind == "linear":
                    weights = layer["W"]
                    if (
                        get_native() is not None
                        or get_backend() == "gpu"
                    ):
                        fuse_relu = (
                            index + 1 < len(layers)
                            and isinstance(layers[index + 1], DictValue)
                            and "kind" in layers[index + 1]
                            and layers[index + 1]["kind"] == "activation"
                            and "name" in layers[index + 1]
                            and layers[index + 1]["name"] == "relu"
                        )
                        output = output.linear(
                            weights, layer["b"], fused_relu=fuse_relu
                        )
                        if fuse_relu:
                            skip_until = index + 2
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
                elif kind == "embedding":
                    output = layer["W"].embedding(output)
                elif kind == "positional_encoding":
                    shape = output.shape()
                    table_shape = layer["W"].shape()
                    if (
                        len(shape) not in (2, 3)
                        or any(dimension <= 0 for dimension in shape)
                        or shape[-1] != table_shape[1]
                        or shape[-2] > table_shape[0]
                    ):
                        raise R(
                            "positional_encoding ожидает [sequence, features] "
                            "или [batch, sequence, features], sequence не "
                            "длиннее max_length и features равный embedding_dim"
                        )
                    positions = list(range(shape[-2]))
                    if len(shape) == 3:
                        positions = [
                            list(positions) for _ in range(shape[0])
                        ]
                    output = output.add(layer["W"].embedding(positions))
                elif kind in ("rnn", "lstm", "gru"):
                    output = _run_recurrent_layer(
                        layer, output, training=training,
                        lengths=sequence_lengths,
                    )
                elif kind == "conv2d":
                    output = output.conv2d(
                        layer["W"], layer["b"], layer["stride"], layer["padding"],
                        layer["groups"] if "groups" in layer else 1,
                    )
                elif kind == "conv_transpose2d":
                    output = output.conv_transpose2d(
                        layer["W"], layer["b"], layer["stride"],
                        layer["padding"], layer["output_padding"],
                    )
                elif kind == "conv_transpose1d":
                    output = output.conv_transpose1d(
                        layer["W"], layer["b"], layer["stride"],
                        layer["padding"], layer["output_padding"],
                    )
                elif kind == "conv_transpose3d":
                    output = output.conv_transpose3d(
                        layer["W"], layer["b"], layer["stride"],
                        layer["padding"], layer["output_padding"],
                    )
                elif kind == "conv3d":
                    output = output.conv3d(
                        layer["W"], layer["b"], layer["stride"], layer["padding"]
                    )
                elif kind == "conv1d":
                    output = output.conv1d(
                        layer["W"], layer["b"], layer["stride"], layer["padding"],
                        layer["dilation"],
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
                elif kind == "avg_pool2d":
                    output = output.avg_pool2d(layer["kernel"], layer["stride"])
                elif kind == "upsample_nearest2d":
                    output = output.upsample_nearest2d(
                        [layer["scale_h"], layer["scale_w"]]
                    )
                elif kind == "upsample_nearest1d":
                    output = output.upsample_nearest1d(layer["scale"])
                elif kind == "upsample_nearest3d":
                    output = output.upsample_nearest3d(
                        [
                            layer["scale_d"], layer["scale_h"],
                            layer["scale_w"],
                        ]
                    )
                elif kind == "upsample_bilinear2d":
                    output = output.upsample_bilinear2d(
                        [layer["scale_h"], layer["scale_w"]],
                        layer["align_corners"],
                    )
                elif kind == "upsample_trilinear3d":
                    output = output.upsample_trilinear3d(
                        [
                            layer["scale_d"], layer["scale_h"],
                            layer["scale_w"],
                        ],
                        layer["align_corners"],
                    )
                elif kind == "max_pool3d":
                    output = output.max_pool3d(layer["kernel"], layer["stride"])
                elif kind == "avg_pool3d":
                    output = output.avg_pool3d(layer["kernel"], layer["stride"])
                elif kind == "max_pool1d":
                    output = output.max_pool1d(layer["kernel"], layer["stride"])
                elif kind == "avg_pool1d":
                    output = output.avg_pool1d(layer["kernel"], layer["stride"])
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
                        layer["layers"], output, training,
                        sequence_lengths=sequence_lengths,
                        attention_context=attention_context,
                        key_padding_mask=key_padding_mask,
                        query_padding_mask=query_padding_mask,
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
                        key_padding_mask=key_padding_mask,
                        query_padding_mask=query_padding_mask,
                        rotary=(
                            layer["rotary"] if "rotary" in layer else False
                        ),
                    )
                elif kind == "cross_attention":
                    if attention_context is None:
                        raise R(
                            "cross_attention требует context: "
                            "передайте его четвёртым аргументом nn.forward_layers"
                        )
                    output = output.multihead_cross_attention(
                        attention_context,
                        [
                            layer["Wq"], layer["Wk"],
                            layer["Wv"], layer["Wo"],
                        ],
                        [
                            layer["bq"], layer["bk"],
                            layer["bv"], layer["bo"],
                        ],
                        heads=layer["heads"],
                        key_padding_mask=key_padding_mask,
                        query_padding_mask=query_padding_mask,
                        causal=layer["causal"],
                    )
                elif kind == "transformer_block":
                    normalized = _forward_layer_list(
                        [layer["norm1"]], output, training
                    )
                    attended = _forward_layer_list(
                        [layer["attention"]],
                        normalized,
                        training,
                        key_padding_mask=key_padding_mask,
                        query_padding_mask=query_padding_mask,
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
                elif kind == "transformer_decoder_block":
                    if attention_context is None:
                        raise R(
                            "transformer_decoder_block требует encoder context; "
                            "передай его четвёртым аргументом nn.forward_layers"
                        )
                    normalized = _forward_layer_list(
                        [layer["norm1"]], output, training
                    )
                    self_attended = _forward_layer_list(
                        [layer["self_attention"]],
                        normalized,
                        training,
                        key_padding_mask=query_padding_mask,
                        query_padding_mask=query_padding_mask,
                    )
                    self_attended = _apply_dropout(
                        self_attended, layer["dropout"], training
                    )
                    residual = output.add(self_attended)
                    normalized = _forward_layer_list(
                        [layer["norm2"]], residual, training
                    )
                    cross_attended = _forward_layer_list(
                        [layer["cross_attention"]],
                        normalized,
                        training,
                        attention_context=attention_context,
                        key_padding_mask=key_padding_mask,
                        query_padding_mask=query_padding_mask,
                    )
                    cross_attended = _apply_dropout(
                        cross_attended, layer["dropout"], training
                    )
                    residual = residual.add(cross_attended)
                    normalized = _forward_layer_list(
                        [layer["norm3"]], residual, training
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

        def _zero_padding_queries(output, padding_mask):
            if padding_mask is None:
                return output
            shape = output.shape()
            if len(shape) not in (2, 3):
                raise R(
                    "padding mask ожидает выход [sequence, features] "
                    "или [batch, sequence, features]"
                )
            if isinstance(padding_mask, GradTensor):
                mask_data = padding_mask.data
            elif isinstance(padding_mask, Tensor):
                mask_data = padding_mask.to_list()
            else:
                mask_data = padding_mask
            try:
                mask_shape = Tensor._shape_list(mask_data)
            except (TypeError, ValueError, R) as error:
                raise R("padding mask должна быть логическим вектором/матрицей") from error
            sequence_length = shape[-2]
            if len(shape) == 2:
                if mask_shape == [sequence_length]:
                    rows = [mask_data]
                elif mask_shape == [1, sequence_length]:
                    rows = mask_data
                else:
                    raise R("padding mask не совпадает с размером sequence")
            elif mask_shape == [sequence_length]:
                rows = [mask_data for _ in range(shape[0])]
            elif mask_shape == [shape[0], sequence_length]:
                rows = mask_data
            else:
                raise R("padding mask не совпадает с batch/sequence размерами")
            if any(type(value) is not bool for row in rows for value in row):
                raise R("padding mask: True означает padded query; нужны bool")
            if len(shape) == 2:
                gates = [
                    [0.0 if padded else 1.0] * shape[-1]
                    for padded in rows[0]
                ]
            else:
                gates = [
                    [
                        [0.0 if padded else 1.0] * shape[-1]
                        for padded in row
                    ]
                    for row in rows
                ]
            return output.mul(as_grad_tensor(gates))

        def forward_layers(args):
            if len(args) < 2 or len(args) > 6:
                raise R(
                    "nn.forward_layers ожидает model, input, training?, "
                    "sequence_lengths/context/mask?"
                )
            model, source = args[:2]
            training = args[2] if len(args) >= 3 else False
            sequence_lengths = None
            attention_context = None
            key_padding_mask = None
            query_padding_mask = None

            def is_lengths(value):
                if isinstance(value, int) and not isinstance(value, bool):
                    return True
                return (
                    isinstance(value, list)
                    and all(
                        isinstance(length, (int, float))
                        and not isinstance(length, bool)
                        for length in value
                    )
                )

            def is_bool_mask(value):
                if isinstance(value, GradTensor):
                    value = value.data
                elif isinstance(value, Tensor):
                    value = value.to_list()
                if isinstance(value, list):
                    if not value:
                        return False
                    if all(type(item) is bool for item in value):
                        return True
                    return all(is_bool_mask(item) for item in value)
                return False

            if len(args) >= 4:
                optional = args[3]
                if is_lengths(optional):
                    sequence_lengths = optional
                elif is_bool_mask(optional):
                    key_padding_mask = optional
                    query_padding_mask = optional
                else:
                    attention_context = _grad_operand(
                        "forward_layers context", optional
                    )
            if len(args) == 5:
                optional_mask = args[4]
                if attention_context is None and sequence_lengths is None:
                    query_padding_mask = optional_mask
                    if key_padding_mask is None:
                        key_padding_mask = optional_mask
                elif attention_context is not None:
                    key_padding_mask = optional_mask
                else:
                    key_padding_mask = optional_mask
                    query_padding_mask = optional_mask
            elif len(args) == 6:
                if attention_context is None:
                    raise R(
                        "nn.forward_layers с двумя масками требует context "
                        "четвёртым аргументом"
                    )
                key_padding_mask = args[4]
                query_padding_mask = args[5]
            if not isinstance(training, bool):
                raise R("nn.forward_layers: training должен быть bool")
            layers = model["layers"] if isinstance(model, DictValue) else model
            if not isinstance(layers, list):
                raise R("nn.forward_layers ожидает список слоёв или sequential-модель")
            output = _forward_layer_list(
                layers,
                _grad_operand("forward_layers", source),
                training,
                sequence_lengths=sequence_lengths,
                attention_context=attention_context,
                key_padding_mask=key_padding_mask,
                query_padding_mask=query_padding_mask,
            )
            return _zero_padding_queries(output, query_padding_mask)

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

        def _masked_sequence_loss(logits, target, lengths, loss_name):
            if len(logits.shape()) != 3 or logits.shape() != target.shape():
                raise R(
                    "nn.train_layers: variable-length sequences требуют "
                    "logits и targets одинаковой формы [batch, sequence, features]"
                )
            valid_logits = []
            valid_targets = []
            for batch_index, length in enumerate(lengths):
                logit_sequence = logits.select(batch_index, axis=0)
                target_sequence = target.select(batch_index, axis=0)
                for time_index in range(length):
                    valid_logits.append(
                        logit_sequence.select(time_index, axis=0)
                    )
                    valid_targets.append(
                        target_sequence.select(time_index, axis=0)
                    )
            return _autograd_loss(
                GradTensor.stack(valid_logits, axis=0),
                GradTensor.stack(valid_targets, axis=0),
                loss_name,
            )

        def _masked_token_cross_entropy(logits, target_rows, lengths):
            shape = logits.shape()
            if (
                not isinstance(target_rows, list)
                or not isinstance(lengths, list)
                or len(shape) != 3
                or shape[0] != len(target_rows)
                or len(lengths) != shape[0]
            ):
                raise R(
                    "nn.train_layers: token_cce ожидает logits [batch, time, vocab]"
                )
            batch_size, sequence_length, vocabulary_size = shape
            flat_indices = []
            token_targets = []
            for batch_index, length in enumerate(lengths):
                row = target_rows[batch_index]
                if not isinstance(row, list) or len(row) < length:
                    raise R(
                        "nn.train_layers: token targets короче sequence_lengths"
                    )
                for time_index in range(length):
                    token_id = row[time_index]
                    if (
                        not isinstance(token_id, int)
                        or isinstance(token_id, bool)
                        or token_id < 0
                        or token_id >= vocabulary_size
                    ):
                        raise R(
                            "nn.train_layers: token target выходит за "
                            "пределы vocabulary"
                        )
                    flat_indices.append(
                        batch_index * sequence_length + time_index
                    )
                    token_targets.append(token_id)
            valid_count = len(token_targets)
            if not valid_count:
                raise R("nn.train_layers: token_cce не получил валидных targets")
            flattened_logits = logits.reshape([
                batch_size * sequence_length, vocabulary_size,
            ])
            valid_logits = flattened_logits.index_select(flat_indices, axis=0)
            return valid_logits.cross_entropy_indices(token_targets), valid_count

        def _padding_mask_rows(mask, batch_size, sequence_length, name):
            if mask is None:
                return None
            if isinstance(mask, GradTensor):
                mask = mask.data
            elif isinstance(mask, Tensor):
                mask = mask.to_list()
            try:
                shape = Tensor._shape_list(mask)
            except (TypeError, ValueError, R) as error:
                raise R(f"{name}: ожидается bool-вектор или bool-матрица") from error
            if shape == [sequence_length]:
                rows = [list(mask) for _ in range(batch_size)]
            elif shape == [batch_size, sequence_length]:
                rows = [list(row) for row in mask]
            elif batch_size == 1 and shape == [1, sequence_length]:
                rows = [list(mask[0])]
            else:
                raise R(
                    f"{name}: ожидается форма [{sequence_length}] или "
                    f"[batch, {sequence_length}]"
                )
            if any(type(value) is not bool for row in rows for value in row):
                raise R(f"{name}: True означает padding; элементы должны быть bool")
            return rows

        def _masked_attention_loss(logits, target, query_mask, loss_name):
            if len(logits.shape()) != 3 or logits.shape() != target.shape():
                raise R(
                    "masked cross-attention loss требует одинаковые формы "
                    "[batch, query_sequence, features]"
                )
            mask_rows = _padding_mask_rows(
                query_mask,
                logits.shape()[0],
                logits.shape()[1],
                "query_padding_mask",
            )
            valid_logits = []
            valid_targets = []
            for batch_index, row in enumerate(mask_rows):
                for query_index, padded in enumerate(row):
                    if not padded:
                        valid_logits.append(
                            logits.select(batch_index, axis=0).select(
                                query_index, axis=0
                            )
                        )
                        valid_targets.append(
                            target.select(batch_index, axis=0).select(
                                query_index, axis=0
                            )
                        )
            if not valid_logits:
                raise R("masked cross-attention loss: все query позиции masked")
            return (
                _autograd_loss(
                    GradTensor.stack(valid_logits, axis=0),
                    GradTensor.stack(valid_targets, axis=0),
                    loss_name,
                ),
                len(valid_logits),
            )

        def _batch_padding_masks(mask_dataset, indices, sample_count, name):
            if mask_dataset is None:
                return None
            if isinstance(mask_dataset, Tensor):
                data = mask_dataset.to_list()
            else:
                data = mask_dataset
            if not isinstance(data, list) or not data:
                raise R(f"{name} должен быть bool-вектором или набором масок")
            if all(type(value) is bool for value in data):
                return [list(data) for _ in indices]
            if len(data) != sample_count:
                raise R(
                    f"{name} должен содержать одну маску на пример "
                    "или быть общей bool-маской"
                )
            return [data[index] for index in indices]

        def _validate_checkpointable(value):
            if isinstance(value, DictValue):
                kind = value["kind"] if "kind" in value else None
                if kind == "batch_norm":
                    raise R(
                        "gradient_checkpointing сейчас не поддерживает "
                        "BatchNorm в training mode"
                    )
                if kind == "dropout" and value["rate"] > 0.0:
                    raise R(
                        "gradient_checkpointing требует dropout rate 0, "
                        "чтобы повторный forward был детерминированным"
                    )
                if (
                    kind in ("transformer_block", "transformer_decoder_block")
                    and "dropout" in value
                    and value["dropout"] > 0.0
                ):
                    raise R(
                        "gradient_checkpointing требует dropout 0 в "
                        "Transformer blocks"
                    )
                for _, child in value.items():
                    _validate_checkpointable(child)
            elif isinstance(value, (list, tuple)):
                for child in value:
                    _validate_checkpointable(child)

        def _copy_checkpoint_data(data):
            if isinstance(data, NativeTensorBuffer):
                return NativeTensorBuffer.from_nested(
                    data.to_nested(), data.shape
                )
            if hasattr(data, "copy"):
                return data.copy()
            return copy.deepcopy(data)

        def _checkpointed_forward_layers(model, source, sequence_lengths):
            parameters = _collect_parameters(model)
            def forward(current_source):
                if sequence_lengths is None:
                    return forward_layers([model, current_source, True])
                return forward_layers([
                    model, current_source, True, sequence_lengths,
                ])

            output = forward(source)

            def backward(gradient):
                recompute_source = GradTensor._from_owned(
                    _copy_checkpoint_data(source._data),
                    requires_grad=True,
                )
                recomputed = forward(recompute_source)
                previous_gradients = [parameter.grad for parameter in parameters]
                for parameter in parameters:
                    parameter.zero_grad()
                try:
                    recomputed.backward(gradient)
                    parameter_gradients = [
                        parameter.grad for parameter in parameters
                    ]
                finally:
                    for parameter, previous in zip(
                        parameters, previous_gradients
                    ):
                        parameter.grad = previous
                return (
                    recompute_source.grad,
                    *parameter_gradients,
                )

            return source._result_owned(
                output._data,
                (source, *parameters),
                backward,
            )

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

        def _has_cross_attention_layers(layers):
            for layer in layers:
                if not isinstance(layer, DictValue) or "kind" not in layer:
                    continue
                if layer["kind"] in (
                    "cross_attention", "transformer_decoder_block"
                ):
                    return True
                if layer["kind"] == "residual" and _has_cross_attention_layers(
                    layer["layers"]
                ):
                    return True
            return False

        def _has_cross_attention(model):
            return (
                isinstance(model, DictValue)
                and "layers" in model
                and _has_cross_attention_layers(model["layers"])
            )

        def train_layers(args):
            if len(args) < 6 or len(args) > 15:
                raise R(
                    "nn.train_layers ожидает model, X, Y, epochs, lr, batch_size, "
                    "loss?, optimizer?, show_progress?, input_shape?, options?, "
                    "sequence_lengths?, contexts?, key_padding_masks?, "
                    "query_padding_masks?"
                )
            model, X, Y, epochs, learning_rate, batch_size = args[:6]
            loss_name = args[6] if len(args) >= 7 else "cce"
            optimizer = args[7] if len(args) >= 8 else "adam"
            show_progress = args[8] if len(args) >= 9 else True
            input_shape = args[9] if len(args) >= 10 else None
            training_options = args[10] if len(args) >= 11 else None
            sequence_lengths = args[11] if len(args) >= 12 else None
            attention_contexts = args[12] if len(args) >= 13 else None
            key_padding_masks = args[13] if len(args) >= 14 else None
            query_padding_masks = args[14] if len(args) >= 15 else None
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
            if loss_name not in ("cce", "bce", "mse", "token_cce"):
                raise R(
                    "nn.train_layers: loss должен быть cce, bce, mse или token_cce"
                )
            if optimizer not in ("adam", "adamw", "sgd"):
                raise R(
                    "nn.train_layers: optimizer должен быть adam, adamw или sgd"
                )
            if not isinstance(show_progress, bool):
                raise R("nn.train_layers: show_progress должен быть bool")
            try:
                sample_count = len(X)
                if len(Y) != sample_count or sample_count == 0:
                    raise R("nn.train_layers: X и Y должны иметь одинаковую длину > 0")
            except TypeError as error:
                raise R("nn.train_layers: X и Y должны иметь длину") from error
            if attention_contexts is not None:
                try:
                    if len(attention_contexts) != sample_count:
                        raise R(
                            "nn.train_layers: contexts и X должны иметь "
                            "одинаковую длину"
                        )
                except TypeError as error:
                    raise R("nn.train_layers: contexts должны иметь длину") from error
                if sequence_lengths is not None:
                    raise R(
                        "nn.train_layers: sequence_lengths нельзя совмещать "
                        "с multi-input contexts; используй padding masks"
                    )
            if (
                attention_contexts is None
                and (key_padding_masks is not None or query_padding_masks is not None)
            ):
                raise R(
                    "nn.train_layers: attention masks требуют contexts для "
                    "cross-attention training"
                )
            if attention_contexts is not None and not _has_cross_attention(model):
                raise R(
                    "nn.train_layers: contexts переданы, но модель не содержит "
                    "cross_attention слоя"
                )
            for mask_name, mask_dataset in (
                ("key_padding_masks", key_padding_masks),
                ("query_padding_masks", query_padding_masks),
            ):
                if mask_dataset is not None:
                    if isinstance(mask_dataset, Tensor):
                        mask_data = mask_dataset.to_list()
                    elif isinstance(mask_dataset, list):
                        mask_data = mask_dataset
                    else:
                        raise R(f"nn.train_layers: {mask_name} должен быть списком")
                    mask_length = len(mask_data)
                    if mask_length != sample_count and not all(
                        type(value) is bool for value in mask_data
                    ):
                        raise R(
                            f"nn.train_layers: {mask_name} должен содержать "
                            "маску для каждого примера или одну общую mask"
                        )
            if sequence_lengths is not None:
                if (
                    not isinstance(sequence_lengths, list)
                    or len(sequence_lengths) != sample_count
                    or any(
                        not isinstance(length, int)
                        or isinstance(length, bool)
                        or length <= 0
                        for length in sequence_lengths
                    )
                ):
                    raise R(
                        "nn.train_layers: sequence_lengths должен содержать "
                        "одно положительное целое на каждый пример"
                    )
            if loss_name == "token_cce" and (
                sequence_lengths is None
                or attention_contexts is not None
                or key_padding_masks is not None
                or query_padding_masks is not None
            ):
                raise R(
                    "nn.train_layers: token_cce требует sequence_lengths "
                    "и пока не совмещается с cross-attention masks"
                )
            accumulation_steps = 1
            max_grad_norm = None
            optimizer_state = None
            weight_decay = None
            gradient_checkpointing = False
            mixed_precision = None
            loss_scale = None
            monitor_options = DictValue()
            if training_options is not None:
                if not isinstance(training_options, DictValue):
                    raise R("nn.train_layers: options должны быть словарём")
                for option_name, option_value in training_options.items():
                    if option_name == "accumulation_steps":
                        accumulation_steps = option_value
                    elif option_name == "max_grad_norm":
                        max_grad_norm = option_value
                    elif option_name == "adam_state":
                        optimizer_state = option_value
                    elif option_name == "weight_decay":
                        weight_decay = option_value
                    elif option_name == "gradient_checkpointing":
                        gradient_checkpointing = option_value
                    elif option_name == "mixed_precision":
                        mixed_precision = option_value
                    elif option_name == "loss_scale":
                        loss_scale = option_value
                    else:
                        monitor_options[option_name] = option_value
            if mixed_precision is not None:
                if mixed_precision not in ("float16", "bfloat16"):
                    raise R(
                        "nn.train_layers: mixed_precision должен быть "
                        "'float16' или 'bfloat16'"
                    )
                if get_backend() != "gpu" or get_numpy() is None:
                    raise R(
                        "nn.train_layers: mixed_precision доступен только "
                        "с CUDA backend"
                    )
                if loss_scale is None:
                    loss_scale = 128.0 if mixed_precision == "float16" else 1.0
                if (
                    not isinstance(loss_scale, (int, float))
                    or isinstance(loss_scale, bool)
                    or not _pymath.isfinite(loss_scale)
                    or loss_scale <= 0.0
                ):
                    raise R(
                        "nn.train_layers: loss_scale должен быть конечным > 0"
                    )
                with mixed_precision_context(mixed_precision):
                    pass
            elif loss_scale is not None:
                raise R(
                    "nn.train_layers: loss_scale требует mixed_precision"
                )
            else:
                loss_scale = 1.0
            if not isinstance(gradient_checkpointing, bool):
                raise R(
                    "nn.train_layers: gradient_checkpointing должен быть bool"
                )
            if gradient_checkpointing:
                if (
                    attention_contexts is not None
                    or key_padding_masks is not None
                    or query_padding_masks is not None
                    or _has_cross_attention(model)
                ):
                    raise R(
                        "gradient_checkpointing пока поддерживает только "
                        "модели без cross-attention masks/context"
                    )
                _validate_checkpointable(model)
            if (
                not isinstance(accumulation_steps, int)
                or isinstance(accumulation_steps, bool)
                or accumulation_steps <= 0
            ):
                raise R(
                    "nn.train_layers: accumulation_steps должен быть "
                    "положительным целым"
                )
            if max_grad_norm is not None and (
                not isinstance(max_grad_norm, (int, float))
                or isinstance(max_grad_norm, bool)
                or not _pymath.isfinite(max_grad_norm)
                or max_grad_norm < 0
            ):
                raise R(
                    "nn.train_layers: max_grad_norm должен быть конечным >= 0"
                )
            if (
                (attention_contexts is not None or key_padding_masks is not None
                 or query_padding_masks is not None)
                and len(monitor_options)
            ):
                raise R(
                    "nn.train_layers: validation options пока не поддерживаются "
                    "вместе с multi-input attention data"
                )
            params = _collect_parameters(model)
            if not params:
                raise R("nn.train_layers: в модели нет обучаемых параметров")
            if optimizer_state is not None and optimizer not in ("adam", "adamw"):
                raise R(
                    "nn.train_layers: adam_state можно использовать только "
                    "с optimizer='adam' или 'adamw'"
                )
            if optimizer == "adam":
                if weight_decay is None:
                    weight_decay = 0.0
                if (
                    not isinstance(weight_decay, (int, float))
                    or isinstance(weight_decay, bool)
                    or not _pymath.isfinite(weight_decay)
                    or weight_decay != 0.0
                ):
                    raise R(
                        "nn.train_layers: weight_decay доступен только "
                        "для optimizer='adamw'"
                    )
                if optimizer_state is None:
                    optimizer_state = _new_adam_optimizer_state(
                        params, "adam", 0.0
                    )
                else:
                    _validate_adam_optimizer_state(
                        optimizer_state, params, "nn.train_layers",
                        "adam", 0.0,
                    )
            elif optimizer == "adamw":
                if weight_decay is None:
                    weight_decay = (
                        optimizer_state["weight_decay"]
                        if isinstance(optimizer_state, DictValue)
                        and "weight_decay" in optimizer_state
                        else 0.01
                    )
                if (
                    not isinstance(weight_decay, (int, float))
                    or isinstance(weight_decay, bool)
                    or not _pymath.isfinite(weight_decay)
                    or weight_decay < 0.0
                ):
                    raise R(
                        "nn.train_layers: weight_decay должен быть "
                        "конечным числом >= 0"
                    )
                if optimizer_state is None:
                    optimizer_state = _new_adam_optimizer_state(
                        params, "adamw", weight_decay
                    )
                else:
                    _validate_adam_optimizer_state(
                        optimizer_state, params, "nn.train_layers",
                        "adamw", weight_decay,
                    )
            elif weight_decay is not None:
                raise R(
                    "nn.train_layers: weight_decay доступен только "
                    "для optimizer='adamw'"
                )
            if mixed_precision is not None:
                fp32_dtype = get_numpy().float32
                if any(
                    getattr(parameter._data, "dtype", None) != fp32_dtype
                    for parameter in params
                ):
                    raise R(
                        "nn.train_layers: mixed_precision требует "
                        "FP32 master weights; задайте --gpu-dtype=float32 "
                        "до создания модели"
                    )
                if optimizer in ("adam", "adamw") and not (
                    _adam_moments_match_dtype(
                        optimizer_state, fp32_dtype
                    )
                ):
                    raise R(
                        "nn.train_layers: mixed_precision требует FP32 "
                        "Adam moments; создайте optimizer state после "
                        "установки --gpu-dtype=float32"
                    )
            monitor = None
            if len(monitor_options):
                monitor = _TrainingMonitor(
                    monitor_options,
                    model,
                    X,
                    Y,
                    loss_name,
                    learning_rate,
                    epochs,
                    input_shape=input_shape,
                )
            history = []
            order = list(range(sample_count))
            batches_per_epoch = _pymath.ceil(sample_count / batch_size)
            total_steps = epochs * batches_per_epoch
            for epoch in range(epochs):
                _pyrandom.shuffle(order)
                epoch_loss = 0.0
                epoch_units_seen = 0
                pending_batches = 0
                pending_units = 0
                for batch_index, start in enumerate(
                    range(0, sample_count, batch_size)
                ):
                    indices = order[start:start + batch_size]
                    batch_lengths = (
                        [sequence_lengths[index] for index in indices]
                        if sequence_lengths is not None else None
                    )
                    x_batch = _autograd_batch(X, indices, "train_layers")
                    y_batch = _autograd_batch(Y, indices, "train_layers")
                    context_batch = (
                        _autograd_batch(
                            attention_contexts, indices, "train_layers"
                        )
                        if attention_contexts is not None else None
                    )
                    batch_key_mask = _batch_padding_masks(
                        key_padding_masks, indices, sample_count,
                        "key_padding_masks",
                    )
                    batch_query_mask = _batch_padding_masks(
                        query_padding_masks, indices, sample_count,
                        "query_padding_masks",
                    )
                    x_value = _prepare_graph_input(
                        x_batch, input_shape, isinstance(X, MNISTView)
                    )
                    y_value = (
                        None if loss_name == "token_cce"
                        else _autograd_batch_tensor(Y, y_batch)
                    )
                    with mixed_precision_context(mixed_precision):
                        if attention_contexts is not None:
                            context_value = _prepare_graph_input(
                                context_batch, None,
                                isinstance(attention_contexts, MNISTView),
                            )
                            logits = forward_layers([
                                model, x_value, True, context_value,
                                batch_key_mask, batch_query_mask,
                            ])
                            if batch_query_mask is None:
                                loss_value = _autograd_loss(
                                    logits, y_value, loss_name
                                )
                                batch_units = len(indices)
                            else:
                                loss_value, batch_units = _masked_attention_loss(
                                    logits, y_value, batch_query_mask, loss_name
                                )
                        elif batch_lengths is None:
                            logits = (
                                _checkpointed_forward_layers(
                                    model, x_value, None
                                )
                                if gradient_checkpointing
                                else forward_layers([model, x_value, True])
                            )
                            loss_value = _autograd_loss(
                                logits, y_value, loss_name
                            )
                            batch_units = len(indices)
                        else:
                            logits = (
                                _checkpointed_forward_layers(
                                    model, x_value, batch_lengths
                                )
                                if gradient_checkpointing
                                else forward_layers(
                                    [model, x_value, True, batch_lengths]
                                )
                            )
                            if loss_name == "token_cce":
                                loss_value, batch_units = (
                                    _masked_token_cross_entropy(
                                        logits, y_batch, batch_lengths
                                    )
                                )
                            else:
                                loss_value = _masked_sequence_loss(
                                    logits, y_value, batch_lengths, loss_name
                                )
                                batch_units = sum(batch_lengths)
                        if batch_units <= 0:
                            raise R(
                                "nn.train_layers: batch должен содержать "
                                "хотя бы одну обучающую единицу"
                            )
                        loss_multiplier = loss_scale * (
                            batch_units if accumulation_steps > 1 else 1
                        )
                        if loss_multiplier != 1.0:
                            loss_value.scalar_mul(loss_multiplier).backward()
                        else:
                            loss_value.backward()
                    pending_batches += 1
                    pending_units += batch_units
                    update_now = (
                        pending_batches >= accumulation_steps
                        or batch_index + 1 == batches_per_epoch
                    )
                    if update_now:
                        gradient_scale = (
                            1.0 / pending_units
                            if accumulation_steps > 1 else 1.0
                        ) / loss_scale
                        if gradient_scale != 1.0:
                            scale = gradient_scale

                            def scale_gradient(value):
                                if hasattr(value, "shape") and get_numpy() is not None:
                                    return get_numpy().asarray(
                                        value, dtype=float
                                    ) * scale
                                if isinstance(value, list):
                                    return [scale_gradient(child) for child in value]
                                return float(value) * scale

                            for param in params:
                                if param.grad is not None:
                                    scaled_gradient = scale_gradient(param.grad)
                                    if isinstance(param._grad, NativeTensorBuffer):
                                        scaled_gradient = (
                                            NativeTensorBuffer.from_nested(
                                                scaled_gradient, param.shape()
                                            )
                                        )
                                    param.grad = scaled_gradient
                        if max_grad_norm is not None:
                            grad_clip_norm([params, max_grad_norm])
                        if optimizer in ("adam", "adamw"):
                            for param_index, param in enumerate(params):
                                param.apply_adam(
                                    float(learning_rate),
                                    optimizer_state["states"][param_index],
                                    weight_decay=(
                                        weight_decay
                                        if optimizer == "adamw" else 0.0
                                    ),
                                )
                            optimizer_state["step"] += 1
                        else:
                            for param in params:
                                param.apply_sgd(float(learning_rate))
                        for param in params:
                            param.zero_grad()
                        pending_batches = 0
                        pending_units = 0
                    epoch_loss += loss_value.item() * batch_units
                    epoch_units_seen += batch_units
                    if show_progress:
                        completed_steps = epoch * batches_per_epoch + batch_index + 1
                        width = 20
                        filled = int(width * completed_steps / total_steps)
                        bar = "█" * filled + "░" * (width - filled)
                        running_loss = epoch_loss / epoch_units_seen
                        print(
                            f"\r[{bar}] "
                            f"{int(100 * completed_steps / total_steps)}% "
                            f"loss: {running_loss:.6g}",
                            end="",
                            flush=True,
                        )
                mean_loss = epoch_loss / epoch_units_seen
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
            if len(args) < 3 or len(args) > 9:
                raise R(
                    "nn.evaluate_layers ожидает model, X, Y, loss?, "
                    "input_shape?, sequence_lengths?, contexts?, "
                    "key_padding_masks?, query_padding_masks?"
                )
            model, X, Y = args[:3]
            loss_name = args[3] if len(args) >= 4 else "cce"
            input_shape = args[4] if len(args) >= 5 else None
            sequence_lengths = args[5] if len(args) >= 6 else None
            attention_contexts = args[6] if len(args) >= 7 else None
            key_padding_masks = args[7] if len(args) >= 8 else None
            query_padding_masks = args[8] if len(args) >= 9 else None
            try:
                sample_count = len(X)
                if len(Y) != sample_count or sample_count == 0:
                    raise R("nn.evaluate_layers: X и Y должны иметь одинаковую длину > 0")
            except TypeError as error:
                raise R("nn.evaluate_layers: X и Y должны иметь длину") from error
            if loss_name not in ("cce", "bce", "mse", "token_cce"):
                raise R(
                    "nn.evaluate_layers: loss должен быть cce, bce, mse "
                    "или token_cce"
                )
            if attention_contexts is not None:
                if len(attention_contexts) != sample_count:
                    raise R(
                        "nn.evaluate_layers: contexts и X должны иметь одинаковую длину"
                    )
                if sequence_lengths is not None:
                    raise R(
                        "nn.evaluate_layers: sequence_lengths нельзя совмещать "
                        "с contexts; используй padding masks"
                    )
                if not _has_cross_attention(model):
                    raise R(
                        "nn.evaluate_layers: contexts переданы, но модель не "
                        "содержит cross_attention слоя"
                    )
            if (
                attention_contexts is None
                and (key_padding_masks is not None or query_padding_masks is not None)
            ):
                raise R("nn.evaluate_layers: attention masks требуют contexts")
            if sequence_lengths is not None and (
                not isinstance(sequence_lengths, list)
                or len(sequence_lengths) != sample_count
                or any(
                    not isinstance(length, int)
                    or isinstance(length, bool)
                    or length <= 0
                    for length in sequence_lengths
                )
            ):
                raise R(
                    "nn.evaluate_layers: sequence_lengths должен содержать "
                    "одно положительное целое на каждый пример"
                )
            if loss_name == "token_cce" and (
                sequence_lengths is None or attention_contexts is not None
                or key_padding_masks is not None or query_padding_masks is not None
            ):
                raise R(
                    "nn.evaluate_layers: token_cce требует sequence_lengths "
                    "и пока не совмещается с cross-attention masks"
                )
            total_loss = 0.0
            correct = 0
            total_units = 0
            for start in range(0, sample_count, 256):
                indices = list(range(start, min(start + 256, sample_count)))
                batch_lengths = (
                    [sequence_lengths[index] for index in indices]
                    if sequence_lengths is not None else None
                )
                x_batch = _autograd_batch(X, indices, "evaluate_layers")
                y_batch = _autograd_batch(Y, indices, "evaluate_layers")
                graph_input = _prepare_graph_input(
                    x_batch, input_shape, isinstance(X, MNISTView)
                )
                context_batch = (
                    _autograd_batch(
                        attention_contexts, indices, "evaluate_layers"
                    )
                    if attention_contexts is not None else None
                )
                batch_key_mask = _batch_padding_masks(
                    key_padding_masks, indices, sample_count,
                    "key_padding_masks",
                )
                batch_query_mask = _batch_padding_masks(
                    query_padding_masks, indices, sample_count,
                    "query_padding_masks",
                )
                if attention_contexts is not None:
                    context_value = _prepare_graph_input(context_batch, None)
                    logits = forward_layers([
                        model, graph_input, False, context_value,
                        batch_key_mask, batch_query_mask,
                    ])
                elif batch_lengths is None:
                    logits = forward_layers([model, graph_input, False])
                else:
                    logits = forward_layers(
                        [model, graph_input, False, batch_lengths]
                    )
                target = (
                    None if loss_name == "token_cce"
                    else _autograd_batch_tensor(Y, y_batch)
                )
                if loss_name == "token_cce":
                    batch_loss, batch_units = _masked_token_cross_entropy(
                        logits, y_batch, batch_lengths
                    )
                elif batch_query_mask is not None:
                    batch_loss, batch_units = _masked_attention_loss(
                        logits, target, batch_query_mask, loss_name
                    )
                elif batch_lengths is None:
                    batch_loss = _autograd_loss(
                        logits, target, loss_name
                    )
                    batch_units = (
                        logits.shape()[0] * logits.shape()[1]
                        if len(logits.shape()) == 3 else len(indices)
                    )
                else:
                    batch_loss = _masked_sequence_loss(
                        logits, target, batch_lengths, loss_name
                    )
                    batch_units = sum(batch_lengths)
                total_loss += batch_loss.item() * batch_units
                total_units += batch_units
                output = logits.data
                if hasattr(output, "shape"):
                    output = output.tolist()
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
                elif len(logits.shape()) == 3:
                    mask_rows = (
                        _padding_mask_rows(
                            batch_query_mask,
                            logits.shape()[0],
                            logits.shape()[1],
                            "query_padding_mask",
                        )
                        if batch_query_mask is not None
                        else [
                            [False] * logits.shape()[1]
                            for _ in range(logits.shape()[0])
                        ]
                    )
                    for sample_index, row_mask in enumerate(mask_rows):
                        valid_length = (
                            batch_lengths[sample_index]
                            if batch_lengths is not None else logits.shape()[1]
                        )
                        for time_index in range(valid_length):
                            if row_mask[time_index]:
                                continue
                            row = output[sample_index][time_index]
                            label = y_batch[sample_index][time_index]
                            if loss_name == "token_cce":
                                correct += int(row.index(max(row)) == label)
                            elif len(row) == 1:
                                target_value = (
                                    label[0] if isinstance(label, list) else label
                                )
                                correct += int(
                                    (row[0] >= 0.0) == (target_value >= 0.5)
                                )
                            else:
                                correct += int(
                                    row.index(max(row))
                                    == label.index(max(label))
                                )
            return [total_loss / total_units, correct / total_units]

        def predict_layers(args):
            if len(args) < 2 or len(args) > 8:
                raise R(
                    "nn.predict_layers ожидает model, X, limit?, input_shape?, "
                    "sequence_lengths?, contexts?, key_padding_masks?, "
                    "query_padding_masks?"
                )
            model, X = args[:2]
            limit = args[2] if len(args) >= 3 else None
            input_shape = args[3] if len(args) >= 4 else None
            sequence_lengths = args[4] if len(args) >= 5 else None
            attention_contexts = args[5] if len(args) >= 6 else None
            key_padding_masks = args[6] if len(args) >= 7 else None
            query_padding_masks = args[7] if len(args) >= 8 else None
            if limit is not None and (
                not isinstance(limit, int) or isinstance(limit, bool) or limit < 0
            ):
                raise R("nn.predict_layers: limit должен быть целым >= 0")
            count = len(X)
            if attention_contexts is not None:
                if len(attention_contexts) != count:
                    raise R(
                        "nn.predict_layers: contexts и X должны иметь одинаковую длину"
                    )
                if sequence_lengths is not None:
                    raise R(
                        "nn.predict_layers: sequence_lengths нельзя совмещать "
                        "с contexts; используй padding masks"
                    )
                if not _has_cross_attention(model):
                    raise R(
                        "nn.predict_layers: contexts переданы, но модель не "
                        "содержит cross_attention слоя"
                    )
            if (
                attention_contexts is None
                and (key_padding_masks is not None or query_padding_masks is not None)
            ):
                raise R("nn.predict_layers: attention masks требуют contexts")
            if sequence_lengths is not None and (
                not isinstance(sequence_lengths, list)
                or len(sequence_lengths) != count
                or any(
                    not isinstance(length, int)
                    or isinstance(length, bool)
                    or length <= 0
                    for length in sequence_lengths
                )
            ):
                raise R(
                    "nn.predict_layers: sequence_lengths должен содержать "
                    "одно положительное целое на каждый пример"
                )
            if limit is not None:
                count = min(count, limit)
            predictions = []
            for start in range(0, count, 256):
                indices = list(range(start, min(start + 256, count)))
                x_batch = _autograd_batch(X, indices, "predict_layers")
                graph_input = _prepare_graph_input(
                    x_batch, input_shape, isinstance(X, MNISTView)
                )
                context_batch = (
                    _autograd_batch(
                        attention_contexts, indices, "predict_layers"
                    )
                    if attention_contexts is not None else None
                )
                batch_key_mask = _batch_padding_masks(
                    key_padding_masks, indices, len(X),
                    "key_padding_masks",
                )
                batch_query_mask = _batch_padding_masks(
                    query_padding_masks, indices, len(X),
                    "query_padding_masks",
                )
                if attention_contexts is not None:
                    context_value = _prepare_graph_input(context_batch, None)
                    logits = forward_layers([
                        model, graph_input, False, context_value,
                        batch_key_mask, batch_query_mask,
                    ])
                elif sequence_lengths is None:
                    logits = forward_layers([model, graph_input, False])
                else:
                    batch_lengths = [
                        sequence_lengths[index] for index in indices
                    ]
                    logits = forward_layers(
                        [model, graph_input, False, batch_lengths]
                    )
                logits_shape = logits.shape()
                if (
                    len(logits_shape) in (2, 3)
                    and logits_shape[-1] == 1
                ):
                    probabilities = logits.sigmoid().data
                else:
                    probabilities = logits.softmax().data
                array_module = get_numpy()
                if sequence_lengths is not None and len(logits_shape) == 3:
                    if (
                        array_module is not None
                        and hasattr(probabilities, "shape")
                    ):
                        time_indexes = array_module.arange(
                            logits_shape[1]
                        )[None, :]
                        length_limits = array_module.asarray(
                            batch_lengths
                        )[:, None]
                        padded_steps = time_indexes >= length_limits
                        probabilities = array_module.where(
                            padded_steps[:, :, None],
                            0.0,
                            probabilities,
                        )
                    else:
                        for batch_index, length in enumerate(batch_lengths):
                            for time_index in range(
                                length, logits_shape[1]
                            ):
                                probabilities[batch_index][time_index] = [
                                    0.0
                                ] * logits_shape[2]
                if batch_query_mask is not None and len(logits_shape) == 3:
                    mask_rows = _padding_mask_rows(
                        batch_query_mask,
                        logits_shape[0],
                        logits_shape[1],
                        "query_padding_mask",
                    )
                    if (
                        array_module is not None
                        and hasattr(probabilities, "shape")
                    ):
                        query_mask = array_module.asarray(
                            mask_rows,
                            dtype=bool,
                        )
                        probabilities = array_module.where(
                            query_mask[:, :, None],
                            0.0,
                            probabilities,
                        )
                    else:
                        for batch_index, row in enumerate(mask_rows):
                            for time_index, padded in enumerate(row):
                                if padded:
                                    probabilities[batch_index][time_index] = [
                                        0.0
                                    ] * logits_shape[2]
                if hasattr(probabilities, "tolist"):
                    probabilities = probabilities.tolist()
                predictions.extend(probabilities)
            return predictions

        def train_sequence_layers(args):
            if len(args) < 7 or len(args) > 10:
                raise R(
                    "nn.train_sequence_layers ожидает model, X, Y, lengths, "
                    "epochs, lr, batch_size, loss?, optimizer?, show_progress?"
                )
            model, X, Y, lengths, epochs, learning_rate, batch_size = args[:7]
            loss_name = args[7] if len(args) >= 8 else "cce"
            optimizer = args[8] if len(args) >= 9 else "adam"
            show_progress = args[9] if len(args) >= 10 else True
            return train_layers([
                model, X, Y, epochs, learning_rate, batch_size,
                loss_name, optimizer, show_progress, None, None, lengths,
            ])

        def evaluate_sequence_layers(args):
            if len(args) not in (4, 5):
                raise R(
                    "nn.evaluate_sequence_layers ожидает model, X, Y, "
                    "lengths и loss?"
                )
            model, X, Y, lengths = args[:4]
            loss_name = args[4] if len(args) == 5 else "cce"
            return evaluate_layers([
                model, X, Y, loss_name, None, lengths,
            ])

        def predict_sequence_layers(args):
            if len(args) not in (3, 4):
                raise R(
                    "nn.predict_sequence_layers ожидает model, X, lengths "
                    "и limit?"
                )
            model, X, lengths = args[:3]
            limit = args[3] if len(args) == 4 else None
            return predict_layers([model, X, limit, None, lengths])

        def train_cross_attention_layers(args):
            if len(args) < 7 or len(args) > 12:
                raise R(
                    "nn.train_cross_attention_layers ожидает model, queries, "
                    "contexts, targets, epochs, lr, batch_size, loss?, "
                    "optimizer?, show_progress?, key_masks?, query_masks?"
                )
            model, queries, contexts, targets = args[:4]
            epochs, learning_rate, batch_size = args[4:7]
            loss_name = args[7] if len(args) >= 8 else "cce"
            optimizer = args[8] if len(args) >= 9 else "adam"
            show_progress = args[9] if len(args) >= 10 else True
            key_masks = args[10] if len(args) >= 11 else None
            query_masks = args[11] if len(args) >= 12 else None
            return train_layers([
                model, queries, targets, epochs, learning_rate, batch_size,
                loss_name, optimizer, show_progress, None, None, None,
                contexts, key_masks, query_masks,
            ])

        def evaluate_cross_attention_layers(args):
            if len(args) < 4 or len(args) > 7:
                raise R(
                    "nn.evaluate_cross_attention_layers ожидает model, queries, "
                    "contexts, targets, loss?, key_masks?, query_masks?"
                )
            model, queries, contexts, targets = args[:4]
            loss_name = args[4] if len(args) >= 5 else "cce"
            key_masks = args[5] if len(args) >= 6 else None
            query_masks = args[6] if len(args) >= 7 else None
            return evaluate_layers([
                model, queries, targets, loss_name, None, None,
                contexts, key_masks, query_masks,
            ])

        def predict_cross_attention_layers(args):
            if len(args) < 3 or len(args) > 6:
                raise R(
                    "nn.predict_cross_attention_layers ожидает model, queries, "
                    "contexts, limit?, key_masks?, query_masks?"
                )
            model, queries, contexts = args[:3]
            limit = args[3] if len(args) >= 4 else None
            key_masks = args[4] if len(args) >= 5 else None
            query_masks = args[5] if len(args) >= 6 else None
            return predict_layers([
                model, queries, limit, None, None,
                contexts, key_masks, query_masks,
            ])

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
            array_module = _cupy_gpu_module()
            if array_module is not None:
                dtype = array_module.asarray(0.0).dtype
                W = Tensor(
                    array_module.random.uniform(
                        -limit,
                        limit,
                        size=(out_dim, in_dim),
                    ).astype(dtype, copy=False)
                )
                b = Tensor(array_module.zeros(out_dim, dtype=dtype))
            else:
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
            if get_backend() == "gpu":
                get_numpy().random.seed(seed)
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

        def load_text(args):
            if len(args) != 1 or not isinstance(args[0], str):
                raise R("nn.load_text ожидает путь к UTF-8 тексту")
            try:
                with open(_resolve_path(args[0]), "r", encoding="utf-8") as source:
                    return source.read()
            except (OSError, UnicodeDecodeError) as error:
                raise R(f"nn.load_text: не удалось прочитать текст: {error}")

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

        def _validate_bpe(tokenizer, caller):
            special_tokens = (
                tokenizer["special_tokens"]
                if isinstance(tokenizer, DictValue)
                and "special_tokens" in tokenizer else []
            )
            if (
                not isinstance(tokenizer, DictValue)
                or "kind" not in tokenizer
                or tokenizer["kind"] != "byte_bpe"
                or "version" not in tokenizer
                or tokenizer["version"] != 1
                or "merges" not in tokenizer
                or not isinstance(tokenizer["merges"], list)
                or not isinstance(special_tokens, list)
                or any(
                    not isinstance(token, str) or not token
                    for token in special_tokens
                )
                or len(set(special_tokens)) != len(special_tokens)
                or "vocab_size" not in tokenizer
                or tokenizer["vocab_size"]
                != 256 + len(tokenizer["merges"]) + len(special_tokens)
                or (
                    "min_frequency" in tokenizer
                    and (
                        not isinstance(tokenizer["min_frequency"], int)
                        or isinstance(tokenizer["min_frequency"], bool)
                        or tokenizer["min_frequency"] <= 0
                    )
                )
            ):
                raise R(f"{caller}: некорректный byte-BPE tokenizer")
            for index, pair in enumerate(tokenizer["merges"]):
                next_id = 256 + index
                if (
                    not isinstance(pair, list)
                    or len(pair) != 2
                    or any(
                        not isinstance(token_id, int)
                        or isinstance(token_id, bool)
                        or token_id < 0
                        or token_id >= next_id
                        for token_id in pair
                    )
                ):
                    raise R(f"{caller}: некорректное BPE merge #{index}")

        def bpe_train(args):
            if len(args) < 2 or len(args) > 4:
                raise R(
                    "nn.bpe_train ожидает corpus, vocab_size, min_frequency? "
                    "и special_tokens?"
                )
            corpus, vocab_size = args[:2]
            min_frequency = 2
            special_tokens = []
            if len(args) >= 3:
                if isinstance(args[2], list):
                    special_tokens = args[2]
                else:
                    min_frequency = args[2]
            if len(args) == 4:
                special_tokens = args[3]
            if isinstance(corpus, str):
                corpus = [corpus]
            if (
                not isinstance(corpus, list)
                or not corpus
                or any(not isinstance(text, str) for text in corpus)
            ):
                raise R("nn.bpe_train: corpus должен быть строкой или списком строк")
            if (
                not isinstance(vocab_size, int)
                or isinstance(vocab_size, bool)
                or vocab_size < 256
                or vocab_size > 1_000_000
            ):
                raise R("nn.bpe_train: vocab_size должен быть в диапазоне 256..1000000")
            if (
                not isinstance(min_frequency, int)
                or isinstance(min_frequency, bool)
                or min_frequency <= 0
            ):
                raise R("nn.bpe_train: min_frequency должен быть положительным целым")
            if (
                not isinstance(special_tokens, list)
                or any(
                    not isinstance(token, str) or not token
                    for token in special_tokens
                )
                or len(set(special_tokens)) != len(special_tokens)
            ):
                raise R(
                    "nn.bpe_train: special_tokens должен быть списком "
                    "уникальных непустых строк"
                )
            if vocab_size < 256 + len(special_tokens):
                raise R(
                    "nn.bpe_train: vocab_size должен вместить байты и "
                    "special tokens"
                )
            sequences = [
                list(text.encode("utf-8"))
                for text in corpus
            ]
            merges = []
            for _ in range(vocab_size - 256 - len(special_tokens)):
                pair_counts = Counter()
                for sequence in sequences:
                    pair_counts.update(zip(sequence, sequence[1:]))
                if not pair_counts:
                    break
                highest_count = max(pair_counts.values())
                if highest_count < min_frequency:
                    break
                pair = min(
                    pair for pair, count in pair_counts.items()
                    if count == highest_count
                )
                merged_id = 256 + len(merges)
                merges.append([pair[0], pair[1]])
                updated_sequences = []
                for sequence in sequences:
                    updated = []
                    index = 0
                    while index < len(sequence):
                        if (
                            index + 1 < len(sequence)
                            and sequence[index] == pair[0]
                            and sequence[index + 1] == pair[1]
                        ):
                            updated.append(merged_id)
                            index += 2
                        else:
                            updated.append(sequence[index])
                            index += 1
                    updated_sequences.append(updated)
                sequences = updated_sequences
            tokenizer = DictValue()
            tokenizer["kind"] = "byte_bpe"
            tokenizer["version"] = 1
            tokenizer["vocab_size"] = (
                256 + len(merges) + len(special_tokens)
            )
            tokenizer["min_frequency"] = min_frequency
            tokenizer["merges"] = merges
            tokenizer["special_tokens"] = list(special_tokens)
            return tokenizer

        def bpe_encode(args):
            if len(args) != 2 or not isinstance(args[1], str):
                raise R("nn.bpe_encode ожидает tokenizer и text")
            tokenizer, text = args
            _validate_bpe(tokenizer, "nn.bpe_encode")

            def encode_plain(segment):
                sequence = list(segment.encode("utf-8"))
                for merge_index, pair in enumerate(tokenizer["merges"]):
                    merged_id = 256 + merge_index
                    updated = []
                    index = 0
                    while index < len(sequence):
                        if (
                            index + 1 < len(sequence)
                            and sequence[index] == pair[0]
                            and sequence[index + 1] == pair[1]
                        ):
                            updated.append(merged_id)
                            index += 2
                        else:
                            updated.append(sequence[index])
                            index += 1
                    sequence = updated
                return sequence

            special_tokens = (
                tokenizer["special_tokens"]
                if "special_tokens" in tokenizer else []
            )
            token_ids = []
            offset = 0
            while offset < len(text):
                matches = [
                    (position, -len(token), token_index)
                    for token_index, token in enumerate(special_tokens)
                    if (position := text.find(token, offset)) >= 0
                ]
                if not matches:
                    token_ids.extend(encode_plain(text[offset:]))
                    break
                position, _, token_index = min(matches)
                token_ids.extend(encode_plain(text[offset:position]))
                token_ids.append(
                    256 + len(tokenizer["merges"]) + token_index
                )
                offset = position + len(special_tokens[token_index])
            return token_ids

        def bpe_decode(args):
            if len(args) != 2:
                raise R("nn.bpe_decode ожидает tokenizer и token_ids")
            tokenizer, token_ids = args
            _validate_bpe(tokenizer, "nn.bpe_decode")
            if (
                not isinstance(token_ids, list)
                or any(
                    not isinstance(token_id, int)
                    or isinstance(token_id, bool)
                    or token_id < 0
                    or token_id >= tokenizer["vocab_size"]
                    for token_id in token_ids
                )
            ):
                raise R("nn.bpe_decode: token_ids содержат неизвестный token ID")
            byte_tokens = [[value] for value in range(256)]
            for pair in tokenizer["merges"]:
                byte_tokens.append(
                    byte_tokens[pair[0]] + byte_tokens[pair[1]]
                )
            decoded = bytearray()
            parts = []
            special_tokens = (
                tokenizer["special_tokens"]
                if "special_tokens" in tokenizer else []
            )
            special_offset = 256 + len(tokenizer["merges"])
            for token_id in token_ids:
                if token_id < special_offset:
                    decoded.extend(byte_tokens[token_id])
                else:
                    try:
                        parts.append(decoded.decode("utf-8"))
                    except UnicodeDecodeError as error:
                        raise R(
                            "nn.bpe_decode: последовательность token IDs "
                            "не образует UTF-8"
                        ) from error
                    decoded.clear()
                    parts.append(
                        special_tokens[token_id - special_offset]
                    )
            try:
                parts.append(decoded.decode("utf-8"))
                return "".join(parts)
            except UnicodeDecodeError as error:
                raise R(
                    "nn.bpe_decode: последовательность token IDs не образует UTF-8"
                ) from error

        def bpe_save(args):
            if len(args) != 2 or not isinstance(args[1], str):
                raise R("nn.bpe_save ожидает tokenizer и path")
            tokenizer, path = args
            _validate_bpe(tokenizer, "nn.bpe_save")
            full_path = _resolve_path(path)
            parent = os.path.dirname(full_path) or "."
            temporary_path = None
            try:
                descriptor, temporary_path = tempfile.mkstemp(
                    prefix=".uray-bpe-", suffix=".tmp", dir=parent
                )
                with os.fdopen(descriptor, "w", encoding="utf-8") as output:
                    json.dump({
                        "format": "uray_byte_bpe",
                        "version": tokenizer["version"],
                        "vocab_size": tokenizer["vocab_size"],
                        "min_frequency": (
                            tokenizer["min_frequency"]
                            if "min_frequency" in tokenizer else 2
                        ),
                        "merges": tokenizer["merges"],
                        "special_tokens": (
                            tokenizer["special_tokens"]
                            if "special_tokens" in tokenizer else []
                        ),
                    }, output, ensure_ascii=False, separators=(",", ":"))
                    output.flush()
                    os.fsync(output.fileno())
                os.replace(temporary_path, full_path)
            except (OSError, TypeError, ValueError) as error:
                if temporary_path and os.path.exists(temporary_path):
                    try:
                        os.unlink(temporary_path)
                    except OSError:
                        pass
                raise R(f"nn.bpe_save: не удалось записать tokenizer: {error}")
            return full_path

        def bpe_load(args):
            if len(args) != 1 or not isinstance(args[0], str):
                raise R("nn.bpe_load ожидает path")
            full_path = _resolve_path(args[0])
            try:
                with open(full_path, "r", encoding="utf-8") as source:
                    data = json.load(source)
            except (OSError, ValueError) as error:
                raise R(f"nn.bpe_load: не удалось прочитать tokenizer: {error}")
            if (
                not isinstance(data, dict)
                or data.get("format") != "uray_byte_bpe"
                or data.get("version") != 1
                or not isinstance(data.get("merges"), list)
                or not isinstance(data.get("special_tokens", []), list)
            ):
                raise R("nn.bpe_load: неизвестный формат tokenizer")
            tokenizer = DictValue()
            tokenizer["kind"] = "byte_bpe"
            tokenizer["version"] = 1
            tokenizer["vocab_size"] = data.get("vocab_size")
            tokenizer["min_frequency"] = data.get("min_frequency", 2)
            tokenizer["merges"] = data["merges"]
            tokenizer["special_tokens"] = data.get("special_tokens", [])
            _validate_bpe(tokenizer, "nn.bpe_load")
            return tokenizer

        def causal_lm_batch(args):
            if len(args) < 2 or len(args) > 3:
                raise R(
                    "nn.causal_lm_batch ожидает token_sequences, vocab_size "
                    "и pad_token_id?"
                )
            token_sequences, vocab_size = args[:2]
            pad_token_id = args[2] if len(args) == 3 else 0
            if (
                not isinstance(vocab_size, int)
                or isinstance(vocab_size, bool)
                or vocab_size <= 0
            ):
                raise R("nn.causal_lm_batch: vocab_size должен быть > 0")
            if (
                not isinstance(pad_token_id, int)
                or isinstance(pad_token_id, bool)
                or not 0 <= pad_token_id < vocab_size
            ):
                raise R(
                    "nn.causal_lm_batch: pad_token_id вне vocabulary"
                )
            if isinstance(token_sequences, Tensor):
                token_sequences = token_sequences.to_list()
            if (
                not isinstance(token_sequences, list)
                or not token_sequences
            ):
                raise R(
                    "nn.causal_lm_batch: ожидается непустой список token sequences"
                )
            if token_sequences and all(
                isinstance(token, int) and not isinstance(token, bool)
                for token in token_sequences
            ):
                token_sequences = [token_sequences]
            if any(
                not isinstance(sequence, list)
                or len(sequence) < 2
                or any(
                    not isinstance(token, int)
                    or isinstance(token, bool)
                    or not 0 <= token < vocab_size
                    for token in sequence
                )
                for sequence in token_sequences
            ):
                raise R(
                    "nn.causal_lm_batch: каждая sequence должна содержать "
                    "минимум два token ID из vocabulary"
                )
            lengths = [len(sequence) - 1 for sequence in token_sequences]
            maximum_length = max(lengths)
            inputs = []
            targets = []
            for sequence, length in zip(token_sequences, lengths):
                inputs.append(
                    list(sequence[:-1])
                    + [pad_token_id] * (maximum_length - length)
                )
                targets.append(
                    list(sequence[1:])
                    + [pad_token_id] * (maximum_length - length)
                )
            result = DictValue()
            result["input_ids"] = inputs
            result["target_ids"] = targets
            result["sequence_lengths"] = lengths
            result["pad_token_id"] = pad_token_id
            return result

        def causal_lm_dataset(args):
            if len(args) < 2 or len(args) > 4:
                raise R(
                    "nn.causal_lm_dataset ожидает token_ids, context_length, "
                    "validation_ratio? и stride?"
                )
            token_ids, context_length = args[:2]
            validation_ratio = args[2] if len(args) > 2 else 0.1
            stride = args[3] if len(args) > 3 else context_length
            if isinstance(token_ids, Tensor):
                token_ids = token_ids.to_list()
            if (
                not isinstance(token_ids, list)
                or any(
                    not isinstance(token_id, int)
                    or isinstance(token_id, bool)
                    or token_id < 0
                    for token_id in token_ids
                )
            ):
                raise R("nn.causal_lm_dataset: token_ids должен быть списком ID >= 0")
            if (
                not isinstance(context_length, int)
                or isinstance(context_length, bool)
                or context_length <= 0
            ):
                raise R(
                    "nn.causal_lm_dataset: context_length должен быть целым > 0"
                )
            if (
                not isinstance(validation_ratio, (int, float))
                or isinstance(validation_ratio, bool)
                or not _pymath.isfinite(validation_ratio)
                or not 0.0 <= validation_ratio < 1.0
            ):
                raise R(
                    "nn.causal_lm_dataset: validation_ratio должен быть "
                    "в диапазоне [0, 1)"
                )
            if (
                not isinstance(stride, int)
                or isinstance(stride, bool)
                or stride <= 0
                or stride > context_length
            ):
                raise R(
                    "nn.causal_lm_dataset: stride должен быть в диапазоне "
                    "1..context_length"
                )
            if validation_ratio == 0.0:
                split_index = len(token_ids)
            else:
                split_index = int(len(token_ids) * (1.0 - validation_ratio))
                if split_index < 2 or len(token_ids) - split_index < 2:
                    raise R(
                        "nn.causal_lm_dataset: token_ids мало для непустых "
                        "train и validation splits"
                    )

            def make_windows(segment):
                windows = []
                start = 0
                while start + 1 < len(segment):
                    end = min(start + context_length + 1, len(segment))
                    windows.append(segment[start:end])
                    if end == len(segment):
                        break
                    start += stride
                return windows

            train_sequences = make_windows(token_ids[:split_index])
            validation_sequences = (
                make_windows(token_ids[split_index:])
                if validation_ratio > 0.0 else []
            )
            if not train_sequences or (
                validation_ratio > 0.0 and not validation_sequences
            ):
                raise R(
                    "nn.causal_lm_dataset: недостаточно token IDs для окон "
                    "заданной длины и split"
                )
            result = DictValue()
            result["train"] = train_sequences
            result["validation"] = validation_sequences
            result["split_index"] = split_index
            return result

        def streaming_causal_lm_dataset(args):
            if len(args) < 3 or len(args) > 6:
                raise R(
                    "nn.streaming_causal_lm_dataset ожидает path, tokenizer, "
                    "context_length и validation_ratio?, split?, stride?"
                )
            path, tokenizer, context_length = args[:3]
            if not isinstance(path, str):
                raise R("nn.streaming_causal_lm_dataset: path должен быть строкой")
            validation_ratio = args[3] if len(args) > 3 else 0.0
            split = args[4] if len(args) > 4 else "train"
            stride = args[5] if len(args) > 5 else context_length
            _validate_bpe(tokenizer, "nn.streaming_causal_lm_dataset")
            special_tokens = (
                tokenizer["special_tokens"]
                if "special_tokens" in tokenizer else []
            )

            def encode_text(text):
                return bpe_encode([tokenizer, text])

            try:
                return StreamingCausalLMDataset(
                    _resolve_path(path),
                    encode_text,
                    context_length,
                    stride,
                    validation_ratio,
                    split,
                    "<bos>" if "<bos>" in special_tokens else None,
                    "<eos>" if "<eos>" in special_tokens else None,
                    tokenizer["vocab_size"],
                )
            except (OSError, UnicodeDecodeError, ValueError) as error:
                raise R(
                    f"nn.streaming_causal_lm_dataset: {error}"
                ) from error

        def _streaming_causal_lm_groups(dataset, group_size):
            group = []
            try:
                for token_sequence in dataset:
                    group.append(token_sequence)
                    if len(group) >= group_size:
                        yield group
                        group = []
            except ValueError as error:
                raise R(
                    f"streaming causal dataset: {error}"
                ) from error
            if group:
                yield group

        def train_streaming_causal_lm(args):
            if len(args) < 5 or len(args) > 8:
                raise R(
                    "nn.train_streaming_causal_lm ожидает model, dataset, "
                    "epochs, learning_rate, batch_size, optimizer?, "
                    "show_progress?, options?"
                )
            model, dataset, epochs, learning_rate, batch_size = args[:5]
            optimizer = args[5] if len(args) > 5 else "adamw"
            show_progress = args[6] if len(args) > 6 else False
            options = args[7] if len(args) > 7 else None
            if not isinstance(dataset, StreamingCausalLMDataset):
                raise R(
                    "nn.train_streaming_causal_lm ожидает "
                    "StreamingCausalLMDataset"
                )
            if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs <= 0:
                raise R("nn.train_streaming_causal_lm: epochs должен быть > 0")
            if (
                not isinstance(batch_size, int)
                or isinstance(batch_size, bool)
                or batch_size <= 0
            ):
                raise R(
                    "nn.train_streaming_causal_lm: batch_size должен быть > 0"
                )
            if not isinstance(show_progress, bool):
                raise R(
                    "nn.train_streaming_causal_lm: show_progress должен быть bool"
                )
            if options is not None and not isinstance(options, DictValue):
                raise R("nn.train_streaming_causal_lm: options должен быть словарём")
            accumulation_steps = (
                options["accumulation_steps"]
                if options is not None and "accumulation_steps" in options
                else 1
            )
            if (
                not isinstance(accumulation_steps, int)
                or isinstance(accumulation_steps, bool)
                or accumulation_steps <= 0
            ):
                raise R(
                    "nn.train_streaming_causal_lm: accumulation_steps должен "
                    "быть положительным целым"
                )
            if optimizer in ("adam", "adamw"):
                if options is None:
                    options = DictValue()
                if "adam_state" not in options:
                    weight_decay = (
                        options["weight_decay"]
                        if "weight_decay" in options
                        else (0.01 if optimizer == "adamw" else 0.0)
                    )
                    options["adam_state"] = adam_optimizer_init([
                        model, optimizer, weight_decay,
                    ])
            group_size = batch_size * accumulation_steps
            history = []
            for _ in range(epochs):
                total_loss = 0.0
                total_tokens = 0
                for token_group in _streaming_causal_lm_groups(
                    dataset, group_size
                ):
                    batch = causal_lm_batch([
                        token_group, dataset.vocab_size,
                    ])
                    group_history = train_layers([
                        model,
                        batch["input_ids"],
                        batch["target_ids"],
                        1,
                        learning_rate,
                        batch_size,
                        "token_cce",
                        optimizer,
                        False,
                        None,
                        options,
                        batch["sequence_lengths"],
                    ])
                    token_count = sum(batch["sequence_lengths"])
                    total_loss += group_history[0] * token_count
                    total_tokens += token_count
                if total_tokens <= 0:
                    raise R(
                        "nn.train_streaming_causal_lm: stream не содержит "
                        "достаточно token IDs для causal windows"
                    )
                epoch_loss = total_loss / total_tokens
                history.append(epoch_loss)
                if show_progress:
                    print(
                        f"epoch {len(history)}/{epochs}: "
                        f"loss={epoch_loss:.6f}, tokens={total_tokens}"
                    )
            return history

        def evaluate_streaming_causal_lm(args):
            if len(args) != 3:
                raise R(
                    "nn.evaluate_streaming_causal_lm ожидает model, dataset "
                    "и batch_size"
                )
            model, dataset, batch_size = args
            if not isinstance(dataset, StreamingCausalLMDataset):
                raise R(
                    "nn.evaluate_streaming_causal_lm ожидает "
                    "StreamingCausalLMDataset"
                )
            if (
                not isinstance(batch_size, int)
                or isinstance(batch_size, bool)
                or batch_size <= 0
            ):
                raise R(
                    "nn.evaluate_streaming_causal_lm: batch_size должен быть > 0"
                )
            total_loss = 0.0
            total_accuracy = 0.0
            total_tokens = 0
            for token_group in _streaming_causal_lm_groups(
                dataset, batch_size
            ):
                batch = causal_lm_batch([
                    token_group, dataset.vocab_size,
                ])
                metrics = evaluate_layers([
                    model,
                    batch["input_ids"],
                    batch["target_ids"],
                    "token_cce",
                    None,
                    batch["sequence_lengths"],
                ])
                token_count = sum(batch["sequence_lengths"])
                total_loss += metrics[0] * token_count
                total_accuracy += metrics[1] * token_count
                total_tokens += token_count
            if total_tokens <= 0:
                raise R(
                    "nn.evaluate_streaming_causal_lm: stream не содержит "
                    "достаточно token IDs для causal windows"
                )
            return [
                total_loss / total_tokens,
                total_accuracy / total_tokens,
            ]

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
                if kind in (
                    "linear", "conv1d", "conv2d", "conv3d",
                    "conv_transpose1d", "conv_transpose2d",
                    "conv_transpose3d", "graph_conv"
                ):
                    plain["W"] = layer["W"].to_list()
                    plain["b"] = layer["b"].to_list()
                    if kind == "graph_conv":
                        plain["edge_sources"] = list(layer["edge_sources"])
                        plain["edge_targets"] = list(layer["edge_targets"])
                elif kind in ("embedding", "positional_encoding"):
                    plain["W"] = layer["W"].to_list()
                elif kind in ("rnn", "lstm", "gru"):
                    plain["input_size"] = layer["input_size"]
                    plain["hidden_size"] = layer["hidden_size"]
                    plain["num_layers"] = layer["num_layers"]
                    plain["bidirectional"] = layer["bidirectional"]
                    plain["dropout"] = layer["dropout"]
                    plain["layers"] = [
                        {
                            "directions": [
                                {
                                    "input_size": cell["input_size"],
                                    "hidden_size": cell["hidden_size"],
                                    "parameters": {
                                        name: cell[name].to_list()
                                        for name in _recurrent_parameter_names(kind)
                                    },
                                }
                                for cell in stage["directions"]
                            ]
                        }
                        for stage in layer["layers"]
                    ]
                if kind in (
                    "conv1d", "conv2d", "conv3d",
                    "conv_transpose1d", "conv_transpose2d",
                    "conv_transpose3d"
                ):
                    plain["stride"] = layer["stride"]
                    plain["padding"] = layer["padding"]
                    if kind == "conv1d":
                        plain["dilation"] = layer["dilation"]
                    elif kind == "conv2d":
                        plain["groups"] = (
                            layer["groups"] if "groups" in layer else 1
                        )
                    elif kind in (
                        "conv_transpose1d", "conv_transpose2d",
                        "conv_transpose3d",
                    ):
                        plain["output_padding"] = layer["output_padding"]
                elif kind == "activation":
                    plain["name"] = layer["name"]
                elif kind == "max_pool2d":
                    plain["kernel"] = layer["kernel"]
                    plain["stride"] = layer["stride"]
                elif kind == "avg_pool2d":
                    plain["kernel"] = layer["kernel"]
                    plain["stride"] = layer["stride"]
                elif kind == "max_pool3d":
                    plain["kernel"] = layer["kernel"]
                    plain["stride"] = layer["stride"]
                elif kind == "avg_pool3d":
                    plain["kernel"] = layer["kernel"]
                    plain["stride"] = layer["stride"]
                elif kind == "max_pool1d":
                    plain["kernel"] = layer["kernel"]
                    plain["stride"] = layer["stride"]
                elif kind == "avg_pool1d":
                    plain["kernel"] = layer["kernel"]
                    plain["stride"] = layer["stride"]
                elif kind == "upsample_nearest2d":
                    plain["scale_h"] = layer["scale_h"]
                    plain["scale_w"] = layer["scale_w"]
                elif kind == "upsample_nearest1d":
                    plain["scale"] = layer["scale"]
                elif kind == "upsample_nearest3d":
                    plain["scale_d"] = layer["scale_d"]
                    plain["scale_h"] = layer["scale_h"]
                    plain["scale_w"] = layer["scale_w"]
                elif kind == "upsample_bilinear2d":
                    plain["scale_h"] = layer["scale_h"]
                    plain["scale_w"] = layer["scale_w"]
                    plain["align_corners"] = layer["align_corners"]
                elif kind == "upsample_trilinear3d":
                    plain["scale_d"] = layer["scale_d"]
                    plain["scale_h"] = layer["scale_h"]
                    plain["scale_w"] = layer["scale_w"]
                    plain["align_corners"] = layer["align_corners"]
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
                elif kind == "cross_attention":
                    plain["weights"] = {
                        name: layer[f"W{name}"].to_list()
                        for name in ("q", "k", "v", "o")
                    }
                    plain["biases"] = {
                        name: layer[f"b{name}"].to_list()
                        for name in ("q", "k", "v", "o")
                    }
                    plain["query_dim"] = layer["query_dim"]
                    plain["context_dim"] = layer["context_dim"]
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
                elif kind == "transformer_decoder_block":
                    for name in (
                        "norm1", "self_attention", "norm2",
                        "cross_attention", "norm3",
                    ):
                        plain[name] = serialize_layer(layer[name])
                    plain["ff_layers"] = [
                        serialize_layer(child)
                        for child in layer["ff_layers"]
                    ]
                    plain["dropout"] = layer["dropout"]
                elif kind not in (
                    "linear", "conv1d", "conv2d", "conv3d",
                    "conv_transpose1d", "conv_transpose2d",
                    "conv_transpose3d", "embedding",
                    "graph_conv", "positional_encoding", "rnn", "lstm",
                    "gru", "flatten", "max_pool1d", "avg_pool1d",
                    "max_pool3d", "avg_pool3d", "upsample_nearest1d",
                    "upsample_nearest2d", "upsample_nearest3d",
                    "upsample_bilinear2d", "upsample_trilinear3d",
                    "cross_attention",
                ):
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
                if kind in (
                    "linear", "conv1d", "conv2d", "conv3d",
                    "conv_transpose1d", "conv_transpose2d",
                    "conv_transpose3d", "graph_conv"
                ):
                    if "W" not in plain or "b" not in plain:
                        raise R("nn.load_layers: в слое отсутствуют веса или bias")
                    layer["W"] = as_grad_tensor(plain["W"], requires_grad=True)
                    layer["b"] = as_grad_tensor(plain["b"], requires_grad=True)
                    if kind == "graph_conv":
                        sources = plain.get("edge_sources")
                        targets = plain.get("edge_targets")
                        if (
                            not isinstance(sources, list)
                            or not isinstance(targets, list)
                            or not sources
                            or len(sources) != len(targets)
                            or any(
                                not isinstance(node, int)
                                or isinstance(node, bool)
                                or node < 0
                                for node in sources + targets
                            )
                            or len(layer["W"].shape()) != 2
                            or layer["W"].shape()[1] <= 0
                            or layer["b"].shape() != [layer["W"].shape()[0]]
                        ):
                            raise R("nn.load_layers: некорректный graph_conv слой")
                        layer["edge_sources"] = list(sources)
                        layer["edge_targets"] = list(targets)
                    elif kind == "conv1d":
                        weight_shape = layer["W"].shape()
                        if (
                            len(weight_shape) != 3
                            or any(dimension <= 0 for dimension in weight_shape)
                            or layer["b"].shape() != [weight_shape[0]]
                        ):
                            raise R("nn.load_layers: некорректный conv1d слой")
                elif kind in ("embedding", "positional_encoding"):
                    weights = plain.get("W")
                    try:
                        shape = Tensor._shape_list(weights)
                    except (TypeError, ValueError, R):
                        shape = []
                    if (
                        len(shape) != 2
                        or shape[0] <= 0
                        or shape[1] <= 0
                    ):
                        raise R(
                            "nn.load_layers: некорректная таблица "
                            f"{kind}"
                        )
                    layer["W"] = as_grad_tensor(
                        weights, requires_grad=(kind == "embedding")
                    )
                elif kind in ("rnn", "lstm", "gru"):
                    input_size = plain.get("input_size")
                    hidden_size = plain.get("hidden_size")
                    num_layers = plain.get("num_layers")
                    bidirectional = plain.get("bidirectional")
                    dropout = plain.get("dropout", 0.0)
                    stored_layers = plain.get("layers")
                    if (
                        not isinstance(input_size, int)
                        or isinstance(input_size, bool)
                        or input_size <= 0
                        or not isinstance(hidden_size, int)
                        or isinstance(hidden_size, bool)
                        or hidden_size <= 0
                        or not isinstance(num_layers, int)
                        or isinstance(num_layers, bool)
                        or num_layers <= 0
                        or not isinstance(bidirectional, bool)
                        or not isinstance(dropout, (int, float))
                        or isinstance(dropout, bool)
                        or not _pymath.isfinite(float(dropout))
                        or dropout < 0.0
                        or dropout >= 1.0
                        or not isinstance(stored_layers, list)
                        or len(stored_layers) != num_layers
                    ):
                        raise R("nn.load_layers: некорректный recurrent слой")
                    layer["input_size"] = input_size
                    layer["hidden_size"] = hidden_size
                    layer["num_layers"] = num_layers
                    layer["bidirectional"] = bidirectional
                    layer["dropout"] = float(dropout)
                    layer["layers"] = []
                    direction_count = 2 if bidirectional else 1
                    expected_input = input_size
                    for stored_stage in stored_layers:
                        stored_directions = (
                            stored_stage.get("directions")
                            if isinstance(stored_stage, dict) else None
                        )
                        if (
                            not isinstance(stored_directions, list)
                            or len(stored_directions) != direction_count
                        ):
                            raise R(
                                "nn.load_layers: некорректные направления "
                                f"в {kind}"
                            )
                        stage = DictValue()
                        stage["directions"] = []
                        for stored_cell in stored_directions:
                            if not isinstance(stored_cell, dict):
                                raise R(
                                    "nn.load_layers: некорректная recurrent cell"
                                )
                            stored_parameters = stored_cell.get("parameters")
                            if (
                                stored_cell.get("input_size") != expected_input
                                or stored_cell.get("hidden_size") != hidden_size
                                or not isinstance(stored_parameters, dict)
                                or any(
                                    name not in stored_parameters
                                    for name in _recurrent_parameter_names(kind)
                                )
                            ):
                                raise R(
                                    "nn.load_layers: некорректные размеры "
                                    f"параметров в {kind}"
                                )
                            cell = DictValue()
                            cell["kind"] = kind
                            cell["input_size"] = expected_input
                            cell["hidden_size"] = hidden_size
                            for name in _recurrent_parameter_names(kind):
                                try:
                                    parameter_shape = Tensor._shape_list(
                                        stored_parameters[name]
                                    )
                                except (TypeError, ValueError, R):
                                    parameter_shape = []
                                if name.startswith("Wx_") or name == "Wx":
                                    expected_shape = [
                                        hidden_size, expected_input
                                    ]
                                elif name.startswith("Wh_") or name == "Wh":
                                    expected_shape = [
                                        hidden_size, hidden_size
                                    ]
                                else:
                                    expected_shape = [hidden_size]
                                if parameter_shape != expected_shape:
                                    raise R(
                                        "nn.load_layers: неверная форма "
                                        f"параметра {name!r} в {kind}"
                                    )
                                cell[name] = as_grad_tensor(
                                    stored_parameters[name],
                                    requires_grad=True,
                                )
                            stage["directions"].append(cell)
                        layer["layers"].append(stage)
                        expected_input = hidden_size * direction_count
                if kind in (
                    "conv1d", "conv2d", "conv3d",
                    "conv_transpose1d", "conv_transpose2d",
                    "conv_transpose3d"
                ):
                    stride = plain.get("stride", 1)
                    padding = plain.get("padding", 0)
                    if (
                        not isinstance(stride, int)
                        or isinstance(stride, bool)
                        or stride <= 0
                        or not isinstance(padding, int)
                        or isinstance(padding, bool)
                        or padding < 0
                    ):
                        raise R(
                            f"nn.load_layers: некорректные stride/padding в {kind}"
                        )
                    layer["stride"] = stride
                    layer["padding"] = padding
                    if kind in (
                        "conv_transpose1d", "conv_transpose2d",
                        "conv_transpose3d",
                    ):
                        output_padding = plain.get("output_padding", 0)
                        if (
                            not isinstance(output_padding, int)
                            or isinstance(output_padding, bool)
                            or output_padding < 0 or output_padding >= stride
                        ):
                            raise R(
                                "nn.load_layers: некорректный "
                                f"output_padding в {kind}"
                            )
                        weight_shape = layer["W"].shape()
                        expected_rank = {
                            "conv_transpose1d": 3,
                            "conv_transpose2d": 4,
                            "conv_transpose3d": 5,
                        }[kind]
                        if (
                            len(weight_shape) != expected_rank
                            or any(dimension <= 0 for dimension in weight_shape)
                            or layer["b"].shape() != [weight_shape[1]]
                        ):
                            raise R(
                                f"nn.load_layers: некорректный {kind} слой"
                            )
                        layer["output_padding"] = output_padding
                    elif kind == "conv1d":
                        dilation = plain.get("dilation", 1)
                        _positive_int("load_layers conv1d dilation", dilation)
                        layer["dilation"] = dilation
                    elif kind == "conv2d":
                        groups = plain.get("groups", 1)
                        _positive_int("load_layers conv2d groups", groups)
                        weight_shape = layer["W"].shape()
                        if (
                            len(weight_shape) != 4
                            or any(dimension <= 0 for dimension in weight_shape)
                            or layer["b"].shape() != [weight_shape[0]]
                            or weight_shape[0] % groups != 0
                        ):
                            raise R(
                                "nn.load_layers: некорректные веса/groups "
                                "в conv2d"
                            )
                        layer["groups"] = groups
                    else:
                        weight_shape = layer["W"].shape()
                        if (
                            len(weight_shape) != 5
                            or any(dimension <= 0 for dimension in weight_shape)
                            or layer["b"].shape() != [weight_shape[0]]
                        ):
                            raise R("nn.load_layers: некорректный conv3d слой")
                elif kind == "activation":
                    if plain.get("name") not in ("relu", "sigmoid", "tanh", "softmax"):
                        raise R("nn.load_layers: неизвестная активация")
                    layer["name"] = plain["name"]
                elif kind == "max_pool2d":
                    layer["kernel"] = plain.get("kernel")
                    layer["stride"] = plain.get("stride")
                elif kind == "avg_pool2d":
                    kernel = plain.get("kernel")
                    stride = plain.get("stride")
                    _positive_int("load_layers avg_pool2d kernel", kernel)
                    _positive_int("load_layers avg_pool2d stride", stride)
                    layer["kernel"] = kernel
                    layer["stride"] = stride
                elif kind == "upsample_nearest2d":
                    scale_h = plain.get("scale_h")
                    scale_w = plain.get("scale_w")
                    _positive_int("load_layers upsample scale_h", scale_h)
                    _positive_int("load_layers upsample scale_w", scale_w)
                    layer["scale_h"] = scale_h
                    layer["scale_w"] = scale_w
                elif kind == "upsample_nearest1d":
                    scale = plain.get("scale")
                    _positive_int("load_layers upsample scale", scale)
                    layer["scale"] = scale
                elif kind == "upsample_nearest3d":
                    scale_d = plain.get("scale_d")
                    scale_h = plain.get("scale_h")
                    scale_w = plain.get("scale_w")
                    _positive_int("load_layers upsample scale_d", scale_d)
                    _positive_int("load_layers upsample scale_h", scale_h)
                    _positive_int("load_layers upsample scale_w", scale_w)
                    layer["scale_d"] = scale_d
                    layer["scale_h"] = scale_h
                    layer["scale_w"] = scale_w
                elif kind == "upsample_bilinear2d":
                    scale_h = plain.get("scale_h")
                    scale_w = plain.get("scale_w")
                    align_corners = plain.get("align_corners", False)
                    _positive_int("load_layers bilinear scale_h", scale_h)
                    _positive_int("load_layers bilinear scale_w", scale_w)
                    if not isinstance(align_corners, bool):
                        raise R(
                            "nn.load_layers: align_corners должен быть bool"
                        )
                    layer["scale_h"] = scale_h
                    layer["scale_w"] = scale_w
                    layer["align_corners"] = align_corners
                elif kind == "upsample_trilinear3d":
                    scale_d = plain.get("scale_d")
                    scale_h = plain.get("scale_h")
                    scale_w = plain.get("scale_w")
                    align_corners = plain.get("align_corners", False)
                    _positive_int("load_layers trilinear scale_d", scale_d)
                    _positive_int("load_layers trilinear scale_h", scale_h)
                    _positive_int("load_layers trilinear scale_w", scale_w)
                    if not isinstance(align_corners, bool):
                        raise R(
                            "nn.load_layers: align_corners должен быть bool"
                        )
                    layer["scale_d"] = scale_d
                    layer["scale_h"] = scale_h
                    layer["scale_w"] = scale_w
                    layer["align_corners"] = align_corners
                elif kind == "max_pool3d":
                    kernel = plain.get("kernel")
                    stride = plain.get("stride")
                    _positive_int("load_layers max_pool3d kernel", kernel)
                    _positive_int("load_layers max_pool3d stride", stride)
                    layer["kernel"] = kernel
                    layer["stride"] = stride
                elif kind == "avg_pool3d":
                    kernel = plain.get("kernel")
                    stride = plain.get("stride")
                    _positive_int("load_layers avg_pool3d kernel", kernel)
                    _positive_int("load_layers avg_pool3d stride", stride)
                    layer["kernel"] = kernel
                    layer["stride"] = stride
                elif kind == "max_pool1d":
                    kernel = plain.get("kernel")
                    stride = plain.get("stride")
                    _positive_int("load_layers max_pool1d kernel", kernel)
                    _positive_int("load_layers max_pool1d stride", stride)
                    layer["kernel"] = kernel
                    layer["stride"] = stride
                elif kind == "avg_pool1d":
                    kernel = plain.get("kernel")
                    stride = plain.get("stride")
                    _positive_int("load_layers avg_pool1d kernel", kernel)
                    _positive_int("load_layers avg_pool1d stride", stride)
                    layer["kernel"] = kernel
                    layer["stride"] = stride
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
                elif kind == "cross_attention":
                    stored_weights = plain.get("weights")
                    stored_biases = plain.get("biases")
                    query_dim = plain.get("query_dim")
                    context_dim = plain.get("context_dim")
                    heads = plain.get("heads")
                    causal = plain.get("causal")
                    if (
                        not isinstance(stored_weights, dict)
                        or not isinstance(stored_biases, dict)
                        or not isinstance(query_dim, int)
                        or isinstance(query_dim, bool)
                        or query_dim <= 0
                        or not isinstance(context_dim, int)
                        or isinstance(context_dim, bool)
                        or context_dim <= 0
                        or not isinstance(heads, int)
                        or isinstance(heads, bool)
                        or heads <= 0
                        or query_dim % heads
                        or not isinstance(causal, bool)
                    ):
                        raise R(
                            "nn.load_layers: некорректные параметры cross-attention"
                        )
                    expected_shapes = {
                        "q": [query_dim, query_dim],
                        "k": [context_dim, query_dim],
                        "v": [context_dim, query_dim],
                        "o": [query_dim, query_dim],
                    }
                    for name in ("q", "k", "v", "o"):
                        if name not in stored_weights or name not in stored_biases:
                            raise R(
                                "nn.load_layers: отсутствует проекция "
                                "cross-attention"
                            )
                        if (
                            Tensor._shape_list(stored_weights[name])
                            != expected_shapes[name]
                            or Tensor._shape_list(stored_biases[name])
                            != [query_dim]
                        ):
                            raise R(
                                "nn.load_layers: неверная форма проекции "
                                f"cross-attention {name}"
                            )
                        layer[f"W{name}"] = as_grad_tensor(
                            stored_weights[name], requires_grad=True
                        )
                        layer[f"b{name}"] = as_grad_tensor(
                            stored_biases[name], requires_grad=True
                        )
                    layer["query_dim"] = query_dim
                    layer["context_dim"] = context_dim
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
                elif kind == "transformer_decoder_block":
                    required = (
                        "norm1", "self_attention", "norm2",
                        "cross_attention", "norm3", "ff_layers", "dropout",
                    )
                    if any(name not in plain for name in required):
                        raise R(
                            "nn.load_layers: неполный transformer_decoder_block"
                        )
                    if not isinstance(plain["ff_layers"], list) or not plain["ff_layers"]:
                        raise R(
                            "nn.load_layers: некорректный decoder feed-forward блок"
                        )
                    dropout = plain["dropout"]
                    if (
                        not isinstance(dropout, (int, float))
                        or isinstance(dropout, bool)
                        or dropout < 0.0
                        or dropout >= 1.0
                    ):
                        raise R(
                            "nn.load_layers: некорректный dropout в decoder block"
                        )
                    for name in (
                        "norm1", "self_attention", "norm2",
                        "cross_attention", "norm3",
                    ):
                        layer[name] = deserialize_layer(plain[name])
                    if (
                        layer["norm1"]["kind"] != "layer_norm"
                        or layer["self_attention"]["kind"] != "self_attention"
                        or layer["norm2"]["kind"] != "layer_norm"
                        or layer["cross_attention"]["kind"] != "cross_attention"
                        or layer["norm3"]["kind"] != "layer_norm"
                        or layer["cross_attention"]["causal"]
                    ):
                        raise R(
                            "nn.load_layers: неверные компоненты "
                            "transformer_decoder_block"
                        )
                    query_dim = layer["cross_attention"]["query_dim"]
                    if (
                        layer["self_attention"]["Wq"].shape()
                        != [query_dim, query_dim]
                        or layer["norm1"]["gamma"].shape() != [query_dim]
                        or layer["norm2"]["gamma"].shape() != [query_dim]
                        or layer["norm3"]["gamma"].shape() != [query_dim]
                        or layer["self_attention"]["heads"]
                        != layer["cross_attention"]["heads"]
                    ):
                        raise R(
                            "nn.load_layers: несовпадающие размеры "
                            "transformer_decoder_block"
                        )
                    layer["ff_layers"] = [
                        deserialize_layer(child)
                        for child in plain["ff_layers"]
                    ]
                    layer["dropout"] = float(dropout)
                elif kind not in (
                    "linear", "conv1d", "conv2d", "conv3d",
                    "conv_transpose1d", "conv_transpose2d",
                    "conv_transpose3d", "graph_conv", "embedding",
                    "positional_encoding", "rnn", "lstm", "gru", "flatten",
                    "max_pool3d", "avg_pool3d", "upsample_nearest1d",
                    "upsample_nearest2d", "upsample_nearest3d",
                    "upsample_bilinear2d", "upsample_trilinear3d",
                ):
                    raise R(f"nn.load_layers: неизвестный тип слоя {kind!r}")
                return layer

            layers = [
                deserialize_layer(plain) for plain in data["layers"]
            ]
            model = DictValue()
            model["kind"] = "sequential"
            model["layers"] = layers
            return model

        def adam_checkpoint_save(args):
            if len(args) != 3 or not isinstance(args[2], str):
                raise R(
                    "nn.adam_checkpoint_save ожидает model, adam_state и path"
                )
            model, optimizer_state, path = args
            if (
                not isinstance(model, DictValue)
                or "kind" not in model
                or model["kind"] != "sequential"
            ):
                raise R(
                    "nn.adam_checkpoint_save ожидает nn.sequential model"
                )
            params = _collect_parameters(model)
            _validate_adam_optimizer_state(
                optimizer_state, params, "nn.adam_checkpoint_save"
            )
            full_path = _resolve_path(path)
            parent = os.path.dirname(full_path) or "."
            model_temp = None
            checkpoint_temp = None

            def plain_moment(value):
                if isinstance(value, (Tensor, NativeTensorBuffer)):
                    value = value.to_list() if isinstance(value, Tensor) else value.to_nested()
                elif hasattr(value, "shape") and hasattr(value, "tolist"):
                    value = value.tolist()
                if isinstance(value, list):
                    return [plain_moment(child) for child in value]
                if (
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                    or not _pymath.isfinite(value)
                ):
                    raise R("nn.adam_checkpoint_save: moment должен содержать finite numbers")
                return float(value)

            try:
                descriptor, model_temp = tempfile.mkstemp(
                    prefix=".uray-model-", suffix=".json", dir=parent
                )
                os.close(descriptor)
                save_layers([model, model_temp])
                with open(model_temp, "r", encoding="utf-8") as source:
                    model_data = json.load(source)
                state_data = []
                for parameter_state in optimizer_state["states"]:
                    state_data.append({
                        "step": parameter_state["step"],
                        "first": (
                            plain_moment(parameter_state["first"])
                            if "first" in parameter_state else None
                        ),
                        "second": (
                            plain_moment(parameter_state["second"])
                            if "second" in parameter_state else None
                        ),
                    })
                payload = {
                    "format": "uray_adam_checkpoint",
                    "version": 1,
                    "model": model_data,
                    "optimizer": {
                        "kind": optimizer_state["kind"],
                        "weight_decay": (
                            optimizer_state["weight_decay"]
                            if "weight_decay" in optimizer_state
                            else 0.0
                        ),
                        "step": optimizer_state["step"],
                        "parameter_shapes": optimizer_state["parameter_shapes"],
                        "states": state_data,
                    },
                }
                descriptor, checkpoint_temp = tempfile.mkstemp(
                    prefix=".uray-adam-", suffix=".tmp", dir=parent
                )
                with os.fdopen(
                    descriptor, "w", encoding="utf-8"
                ) as output:
                    json.dump(
                        payload, output, ensure_ascii=False, allow_nan=False,
                        separators=(",", ":"),
                    )
                    output.flush()
                    os.fsync(output.fileno())
                os.replace(checkpoint_temp, full_path)
                checkpoint_temp = None
            except (OSError, TypeError, ValueError, R) as error:
                if isinstance(error, R):
                    raise
                raise R(
                    f"nn.adam_checkpoint_save: не удалось записать checkpoint: {error}"
                ) from error
            finally:
                for temporary_path in (model_temp, checkpoint_temp):
                    if temporary_path and os.path.exists(temporary_path):
                        try:
                            os.unlink(temporary_path)
                        except OSError:
                            pass
            return full_path

        def adam_checkpoint_load(args):
            if len(args) != 1 or not isinstance(args[0], str):
                raise R("nn.adam_checkpoint_load ожидает path")
            full_path = _resolve_path(args[0])
            try:
                with open(full_path, "r", encoding="utf-8") as source:
                    payload = json.load(source)
            except (OSError, ValueError) as error:
                raise R(
                    f"nn.adam_checkpoint_load: не удалось прочитать checkpoint: {error}"
                ) from error
            if (
                not isinstance(payload, dict)
                or payload.get("format") != "uray_adam_checkpoint"
                or payload.get("version") != 1
                or not isinstance(payload.get("model"), dict)
                or not isinstance(payload.get("optimizer"), dict)
            ):
                raise R("nn.adam_checkpoint_load: неизвестный формат checkpoint")
            optimizer_data = payload["optimizer"]
            optimizer_kind = optimizer_data.get("kind", "adam")
            optimizer_weight_decay = optimizer_data.get(
                "weight_decay",
                0.01 if optimizer_kind == "adamw" else 0.0,
            )
            if (
                optimizer_kind not in ("adam", "adamw")
                or not isinstance(optimizer_data.get("states"), list)
                or not isinstance(optimizer_data.get("parameter_shapes"), list)
                or not isinstance(optimizer_weight_decay, (int, float))
                or isinstance(optimizer_weight_decay, bool)
                or not _pymath.isfinite(optimizer_weight_decay)
                or optimizer_weight_decay < 0.0
                or (
                    optimizer_kind == "adam"
                    and optimizer_weight_decay != 0.0
                )
            ):
                raise R("nn.adam_checkpoint_load: поврежден Adam state")
            parent = os.path.dirname(full_path) or "."
            model_temp = None
            try:
                descriptor, model_temp = tempfile.mkstemp(
                    prefix=".uray-model-", suffix=".json", dir=parent
                )
                with os.fdopen(
                    descriptor, "w", encoding="utf-8"
                ) as output:
                    json.dump(
                        payload["model"], output, ensure_ascii=False,
                        allow_nan=False,
                    )
                model = load_layers([model_temp])
            except (OSError, TypeError, ValueError, R) as error:
                if isinstance(error, R):
                    raise
                raise R(
                    f"nn.adam_checkpoint_load: некорректная model часть: {error}"
                ) from error
            finally:
                if model_temp and os.path.exists(model_temp):
                    try:
                        os.unlink(model_temp)
                    except OSError:
                        pass
            params = _collect_parameters(model)
            state = _new_adam_optimizer_state(
                params, optimizer_kind, optimizer_weight_decay
            )
            if (
                optimizer_data.get("parameter_shapes")
                != _adam_parameter_shapes(params)
                or len(optimizer_data["states"]) != len(params)
            ):
                raise R(
                    "nn.adam_checkpoint_load: Adam state не совпадает "
                    "с параметрами model"
                )
            global_step = optimizer_data.get("step")
            if (
                not isinstance(global_step, int)
                or isinstance(global_step, bool)
                or global_step < 0
            ):
                raise R("nn.adam_checkpoint_load: некорректный global step")
            state["step"] = global_step
            for state_index, (parameter, saved_state) in enumerate(zip(
                params, optimizer_data["states"]
            )):
                if (
                    not isinstance(saved_state, dict)
                    or not isinstance(saved_state.get("step"), int)
                    or isinstance(saved_state.get("step"), bool)
                    or saved_state["step"] < 0
                ):
                    raise R("nn.adam_checkpoint_load: некорректный parameter step")
                target_state = DictValue()
                target_state["step"] = saved_state["step"]
                for moment_name in ("first", "second"):
                    moment = saved_state.get(moment_name)
                    if moment is None:
                        continue
                    try:
                        moment_shape = Tensor._shape_list(moment)
                    except (TypeError, ValueError, R) as error:
                        raise R(
                            f"nn.adam_checkpoint_load: некорректный {moment_name} moment"
                        ) from error
                    if moment_shape != parameter.shape():
                        raise R(
                            f"nn.adam_checkpoint_load: форма {moment_name} "
                            "moment не совпадает с параметром"
                        )
                    target_state[moment_name] = moment
                if ("first" in target_state) != ("second" in target_state):
                    raise R(
                        "nn.adam_checkpoint_load: first/second moments "
                        "должны присутствовать вместе"
                    )
                state["states"][state_index] = target_state
            _validate_adam_optimizer_state(
                state, params, "nn.adam_checkpoint_load"
            )
            result = DictValue()
            result["model"] = model
            result["optimizer_state"] = state
            return result

        def adam_checkpoint_save_binary(args):
            if len(args) not in (3, 4) or not isinstance(args[2], str):
                raise R(
                    "nn.adam_checkpoint_save_binary ожидает model, "
                    "adam_state, path и необязательные metadata"
                )
            model, optimizer_state, path = args[:3]
            metadata = args[3] if len(args) == 4 else DictValue()
            if (
                not isinstance(model, DictValue)
                or "kind" not in model
                or model["kind"] != "sequential"
            ):
                raise R(
                    "nn.adam_checkpoint_save_binary ожидает nn.sequential model"
                )
            if not isinstance(metadata, DictValue):
                raise R(
                    "nn.adam_checkpoint_save_binary: metadata должен быть dict"
                )
            params = _collect_parameters(model)
            _validate_adam_optimizer_state(
                optimizer_state, params, "nn.adam_checkpoint_save_binary"
            )
            try:
                import numpy as host_numpy
            except ImportError as error:
                raise R(
                    "nn.adam_checkpoint_save_binary требует NumPy"
                ) from error

            def plain_metadata(value):
                if isinstance(value, DictValue):
                    return {
                        key: plain_metadata(child)
                        for key, child in value.items()
                    }
                if isinstance(value, (list, tuple)):
                    return [plain_metadata(child) for child in value]
                if value is None or isinstance(value, (str, int, float, bool)):
                    return value
                raise R(
                    "nn.adam_checkpoint_save_binary: metadata поддерживает "
                    "только dict, list, строки, числа, bool и null"
                )

            def host_array(value):
                if isinstance(value, (Tensor, NativeTensorBuffer)):
                    value = (
                        value._data
                        if isinstance(value, Tensor)
                        else value.to_nested()
                    )
                if get_backend() == "gpu" and get_numpy() is not None:
                    value = get_numpy().asnumpy(value)
                result = host_numpy.asarray(value)
                if not host_numpy.isfinite(result).all():
                    raise R(
                        "nn.adam_checkpoint_save_binary: массив содержит "
                        "NaN или infinity"
                    )
                return result

            arrays = {}
            state_metadata = []
            for index, parameter in enumerate(params):
                arrays[f"parameter_{index}"] = host_array(parameter._data)
                parameter_state = optimizer_state["states"][index]
                saved_state = {"step": parameter_state["step"]}
                for moment_name, array_name in (
                    ("first", f"first_{index}"),
                    ("second", f"second_{index}"),
                ):
                    if moment_name in parameter_state:
                        arrays[array_name] = host_array(
                            parameter_state[moment_name]
                        )
                        saved_state[moment_name] = True
                    else:
                        saved_state[moment_name] = False
                state_metadata.append(saved_state)

            payload = {
                "format": "uray_adam_checkpoint_npz",
                "version": 1,
                "optimizer": {
                    "kind": optimizer_state["kind"],
                    "weight_decay": (
                        optimizer_state["weight_decay"]
                        if "weight_decay" in optimizer_state else 0.0
                    ),
                    "step": optimizer_state["step"],
                    "parameter_shapes": _adam_parameter_shapes(params),
                    "states": state_metadata,
                },
                "metadata": plain_metadata(metadata),
            }
            full_path = _resolve_path(path)
            parent = os.path.dirname(full_path) or "."
            temp_path = None
            try:
                descriptor, temp_path = tempfile.mkstemp(
                    prefix=".uray-adam-", suffix=".npz", dir=parent
                )
                with os.fdopen(descriptor, "wb") as output:
                    host_numpy.savez(
                        output,
                        __metadata__=host_numpy.asarray(
                            json.dumps(
                                payload,
                                ensure_ascii=False,
                                allow_nan=False,
                                separators=(",", ":"),
                            )
                        ),
                        **arrays,
                    )
                    output.flush()
                    os.fsync(output.fileno())
                os.replace(temp_path, full_path)
                temp_path = None
            except (OSError, TypeError, ValueError) as error:
                raise R(
                    "nn.adam_checkpoint_save_binary: не удалось записать "
                    f"checkpoint: {error}"
                ) from error
            finally:
                if temp_path and os.path.exists(temp_path):
                    try:
                        os.unlink(temp_path)
                    except OSError:
                        pass
            return full_path

        def adam_checkpoint_load_binary(args):
            if (
                len(args) != 2
                or not isinstance(args[0], DictValue)
                or not isinstance(args[1], str)
            ):
                raise R(
                    "nn.adam_checkpoint_load_binary ожидает model и path"
                )
            model, path = args
            if "kind" not in model or model["kind"] != "sequential":
                raise R(
                    "nn.adam_checkpoint_load_binary ожидает nn.sequential model"
                )
            try:
                import numpy as host_numpy
            except ImportError as error:
                raise R(
                    "nn.adam_checkpoint_load_binary требует NumPy"
                ) from error

            def dict_value(value):
                if isinstance(value, dict):
                    result = DictValue()
                    for key, child in value.items():
                        result[key] = dict_value(child)
                    return result
                if isinstance(value, list):
                    return [dict_value(child) for child in value]
                return value

            def backend_array(value, reference):
                if get_backend() == "gpu" and get_numpy() is not None:
                    dtype = getattr(reference, "dtype", float)
                    return get_numpy().asarray(value, dtype=dtype)
                return value.tolist()

            full_path = _resolve_path(path)
            try:
                archive = host_numpy.load(full_path, allow_pickle=False)
            except (OSError, ValueError) as error:
                raise R(
                    "nn.adam_checkpoint_load_binary: не удалось прочитать "
                    f"checkpoint: {error}"
                ) from error
            with archive:
                try:
                    payload = json.loads(
                        str(archive["__metadata__"].item())
                    )
                except (KeyError, TypeError, ValueError) as error:
                    raise R(
                        "nn.adam_checkpoint_load_binary: повреждены metadata"
                    ) from error
                if (
                    not isinstance(payload, dict)
                    or payload.get("format") != "uray_adam_checkpoint_npz"
                    or payload.get("version") != 1
                    or not isinstance(payload.get("optimizer"), dict)
                    or not isinstance(payload.get("metadata"), dict)
                ):
                    raise R(
                        "nn.adam_checkpoint_load_binary: неизвестный формат"
                    )
                optimizer_data = payload["optimizer"]
                params = _collect_parameters(model)
                shapes = _adam_parameter_shapes(params)
                if (
                    optimizer_data.get("parameter_shapes") != shapes
                    or not isinstance(optimizer_data.get("states"), list)
                    or len(optimizer_data["states"]) != len(params)
                    or optimizer_data.get("kind") not in ("adam", "adamw")
                ):
                    raise R(
                        "nn.adam_checkpoint_load_binary: checkpoint не "
                        "совпадает с архитектурой модели"
                    )
                weight_decay = optimizer_data.get("weight_decay", 0.0)
                global_step = optimizer_data.get("step")
                if (
                    not isinstance(weight_decay, (int, float))
                    or isinstance(weight_decay, bool)
                    or not _pymath.isfinite(weight_decay)
                    or weight_decay < 0
                    or (
                        optimizer_data["kind"] == "adam"
                        and weight_decay != 0.0
                    )
                    or not isinstance(global_step, int)
                    or isinstance(global_step, bool)
                    or global_step < 0
                ):
                    raise R(
                        "nn.adam_checkpoint_load_binary: некорректный "
                        "optimizer metadata"
                    )
                state = _new_adam_optimizer_state(
                    params, optimizer_data["kind"], weight_decay
                )
                state["step"] = global_step
                for index, (parameter, saved_state) in enumerate(zip(
                    params, optimizer_data["states"]
                )):
                    parameter_array = archive[f"parameter_{index}"]
                    if (
                        list(parameter_array.shape) != shapes[index]
                        or not host_numpy.isfinite(parameter_array).all()
                    ):
                        raise R(
                            "nn.adam_checkpoint_load_binary: форма или "
                            "значения параметра повреждены"
                        )
                    parameter._data = backend_array(
                        parameter_array, parameter._data
                    )
                    if (
                        not isinstance(saved_state, dict)
                        or not isinstance(saved_state.get("step"), int)
                        or isinstance(saved_state.get("step"), bool)
                        or saved_state["step"] < 0
                    ):
                        raise R(
                            "nn.adam_checkpoint_load_binary: некорректный "
                            "step параметра"
                        )
                    target_state = state["states"][index]
                    target_state["step"] = saved_state["step"]
                    for moment_name in ("first", "second"):
                        present = saved_state.get(moment_name)
                        if not isinstance(present, bool):
                            raise R(
                                "nn.adam_checkpoint_load_binary: некорректные "
                                "flags moments"
                            )
                        if present:
                            moment = archive[f"{moment_name}_{index}"]
                            if (
                                list(moment.shape) != shapes[index]
                                or not host_numpy.isfinite(moment).all()
                            ):
                                raise R(
                                    "nn.adam_checkpoint_load_binary: форма "
                                    "или значения moment повреждены"
                                )
                            target_state[moment_name] = backend_array(
                                moment, parameter._data
                            )
                    if ("first" in target_state) != ("second" in target_state):
                        raise R(
                            "nn.adam_checkpoint_load_binary: first/second "
                            "moments должны присутствовать вместе"
                        )
                _validate_adam_optimizer_state(
                    state, params, "nn.adam_checkpoint_load_binary"
                )
            result = DictValue()
            result["optimizer_state"] = state
            result["metadata"] = dict_value(payload["metadata"])
            return result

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
            if any(
                layer.get("kind") in (
                    "graph_conv", "conv1d", "conv3d",
                    "conv_transpose1d", "conv_transpose2d",
                    "conv_transpose3d", "upsample_nearest1d",
                    "upsample_nearest2d", "upsample_nearest3d",
                    "upsample_bilinear2d", "upsample_trilinear3d",
                )
                for layer in plain_layers
            ):
                raise R(
                    "nn.export_pytorch: экспорт graph_conv/conv1d/conv3d/"
                    "conv_transpose1d/conv_transpose2d/conv_transpose3d/"
                    "upsample_nearest1d/upsample_nearest2d/"
                    "upsample_nearest3d/upsample_bilinear2d "
                    "/upsample_trilinear3d "
                    "пока не поддерживается"
                )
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
            "permute": Builtin("permute", grad_permute),
            "index_select": Builtin("index_select", grad_index_select),
            "index_add": Builtin("index_add", grad_index_add),
            "reduce_sum": Builtin("reduce_sum", grad_sum),
            "mean": Builtin("mean", grad_mean),
            "reparameterize": Builtin(
                "reparameterize", grad_reparameterize
            ),
            "kl_divergence_standard_normal": Builtin(
                "kl_divergence_standard_normal",
                grad_kl_divergence_standard_normal,
            ),
            "diffusion_schedule": Builtin(
                "diffusion_schedule", diffusion_schedule
            ),
            "diffusion_cosine_schedule": Builtin(
                "diffusion_cosine_schedule", diffusion_cosine_schedule
            ),
            "diffusion_q_sample": Builtin(
                "diffusion_q_sample", diffusion_q_sample
            ),
            "diffusion_p_sample": Builtin(
                "diffusion_p_sample", diffusion_p_sample
            ),
            "rbf_features": Builtin("rbf_features", rbf_features),
            "som_bmu": Builtin("som_bmu", som_bmu),
            "som_update": Builtin("som_update", som_update),
            "memory_read": Builtin("memory_read", memory_read),
            "lif_step": Builtin("lif_step", lif_step),
            "stdp_step": Builtin("stdp_step", stdp_step),
            "memory_write": Builtin("memory_write", memory_write),
            "memory_update": Builtin("memory_update", memory_update),
            "memory_link_update": Builtin(
                "memory_link_update", memory_link_update
            ),
            "memory_link_read": Builtin("memory_link_read", memory_link_read),
            "memory_read_weights": Builtin(
                "memory_read_weights", memory_read_weights
            ),
            "ssm_scan": Builtin("ssm_scan", ssm_scan),
            "ssm_associative_scan": Builtin(
                "ssm_associative_scan", ssm_associative_scan
            ),
            "selective_ssm_scan": Builtin(
                "selective_ssm_scan", selective_ssm_scan
            ),
            "ssm_linear_scan": Builtin(
                "ssm_linear_scan", ssm_linear_scan
            ),
            "neural_ode_rk4": Builtin(
                "neural_ode_rk4", neural_ode_rk4
            ),
            "rotary_embedding": Builtin(
                "rotary_embedding", rotary_embedding
            ),
            "memory_usage_update": Builtin(
                "memory_usage_update", memory_usage_update
            ),
            "memory_allocation": Builtin(
                "memory_allocation", memory_allocation
            ),
            "memory_write_weights": Builtin(
                "memory_write_weights", memory_write_weights
            ),
            "pnn_predict": Builtin("pnn_predict", pnn_predict),
            "gng_step": Builtin("gng_step", gng_step),
            "gng_insert": Builtin("gng_insert", gng_insert),
            "elm_features": Builtin("elm_features", elm_features),
            "elm_solve": Builtin("elm_solve", elm_solve),
            "art1_step": Builtin("art1_step", art1_step),
            "hopfield_store": Builtin("hopfield_store", hopfield_store),
            "hopfield_recall": Builtin("hopfield_recall", hopfield_recall),
            "hopfield_energy": Builtin("hopfield_energy", hopfield_energy),
            "affine_coupling": Builtin("affine_coupling", affine_coupling_forward),
            "affine_coupling_inverse": Builtin(
                "affine_coupling_inverse", affine_coupling_backward
            ),
            "normal_log_prob": Builtin("normal_log_prob", normal_log_prob),
            "realnvp_coupling": Builtin(
                "realnvp_coupling", realnvp_coupling_forward
            ),
            "realnvp_coupling_inverse": Builtin(
                "realnvp_coupling_inverse", realnvp_coupling_backward
            ),
            "maf_forward": Builtin("maf_forward", maf_forward),
            "maf_inverse": Builtin("maf_inverse", maf_inverse),
            "glow_mix": Builtin("glow_mix", glow_mix),
            "glow_mix_inverse": Builtin(
                "glow_mix_inverse", glow_mix_inverse
            ),
            "glow_squeeze": Builtin("glow_squeeze", glow_squeeze),
            "glow_unsqueeze": Builtin("glow_unsqueeze", glow_unsqueeze),
            "glow_split": Builtin("glow_split", glow_split),
            "glow_merge": Builtin("glow_merge", glow_merge),
            "actnorm_init": Builtin("actnorm_init", actnorm_init),
            "actnorm_forward": Builtin("actnorm_forward", actnorm_forward),
            "actnorm_inverse": Builtin("actnorm_inverse", actnorm_inverse),
            "rbm_cd1_meanfield": Builtin(
                "rbm_cd1_meanfield", rbm_cd1_meanfield
            ),
            "rbm_cd": Builtin("rbm_cd", rbm_cd),
            "cross_entropy": Builtin("cross_entropy", grad_cross_entropy),
            "cross_entropy_indices": Builtin(
                "cross_entropy_indices", grad_cross_entropy_indices
            ),
            "binary_cross_entropy": Builtin("binary_cross_entropy", grad_binary_cross_entropy),
            "backward": Builtin("backward", grad_backward),
            "grad": Builtin("grad", grad_value),
            "item": Builtin("item", grad_item),
            "parameters": Builtin("parameters", grad_parameters),
            "parameter_count": Builtin("parameter_count", model_parameter_count),
            "zero_grad": Builtin("zero_grad", grad_zero),
            "clip_grad_norm": Builtin("clip_grad_norm", grad_clip_norm),
            "adam_state_init": Builtin("adam_state_init", adam_optimizer_init),
            "sgd_update": Builtin("sgd_update", grad_sgd),
            "conv2d": Builtin("conv2d", grad_conv2d),
            "conv_transpose2d": Builtin(
                "conv_transpose2d", grad_conv_transpose2d
            ),
            "conv_transpose1d": Builtin(
                "conv_transpose1d", grad_conv_transpose1d
            ),
            "conv_transpose3d": Builtin(
                "conv_transpose3d", grad_conv_transpose3d
            ),
            "conv3d": Builtin("conv3d", grad_conv3d),
            "conv1d": Builtin("conv1d", grad_conv1d),
            "max_pool1d": Builtin("max_pool1d", grad_max_pool1d),
            "avg_pool1d": Builtin("avg_pool1d", grad_avg_pool1d),
            "avg_pool2d": Builtin("avg_pool2d", grad_avg_pool2d),
            "max_pool2d": Builtin("max_pool2d", grad_max_pool2d),
            "upsample_nearest2d": Builtin(
                "upsample_nearest2d", grad_upsample_nearest2d
            ),
            "upsample_nearest1d": Builtin(
                "upsample_nearest1d", grad_upsample_nearest1d
            ),
            "upsample_nearest3d": Builtin(
                "upsample_nearest3d", grad_upsample_nearest3d
            ),
            "upsample_bilinear2d": Builtin(
                "upsample_bilinear2d", grad_upsample_bilinear2d
            ),
            "upsample_trilinear3d": Builtin(
                "upsample_trilinear3d", grad_upsample_trilinear3d
            ),
            "avg_pool3d": Builtin("avg_pool3d", grad_avg_pool3d),
            "max_pool3d": Builtin("max_pool3d", grad_max_pool3d),
            "linear_layer": Builtin("linear_layer", linear_layer),
            "graph_conv_layer": Builtin("graph_conv_layer", graph_conv_layer),
            "embedding_layer": Builtin("embedding_layer", embedding_layer),
            "positional_encoding_layer": Builtin(
                "positional_encoding_layer", positional_encoding_layer
            ),
            "rnn_layer": Builtin("rnn_layer", rnn_layer),
            "lstm_layer": Builtin("lstm_layer", lstm_layer),
            "gru_layer": Builtin("gru_layer", gru_layer),
            "recurrent_forward": Builtin(
                "recurrent_forward", recurrent_forward
            ),
            "conv2d_layer": Builtin("conv2d_layer", conv2d_layer),
            "conv_transpose2d_layer": Builtin(
                "conv_transpose2d_layer", conv_transpose2d_layer
            ),
            "conv_transpose1d_layer": Builtin(
                "conv_transpose1d_layer", conv_transpose1d_layer
            ),
            "conv_transpose3d_layer": Builtin(
                "conv_transpose3d_layer", conv_transpose3d_layer
            ),
            "conv3d_layer": Builtin("conv3d_layer", conv3d_layer),
            "conv1d_layer": Builtin("conv1d_layer", conv1d_layer),
            "max_pool1d_layer": Builtin("max_pool1d_layer", pool1d_layer),
            "avg_pool1d_layer": Builtin("avg_pool1d_layer", avg_pool1d_layer),
            "avg_pool2d_layer": Builtin("avg_pool2d_layer", avg_pool2d_layer),
            "upsample_nearest2d_layer": Builtin(
                "upsample_nearest2d_layer", upsample_nearest2d_layer
            ),
            "upsample_nearest1d_layer": Builtin(
                "upsample_nearest1d_layer", upsample_nearest1d_layer
            ),
            "upsample_nearest3d_layer": Builtin(
                "upsample_nearest3d_layer", upsample_nearest3d_layer
            ),
            "upsample_bilinear2d_layer": Builtin(
                "upsample_bilinear2d_layer", upsample_bilinear2d_layer
            ),
            "upsample_trilinear3d_layer": Builtin(
                "upsample_trilinear3d_layer", upsample_trilinear3d_layer
            ),
            "avg_pool3d_layer": Builtin("avg_pool3d_layer", avg_pool3d_layer),
            "max_pool3d_layer": Builtin("max_pool3d_layer", max_pool3d_layer),
            "batch_norm_layer": Builtin("batch_norm_layer", batch_norm_layer),
            "dropout_layer": Builtin("dropout_layer", dropout_layer),
            "residual_layer": Builtin("residual_layer", residual_layer),
            "layer_norm_layer": Builtin("layer_norm_layer", layer_norm_layer),
            "self_attention_layer": Builtin(
                "self_attention_layer", self_attention_layer
            ),
            "self_attention_forward": Builtin(
                "self_attention_forward", self_attention_forward
            ),
            "cross_attention_layer": Builtin(
                "cross_attention_layer", cross_attention_layer
            ),
            "cross_attention_forward": Builtin(
                "cross_attention_forward", cross_attention_forward
            ),
            "self_attention_step": Builtin(
                "self_attention_step", self_attention_step
            ),
            "transformer_block_step": Builtin(
                "transformer_block_step", transformer_block_step
            ),
            "transformer_decoder_block_step": Builtin(
                "transformer_decoder_block_step", transformer_decoder_block_step
            ),
            "transformer_decoder_step": Builtin(
                "transformer_decoder_step", transformer_decoder_step
            ),
            "generate_tokens": Builtin("generate_tokens", generate_tokens),
            "generate_beam_tokens": Builtin(
                "generate_beam_tokens", generate_beam_tokens
            ),
            "encoder_decoder_step": Builtin(
                "encoder_decoder_step", encoder_decoder_step
            ),
            "transformer_block": Builtin(
                "transformer_block", transformer_block_layer
            ),
            "transformer_decoder_block": Builtin(
                "transformer_decoder_block", transformer_decoder_block
            ),
            "activation_layer": Builtin("activation_layer", activation_layer),
            "max_pool2d_layer": Builtin("max_pool2d_layer", pool2d_layer),
            "flatten_layer": Builtin("flatten_layer", flatten_layer),
            "sequential": Builtin("sequential", sequential),
            "forward_layers": Builtin("forward_layers", forward_layers),
            "train_layers": Builtin("train_layers", train_layers),
            "train_cross_attention_layers": Builtin(
                "train_cross_attention_layers", train_cross_attention_layers
            ),
            "train_sequence_layers": Builtin(
                "train_sequence_layers", train_sequence_layers
            ),
            "evaluate_layers": Builtin("evaluate_layers", evaluate_layers),
            "evaluate_cross_attention_layers": Builtin(
                "evaluate_cross_attention_layers",
                evaluate_cross_attention_layers,
            ),
            "evaluate_sequence_layers": Builtin(
                "evaluate_sequence_layers", evaluate_sequence_layers
            ),
            "predict_layers": Builtin("predict_layers", predict_layers),
            "predict_cross_attention_layers": Builtin(
                "predict_cross_attention_layers", predict_cross_attention_layers
            ),
            "predict_sequence_layers": Builtin(
                "predict_sequence_layers", predict_sequence_layers
            ),
            "save_layers": Builtin("save_layers", save_layers),
            "load_layers": Builtin("load_layers", load_layers),
            "adam_checkpoint_save": Builtin(
                "adam_checkpoint_save", adam_checkpoint_save
            ),
            "adam_checkpoint_load": Builtin(
                "adam_checkpoint_load", adam_checkpoint_load
            ),
            "adam_checkpoint_save_binary": Builtin(
                "adam_checkpoint_save_binary", adam_checkpoint_save_binary
            ),
            "adam_checkpoint_load_binary": Builtin(
                "adam_checkpoint_load_binary", adam_checkpoint_load_binary
            ),
            "bpe_train": Builtin("bpe_train", bpe_train),
            "bpe_encode": Builtin("bpe_encode", bpe_encode),
            "bpe_decode": Builtin("bpe_decode", bpe_decode),
            "bpe_save": Builtin("bpe_save", bpe_save),
            "bpe_load": Builtin("bpe_load", bpe_load),
            "causal_lm_batch": Builtin("causal_lm_batch", causal_lm_batch),
            "causal_lm_dataset": Builtin(
                "causal_lm_dataset", causal_lm_dataset
            ),
            "streaming_causal_lm_dataset": Builtin(
                "streaming_causal_lm_dataset",
                streaming_causal_lm_dataset,
            ),
            "train_streaming_causal_lm": Builtin(
                "train_streaming_causal_lm", train_streaming_causal_lm
            ),
            "evaluate_streaming_causal_lm": Builtin(
                "evaluate_streaming_causal_lm",
                evaluate_streaming_causal_lm,
            ),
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
            "load_text": Builtin("load_text", load_text),
            "split": Builtin("split", split_dataset),
            "dataloader": Builtin("dataloader", dataloader),
            "export_pytorch": Builtin("export_pytorch", export_pytorch),
            "predict": Builtin("predict", predict),
            "sample": Builtin("sample", sample),
            "evaluate": Builtin("evaluate", evaluate),
            "train": Builtin("train", train),
        })
