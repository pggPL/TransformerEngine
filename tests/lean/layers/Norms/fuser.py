# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Run the checkout’s single-op fuser with symbolic tensors and no fusion rewrites."""

import abc
import builtins
import copy
import dataclasses
import functools
import itertools
import math
import operator
from collections.abc import Iterable
from types import SimpleNamespace as NS

from abstract import B, F, Tensor, Unsupported, discard, load


class Value(Tensor):
    requires_grad = True

    def __init__(self, shape, dtype, term):
        super().__init__(shape, dtype, NS(type="cuda"))
        self.term = term

    def requires_grad_(self, flag):
        self.requires_grad = flag
        return self

    def is_contiguous(self):
        return True

    def to(self, dtype):
        return Value(self.shape, dtype, self.term)

    def view(self, shape):
        if shape[0] == -1:
            shape = (math.prod(self.shape) // shape[1], shape[1])
        assert math.prod(shape) == math.prod(self.shape)
        return Value(shape, self.dtype, self.term)


class Parameter(Value):
    def __init__(self, tensor):
        super().__init__(tensor.shape, tensor.dtype, None)


class Module:
    def __init__(self):
        self.params = {}

    def register_parameter(self, name, tensor):
        setattr(self, name, tensor)
        self.params[name] = tensor

    def parameters(self):
        return self.params.values()

    def named_parameters(self):
        return self.params.items()


def setup():
    def lazy_import(module, *args):
        if module == "fuser":
            return NS(OperationFuser=env["OperationFuser"])
        return builtins.__import__(module, *args)

    def disabled(*_):
        return False

    def identity(x):
        return x

    torch = NS(
        Tensor=Value,
        nn=NS(Module=Module, Parameter=Parameter, init=NS(ones_=discard, zeros_=discard)),
        empty=Tensor,
        no_grad=lambda: identity,
        autograd=NS(Function=object, function=NS(once_differentiable=identity)),
        compiler=NS(),
        get_autocast_dtype=lambda _: B,
    )
    env = dict(
        __name__=__name__,
        __builtins__=dict(vars(builtins), __import__=lazy_import),
        abc=abc,
        dataclasses=dataclasses,
        dataclass=dataclasses.dataclass,
        itertools=itertools,
        functools=functools,
        math=math,
        copy=copy,
        Iterable=Iterable,
        os=NS(getenv=lambda _, default: default),
        torch=torch,
        te_device_type=lambda: "cuda",
        canonicalize_dtype=identity,
        canonicalize_device=lambda _: NS(type="cuda"),
        devices_match=operator.eq,
        is_in_onnx_export_mode=disabled,
        is_cpu_offload_enabled=disabled,
        FP8GlobalStateManager=NS(is_fp8_enabled=disabled, is_first_fp8_module=disabled),
        TE_DType={F: F, B: B},
        register_custom_op=lambda impl, **_: impl,
        get_fused_normalization_quantizer=identity,
        TensorSpec=Unsupported,
        QuantizedTensorStorage=Unsupported,
        clear_tensor_data=discard,
    )
    load(env, "ops/_common.py", ["is_quantized_tensor", "maybe_autocast_dtype", "maybe_dequantize"])
    load(
        env,
        "quantized_tensor.py",
        ["prepare_for_saving", "restore_from_saved", "restore_from_func_ctx"],
    )
    load(
        env,
        "ops/op.py",
        ["OperationContext", "FusibleOperation", "BasicOperation", "FusedOperation"],
    )
    load(env, "ops/fuser.py", ["OperationFuser", "_OperationFuserAutogradFunction"])
    return env


def context(env, train, compiled, amp=False):
    torch = env["torch"]
    torch.compiler.is_compiling = lambda: compiled
    torch.is_grad_enabled = lambda: train
    torch.is_autocast_enabled = lambda _: amp
    function = env["_OperationFuserAutogradFunction"]
    ctx = NS()
    ctx.save_for_backward = lambda *xs: setattr(ctx, "saved_tensors", xs)
    function.apply = lambda *args: function.forward(ctx, *args)
    return function, ctx
