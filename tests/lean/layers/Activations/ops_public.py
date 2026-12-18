# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Execute public standalone ops through the checkout's transient OperationFuser."""

import itertools
from types import SimpleNamespace as NS

import metadata
from abstract import Tensor, discard, load
from layers.Norms.fuser import context, setup

BITS = (False, True)


def environment():
    env = setup()
    env["warn_compile_eager_fallback"] = discard
    env["_empty_tensor"] = lambda: Tensor((0,), "u8")
    env["FP8GlobalStateManager"].with_fp8_parameters = lambda: False
    env["canonicalize_device"] = lambda device: NS(type=device)
    torch = env["torch"]
    torch.float32, torch.float16, torch.bfloat16 = "fp32", "fp16", "bf16"
    torch.distributed = NS(get_world_size=lambda p: p)
    torch.nn.ModuleList = list
    torch.nn.Parameter = lambda t: t
    torch.Tensor = Tensor
    torch.empty = lambda *shape, device, dtype: Tensor(shape, dtype, NS(type=device))
    Tensor.is_contiguous = lambda self: getattr(self, "dense", True)
    Tensor.requires_grad_ = lambda self, flag: setattr(self, "requires_grad", flag)
    load(env, "utils.py", ["clear_tensor_data", "canonicalize_dtype"])
    load(env, "ops/basic/bias.py", ["BiasFwdArgs", "BiasBwdArgs", "Bias"])
    return env


def run(env, layer, x, extras=(), *, enabled=True, compiling=False, kwargs=None):
    fn, ctx = context(env, enabled, compiling)
    captured = []
    cls = env["OperationFuser"]

    class Capture(cls):
        def __init__(self, ops):
            super().__init__(ops)
            captured.append(self)

    env["OperationFuser"] = Capture
    try:
        out = layer.forward(x, *extras, **(kwargs or {}))
    finally:
        env["OperationFuser"] = cls
    (fuser,) = captured
    active = fuser.first_op_requiring_backward < fuser._num_basic_ops
    return NS(y=out, active=active, ctx=ctx, fuser=fuser, backward=lambda g: fn.backward(ctx, g))


def table(name, axes, fields, execute):
    rows = []
    types = []
    for key, choices in axes.items():
        kind = "Bool" if choices == BITS else key.title()
        types.append(f"  {key} : {kind}")
    for values in itertools.product(*axes.values()):
        row = tuple(execute(NS(**dict(zip(axes, values, strict=True)))))
        assert len(row) == len(fields)
        rows.append(tuple(str(v).lower() if isinstance(v, bool) else str(v) for v in row))
    print(name, len(rows), "assignments")
    lines = [f"structure {name} where", *types]
    for (field, kind), values in zip(fields, zip(*rows, strict=True), strict=True):
        expr = metadata.compress(list(values), list(axes.items()))
        binder = "c" if "c." in expr else "_c"
        lines.append(f"def {field} ({binder} : {name}) : {kind} := {expr}")
    return "\n".join(lines)
