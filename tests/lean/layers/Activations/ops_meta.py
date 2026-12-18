# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Shared metadata extraction at the fuser's pack and compute boundaries."""

import dataclasses
import itertools
from types import SimpleNamespace as NS

import blocks
import metadata
from abstract import Tensor, load

BITS = (False, True)
DTYPES = ("bf16", "fp16", "fp32")
S, K, N = map(metadata.Dim, ("d.s", "d.k", "d.n"))
X = (S, metadata.MID, K)


class Context:
    def __init__(self, active):
        self.requires_grad = active
        self.saved_tensors = ()

    def save_for_backward(self, *args):
        self.saved_tensors = args


def install(env):
    core = metadata.setup()
    env.update(core)
    env["core"] = core
    torch = env["torch"]
    torch.float16 = "fp16"
    torch.compiler = NS(is_compiling=lambda: True)
    Tensor.is_contiguous = lambda self: True
    load(env, "ops/_common.py", ["maybe_dequantize", "is_quantized_tensor"])
    load(env, "dynamo/fake.py", ["fake_activation", "fake_activation_backward", "fake_bgrad"])


def quant(env, role, enabled=True, *, column=False, recipe="current"):
    if not enabled:
        return None
    q = blocks.quantizer(env, recipe, role)
    q.set_usage(rowwise=True, columnwise=column)
    return q


def add(x, b):
    assert x.shape[-1:] == b.shape
    dtype = x.dtype if x.dtype == b.dtype else "fp32"
    return Tensor(x.shape, dtype)


def reduce_bias(t, axes):
    assert axes == tuple(range(t.ndim - 1))
    return Tensor(t.shape[-1:], t.dtype)


def compute(env, op, args, fake, *, backward=False):
    if fake:
        for field in dataclasses.fields(args):
            value = getattr(args, field.name)
            if isinstance(value, Tensor):
                setattr(args, field.name, env["to_tensor_spec"](value))
    method = "backward_compute" if backward else "forward_compute"
    if fake:
        return getattr(op, method + "_fake")(args)
    return getattr(op, method)(args, in_custom_op=True)


def observe(env, obj, **refs):
    if obj is None:
        return ".absent"
    for name, tensor in refs.items():
        if tensor is obj:
            return f".alias .{name}"
    return metadata.slot(env, obj)


def profile(namespace, axes, fields, run):
    parts = ["namespace " + namespace, "open LinearMeta"]
    for axis, values in axes.items():
        if values != BITS:
            parts.append(
                f"inductive {axis.title()} where\n  | "
                + " | ".join(values)
                + "\n  deriving DecidableEq"
            )
    parts.append(
        "structure Config where\n"
        + "\n".join(f"  {k} : " + ("Bool" if v == BITS else k.title()) for k, v in axes.items())
    )
    parts.append("structure Result where\n" + "\n".join(f"  {f} : Slot" for f in fields))
    shapes = {}

    def intern(slot):
        if not slot.startswith((".plain", ".quantized")):
            return slot
        if slot not in shapes:
            name = f"tensor{len(shapes)}"
            parts.append(f"def {name} (d : Dims) : Slot := {slot}")
            shapes[slot] = f"{name} d"
        return shapes[slot]

    for fake in (False, True):
        data = []
        for bits in itertools.product(*axes.values()):
            cfg = NS(**dict(zip(axes, bits, strict=True)))
            row = tuple(intern(s) for s in run(cfg, fake))
            assert len(row) == len(fields)
            data.append(row)
        name = "fake" if fake else "real"
        print(namespace, name, len(data), "configurations")
        body = []
        for field, column in zip(fields, zip(*data, strict=True), strict=True):
            term = metadata.compress(list(column), list(axes.items()))
            body.append(f"  {field} := {term}")
        parts.append(f"def {name} (c : Config) (d : Dims) : Result where\n" + "\n".join(body))
    parts.append("end " + namespace)
    return "\n\n".join(parts)
