# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Execute public elementwise calls, invalid configurations and mask retention."""

import math
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import Tensor, Unsupported, load
from layers.Activations.ops_meta import add, reduce_bias
from layers.Activations.ops_public import BITS, environment, run, table


class Operand(Tensor):
    def __mul__(self, value):
        out = Operand(self.shape, self.dtype)
        out.factor = value
        return out

    def bernoulli_(self, p):
        assert 0 <= p <= 1

    def numel(self):
        return math.prod(self.shape)

    __add__ = add
    sum = reduce_bias

    def dim(self):
        return self.ndim


def configure():
    env = environment()
    load(env, "ops/basic/constant_scale.py", ["ConstantScale"])
    load(env, "ops/basic/dropout.py", ["Dropout"])
    env["Float8TensorStorage"] = Unsupported
    env["torch"].empty_like = lambda t: Operand(t.shape, t.dtype)
    env["tex"] = NS(
        dropout_fwd=lambda x, p: (Operand(x.shape, x.dtype), Tensor((x.numel() // 8,), "u8")),
        dropout_bwd=lambda dy, mask, p: dy * mask,
    )
    return env


def make(env, c, size, tp=False, p=1):
    return env["Bias"](size, device="meta", dtype=c, tensor_parallel=tp, tensor_parallel_group=p)


def partition(env, c):
    size = 8 if c.divisible else 7
    try:
        layer = make(env, "bf16", size, c.tp, 1 if c.one else 2)
    except ValueError as err:
        assert "tensor parallelism" in str(err)
        return ("none",)
    assert layer.bias.shape == (layer.local_size,)
    sharded = layer.local_size != size
    assert layer.local_size == size // (2 if sharded else 1)
    assert layer.tensor_parallel == sharded
    return (f"(some {str(sharded).lower()})",)


def op(env, c, dtype="bf16", size=8, probability=0.25):
    if c.kind == "Bias":
        layer = make(env, dtype, size)
        layer.bias.requires_grad = c.db
        layer.bias.device = NS(type="cuda")
        return layer
    if c.kind == "ConstantScale":
        return env[c.kind](2.0)
    return env[c.kind](probability)


def guards(env, c):
    layer = op(env, c)
    if c.kind == "Bias":
        layer.bias.dense = c.bDense
        if c.onMeta:
            layer.bias.device = NS(type="meta")
    layer.training = True
    x = Operand((2, 8), "bf16")
    x.requires_grad = True
    x.dense = c.xDense
    try:
        run(
            env,
            layer,
            x,
            (x,) if c.extra else (),
            compiling=c.jit,
            kwargs={"unknown": x} if c.kw else {},
        )
    except (ValueError, RuntimeError, TypeError) as err:
        assert any(
            token in str(err)
            for token in ("extra inputs", "meta device", "keyword argument", "requires contiguous")
        ), str(err)
        return (False,)
    return (True,)


def gradients(env, c):
    size = 8 if c.aligned else 7
    dtype = "bf16" if c.low else "fp32"
    layer = op(env, c, dtype, size)
    layer.training = c.train
    x = Operand((2, size), dtype)
    x.requires_grad = c.dx
    f = run(env, layer, x, enabled=c.grad, compiling=c.jit)
    dy = Operand(x.shape, dtype)
    dx = db = mask = None
    if f.active:
        dx, *rest = f.backward(dy)
        assert rest[:4] == [None] * 4
        if c.kind == "Bias":
            (db,) = rest[4:]
            assert db.shape == (size,) and db is not dy
        else:
            assert len(rest) == 4
        if c.kind == "Dropout":
            (mask,) = f.ctx.saved_tensors
            if mask is not None:
                assert dx.factor is mask
                if mask.dtype == "u8":
                    assert mask.shape == (x.numel() // 8,)
                else:
                    assert mask.shape == x.shape and f.y.factor is mask
        else:
            assert not f.ctx.saved_tensors
    return (
        f.active,
        f.y is x,
        dx is dy,
        db is not None,
        mask is not None,
        mask is not None and mask.dtype == "u8",
        getattr(f.ctx, "use_custom_ops", False),
    )


def endpoint(env, c):
    layer = env["Dropout"](1.0 if c.one else 0.25)
    layer.training = c.train
    x = Operand((1,), "fp32")
    x.requires_grad = False
    try:
        run(env, layer, x, enabled=False)
    except ZeroDivisionError:
        return (False,)
    return (True,)


def main():
    env = configure()
    types = ("Bias", "ConstantScale", "Dropout")
    ctor = table(
        "Shard",
        dict(tp=BITS, one=BITS, divisible=BITS),
        [("constructed", "Option Bool")],
        lambda c: partition(env, c),
    )
    guards_axes = dict.fromkeys("extra kw onMeta jit xDense bDense db".split(), BITS)
    calls = table(
        "Call", dict(kind=types, **guards_axes), [("allowed", "Bool")], lambda c: guards(env, c)
    )
    axes = dict.fromkeys("grad dx db train low aligned jit".split(), BITS)
    names = "active aliasesInput aliasesGrad hasDB saved packed compiled".split()
    grads = table(
        "Flags", dict(kind=types, **axes), [(k, "Bool") for k in names], lambda c: gradients(env, c)
    )
    edge = table(
        "Endpoint", dict(train=BITS, one=BITS), [("returns", "Bool")], lambda c: endpoint(env, c)
    )
    Path("ExtractedElementwiseAdmission.lean").write_text(
        """namespace ElementwisePublic
inductive Kind where
  | Bias | ConstantScale | Dropout
  deriving DecidableEq
"""
        + "\n".join((ctor, calls, grads, edge))
        + "\nend ElementwisePublic\n"
    )


if __name__ == "__main__":
    main()
