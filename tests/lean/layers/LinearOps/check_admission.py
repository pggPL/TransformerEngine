# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Classify public constructor rejections and actual forward/backward guards."""

from pathlib import Path
from types import SimpleNamespace as NS

from abstract import Tensor
from layers.Activations.ops_public import BITS, run, table
from layers.LinearOps import extract
from layers.LinearOps.public import Value, configure, construct, linear_environment, prepare


class Dimension(str):
    def __new__(cls, name, divisible):
        obj = super().__new__(cls, name)
        obj.divisible = divisible
        return obj

    def __mod__(self, p):
        assert p > 1
        return 0 if self.divisible else 1

    def __mul__(self, p):
        assert self == "n" and p > 1
        return Dimension("n*p", True)

    def __floordiv__(self, p):
        assert p > 1 and self.divisible
        return {"k": "k/p", "n": "n/p", "n*p": "n"}[self]


def constructor(env, c):
    mode = None if c.mode == "single" else c.mode
    k, n = Dimension("k", c.inputOK), Dimension("n", c.outputOK)
    try:
        layer = construct(
            env,
            c.basic,
            c.bias,
            k,
            n,
            mode=mode,
            group=1 if c.one else 2,
            sp=c.sp,
            dtype=c.precision,
        )
    except ValueError:
        return ("none",)
    linear, *tail = [layer] if c.basic else layer.basic_ops
    assert linear.weight is layer.weight
    nw, kw = linear.weight.shape
    assert nw in ("n", "n/p") and kw in ("k", "k/p")
    bias = getattr(layer, "bias", None)
    if bias is not None:
        assert tail.pop(0).bias is bias and bias.shape == (nw,)
    path = linear.tensor_parallel_mode or "single"
    if linear.sequence_parallel:
        path += "SP"
    if tail:
        (op,) = tail
        assert path == "single" and type(op).__name__ in ("AllReduce", "ReduceScatter")
        path = "post" + type(op).__name__
    args = (kw == "k/p", nw == "n/p", bias is not None)
    return (f"(some ⟨.{path}, " + ", ".join(str(x).lower() for x in args) + "⟩)",)


def guards(env, c):
    configure(env, "normal" if c.delayed else "plain", c.delayed)
    layer = construct(env, c.basic, c.bias, 16, 24, main=c.main)
    x = prepare(layer, c.dx, c.dw, c.db, size=8, materialize=not c.onMeta)
    if c.buffer:
        layer.weight.main_grad = Value((24, 16), "old")
    kwargs = {"other": x} if c.kw else {}
    if not c.basic:
        kwargs = dict(basic_op_kwargs=[kwargs] + ([{}] if c.bias else []))
    try:
        f = run(
            env, layer, x, (x,) if c.extra else (), enabled=c.grad, compiling=c.jit, kwargs=kwargs
        )
        if f.active:
            f.backward(Value((8, 24), "a.g"))
    except (ValueError, RuntimeError) as err:
        assert any(
            token in str(err)
            for token in (
                "extra inputs",
                "meta device",
                "keyword arguments",
                "Delayed scaling",
                "main_grad",
            )
        ), str(err)
        return (False,)
    return (True,)


def gradients(env, values, c):
    configure(env, "normal" if c.fp8 else "plain")
    layer = construct(env, c.basic, c.bias, 16, 24, main=c.main)
    x = prepare(layer, c.dx, c.dw, c.db, size=8)
    w = layer.weight
    w.main_grad = Value((24, 16), "old")
    detached = w.main_grad.detach()
    w.main_grad.detach = lambda: detached
    w.overwrite_main_grad = c.overwrite
    w.grad_added_to_main_grad = False
    f = run(env, layer, x, enabled=c.grad, compiling=c.jit)
    dx = dw = db = None
    if f.active:
        dx, *rest = f.backward(Value((8, 24), "a.g"))
        assert rest[:4] == [None] * 4
        dw, *tail = rest[4:]
        if tail:
            (db,) = tail
    expected = extract.run(
        values,
        dict(
            basic=c.basic,
            bias=c.bias,
            fusion=True,
            dx=c.dx and c.grad,
            dw=c.dw and c.grad,
            trainB=c.db and c.grad,
            main=c.main,
            overwrite=c.overwrite,
            fp8=c.fp8,
            override=False,
            dequant=False,
        ),
    )
    actual = (
        f.y.term,
        extract.option(dx if c.dx else None),
        extract.option(dw),
        extract.option(db if c.db else None),
        detached.term,
        str(w.grad_added_to_main_grad).lower(),
        str(dw is detached).lower(),
        str(f.active).lower(),
    )
    assert actual == expected, (c, actual, expected)
    return (
        f.active,
        dx is not None,
        dw is not None,
        db is not None,
        dw is detached or dw is w.main_grad,
        w.grad_added_to_main_grad,
        getattr(f.ctx, "use_custom_ops", False),
        not hasattr(x, "data") and not hasattr(w, "data"),
    )


def main():
    env = linear_environment()
    env["torch"].empty = lambda *shape, device, dtype: Tensor(shape, dtype, NS(type="meta"))
    ctor = table(
        "Ctor",
        dict(
            mode=("single", "column", "row", "invalid"),
            precision=("bf16", "fp16", "fp32", "other"),
            one=BITS,
            inputOK=BITS,
            outputOK=BITS,
            basic=BITS,
            bias=BITS,
            sp=BITS,
        ),
        [("constructed", "Option Plan")],
        lambda c: constructor(env, c),
    )
    env = linear_environment()
    axes = dict.fromkeys(
        "extra onMeta kw jit delayed main buffer grad dw basic bias dx db".split(), BITS
    )
    admits = table("Call", axes, [("allowed", "Bool")], lambda c: guards(env, c))
    axes = dict.fromkeys("grad basic bias dx dw db main overwrite fp8 jit".split(), BITS)
    names = "active hasDX hasDW hasDB aliasesMain marked compiled preserved".split()
    values = extract.environment()
    grads = table("Flags", axes, [(k, "Bool") for k in names], lambda c: gradients(env, values, c))
    Path("ExtractedLinearOpsAdmission.lean").write_text(
        """namespace LinearOpsPublic
inductive Mode where
  | single | column | row | invalid
  deriving DecidableEq
inductive Precision where
  | bf16 | fp16 | fp32 | other
  deriving DecidableEq
inductive Stage where
  | single | column | row | columnSP | rowSP | postAllReduce | postReduceScatter
structure Plan where
  stage : Stage
  shardInput : Bool
  shardOutput : Bool
  bias : Bool
"""
        + ctor
        + "\n"
        + admits
        + "\n"
        + grads
        + "\nend LinearOpsPublic\n"
    )


if __name__ == "__main__":
    main()
