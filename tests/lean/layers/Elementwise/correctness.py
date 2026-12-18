# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace Bias through its real kernels and fake TensorSpec functions."""

from pathlib import Path
from types import SimpleNamespace as NS

from layers.Activations.ops_meta import (
    BITS,
    DTYPES,
    K,
    X,
    Context,
    Tensor,
    add,
    compute,
    install,
    observe,
    profile,
    quant,
    reduce_bias,
)
from layers.Elementwise import extract as e


def run(env, c, fake):
    env["core"]["nonTN"] = c.nonTN
    env["FP8GlobalStateManager"] = NS(
        is_fp8_enabled=lambda: c.fp8,
        get_fp8_recipe=lambda: NS(backward_override="dequantized" if c.override else None),
    )
    op = env["Bias"].__new__(env["Bias"])
    op.bias = Tensor((K,), c.bias)
    ctx = Context(True)
    x = Tensor((K,) if c.vector else X, c.activation)
    args = op.pack_forward_args(
        [ctx],
        x,
        basic_op_kwargs=[{}],
        prev_op_grad_output_quantizer=quant(
            env, "gradInput", c.quantize, column=True, recipe=getattr(c, "format", "current")
        ),
    )
    y, extras, aux = compute(env, op, args, fake)
    op.forward_setup_context([ctx], args, aux)
    assert extras == [()] and not aux and not ctx.saved_tensors
    dy = Tensor(y.shape, y.dtype)
    b = op.pack_backward_args([ctx], dy)
    dx, [(db,)], extras = compute(env, op, b, fake, backward=True)
    assert extras == [()]
    assert db is not b.grad_output and db is not dx and dx is not b.grad_output
    return observe(env, y, inp=args.input_, bias=args.bias), observe(env, dx), observe(env, db)


class Symbol(e.Tensor):
    def __mul__(self, value):
        if isinstance(value, Symbol):
            return Symbol(f"(.two .multiply {self} {value})")
        return Symbol(f"(.one .element {self})")

    def bernoulli_(self, p):
        assert p == 0.75
        return self

    def __imul__(self, scalar):
        assert scalar == 1 / 0.75
        return self


def eager():
    env = e.classes()
    env["torch"].empty_like = lambda t: Symbol(f"(.one .element {t})")
    env["tex"] = NS(
        dropout_fwd=lambda x, p: (
            Symbol(f"(.one .element {x})"),
            Symbol(f"(.one .packedMask {x})"),
        ),
        dropout_bwd=lambda dy, mask, p: Symbol(f"(.two .dropoutGrad {dy} {mask})"),
    )
    rows = {}
    for kind in ("Dropout", "ConstantScale"):
        cls = env[kind]
        assert not hasattr(cls, "forward_compute_fake") and not hasattr(
            cls, "backward_compute_fake"
        )
        for train in BITS:
            for aligned in BITS:
                for dtype in DTYPES:
                    op = cls(0.25)
                    op.training = train
                    x = Symbol(".x", dtype=dtype, aligned=aligned)
                    dy = Symbol(".dy", dtype=dtype, aligned=aligned)
                    ctx = Context(True)
                    y = op.op_forward(ctx, x, None, None)
                    dx, _ = op.op_backward(ctx, dy)
                    ts = (y, dx, *ctx.saved_tensors)
                    expr = ", ".join("none" if t is None else f"some {t}" for t in ts)
                    fusion = aligned and dtype != "fp32"
                    key = (kind, train, fusion)
                    assert rows.setdefault(key, expr) == expr
    body = "\n".join(
        f"  | .{k}, {str(t).lower()}, {str(f).lower()} => [{v}]" for (k, t, f), v in rows.items()
    )
    return f"""
namespace BiasMeta
open OpsMeta
inductive Extra where
  | Dropout | ConstantScale

def eager : Extra → Bool → Bool → Trace
{body}
end BiasMeta
"""


def setup():
    env = e.classes()
    install(env)
    Tensor.__add__ = add
    Tensor.dim = lambda t: t.ndim
    Tensor.sum = reduce_bias
    env["torch"].promote_types = lambda a, b: a if a == b else "fp32"
    return env


def main():
    env = setup()
    axes = dict(
        activation=DTYPES,
        bias=DTYPES,
        vector=BITS,
        quantize=BITS,
        fp8=BITS,
        override=BITS,
        nonTN=BITS,
    )
    body = profile("BiasMeta", axes, ("out", "dx", "db"), lambda c, fake: run(env, c, fake))
    Path("ExtractedElementwiseCorrectness.lean").write_text("import OpsMeta\n\n" + body + eager())


if __name__ == "__main__":
    main()
