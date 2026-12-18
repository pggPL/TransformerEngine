# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace public normalization modules through the single-op fuser to native calls."""

import itertools
import math
from pathlib import Path

from abstract import B, F, load
from layers.Norms.fuser import Value, context, setup


class Quantized(Value):
    def dequantize(self, dtype):
        return Value(self.shape, dtype, self.term)


def load_norm(name, file):
    env = setup()
    env["QuantizedTensorStorage"] = Quantized
    load(env, f"ops/basic/{file}.py", [name, name + "FwdArgs", name + "BwdArgs"])
    env[f"_{name}Op"] = env[name]
    load(env, f"module/{name.lower()}.py", [name])
    return env


def trace(env, name, train, cls, zero, compiled, amp, outer, inner, input_type, grad_type):
    layer = name == "LayerNorm"
    rows, cols = math.prod(outer), math.prod(inner)
    dtype = B if amp else F
    calls = []

    def gamma(flag):
        assert isinstance(flag, bool)
        return "zero" if flag == zero else "(!zero)"

    def forward(x, w, *args):
        *bias, eps, out, q, target, margin, flag = args
        assert not isinstance(x, Quantized)
        assert out is q is None and margin == (1 if train else 3)
        assert x.shape == (*outer, cols) and len(bias) == int(layer)
        assert all(t.shape == (cols,) for t in (w, *bias))
        assert target == dtype and all(t.dtype == dtype for t in (x, w, *bias))
        operands = " ".join(t.term for t in (x, w, *bias))
        calls.append(f"let f := k.{name}Fwd {operands} {eps} {gamma(flag)}")
        stats = Value((rows,), F, "f.2.1") if layer else None
        return Value(x.shape, dtype, "f.1"), stats, Value((rows,), F, "f.2.2")

    def backward(dy, x, *args):
        *stats, w, margin, flag = args
        assert not isinstance(x, Quantized) and not isinstance(dy, Quantized)
        assert margin == 2 and dy.shape == x.shape == (rows, cols) and w.shape == (cols,)
        assert len(stats) == 1 + layer and all(t.shape == (rows,) and t.dtype == F for t in stats)
        assert all(t.dtype == dtype for t in (dy, x, w))
        operands = " ".join(t.term for t in (dy, x, *stats, w))
        calls.append(f"let g := k.{name}Bwd {operands} {gamma(flag)}")
        dx = Value(x.shape, dtype, "g.1")
        if layer:
            return dx, Value(w.shape, dtype, "g.2.1"), Value(w.shape, dtype, "g.2.2")
        return dx, Value(w.shape, dtype, "g.2")

    env[f"{name.lower()}_fwd"] = forward
    env[f"{name.lower()}_bwd"] = backward
    function, ctx = context(env, train, compiled, amp)
    op = cls(
        inner,
        eps="eps",
        dtype=F,
        zero_centered_gamma=zero,
        sm_margin={"forward": 1, "backward": 2, "inference": 3},
    )
    op.weight.term = "w"
    if layer:
        op.bias.term = "b"
    shape = outer + inner
    y = op.forward(input_type(shape, F, "x"))
    assert y.shape == shape and y.dtype == dtype
    grad = "none"
    if train:
        assert ctx.use_custom_ops == compiled
        dx, *rest = function.backward(ctx, grad_type(shape, dtype, "dy"))
        assert rest[:4] == [None] * 4 and len(rest[4:]) == 1 + layer
        assert dx.shape == shape and dx.dtype == dtype
        assert all(t.shape == inner and t.dtype == dtype for t in rest[4:])
        params = dict(zip(op.params, rest[4:], strict=True))
        db = "some " + params["bias"].term if layer else "none"
        grad = f"some ({dx.term}, {params['weight'].term}, {db})"
    assert len(calls) == 1 + train
    return "\n      ".join([*calls, f"({y.term}, {grad})"])


HEADER = """-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace TENorm

structure Kernels (X W S E : Type) where
  LayerNormFwd : X → W → W → E → Bool → X × S × S
  LayerNormBwd : X → X → S → S → W → Bool → X × W × W
  RMSNormFwd : X → W → E → Bool → X × Unit × S
  RMSNormBwd : X → X → S → W → Bool → X × W

def extracted {X W S E : Type} (k : Kernels X W S E) (layer train zero : Bool)
    (x dy : X) (w b : W) (eps : E) : X × Option (X × W × Option W) :=
"""


def main():
    code = HEADER
    for name, file in (("LayerNorm", "layer_norm"), ("RMSNorm", "rmsnorm")):
        env = load_norm(name, file)
        code += "  if layer then\n" if name == "LayerNorm" else "  else\n"
        for train in (True, False):
            classes = env[name], env[f"_{name}Op"]
            profiles = itertools.product(
                classes,
                *([(False, True)] * 3),
                [(2,), (2, 3)],
                [(5,), (5, 7)],
                (Value, Quantized),
                (Value, Quantized) if train else (Value,),
            )
            traces = {trace(env, name, train, *args) for args in profiles}
            assert len(traces) == 1, traces
            code += (
                ("    if train then\n" if train else "    else\n") + "      " + traces.pop() + "\n"
            )
    Path("ExtractedNorms.lean").write_text(code + "\nend TENorm\n")


if __name__ == "__main__":
    main()
