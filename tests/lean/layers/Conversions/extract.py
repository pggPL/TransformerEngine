# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Extract L2 arithmetic and FP8 quantizer routing through the single-op fuser."""

import itertools
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import B, F, discard, load
from layers.Norms.fuser import Value, context, setup
from symbolic import check_concrete, explore, render


class Row(Value):
    def float(self):
        return Row(self.shape, F, self.term)

    def pow(self, p):
        assert p == 2 and self.dtype == F
        return Row(self.shape, F, f"(k.square {self.term})")

    def sum(self, *, dim, keepdim):
        assert dim == -1 and keepdim and self.dtype == F
        return Row((*self.shape[:-1], 1), F, f"(k.sum {self.term})")

    def __add__(self, eps):
        assert self.shape[-1] == 1
        return Row(self.shape, F, f"(k.add {self.term} {eps})")

    def rsqrt(self):
        assert self.shape[-1] == 1
        return Row(self.shape, F, f"(k.rsqrt {self.term})")

    def __mul__(self, other):
        assert self.dtype == other.dtype == F
        if self.shape == other.shape:
            return Row(self.shape, F, f"(k.mul {self.term} {other.term})")
        scalar, row = (self, other) if self.shape[-1] == 1 else (other, self)
        assert scalar.shape == (*row.shape[:-1], 1)
        return Row(row.shape, F, f"(k.scale {scalar.term} {row.term})")

    def __truediv__(self, other):
        assert other.shape == (*self.shape[:-1], 1)
        return Row(self.shape, F, f"(k.div {self.term} {other.term})")

    def __sub__(self, other):
        assert self.shape == other.shape
        return Row(self.shape, F, f"(k.sub {self.term} {other.term})")


class Quantized(Row):
    def dequantize(self, dtype=None):
        assert dtype is None
        return Row(self.shape, self.dtype, f"(d {self.term})")


def l2(env, train, compiled, dtype, shape, input_q, grad_q):
    function, ctx = context(env, train, compiled)
    y = env["L2Normalization"](eps="eps").forward(
        (Quantized if input_q else Row)(shape, dtype, "x")
    )
    assert y.shape == shape and y.dtype == dtype
    if not train:
        return f"({y.term}, none)"
    assert ctx.use_custom_ops == compiled
    dx, *rest = function.backward(ctx, (Quantized if grad_q else Row)(shape, dtype, "g"))
    assert dx.shape == shape and dx.dtype == dtype and rest == [None] * 4
    return f"({y.term}, some {dx.term})"


def quantize(env, bits, compiled, override):
    c = NS(**bits)
    recipe = NS(backward_override=override if c.hasOverride else None, delayed=lambda: False)
    env["FP8GlobalStateManager"] = NS(
        is_fp8_enabled=lambda: c.fp8,
        get_fp8_group=lambda: None,
        get_fp8_recipe=lambda: recipe,
        is_first_fp8_module=lambda: False,
        get_meta_tensor_key=lambda forward: forward,
        fp8_graph_capturing=lambda: False,
        add_fp8_tensors_to_global_buffer=discard,
    )
    function, ctx = context(env, c.train, compiled)
    op = env["Quantize"](forward=c.fwd, backward=c.bwd)
    y = op.forward((Quantized if c.inputQ else Row)((2, 5), B, "x"))
    if not c.train:
        return y.term, "none"
    assert not ctx.use_custom_ops
    dx, *rest = function.backward(ctx, (Quantized if c.gradQ else Row)((2, 5), B, "g"))
    assert rest == [None] * 4
    return y.term, f"some {dx.term}"


def recipe_state(_recipe, mode, num_quantizers, roles):
    assert roles is None and num_quantizers == 1
    name = {"forward": "f", "backward": "b"}[mode]
    return NS(make_quantizers=lambda: [lambda t: Quantized(t.shape, t.dtype, f"({name} {t.term})")])


HEADER = """-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace TEConversions

structure Ops (X S : Type) where
  square : X → X
  sum : X → S
  add : S → S → S
  rsqrt : S → S
  mul : X → X → X
  scale : S → X → X
  div : X → S → X
  sub : X → X → X

structure Flags where
  train : Bool
  inputQ : Bool
  gradQ : Bool
  fp8 : Bool
  hasOverride : Bool
  fwd : Bool
  bwd : Bool
"""


def main():
    qenv = setup()
    qenv.update(
        QuantizedTensorStorage=Quantized,
        RecipeState=NS(create=recipe_state),
        warn_compile_eager_fallback=discard,
        _has_delayed_scaling_state=lambda _: False,
    )
    load(qenv, "ops/basic/quantize.py", ["Quantize"])
    env = setup()
    env.update(
        QuantizedTensorStorage=Quantized,
        jit_fuser=lambda f: f,
        gpu_autocast_ctx=lambda enabled: nullcontext(),
    )
    env["torch"].rsqrt = Row.rsqrt
    names = [f"l2normalization{mode}_fused" for mode in ("", "_fwd", "_backward")]
    load(env, "jit.py", names + [name + "_" for name in names])
    load(
        env,
        "ops/basic/l2normalization.py",
        ["L2Normalization", "L2NormalizationFwdArgs", "L2NormalizationBwdArgs"],
    )
    flags = "train inputQ gradQ fp8 hasOverride fwd bwd".split()

    def run(bits):
        profiles = itertools.product((False, True), ("high_precision", "dequantized"))
        traces = {quantize(qenv, bits, *args) for args in profiles}
        assert len(traces) == 1
        return traces.pop()

    terms, _ = explore(flags, run)
    check_concrete(flags, run, terms, None)
    code = (
        HEADER
        + f"""
def quantize {{X : Type}} (c : Flags) (f b : X → X) (x g : X) : X × Option X :=
  ({render(terms[0])}, {render(terms[1])})

def l2 {{X S : Type}} (k : Ops X S) (d : X → X) (c : Flags) (x g : X) (eps : S) : X × Option X :=
"""
    )

    def trace(bits):
        profiles = itertools.product((False, True), (B, F), [(2, 5), (2, 3, 5)])
        traces = {l2(env, bits["train"], *args, bits["inputQ"], bits["gradQ"]) for args in profiles}
        assert len(traces) == 1
        return (traces.pop(),)

    (term,), _ = explore(flags[:3], trace)
    check_concrete(flags[:3], trace, (term,), None)
    code += "  " + render(term) + "\n\nend TEConversions\n"
    Path("ExtractedConversions.lean").write_text(code)


if __name__ == "__main__":
    main()
