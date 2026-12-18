# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Classify fresh and aliased results at the eager operation boundaries."""

from itertools import product
from pathlib import Path

import extract as e


def bias(env, rank, quantize, fp8, override):
    cls = env["Bias"]
    calls = []

    def forward(op, ctxs, x, **opts):
        y, extras = fwd(op, ctxs, x, **opts)
        assert y is not x and y is not op.bias
        assert not getattr(ctxs[0], "saved_tensors", ())
        calls.append("⟨s.x, 0, 0⟩")
        return y, extras

    def backward(op, ctxs, dy, **opts):
        dx, params, extras = bwd(op, ctxs, dy, **opts)
        [(db,)] = params
        assert db is not dy and db is not None
        if dx is dy:
            scratch = "0" if rank == 1 else "s.reduce"
            calls.append(f"⟨s.bias, {scratch}, 0⟩")
        else:
            assert dx is not None and dx is not db
            calls.append("⟨s.bias + s.quant, s.bgrad, 0⟩")
        return dx, params, extras

    fwd, bwd = cls.fuser_forward, cls.fuser_backward
    cls.fuser_forward, cls.fuser_backward = forward, backward
    e.bias(env, rank, quantize, fp8, override)
    cls.fuser_forward, cls.fuser_backward = fwd, bwd
    return tuple(calls)


def dropout(env, train, dtype, aligned):
    op = env["Dropout"](e.Tensor("p"))
    op.training = train
    x = e.Tensor("x", dtype=dtype, aligned=aligned)
    dy = e.Tensor("dy", dtype=dtype, aligned=aligned)
    ctx = e.Context()
    created = []

    def mask_like(t):
        mask = t.clone()
        created.append(mask)
        return mask

    env["torch"].empty_like = mask_like
    y = op.op_forward(ctx, x, None, None)
    (mask,) = ctx.saved_tensors
    dx, _ = op.op_backward(ctx, dy)
    if mask is None:
        assert y is x and dx is dy and not created
        return "", ""
    assert mask is not x and mask is not y and mask is not dx
    assert y is not None and dx is not None and y is not x and dx is not dy
    if created:
        assert len(created) == 1 and mask is created[0]
        return "⟨s.x, s.sample, 0⟩, ⟨s.x, 0, 0⟩", "⟨s.x, 0, s.x⟩"
    return "⟨s.x + s.mask, s.fwd, 0⟩", "⟨s.x, s.bwd, s.mask⟩"


def main():
    env = e.classes()
    op = env["ConstantScale"](2.0)
    x, dy = e.Tensor("x"), e.Tensor("dy")
    ctx = e.Context()
    y = op.op_forward(ctx, x, None, None)
    dx, _ = op.op_backward(ctx, dy)
    assert y is not None and dx is not None and y is not x and dx is not dy
    assert not getattr(ctx, "saved_tensors", ())
    modes = {"scale": ("⟨s.x, 0, 0⟩", "⟨s.x, 0, 0⟩")}

    def mul_in_place(t, other):
        t.term = (t * other).term
        return t

    e.Tensor.__imul__ = mul_in_place
    for quantize, fp8, override in product((False, True), repeat=3):
        for rank in (1, 2, 3, 4):
            mode = (
                "vector"
                if rank == 1
                else ("quantized" if quantize and not (fp8 and override) else "bias")
            )
            actual = bias(env, rank, quantize, fp8, override)
            assert modes.setdefault(mode, actual) == actual
    for train, dtype, aligned in product((False, True), ("fp32", "bf16", "fp16"), (False, True)):
        mode = "eval" if not train else ("fused" if aligned and dtype != "fp32" else "unfused")
        actual = dropout(env, train, dtype, aligned)
        assert modes.setdefault(mode, actual) == actual
    rows = "\n".join(f"  | .{k} => ([{f}], [{b}])" for k, (f, b) in modes.items())
    Path("ExtractedElementwiseMemory.lean").write_text(
        f"""import LayerMemory

namespace ElementwiseMemory
open LayerMemory

structure Bytes where
  x : Nat
  bias : Nat
  quant : Nat
  mask : Nat
  reduce : Nat
  bgrad : Nat
  sample : Nat
  fwd : Nat
  bwd : Nat

inductive Mode where
  | {" | ".join(modes)}

def steps (s : Bytes) : Mode → List Step × List Step
{rows}

end ElementwiseMemory
"""
    )


if __name__ == "__main__":
    main()
