# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Check mixed normalization precision before ordinary autograd accumulation."""

from itertools import product
from pathlib import Path

from abstract import B, F
from layers.Norms.correctness import setup
from layers.Norms.fuser import context
from layers.Norms.fuser_proof_ops import Dim, Plain, Packed


TYPES = (F, B, "fp16")
AMP = {"off": None, "bf16": B, "fp16": "fp16"}


def trace(env, cls, side, params, amp, inp, grad, input_q, grad_q, strided):
    compiled = side != "eager"
    env.update(payloads=[], fake=side == "fake")
    env["TE_DType"]["fp16"] = "fp16"
    env["torch"].get_autocast_dtype = lambda _: AMP[amp]
    fn, ctx = context(env, True, compiled, amp != "off")
    shape = (Dim("d.s"), Dim("d.k"), Dim("d.n"))
    op = cls(shape[-1:], dtype=params)
    x = (Packed if input_q else Plain)(shape, inp).requires_grad_(True)
    x.is_contiguous = lambda: not strided
    x.contiguous = lambda: Plain(x.shape, x.dtype)
    g = (Packed if grad_q else Plain)(shape, grad)
    g.is_contiguous = lambda: False
    g.contiguous = lambda: Plain(g.shape, g.dtype)
    y = op.forward(x)
    saved, *stats = ctx.saved_tensors
    dtype = ctx.basic_op_ctxs[0].dtype
    dx, *tail = fn.backward(ctx, g)
    assert tail[:4] == [None] * 4 and len(tail[4:]) == len(op.params)
    assert all(t.shape == shape for t in (y, saved, dx))
    assert all(t.shape == shape[-1:] for t in tail[4:])
    assert all(t.dtype == F for t in stats)
    assert not x.cleared and not g.cleared
    assert all(t.dtype == params and not t.cleared for t in op.parameters())
    assert all(t.dtype == tail[4].dtype for t in tail[4:])
    return (y.dtype, saved.dtype, dtype, dx.dtype, tail[4].dtype), saved is x, saved.cleared


def projections():
    envs = {k: setup(k, file) for k, file in (("LayerNorm", "layer_norm"), ("RMSNorm", "rmsnorm"))}
    types = {}
    aliases = {}
    cleared = {}
    count = 0
    for (name, env), side, params, amp, inp, grad, input_q, grad_q in product(
        envs.items(),
        ("eager", "real", "fake"),
        TYPES,
        AMP,
        TYPES,
        TYPES,
        (False, True),
        (False, True),
    ):
        for strided in (False, True) if side == "eager" else (False,):
            for cls in (env[name], env["basic"]):
                actual, alias, release = trace(
                    env, cls, side, params, amp, inp, grad, input_q, grad_q, strided
                )
                assert types.setdefault((params, amp), actual) == actual
                assert aliases.setdefault((inp, actual[0], input_q, strided), alias) == alias
                assert cleared.setdefault((side != "eager", alias), release) == release
                count += 1
    assert count == 2 * 4 * 3**4 * 2 * 2 * 2
    return types, aliases, cleared


def extract():
    types, aliases, cleared = projections()
    settings = "\n".join(
        f"  | .{w}, .{amp} => ⟨{', '.join('.'+v for v in obs)}⟩" for (w, amp), obs in types.items()
    )
    same = "\n".join(
        f"  | .{x}, .{y}, {str(q).lower()}, {str(s).lower()} => {str(b).lower()}"
        for (x, y, q, s), b in aliases.items()
    )
    releases = "\n".join(
        f"  | {str(k).lower()}, {str(a).lower()} => {str(b).lower()}"
        for (k, a), b in cleared.items()
    )
    return f"""-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace NormPrecision
inductive Scalar where
  | fp32 | bf16 | fp16
  deriving DecidableEq

inductive AMP where
  | off | bf16 | fp16

structure DTypes where
  out : Scalar
  saved : Scalar
  context : Scalar
  dx : Scalar
  parameters : Scalar

def computed : Scalar → AMP → DTypes
{settings}

def sharesInput : Scalar → Scalar → Bool → Bool → Bool
{same}

def released : Bool → Bool → Bool
{releases}

end NormPrecision
"""


if __name__ == "__main__":
    Path("ExtractedNormsPrecision.lean").write_text(extract())
