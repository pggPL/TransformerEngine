# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Check gradient activation across L2 dispatch and the Quantize public API."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import B, F
from layers.Conversions.check_recipes import FAMILIES, factories
from layers.Conversions.correctness import l2_environment
from layers.Conversions.correctness_recipe import recipes
from layers.Norms.check_admission import lower
from layers.Norms.fuser import context
from layers.Norms.fuser_proof_ops import Dim, Plain, Packed, observe


def l2():
    env = l2_environment()
    shape = (Dim("d.s"), Dim("d.k"), Dim("d.n"))
    for side in ("eager", "real", "fake", "realFwd", "fakeFwd", "realBwd", "fakeBwd", "fallback"):
        for inp, enabled, xq, gq, bf16 in product((False, True), repeat=5):
            dtype = B if bf16 else F
            bits = dict(train=inp and enabled, inputQ=xq, gradQ=gq)
            op = env["L2Normalization"]
            masked = observe(env, op(eps=0.25), side, bits, shape, dtype, (enabled, inp))
            assert masked == observe(env, op(), side, bits, shape, dtype)


def probe(env, bits):
    c = NS(**bits)
    for cls, kw in FAMILIES.values():
        if cls == "DelayedScaling" and (c.override or c.compile):
            continue
        recipe = env[cls](backward_override="dequantized" if c.override else None, **kw)
        fn, ctx = context(env, bool(c.enabled), bool(c.compile))
        env["check_recipe_support"](recipe)
        env["active"] = recipe
        op = env["Quantize"](forward=bool(c.forward), backward=bool(c.backward))
        x = (Packed if c.inputQ else Plain)((128, 128), B).requires_grad_(bool(c.inp))
        try:
            y = op.forward(x, *([x] if c.extra else []), **({"kw": 1} if c.keyword else {}))
        except ValueError as exc:
            assert "extra inputs" in str(exc)
            yield ".extra"
            continue
        except TypeError as exc:
            assert "unexpected keyword" in str(exc)
            yield ".keyword"
            continue
        assert (y is not x) == (bool(c.forward) and not c.inputQ)
        if not c.enabled or not ctx.basic_op_ctxs[0].requires_grad:
            yield ".inference"
            continue
        assert not ctx.use_custom_ops and not ctx.saved_tensors
        g = (Packed if c.gradQ else Plain)(x.shape, B)
        dx, *tail = fn.backward(ctx, g)
        assert tail == [None] * 4
        yield ".quantized" if dx is not g else ".pass"


if __name__ == "__main__":
    l2()
    env = recipes()
    factories(env)
    code = """-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace QuantizeTraining
inductive Status where
  | extra | keyword | inference | quantized | pass
  deriving DecidableEq
"""
    code += lower(
        "Call",
        "run",
        "extra keyword enabled inp compile forward backward override inputQ gradQ",
        lambda bits: probe(env, bits),
        "Status",
    )
    Path("ExtractedConversionsTraining.lean").write_text(code + "\nend QuantizeTraining\n")
