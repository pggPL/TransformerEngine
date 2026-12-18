# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace JIT outputs, context saves, and fresh vs aliased quantization results."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import B, F, discard, load
from layers.Conversions.extract import Quantized, quantize, recipe_state
from layers.Norms.fuser import setup
from layers.Norms.memory import Storage, plans
from symbolic import check_concrete, explore, render


def jit(env, bits, dtype, shape, compiled):
    storage = Storage(env)

    def infer(x, eps):
        storage.launch()
        return storage.fresh(x.shape, x.dtype, "a")

    def train(x, eps):
        return infer(x, eps), storage.fresh((*x.shape[:-1], 1), F, "r")

    def backward(g, x, r, eps):
        storage.launch()
        assert g.shape == x.shape and r.shape == (*x.shape[:-1], 1)
        return storage.fresh(x.shape, x.dtype, "a")

    env.update(
        l2normalization_fused=infer,
        l2normalization_fwd_fused=train,
        l2normalization_backward_fused=backward,
    )
    return storage.run(env, env["L2Normalization"](), shape, dtype, bits, compiled)


def quantization(env, bits, compiled, override):
    calls = []

    def make(recipe, mode, **kwargs):
        factory = recipe_state(recipe, mode, **kwargs)
        (apply,) = factory.make_quantizers()

        def run(x):
            calls.append(mode)
            return apply(x)

        return NS(make_quantizers=lambda: [run])

    env["RecipeState"] = NS(create=make)
    y, dx = quantize(env, bits, compiled, override)
    assert y in {"x", "(f x)"} and dx in {"none", "some g", "some (b g)"}
    fresh_y, fresh_dx = y != "x", dx == "some (b g)"
    assert calls == ["forward"] * fresh_y + ["backward"] * fresh_dx
    return fresh_y, fresh_dx


HEADER = """-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import LayerMemory
namespace ConversionStorage
open LayerMemory

structure Mode where
  train : Bool
  inputQ : Bool
  gradQ : Bool
  fp8 : Bool
  hasOverride : Bool
  fwd : Bool
  bwd : Bool
"""


def main():
    env = setup()
    load(
        env,
        "ops/basic/l2normalization.py",
        ["L2Normalization", "L2NormalizationFwdArgs", "L2NormalizationBwdArgs"],
    )
    qenv = setup()
    save = qenv["prepare_for_saving"]

    def empty(*args):
        assert not args
        return save(*args)

    qenv.update(
        QuantizedTensorStorage=Quantized,
        prepare_for_saving=empty,
        warn_compile_eager_fallback=discard,
        _has_delayed_scaling_state=lambda _: False,
    )
    load(qenv, "ops/basic/quantize.py", ["Quantize"])

    def run_l2(bits):
        profiles = product((B, F), ((2, 5), (2, 3, 5)), (False, True))
        rows = {jit(env, bits, *args) for args in profiles}
        assert len(rows) == 1
        return rows.pop()

    def run_q(bits):
        profiles = product((False, True), ("high_precision", "dequantized"))
        rows = {quantization(qenv, bits, *args) for args in profiles}
        assert len(rows) == 1
        return rows.pop()

    keys = "train inputQ gradQ fp8 hasOverride fwd bwd".split()
    code = HEADER + plans(keys[:3], run_l2, "a r")
    terms, _ = explore(keys, run_q)
    check_concrete(keys, run_q, terms, None)
    for name, term in zip(("qForward", "qBackward"), terms, strict=True):
        steps = render(term, lambda fresh: "[⟨bytes, scratch, 0⟩]" if fresh else "[]")
        code += f"\ndef {name} (c : Mode) (bytes scratch : Nat) : List Step :=\n  {steps}\n"
    Path("ExtractedConversionsMemory.lean").write_text(code + "\nend ConversionStorage\n")


if __name__ == "__main__":
    main()
