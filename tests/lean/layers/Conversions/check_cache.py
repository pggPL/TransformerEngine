# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Extract Quantize cache transitions for non-delayed built-in profiles."""

from itertools import product
from pathlib import Path

from abstract import B
from layers.Conversions.check_recipes import FAMILIES, factories, setting
from layers.Conversions.correctness_recipe import recipes
from layers.Norms.fuser import context
from layers.Norms.fuser_proof_ops import Plain

PROFILES = ["off"] + [name for name, (cls, _) in FAMILIES.items() if cls != "DelayedScaling"]


def transitions(env, persistent, compiling, old_override, new_override):
    context(env, True, compiling)
    inputs = {("off", v): None for v in (False, True)}
    for name, override in product(PROFILES[1:], (False, True)):
        cls, kw = FAMILIES[name]
        inputs[name, override] = env[cls](
            backward_override="dequantized" if override else None, **kw
        )
        env["check_recipe_support"](inputs[name, override])

    def invoke(call, op, name, override):
        env["active"] = inputs[name, override]
        fn, ctx = context(env, True, compiling)
        x = Plain((128, 128), B).requires_grad_(True)
        y = call(x)
        dy = Plain(x.shape, B)
        dx, *tail = fn.backward(ctx, dy)
        a, b = op.get_input_quantizer(), op.get_grad_output_quantizer()
        assert tail == [None] * 4
        if name == "off":
            assert y is x and dx is dy and a is b is None
            return None
        assert y._quantizer is a and (dx is dy if override else dx._quantizer is b)
        return a, b

    fresh = {}
    for name in PROFILES:
        op = env["Quantize"](True, True)
        pair = invoke(op.forward, op, name, new_override)
        if pair:
            fresh[name] = tuple(map(setting, pair))

    for old, new in product(PROFILES, repeat=2):
        op = env["Quantize"](True, True)
        call = env["OperationFuser"]([op]) if persistent else op.forward
        before = invoke(call, op, old, old_override)
        after = invoke(call, op, new, new_override)
        same = False
        if after is not None:
            if before is not None:
                same = after[0] is before[0]
                assert same == (after[1] is before[1])
            assert tuple(map(setting, after)) == fresh[old if same else new]
        yield (old, new), same


if __name__ == "__main__":
    env = recipes()
    factories(env)
    states = {}
    for bits in product((False, True), repeat=4):
        for key, same in transitions(env, *bits):
            assert states.setdefault(key, same) == same
    names = " | ".join(PROFILES)
    families = "\n".join(f"  | .{n} => some .{n}" for n in PROFILES[1:])
    keep = "\n".join(f"  | .{a}, .{b} => true" for (a, b), same in states.items() if same)
    Path("ExtractedConversionsCache.lean").write_text(
        f"""-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedConversionsRecipes
namespace QuantizeCache
open QuantizePublic

inductive Profile where
  | {names}
  deriving DecidableEq

def family : Profile → Option Family
  | .off => none
{families}

def retained : Profile → Profile → Bool
{keep}
  | _, _ => false
end QuantizeCache
"""
    )
