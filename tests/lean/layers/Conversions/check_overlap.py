# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""A saved Quantize backward after other calls through the same instance."""

from itertools import product
from pathlib import Path
from traceback import extract_tb

from abstract import B
from layers.Conversions.check_recipes import factories
from layers.Conversions.correctness_recipe import recipes
from layers.Norms.fuser import context
from layers.Norms.fuser_proof_ops import Packed, Plain

SCHEDULES = {"none": (), "same": ("a",), "off": ("off",), "different": ("mx",), "new": ("off", "b")}


def run(env, schedule, fp8, backward, override, packed, forward, compiling, persistent, train):
    op = env["Quantize"](forward=forward, backward=backward)
    call = env["OperationFuser"]([op]) if persistent else op.forward
    fn, ctx = context(env, True, compiling)
    current = env["Float8CurrentScaling"]
    a = current(use_power_2_scales=False, backward_override="high_precision" if override else None)
    others = {
        "off": None,
        "a": a,
        "b": current(use_power_2_scales=True),
        "mx": env["MXFP8BlockScaling"](),
    }
    shape = (128, 128)

    def invoke(recipe, need):
        env["active"] = recipe
        if recipe is not None:
            env["check_recipe_support"](recipe)
        call(Plain(shape, B).requires_grad_(need))

    invoke(a if fp8 else None, True)
    first = op.get_grad_output_quantizer()
    for entry in SCHEDULES[schedule]:
        context(env, train, compiling)
        invoke(others[entry], train)
    context(env, False, compiling)
    env["active"] = None
    dy = (Packed if packed else Plain)(shape, B)
    try:
        dx, *tail = fn.backward(ctx, dy)
    except TypeError as exc:
        frame = extract_tb(exc.__traceback__)[-1]
        assert frame.name == "op_backward" and str(exc) == "'NoneType' object is not callable"
        assert op.get_grad_output_quantizer() is None
        return ".missing"
    assert tail == [None] * 4
    if dx is dy:
        return ".identity"
    q = dx._quantizer
    assert q is op.get_grad_output_quantizer()
    if hasattr(q, "code"):
        assert q.code.startswith(".mx8 ")
        return ".mx"
    if q is first:
        assert not q.force_pow_2_scales
        return ".original"
    assert q.force_pow_2_scales
    return ".power"


def extract():
    env = recipes()
    factories(env)

    def visit(name, fields, bits=()):
        if not fields:
            results = {run(env, name, *bits, *extra) for extra in product((False, True), repeat=4)}
            assert len(results) == 1
            return results.pop()
        no, yes = (visit(name, fields[1:], (*bits, b)) for b in (False, True))
        return no if no == yes else f"(if {fields[0]} then {yes} else {no})"

    keys = "fp8 backward override packed".split()
    output = "\n".join(f"  | .{name} => {visit(name,keys)}" for name in SCHEDULES)
    return f"""-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace QuantizeOverlap
inductive Schedule where
  | {" | ".join(SCHEDULES)}
  deriving DecidableEq

inductive Outcome where
  | identity | original | missing | power | mx
  deriving DecidableEq

def observed ({" ".join(keys)} : Bool) : Schedule → Outcome
{output}
end QuantizeOverlap
"""


if __name__ == "__main__":
    Path("ExtractedConversionsOverlap.lean").write_text(extract())
