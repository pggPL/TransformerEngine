# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Observe the backward cutoff and repeated no-grad and grad invocations of one fuser."""

import ast
from pathlib import Path

from abstract import F
from layers.Conversions.correctness_recipe import recipes
from layers.Norms.check_admission import lower
from layers.Norms.correctness import setup
from layers.Norms.fuser import context
from layers.Norms.fuser_proof import method
from layers.Norms.fuser_proof_ops import Dim, Plain


def first_slot(env):
    fn = method("ops/fuser.py", "OperationFuser", "maybe_fuse_ops")
    [loop] = [
        n for n in ast.walk(fn) if isinstance(n, ast.For) and ast.unparse(n.target) == "op_idx"
    ]
    assert ast.unparse(loop.iter) == "range(self._num_basic_ops)"
    [bind, test] = loop.body
    assert ast.unparse(test.body[0]) == "first_op_requiring_backward = op_idx"
    assert isinstance(test.body[1], ast.Break) and not test.orelse
    assign = compile(ast.Module([bind], []), "maybe_fuse_ops", "exec")
    predicate = compile(ast.Expression(test.test), "maybe_fuse_ops", "eval")

    def probe(bits):
        op = env["RMSNorm"]((16,), dtype=F)
        op.weight.requires_grad_(bool(bits["parameter"]))
        extra = Plain((16,), F).requires_grad_(bool(bits["extra"]))
        scope = dict(env, self=env["OperationFuser"]([op]), op_idx=0, extra_inputs=[[None, extra]])
        exec(assign, scope)
        yield str(eval(predicate, scope)).lower()

    return lower("Sources", "needed", "parameter extra", probe, "Bool")


def trace(env, recipe, c, side):
    ops = [env["RMSNorm"]((Dim("d.n"),), dtype=F) for _ in range(2)]
    ops[0].weight.requires_grad_(bool(c["first"]))
    ops[1].weight.requires_grad_(bool(c["second"]))
    fuser = env["OperationFuser"](ops)
    reset = []
    for op in ops:

        def update(*, recipe, child=op, fn=op.reset_recipe_state):
            reset.append((child, recipe))
            fn(recipe=recipe)

        op.reset_recipe_state = update

    def execute(active, current):
        env.update(payloads=[], fake=side == "fake", active=current)
        fn, ctx = context(env, active, side != "eager")
        x = Plain((Dim("d.s"), Dim("d.k"), Dim("d.n")), F).requires_grad_(bool(c["inp"]))
        previous = len(reset)
        y = fuser(x)
        if len(reset) != previous:
            assert [child for child, _ in reset[previous:]] == ops
            assert all(recipe is current for _, recipe in reset[previous:])
        assert y.shape == x.shape and y.dtype == F
        fw, bw = fuser._forward_ops, fuser._backward_ops
        assert all(plan == [(ops[0], [0]), (ops[1], [1])] for plan in (fw, bw))
        cut = fuser.first_op_requiring_backward
        saved = len(getattr(ctx, "saved_tensors", ()))
        dx = dw0 = dw1 = None
        if active and any(t.requires_grad for t in ctx.basic_op_ctxs):
            dx, *tail = fn.backward(ctx, Plain(y.shape, y.dtype))
            assert tail[:4] == [None] * 4 and ctx.tensor_objects is None
            dw0, dw1 = tail[4:]
            if dx is not None:
                assert dx.shape == x.shape
            for w in (dw0, dw1):
                if w is not None:
                    assert w.shape == (Dim("d.n"),)
        return (fw, bw), (cut, saved, dx is not None, dw0 is not None, dw1 is not None)

    def reused(left, right):
        assert (left[0] is right[0]) == (left[1] is right[1])
        return left[0] is right[0]

    base = recipe()
    change = recipe(
        use_power_2_scales=bool(c["power"]),
        backward_override="dequantized" if c["override"] else None,
    )
    a, old = execute(False, base)
    b, new = execute(bool(c["enabled"]), change)
    assert old == (2, 0, False, False, False)
    for expected, record, enabled, fmt in [
        (a, old, False, base),
        (b, new, bool(c["enabled"]), change),
    ]:
        plan, actual = execute(enabled, fmt)
        assert reused(plan, expected) and actual == record
    return tuple(
        str(x).lower() for x in (*new, reused(a, b), len(fuser._fused_ops_cache), len(reset) // 2)
    )


if __name__ == "__main__":
    env = setup("RMSNorm", "rmsnorm")
    recipe = recipes()["Float8CurrentScaling"]
    env["FP8GlobalStateManager"].is_fp8_enabled = lambda: True
    env["FP8GlobalStateManager"].get_fp8_group = lambda: None
    env["FP8GlobalStateManager"].get_meta_tensor_key = lambda forward: (
        "scaling_fwd" if forward else "scaling_bwd"
    )
    env["FP8GlobalStateManager"].get_fp8_recipe = lambda: env["active"]
    env["_has_delayed_scaling_state"] = lambda _: False
    code = """-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace FuserReplay
structure Report where
  cut : Nat
  saved : Nat
  dx : Bool
  dw0 : Bool
  dw1 : Bool
  shared : Bool
  count : Nat
  resets : Nat
"""
    code += first_slot(env)
    code += lower(
        "Config",
        "replay",
        "enabled inp first second power override",
        lambda bits: (trace(env, recipe, bits, side) for side in ("eager", "real", "fake")),
        "Report",
    )
    Path("ExtractedNormsReplay.lean").write_text(code + "\nend FuserReplay\n")
