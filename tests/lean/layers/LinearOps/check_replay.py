# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Replay the same fuser under the distributed recomputation context."""

import contextlib
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import load
from layers.Activations.ops_public import BITS, table
from layers.LinearOps.check_parallel import MODES, PATHS, PRECISION, install, trace
from layers.LinearOps.public import linear_environment
from layers.Norms.fuser import context


def replay(env, c):
    region = env["activation_recompute_forward"]
    output = []

    def invoke(env, layer, x, *, compiling):
        fuser = env["OperationFuser"]([layer])
        state = env["FP8GlobalStateManager"].quantization_state
        state.is_first_fp8_module = True
        with region(True, False):
            context(env, not c.reentrant, compiling)
            original = fuser(x)
            first = fuser.first_op_requiring_backward
            plan = fuser._forward_ops, fuser._backward_ops
        state.is_first_fp8_module = False
        with region(True, True):
            assert state.is_first_fp8_module and not region._is_first_fp8_module
            fn, ctx = context(env, True, compiling)
            out = fuser(x)
            assert out.term == original.term
            second = fuser.first_op_requiring_backward
            repeated = fuser._forward_ops, fuser._backward_ops
            active = second < fuser._num_basic_ops
        hit = tuple(a is b for a, b in zip(plan, repeated, strict=True))
        assert hit[0] == hit[1]
        output.extend((first, second, hit[0], len(fuser._fused_ops_cache), fuser._num_basic_ops))
        return NS(y=out, active=active, backward=lambda g: fn.backward(ctx, g))

    args = (env, c.mode, c.path, c.precision, c.jit, c.dx, c.dw, c.db, False)
    actual = trace(*args, invoke=invoke)
    assert actual == trace(*args)
    return output


def main():
    env = linear_environment()
    install(env)
    env.update(
        AbstractContextManager=contextlib.AbstractContextManager,
        ContextDecorator=contextlib.ContextDecorator,
    )
    env["FP8GlobalStateManager"].quantization_state = NS()
    load(env, "distributed.py", ["activation_recompute_forward"])
    axes = dict(
        reentrant=BITS,
        dx=BITS,
        dw=BITS,
        db=BITS,
        path=tuple(PATHS),
        mode=tuple(MODES),
        precision=tuple(PRECISION),
        jit=BITS,
    )
    fields = [
        ("first", "Nat"),
        ("second", "Nat"),
        ("hit", "Bool"),
        ("count", "Nat"),
        ("length", "Nat"),
    ]
    rows = table("Call", axes, fields, lambda c: replay(env, c))
    definitions = [
        f"inductive {n.title()} where\n  | " + " | ".join(v) + "\n  deriving DecidableEq"
        for n, v in axes.items()
        if v != BITS
    ]
    Path("ExtractedLinearOpsReplay.lean").write_text(
        "namespace LinearOpsReplay\n"
        + "\n".join(definitions)
        + "\n"
        + rows
        + "\nend LinearOpsReplay\n"
    )


if __name__ == "__main__":
    main()
