# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Measure the FP8 settings that reach the native calls after a recipe change."""

from pathlib import Path
from layers.Activations.ops_public import BITS, table
from layers.LinearOps.public import Value, construct, linear_environment, prepare
from layers.Norms.fuser import context
from layers.Conversions.correctness_recipe import recipes


def setup():
    env = linear_environment()
    actual = recipes()
    for key in (
        "RecipeState",
        "Float8CurrentScaling",
        "Format",
        "Float8CurrentScalingQuantizer",
        "check_recipe_support",
        "QuantizerRole",
    ):
        env[key] = actual[key]
    env["raw"] = actual
    state = actual["FP8GlobalStateManager"]
    state.with_fp8_parameters = lambda: False
    env["FP8GlobalStateManager"] = state
    actual["torch"].is_grad_enabled = lambda: True
    quantize = env["tex"].quantize

    def quant(x, q):
        q.role = {"a.x": "input", "a.w": "weight", "a.g": "grad"}[x.term]
        assert q.dtype in ("e4m3", "e5m2")
        env["events"].append((q.role, q.force_pow_2_scales, q.dtype == "e5m2"))
        return quantize(x, q)

    actual["tex"].quantize = quant
    env["tex"].bgrad_quantize = lambda dy, q: (
        Value(dy.shape[1:], f"(t.reduce {dy.term})"),
        quant(dy, q),
    )
    return env


def invoke(env, c):
    op = construct(env, c.path == "basic", c.path == "biased", 16, 32)
    prepare(op, True, True, True, size=16)
    call = env["OperationFuser"]([op]) if c.persistent else op.forward

    def execute(recipe):
        env["events"] = []
        env["raw"]["active"] = recipe
        fn, ctx = context(env, True, c.jit)
        x = Value((16, 16), "a.x")
        x.requires_grad = True
        y = call(x)
        dx, *rest = fn.backward(ctx, Value(y.shape, "a.g"))
        assert dx.shape == x.shape and rest[4].shape == op.weight.shape
        data = env["events"]
        if recipe is None:
            assert not data
            return
        assert data[0][0] == "input" and data[1][0] == "weight"
        assert not data[0][2] and not data[1][2]
        xp, wp = data[0][1], data[1][1]
        if len(data) == 2:
            return xp, wp, False, False, False
        assert len(data) == 3 and data[2][0] == "grad"
        return xp, wp, True, *data[2][1:]

    def make(power, hybrid, override=None):
        fmt = env["Format"]
        obj = env["Float8CurrentScaling"](
            use_power_2_scales=power,
            fp8_format=fmt.HYBRID if hybrid else fmt.E4M3,
            backward_override=override,
        )
        env["check_recipe_support"](obj)
        return obj

    first = execute(make(c.firstPower, c.firstHybrid))
    assert first == (c.firstPower, c.firstPower, True, c.firstPower, c.firstHybrid)
    if c.reset:
        execute(None)
    return execute(make(c.power, c.hybrid, "high_precision" if c.override else None))


def main():
    env = setup()
    axes = dict.fromkeys(
        "reset persistent override firstPower power firstHybrid hybrid jit".split(), BITS
    )
    axes["path"] = ("basic", "linear", "biased")
    names = "inputPower weightPower quantized gradPower gradHybrid".split()
    output = table("Request", axes, [(name, "Bool") for name in names], lambda c: invoke(env, c))
    Path("ExtractedLinearOpsRefresh.lean").write_text(
        """namespace LinearOpsRefresh
inductive Path where
  | basic | linear | biased
  deriving DecidableEq
"""
        + output
        + "\nend LinearOpsRefresh\n"
    )


if __name__ == "__main__":
    main()
