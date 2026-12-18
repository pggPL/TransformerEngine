# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace Quantize recipe construction, reuse, and the settings seen by tex.quantize."""

import ast
from types import SimpleNamespace as NS

from abstract import B, F, ROOT, discard, load
from layers.Norms.fuser import context, setup
from layers.Norms.fuser_proof_ops import Plain, Packed, Storage, Device
from symbolic import check_concrete, explore, render


def recipes():
    env = setup()
    recipe = ast.parse((ROOT / "../common/recipe/__init__.py").read_text())
    for node in recipe.body[:]:
        if isinstance(node, ast.ImportFrom) and node.module == "pydantic.dataclasses":
            node.module = "dataclasses"
        if isinstance(node, ast.Import) and node.names[0].name == "os":
            recipe.body.remove(node)
    exec(compile(recipe, "recipe", "exec"), env)
    env.update(
        QuantizedTensorStorage=Storage,
        DType=NS(kFloat8E4M3="e4m3", kFloat8E5M2="e5m2", kFloat4E2M1="e2m1", kFloat8UE5M3="ue5m3"),
        warn_compile_eager_fallback=discard,
        get_device_compute_capability=lambda: (9, 0),
        check_fp8_support=lambda: (True, ""),
        check_fp8_block_scaling_support=lambda: (True, ""),
        check_mxfp8_support=lambda: (True, ""),
        check_nvfp4_support=lambda: (True, ""),
    )
    torch = env["torch"]
    torch.device = Device
    torch.float32 = F
    load(
        env,
        "quantization.py",
        [
            "QuantizerRole",
            "RecipeState",
            "Float8CurrentScalingRecipeState",
            "Float8BlockScalingRecipeState",
            "DelayedScalingRecipeState",
            "MXFP8BlockScalingRecipeState",
            "NVFP4BlockScalingRecipeState",
            "get_fp8_te_dtype",
            "get_fp4_te_dtype",
            "check_recipe_support",
            "_has_delayed_scaling_state",
        ],
    )
    load(env, "quantized_tensor.py", ["Quantizer"])
    load(env, "tensor/float8_tensor.py", ["Float8CurrentScalingQuantizer"])
    load(env, "tensor/_quantization_helpers.py", ["_QuantizeFunc"])
    load(env, "ops/basic/quantize.py", ["Quantize"])
    env["_QuantizeFunc"].apply = lambda *args: env["_QuantizeFunc"].forward(None, *args)
    builtins = env["__builtins__"]
    original = builtins["__import__"]

    def local(module, *args):
        if module.startswith("tensor."):
            return NS(**env)
        return original(module, *args)

    def kernel(t, q):
        result = Packed(t.shape, t.dtype)
        result._quantizer = q
        return result

    builtins["__import__"] = local
    env["tex"] = NS(quantize=kernel)
    env["FP8GlobalStateManager"] = NS(
        is_fp8_enabled=lambda: env["active"] is not None,
        get_fp8_group=lambda: None,
        get_fp8_recipe=lambda: env["active"],
        is_first_fp8_module=lambda: False,
        get_meta_tensor_key=lambda forward: "scaling_fwd" if forward else "scaling_bwd",
        fp8_graph_capturing=lambda: False,
        add_fp8_tensors_to_global_buffer=discard,
    )
    return env


def run_pair(env, bits):
    c = NS(**bits)
    op = env["Quantize"](forward=True, backward=True)
    invoke = env["OperationFuser"]([op]) if c.persistent else op.forward

    def execute(recipe):
        env["active"] = recipe
        fn, ctx = context(env, True, bool(c.compile))
        if recipe is not None:
            env["check_recipe_support"](recipe)
        x = Plain((16, 16), B).requires_grad_(True)
        y = invoke(x)
        dy = Plain((16, 16), B)
        dx, *tail = fn.backward(ctx, dy)
        assert tail == [None] * 4
        if recipe is None:
            assert y is x and dx is dy
            return None
        a = y._quantizer
        assert a.dtype == "e4m3"
        if dx is dy:
            return (a.force_pow_2_scales, False, False, False)
        b = dx._quantizer
        assert b.dtype in ("e4m3", "e5m2")
        return (a.force_pow_2_scales, True, b.force_pow_2_scales, b.dtype == "e5m2")

    def recipe(power, hybrid, override=None):
        fmt = env["Format"]
        return env["Float8CurrentScaling"](
            use_power_2_scales=bool(power),
            fp8_format=fmt.HYBRID if hybrid else fmt.E4M3,
            backward_override=override,
        )

    first = execute(recipe(c.oldPower, c.oldHybrid))
    assert first == (bool(c.oldPower), True, bool(c.oldPower), bool(c.oldHybrid))
    if c.reset:
        execute(None)
    second = execute(recipe(c.power, c.hybrid, "high_precision" if c.override else None))
    return tuple(str(v).lower() for v in second)


def cache(env):
    keys = "persistent compile reset oldPower oldHybrid power hybrid override".split()

    def trace(bits):
        return run_pair(env, bits)

    terms, _ = explore(keys, trace)
    check_concrete(keys, trace, terms, None)
    return (
        """
namespace QuantizeChecks
structure Reuse where
"""
        + "".join(f"  {k} : Bool\n" for k in keys)
        + f"""
structure Settings where
  power : Bool
  quantizeGrad : Bool
  gradPower : Bool
  hybridGrad : Bool
  deriving DecidableEq

def settings (c : Reuse) : Settings :=
  ⟨{", ".join(map(render,terms))}⟩
end QuantizeChecks
"""
    )
