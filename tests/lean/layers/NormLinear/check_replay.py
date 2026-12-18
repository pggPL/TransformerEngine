# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Replay LayerNormLinear through its quantized cache with real and fake operators."""

import dataclasses
from pathlib import Path
from types import SimpleNamespace as NS

from layers.NormLinear import check_admission as public
from layers.NormLinear import correctness as layer
from layers.NormLinear.correctness_support import snapshot
import blocks
from abstract import Tensor, B
from metadata import gemm
from symbolic import explore, render
from values import Value

RECIPES = ("current",) + blocks.RECIPES
FLAGS = "rms returnNorm dw cache first warm reentrant nonTN override dequant".split()


def setup():
    env, scope = public.setup()

    def product(*args, **kw):
        y, *other = gemm(*args, **kw)
        assert y.dtype == B
        if isinstance(y, env["QuantizedTensorStorage"]):
            return y, *other
        return Value(y.shape, "y"), *other

    env["general_gemm"] = product
    for _, storage in blocks.TYPES.values():
        env[storage].detach = lambda x: x
    return env, scope


def capture(env, scope, side, recipe, flags, *, primary=False):
    settings = dict(flags, fp8=True, dx=True, primary=primary)
    c, model, x = public.fresh(env, scope, settings, layer.configure)
    torch, tex = env["torch"], env["tex"]
    torch.compiler.is_compiling = lambda: True
    region = env["activation_recompute_forward"]

    def q(role):
        return blocks.quantizer(env, recipe, role)

    model.quantizers = dict(
        scaling_fwd=[q("input"), q("weight"), q("output")],
        scaling_bwd=[q("grad"), q("dx")],
    )

    if primary:
        qw = q("weight")
        qw.set_usage(rowwise=True, columnwise=True)
        qw.internal = False
        with_grad = model.weight.requires_grad
        torch.is_grad_enabled = lambda: False
        model.weight = qw(model.weight)
        torch.is_grad_enabled = lambda: c.train
        model.weight.requires_grad = with_grad
        model.quantizers["scaling_fwd"][2].internal = False
        if recipe == "current":
            tex.quantize = lambda x, q: env["Float8TensorStorage"](x, q)
            env["Float8TensorStorage"].dequantize = lambda t, dtype: Tensor(t.shape, dtype)

    def pull(g, *args):
        assert g.shape == x.shape and g.dtype == B
        dx = Tensor(x.shape, B)
        gamma = Tensor((layer.K,), B)
        return (dx, gamma) if c.rms else (dx, gamma, Tensor((layer.K,), B))

    tex.layernorm_bwd = tex.rmsnorm_bwd = pull
    trace = []

    def convert(t):
        if t is None or side == "impl" or isinstance(t, env["TensorSpec"]):
            return t
        return env["to_tensor_spec"](t)

    def compiled(args):
        torch.is_grad_enabled = lambda: False
        aliases = {key: convert(getattr(args, key)) for key in layer.NAMES}
        args = dataclasses.replace(args, **aliases)
        y, z, ws, saved, attrs = env["_layernorm_linear_forward_" + side](args)
        trace.extend(snapshot((y, z, ws), aliases, {}))
        if primary and not c.train:
            assert saved is None and attrs is None
            trace.extend(["none"] * 13)
        elif replay:
            assert saved is not None
            trace.extend(snapshot(saved, aliases, {}, attrs["saved_tensor_aliases"]))
            b = env["LayerNormLinearBwdArgs"]()
            restored = env["_layernorm_linear_setup_ctx"](b, args, (y, z, ws), attrs, saved)
            b.setup_saved_tensors(NS(saved_tensors=restored))
            g = convert(Value(y.shape, "a.g"))
            h = None if z is None else convert(Value(z.shape, "a.h"))
            b.setup_grad_outputs((g, h, None))
            grads = env["_layernorm_linear_backward_" + side](b)
            trace.extend(snapshot(grads, {}, {}))
        return y, z, ws

    env["_layernorm_linear_op"] = compiled
    if primary:
        replay = True
        quantized = (
            not c.train and c.quantOut and recipe not in ("mx4", "nvRow", "nvRowW", "nvRowX")
        )
        out = model.forward(x, bool(c.first) if c.cache else None, fp8_output=quantized)
        assert not model._fp8_workspaces and len(trace) == 16
        assert isinstance(out, tuple) == c.returnNorm
        return trace
    if c.cache and c.warm:
        replay = False
        torch.is_grad_enabled = lambda: False
        model.forward(x, True)
        assert model._fp8_workspaces["weight"] is not None
        trace.clear()
        if hasattr(c, "nf"):
            del c.nf
    for replay in (False, True):
        torch.is_grad_enabled = lambda: replay or not c.reentrant
        with region(True, replay):
            model.forward(x, bool(c.first) if c.cache else None)
        if hasattr(c, "nf"):
            del c.nf
    assert not region._is_first_fp8_module
    assert len(trace) == 19
    return trace


def formats(env, recipe):
    layouts = {}
    env["nonTN"] = False
    for role, name, rows in (("weight", "weight", layer.N), ("input", "input", layer.M)):
        x = Value((rows, layer.K), "operand")
        for extra in (False, True):
            q = blocks.quantizer(env, recipe, role)
            q.set_usage(rowwise=not extra or role == "weight", columnwise=extra)
            create = env["Float8TensorStorage"] if recipe == "current" else q.storage
            (slot,) = snapshot((create(x, q),), {}, {})
            label = name + ("Both" if role == "weight" else "Col") if extra else name
            assert slot not in layouts
            layouts[slot] = f"f.{label}"
    q = blocks.quantizer(env, recipe, "output")
    q.set_usage(rowwise=True, columnwise=False)
    (slot,) = snapshot((create(Value((layer.M, layer.N), "y"), q),), {}, {})
    assert slot not in layouts
    layouts[slot] = "f.output"
    return layouts


def extract(lines, primary):
    env, scope = setup()
    keys = (
        "rms returnNorm dw cache first train nonTN override dequant quantOut".split()
        if primary
        else FLAGS
    )
    members = {side: [] for side in ("impl", "fake")}
    classes = []
    paths = dict.fromkeys(members, 0)
    for recipe in RECIPES:
        layouts = formats(env, recipe)
        classes.append(f"  | .{recipe} => ⟨" + ", ".join(layouts) + "⟩")
        for side in members:

            def observe(flags):
                series = capture(env, scope, side, recipe, flags, primary=primary)
                assert all("quantized" not in v or v in layouts for v in series)
                return tuple(layouts.get(v, v) for v in series)

            terms, count = explore(keys, observe)
            paths[side] += count
            members[side].append(list(map(render, terms)))
    if not primary:
        lines.append("def native (d : Dims) : Recipe → Format\n" + "\n".join(classes))
    for side, rows in members.items():
        print(
            "LayerNormLinear primary" if primary else "LayerNormLinear replay",
            side,
            paths[side],
            "paths across",
            len(RECIPES),
            "recipes",
            flush=True,
        )
        fields = []
        for points in zip(*rows, strict=True):
            groups = {}
            for recipe, expr in zip(RECIPES, points, strict=True):
                groups.setdefault(expr, []).append(recipe)
            expr, _ = max(groups.items(), key=lambda g: len(g[1]))
            del groups[expr]
            for body, kinds in groups.items():
                condition = " ∨ ".join(f"c.recipe = .{k}" for k in kinds)
                expr = f"(if {condition} then {body} else {expr})"
            fields.append(expr)
        profile = "Primary" if primary else "Request"
        name = "primary" + side.title() if primary else side
        lines.append(
            f"def {name} (c : {profile}) (d : Dims) (f : Format) : List Slot :=\n  ["
            + ",\n   ".join(fields)
            + "]"
        )


def emit():
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    lines = [
        "import NormLinearReplaySpec",
        "namespace NormLinearReplay",
        "open NormLinearChecked NormMeta",
    ]
    extract(lines, False)
    extract(lines, True)
    lines.append("end NormLinearReplay")
    Path("ExtractedNormLinearReplay.lean").write_text("\n\n".join(lines) + "\n")


if __name__ == "__main__":
    emit()
