# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Run the constructor, eager graph and projection fake kernels on the same TP profile."""

import dataclasses
from functools import cache
from pathlib import Path
from types import SimpleNamespace as NS

from layers.MHA import check_children as init
from layers.MHA import correctness_parallel as tp
from layers.NormLinear import correctness as norm
from layers.NormLinear.correctness_support import snapshot
from symbolic import explore, render

tp.mha.env["torch"].bool = bool
tp.env = env = norm.setup()
env["FP8GlobalStateManager"].is_fp8_enabled = lambda: False
tp.plain = dict(env, Linear=env["Linear"].__base__)
for scope in (init.normalized, init.ordinary):
    scope["FP8GlobalStateManager"].with_fp8_parameters = lambda: False

flags = (*tp.FLAGS, "triple", "allHeads", "interleave")
checks = ("number", "mask", "validNorm")
layouts = {}
compiled = {}
history = {}


def build(role, normalized, width, out, kw, saved):
    cls = init.normalized["LayerNormLinear"] if normalized else init.ordinary["Linear"]
    child = cls(width, out, **kw)

    def probe(layer, x, options):
        assert (
            child.weight_names == ["weight"] and layer.weight.shape == child.params["weight"].shape
        )
        for key in child.params:
            assert getattr(layer, key).shape == child.params[key].shape
        for key in (
            "parallel_mode",
            "sequence_parallel",
            "tp_size",
            "tp_group",
            "use_bias",
            "return_bias",
            "apply_bias",
            "return_input",
            "fuse_wgrad_accumulation",
            "ub_bulk_wgrad",
            "ub_bulk_dgrad",
            "ub_overlap_ag_fprop",
            "ub_overlap_rs_dgrad",
            "ub_overlap_rs_fprop",
            "ub_overlap_ag_dgrad",
        ):
            assert getattr(child, key) == getattr(layer, key), key
        layer.ub_name, layer.wgrad_store = child.ub_name, child.wgrad_store
        if normalized:
            for key in ("normalization", "return_layernorm_output", "eps", "zero_centered_gamma"):
                assert getattr(child, key) == getattr(layer, key), key

        def custom(a):
            assert a.wgrad_store is None
            fake = dataclasses.replace(a, **{k: spec(getattr(a, k)) for k in names})
            shadow = env[name + "_forward_fake"](fake)
            compiled[role] = (a, fake, shadow)
            return shadow[:-2]

        name = "_layernorm_linear" if normalized else "_linear"
        names = norm.NAMES if normalized else "inp weight bias weight_workspace".split()
        env[name + "_op"] = custom
        env["torch"].compiler.is_compiling = lambda: True
        out = layer.forward(x, **options)
        env["torch"].compiler.is_compiling = lambda: False
        assert role in compiled
        y, z = out if isinstance(out, tuple) else (out, None)
        _, _, shadow = compiled[role]
        assert y is shadow[0] and z is (shadow[1] if normalized else None)

    return tp.project(role, normalized, width, out, kw, saved, probe=probe)


def spec(x):
    return None if x is None else env["to_tensor_spec"](x)


def install(normalized):
    name = "_layernorm_linear" if normalized else "_linear"
    args = env["LayerNormLinearBwdArgs" if normalized else "LinearBwdArgs"]
    run_forward = env[name + "_forward_impl"]
    run_backward = env[name + "_backward_impl"]
    names = norm.NAMES if normalized else "inp weight bias weight_workspace".split()
    fields = norm.SAVED if normalized else norm.SAVED[:4]

    def forward(a):
        role = a.weight.term
        captured, fake, shadow = compiled[role]
        assert captured == dataclasses.replace(a, wgrad_store=None)
        assert all(getattr(captured, k) is getattr(a, k) for k in names)
        assert a.bias is None and not a.fp8
        assert not a.cache_weight and not a.fuse_wgrad_accumulation
        assert a.wgrad_store is None or not a.wgrad_store.delay_wgrad_compute()
        assert a.input_requires_grad and a.weight_requires_grad and a.is_grad_enabled
        if normalized:
            assert a.ln_weight_requires_grad and a.ln_bias_requires_grad
        real = run_forward(a)
        b = args()
        for side, inputs, (*results, saved, attrs) in (("impl", a, real), ("fake", fake, shadow)):
            aliases = {k: getattr(inputs, k) for k in names}
            slots = snapshot(results, aliases, {})
            aliases.update(out=results[0], new_weight_workspace=results[-1])
            if normalized:
                aliases["ln_out"] = results[1]
            slots += snapshot(saved, aliases, {}, attrs["saved_tensor_aliases"])
            if side == "fake":
                assert results[0].requires_grad
                restored = env[name + "_setup_ctx"](b, fake, tuple(results), attrs, saved)
                b.setup_saved_tensors(NS(saved_tensors=restored))
            history[role, side] = (slots, aliases, b)
        return real

    def backward(a):
        role = a.saved_weight.term
        b = history[role, "fake"][2]
        if normalized:
            b.setup_grad_outputs((spec(a.grad_output), spec(a.grad_ln_out), None))
        else:
            b.grad_output = spec(a.grad_output)
        for side, inputs in (("impl", a), ("fake", b)):
            slots, aliases, _ = history[role, side]
            slots += snapshot(tuple(getattr(inputs, k) for k in fields), aliases, {})
            aliases.update(g=inputs.grad_output, gz=getattr(inputs, "grad_ln_out", None))
            if side == "impl":
                gradients = real = run_backward(a)
            else:
                gradients = env[name + "_backward_fake"](b)
            slots += snapshot(gradients, aliases, {})
            assert len(slots) == (24 if normalized else 13)
            history[role, side] = layouts.setdefault(slots, f"slots{len(layouts)}")
        return real

    env[name + "_forward_impl"] = forward
    env[name + "_backward_impl"] = backward


def trace(bits):
    c = NS(**{k: bool(v) for k, v in bits.items()})
    compiled.clear()
    history.clear()
    try:
        terms = tp.trace(
            {k: getattr(c, k) for k in tp.FLAGS},
            3 if c.triple else 2,
            12 if c.allHeads else 6,
            c.interleave,
            build=build,
            init=dict(
                layer_number=int(c.number), normalization="LayerNorm" if c.validNorm else "invalid"
            ),
            mask=(NS(dtype=bool if c.mask else float), NS(dtype=bool)),
        )
    except AssertionError as err:
        if not any(
            msg in str(err)
            for msg in ("layer_number must", "Unsupported normalization", "boolean type")
        ):
            raise
        assert not history and not compiled
        return None

    def boundary(side):
        return (
            "["
            + ", ".join(history[role, side] for role in ("first", "kv", "row") if role in compiled)
            + "]"
        )

    return (*terms, boundary("impl"), boundary("fake"))


def generate():
    install(False)
    install(True)

    @cache
    def run(**bits):
        return trace(bits)

    def observe(bits):
        values = {k: bool(v) for k, v in bits.items()}
        observed = run(**values)
        canonical = run(**dict(values, **dict.fromkeys(checks, True)))
        assert canonical is not None and (observed is None or observed == canonical)
        return (observed is not None, *canonical)

    (accepted, *terms), _ = explore((*flags, *checks), observe)
    body = list(map(render, terms))
    return (
        """import ExtractedMHACorrectness
import NormCorrectnessSupport

namespace TPTraining
open MHAParallel NormMeta

structure Profile extends Mode where
"""
        + "".join(f"  {field} : Bool\n" for field in (*flags[4:], *checks))
        + f"""
def accepted (c : Profile) : Bool := {render(accepted, lambda x:str(x).lower())}

def result {{X : Type}} [Add X] (n : Net X) (k : Local X) (c : Profile) (a : Inputs X) : Result X :=
  ⟨{", ".join(body[:5])}⟩

def sizes (c : Profile) (d : Dims) : Sizes :=
  ⟨[{", ".join(body[5:10])}], [{", ".join(body[10:13])}]⟩

def grads {{X : Type}} [Add X] (n : Net X) (k : Local X) (v : Pull X) (c : Profile)
    (a : Inputs X) : Gradients X :=
  ⟨{", ".join(body[13:18])}⟩
"""
        + "".join(
            f"\ndef {name} : List Slot := [{', '.join(slots)}]\n" for slots, name in layouts.items()
        )
        + f"""
def impl (c : Profile) : List (List Slot) := {body[18]}
def fake (c : Profile) : List (List Slot) := {body[19]}

end TPTraining
"""
    )


if __name__ == "__main__":
    Path("ExtractedMHATraining.lean").write_text(generate())
