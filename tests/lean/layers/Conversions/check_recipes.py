# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Follow built-in recipes through the public Quantize operation and its two slots."""

from itertools import product
from pathlib import Path

from abstract import B
from layers.Conversions.correctness_recipe import recipes
from layers.Norms.fuser import context
from layers.Norms.fuser_proof_ops import Packed, Plain


FAMILIES = {
    "delayed": ("DelayedScaling", {}),
    "current": ("Float8CurrentScaling", {}),
    "power2": ("Float8CurrentScaling", dict(use_power_2_scales=True)),
    "mx8": ("MXFP8BlockScaling", dict(enable_2d_quantization=True)),
    "block": ("Float8BlockScaling", {}),
    "blockInput": ("Float8BlockScaling", dict(x_block_scaling_dim=2, w_block_scaling_dim=1)),
    "blockGrad": ("Float8BlockScaling", dict(grad_block_scaling_dim=2, w_block_scaling_dim=1)),
    "blockFloat": ("Float8BlockScaling", dict(use_f32_scales=True)),
    "nv4": ("NVFP4BlockScaling", {}),
    "nvRow": ("NVFP4BlockScaling", dict(row_scaled_activation=True)),
    "nvAdaptive": ("NVFP4BlockScaling", dict(disable_rht=True, nvfp4_4over6="activations")),
}
PRECISIONS = {"normal": None, "high": "high_precision", "dequant": "dequantized"}


class History:
    def __init__(self, *shape, **_):
        self.shape = shape

    def __getitem__(self, index):
        assert index == 0
        return History(*self.shape[1:])

    def reshape(self, shape):
        assert shape == (1,)
        return self


def factories(env):
    class Recorder:
        def __init__(self, name, *args):
            self.code = "." + name + " " + " ".join(str(a).lower() for a in args)

        def __call__(self, t):
            return env["tex"].quantize(t, self)

    def block(**kw):
        assert kw["fp8_dtype"] == "e4m3" and kw["rowwise"] and kw["columnwise"]
        return Recorder("block", kw["block_scaling_dim"], kw["force_pow_2_scales"])

    def nv(**kw):
        assert kw["fp4_dtype"] == "e2m1" and kw["scale_dtype"] == "e4m3"
        assert kw["rowwise"] and kw["columnwise"] and not kw["with_2d_quantization"]
        assert kw["with_rht"] == kw["with_post_rht_amax"]
        return Recorder(
            "nv4",
            kw["with_rht"],
            kw["row_scaled_nvfp4"],
            kw["stochastic_rounding"],
            kw["nvfp4_e4m3_max"],
        )

    env["torch"].ones = env["torch"].zeros = History
    env.update(
        Float8Quantizer=lambda _s, _a, fmt: Recorder("delayed", fmt == "e5m2"),
        MXFP8Quantizer=lambda fmt, with_2d_quantization=False: Recorder(
            "mx8", fmt == "e5m2", with_2d_quantization
        ),
        Float8BlockQuantizer=block,
        NVFP4Quantizer=nv,
    )


def setting(q):
    if hasattr(q, "code"):
        return q.code
    return f".current {str(q.dtype=='e5m2').lower()} {str(q.force_pow_2_scales).lower()}"


def run(env, compile_, forward, backward, train, input_q, grad_q):
    fn, ctx = context(env, train, compile_)
    op = env["Quantize"](forward=forward, backward=backward)
    x = (Packed if input_q else Plain)((128, 128), B).requires_grad_(True)
    y = op.forward(x)
    a, b = op.get_input_quantizer(), op.get_grad_output_quantizer()
    assert (a is not None) == forward and (b is not None) == backward
    if y is not x:
        assert y._quantizer is a and not input_q
    grad = None
    if train:
        dy = (Packed if grad_q else Plain)(x.shape, B)
        dx, *tail = fn.backward(ctx, dy)
        assert tail == [None] * 4
        grad = dx is not dy
        if grad:
            assert dx._quantizer is b and not grad_q
    return (setting(a) if forward else None, setting(b) if backward else None), (y is not x, grad)


def extract(env):
    guards = []
    slots = {}
    routes = {}
    for name, (cls, kwargs) in FAMILIES.items():
        valid = []
        for (prec, override), compile_, blackwell in product(
            PRECISIONS.items(), (False, True), (False, True)
        ):
            context(env, True, compile_)
            env["get_device_compute_capability"] = lambda bw=blackwell: (10, 0) if bw else (9, 0)
            try:
                env["active"] = env[cls](backward_override=override, **kwargs)
                env["check_recipe_support"](env["active"])
            except (AssertionError, ValueError, RuntimeError):
                continue
            valid.append((prec, compile_, blackwell))
            for flags in product((False, True), repeat=5):
                pair, out = run(env, compile_, *flags)
                for mode, q in enumerate(pair):
                    if q is not None:
                        assert slots.setdefault((name, mode), q) == q
                key = (*flags, override is not None)
                assert routes.setdefault(key, out) == out
        assert valid
        clauses = [
            f"(p == .{prec} && compiling == {str(comp).lower()} && blackwell == {str(bw).lower()})"
            for prec, comp, bw in valid
        ]
        guards.append(f"  | .{name} => " + " || ".join(clauses))

    def tree(fields, keys=()):
        if not fields:
            fwd, grad = routes[keys]
            b = "none" if grad is None else "some " + str(grad).lower()
            return f"({str(fwd).lower()}, {b})"
        no, yes = (tree(fields[1:], (*keys, b)) for b in (False, True))
        return no if no == yes else f"(if {fields[0]} then {yes} else {no})"

    fields = "forward backward train inputQ gradQ overridden".split()
    declarations = " | ".join(FAMILIES)
    assignments = "\n".join(f"  | .{n} => ({slots[n,0]}, {slots[n,1]})" for n in FAMILIES)
    return f"""-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace QuantizePublic
inductive Family where
  | {declarations}
  deriving DecidableEq

inductive Precision where
  | normal | high | dequant
  deriving DecidableEq

inductive Slot where
  | current (e5 pow2 : Bool)
  | delayed (e5 : Bool)
  | mx8 (e5 twoDim : Bool)
  | block (dim : Nat) (pow2 : Bool)
  | nv4 (rht row stochastic : Bool) (max4over6 : Nat)

def accepted (f : Family) (p : Precision) (compiling blackwell : Bool) : Bool :=
  match f with
{chr(10).join(guards)}

def slots : Family → Slot × Slot
{assignments}

def uses ({" ".join(fields)} : Bool) : Bool × Option Bool :=
  {tree(fields)}
end QuantizePublic
"""


if __name__ == "__main__":
    env = recipes()
    factories(env)
    Path("ExtractedConversionsRecipes.lean").write_text(extract(env))
