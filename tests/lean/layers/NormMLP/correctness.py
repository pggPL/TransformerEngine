# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Compare LayerNormMLP implementation metadata and exercise delayed weight writes."""

import ast
from dataclasses import replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import extract as layer
import correctness_parallel
from abstract import B, F, ROOT, load
from layers.NormLinear.correctness_support import install_fake, snapshot

BITS = (False, True)
INPUTS = "inp ln_weight ln_bias fc1_weight fc1_bias fc2_weight fc2_bias".split()
GATED = {"geglu", "glu", "qgeglu", "reglu", "sreglu", "swiglu", "clamped_swiglu"}


class Width(str):
    def __floordiv__(self, value):
        assert self == "n" and value == 2
        return "h"


def install(env):
    install_fake(env)
    load(env, layer.FILE, ["_layernorm_mlp_forward_fake", "_layernorm_mlp_backward_fake"])
    for node in ast.parse((ROOT / layer.FILE).read_text()).body:
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "_GATED_ACTIVATIONS":
            exec(compile(ast.Module([node], []), layer.FILE, "exec"), env)
    original = env["apply_normalization"]

    def norm(*args):
        y, mu, inv = original(*args)
        if mu is not None:
            mu.dtype = F
        inv.dtype = F
        return y, mu, inv

    env["apply_normalization"] = norm


def metadata(env, rms, bias, aux, dw1, dw2, act, fusion):
    real_forward = env["_layernorm_mlp_forward_impl"]
    real_backward = env["_layernorm_mlp_backward_impl"]
    fake_backward = env["LayerNormMLPBwdArgs"]()
    dims = {"m": "d.m", "k": "d.k", "h": "d.h", "n": "2 * d.h" if act in GATED else "d.h"}
    real, fake = [], []

    def spec(t):
        if t is None:
            return None
        shape = tuple(Width(s) if s == "n" else s for s in t.shape)
        return env["TensorSpec"](
            shape=shape, dtype=t.dtype, device=t.device, requires_grad=t.requires_grad
        )

    def push(items, values, names=None):
        items.extend(snapshot(values, {}, dims, saved_aliases=names))

    def forward(args):
        specs = replace(args, **{name: spec(getattr(args, name)) for name in INPUTS})
        result = real_forward(args)
        predicted = env["_layernorm_mlp_forward_fake"](specs)
        for items, out in ((real, result), (fake, predicted)):
            push(items, out[:4])
            push(items, out[4], out[5]["saved_tensor_aliases"])
        assert all(t.requires_grad for t in predicted[:2] if t is not None)
        saved = env["_layernorm_mlp_setup_ctx"](
            fake_backward, specs, predicted[:4], predicted[5], predicted[4]
        )
        fake_backward.set_saved_tensors(saved)
        return result

    def backward(args):
        fake_backward.setup_grad_outputs(
            (spec(args.grad_output), spec(args.grad_ln_out), None, None)
        )
        result = real_backward(args)
        push(real, result)
        push(fake, env["_layernorm_mlp_backward_fake"](fake_backward))
        return result

    with patch.dict(
        env, _layernorm_mlp_forward_impl=forward, _layernorm_mlp_backward_impl=backward
    ):
        layer.run(env, rms, bias, aux, dw1, dw2, act, fusion, False, False)
    assert len(real) == len(fake) == 25
    return tuple(real), tuple(fake)


def column(rows, i, flags, key=()):
    if len(key) == len(flags):
        return rows[key][i]
    flag = flags[len(key)]
    no, yes = (column(rows, i, flags, (*key, b)) for b in BITS)
    return yes if no == yes else f"(if {flag} then {yes} else {no})"


def emit_metadata(env):
    rows = {}
    count = 0
    for rms, aux, w1, w2 in product(BITS, repeat=4):
        for bias, act, fusion in product(layer.BIAS, layer.ACTS, BITS):
            if fusion and act != "gelu":
                continue
            key = rms, aux, w1, w2, bias != "off", bias == "applied", fusion, act in GATED
            impl, fake = metadata(env, rms, bias, aux, w1, w2, act, fusion)
            row = (*impl, *fake)
            if rows.setdefault(key, row) != row:
                raise ValueError(f"Different slot profile for {act} under {key}")
            count += 1
    for key in product(BITS, repeat=8):
        if key not in rows:
            rows[key] = rows[(*key[:5], key[4] and key[5], key[6] and not key[7], key[7])]
    flags = [
        "c.rms",
        "c.aux",
        "c.dw₁",
        "c.dw₂",
        "c.bias ≠ .off",
        "c.bias = .applied",
        "c.biasGelu",
        "gated c.act",
    ]
    lean = """import NormMLP
import NormCorrectnessSupport
namespace NormMLP
open NormMeta

structure Dimensions where
  m : Nat
  k : Nat
  h : Nat

def gated : Activation → Bool
  | .geglu | .glu | .qgeglu | .reglu | .sreglu | .swiglu | .clamped_swiglu => true
  | _ => false
"""
    for name, start in (("realSlots", 0), ("fakeSlots", 25)):
        slots = [column(rows, i, flags) for i in range(start, start + 25)]
        lean += f"\ndef {name} (c : Config) (d : Dimensions) : List Slot :=\n"
        lean += "  [" + ",\n   ".join(slots) + "]\n"
    print(f"LayerNormMLP: {count} fake/real profiles, 25 slots each")
    return lean


def trace_writes(env, config, baseline, act, fusion, bias, replay):
    first_grad, second_grad, fuse, delay, first, force1, force2, warm = config
    cls = env["Layer"]
    original = cls.forward
    keep = []
    hooks = []

    def start(module, x):
        keep.append(module)
        module.fuse_wgrad_accumulation = fuse
        module.wgrad_store = env["WeightGradStore"](delay, False)
        module._fp8_workspaces = {}
        module._trigger_wgrad_accumulation_and_reduce_hooks = lambda: hooks.append(1)
        for i, weight, force in ((1, module.fc1_weight, force1), (2, module.fc2_weight, force2)):
            weight.main_grad = layer.Value(weight.shape, f"main{i}")
            weight.grad = layer.Value(weight.shape, f"grad{i}") if warm else None
            weight.overwrite_main_grad = force
        module.fc1_bias.grad = module.fc2_bias.grad = None
        return original(module, x, first)

    def generic(*args, **kw):
        args = list(args)
        out, accumulate = args[4], args[14]
        if out is None:
            return layer.gemm(*args, **kw)
        assert args[3] and kw["beta"] == int(accumulate)
        args[4], args[14], kw["beta"] = None, False, 0
        delta, *rest = layer.gemm(*args, **kw)
        assert out.shape == delta.shape
        out.term = f"{out.term} + {delta.term}" if accumulate else delta.term
        return out, *rest

    def add_(self, other):
        assert self.shape == other.shape
        self.term += " + " + other.term
        return self

    def mode(value, old, target):
        term = None if value is None else value.term
        if term == old:
            return ".keep"
        if target == f"(some {term})":
            return ".assign"
        if old is not None and f"(some {term})" == target.replace("(some ", f"(some {old} + ", 1):
            return ".add"
        raise ValueError(f"Unexpected write {term}, expected {target}")

    def ordinary(w, i, returned, target):
        if returned != "none":
            assert returned == target
            term = returned[len("(some ") : -1]
            delta = layer.Value(w.shape, term)
            if w.grad is None:
                w.grad = delta
            else:
                w.grad.add_(delta)
        return mode(w.grad, f"grad{i}" if warm else None, target)

    with patch.object(cls, "forward", start), patch.object(
        env["tex"], "generic_gemm", generic
    ), patch.object(layer.Value, "add_", add_, create=True), patch.object(
        layer.Value, "is_contiguous", lambda self: True, create=True
    ):
        result = layer.run(
            env, False, bias, True, first_grad, second_grad, act, fusion, False, replay
        )
        assert result[:6] == baseline[:6]
        (obj,) = keep
        w1, w2 = obj.fc1_weight, obj.fc2_weight
        target1, target2 = baseline[6], baseline[8]
        queue = obj.wgrad_store.context
        queued = queue.qsize() if queue is not None else 0
        early = (mode(w1.main_grad, "main1", target1), mode(w2.main_grad, "main2", target2))
        ret = (result[6] != "none", result[8] != "none")
        try:
            obj.backward_dw()
        except RuntimeError as err:
            if "Pop empty queue" not in str(err):
                raise
            ok = False
            final = (
                mode(w1.main_grad, "main1", target1),
                mode(w2.main_grad, "main2", target2),
                mode(w1.grad, "grad1" if warm else None, target1),
                mode(w2.grad, "grad2" if warm else None, target2),
            )
        else:
            ok = True
            final = (
                mode(w1.main_grad, "main1", target1),
                mode(w2.main_grad, "main2", target2),
                ordinary(w1, 1, result[6], target1),
                ordinary(w2, 2, result[8], target2),
            )
            for i, b in ((7, obj.fc1_bias), (9, obj.fc2_bias)):
                if result[i] != "none":
                    assert result[i] == baseline[i] and b.grad is None
                else:
                    assert layer.option(b.grad) == baseline[i]
        assert queue is None or queue.empty()
        return tuple(str(x).lower() for x in (ok, queued, len(hooks), *ret, *early, *final))


def emit_writes(env):
    cls = env["Layer"]
    cls.need_backward_dw = env["need_backward_dw"]
    cls.backward_dw = load(env, layer.FILE, ["backward_dw"], "LayerNormMLP")["backward_dw"]
    env["torch"].distributed = NS(is_initialized=lambda: False)
    rows, count = {}, 0
    profiles = [("relu", False), ("swiglu", False), ("gelu", False), ("gelu", True)]
    for (act, fusion), bias, replay, g1, g2 in product(profiles, layer.BIAS, BITS, BITS, BITS):
        baseline = layer.run(env, False, bias, True, g1, g2, act, fusion, False, replay)
        for flags in product(BITS, BITS, (*BITS, None), BITS, BITS, BITS):
            key = (g1, g2, *map(bool, flags))
            row = trace_writes(env, (g1, g2, *flags), baseline, act, fusion, bias, replay)
            if rows.setdefault(key, row) != row:
                raise ValueError(f"Different update routing for {act} under {key}")
            count += 1
    flags = "dw₁ dw₂ fuse delay first overwrite₁ overwrite₂ warm".split()
    output = """
inductive Write where
  | keep | assign | add
  deriving DecidableEq

structure Schedule where
"""
    output += "".join(f"  {field} : Bool\n" for field in flags)
    output += """
structure Outcome where
  success : Bool
  queued : Nat
  hooks : Nat
  ret₁ : Bool
  ret₂ : Bool
  early₁ : Write
  early₂ : Write
  main₁ : Write
  main₂ : Write
  ordinary₁ : Write
  ordinary₂ : Write

def detected (s : Schedule) : Outcome :=
"""
    columns = [column(rows, i, ["s." + f for f in flags]) for i in range(11)]
    print(f"LayerNormMLP: {count} eager update profiles")
    return output + "  ⟨" + ",\n   ".join(columns) + "⟩\n"


def main():
    if not __debug__:
        raise RuntimeError("The extractor requires assertions")
    env = layer.setup()
    install(env)
    output = emit_metadata(env) + emit_writes(env)
    output += correctness_parallel.emit(env, metadata, column)
    Path("ExtractedNormMLPCorrectness.lean").write_text(output + "\nend NormMLP\n")


if __name__ == "__main__":
    main()
