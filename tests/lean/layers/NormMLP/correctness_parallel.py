# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Extract LayerNormMLP TP/SP communication and operator metadata."""

from itertools import product
from unittest.mock import patch

import extract as layer
from layers.NormLinear.correctness_support import install_parallel
from metadata import Dim, TP

M, R = Dim("d.m"), TP("d.r")
Value = layer.Value


def connect(fn, tag):
    def run(x, group, **kw):
        assert group == R and kw.get("quantizer") is None
        y, work = fn(x, group, **kw)
        assert y.dtype == x.dtype
        return Value(y.shape, f"(.{tag} {x.term})"), work

    return run


def activate(x, q):
    assert q is None and x.term == "fc1"
    return Value((x.shape[0], "h"), "activation")


def pull(dy, x, q):
    assert q is None and x.term == "fc1" and dy.term == "fc2Back"
    assert dy.shape == (x.shape[0], "h")
    return Value(x.shape, "activationBack")


def add(x, y):
    assert x.shape[-1] == y.shape[-1]
    if y.ndim == 2:
        assert x.shape[0] == y.shape[0] or (x.shape[0] == M * R // R and y.shape[0] == M)
    return Value(x.shape, f"(.plus {x.term} {y.term})")


def bias_sum(x, dim):
    assert x.term == "activationBack" and dim == (0,)
    return Value("n", "fc1BiasGrad")


def trace(env, metadata, sp, aux, gathered, rms, gated, dw1, dw2, bias):
    act = "swiglu" if gated else "relu"
    cls, auto, tex = env["Layer"], env["_LayerNormMLP"], env["tex"]
    forward, backward, norm = cls.forward, auto.backward, env["apply_normalization"]
    path = {}

    def generic(a, ta, b, tb, *rest, **kw):
        y, *other = layer.gemm(a, ta, b, tb, *rest, **kw)
        if tb:
            assert a.shape[0] == b.shape[0]
            if b.term == "activationBack":
                path["w1"] = a.term
            else:
                assert a.term == "activation"
                path["w2"] = b.term
        else:
            y.shape = (b.shape[0], y.shape[1])
            if ta and a.term == "a.w₁":
                path["x"], y.term = b.term, "fc1"
            elif ta:
                assert a.term == "a.w₂" and b.term == "activation" and rest[3] is None
                y.term = ".projected"
            elif a.term == "a.w₂":
                path["dy"], y.term = b.term, "fc2Back"
            else:
                assert a.term == "a.w₁" and b.term == "activationBack"
                y.term = ".partialGrad"
        return (y, *other)

    def normalization(*args):
        y, mu, inv = norm(*args)
        y.shape, y.term = args[0].shape, ".norm"
        return y, mu, inv

    def start(module, x):
        module.tp_group = module.tp_size = R
        module.set_parallel_mode = True
        module.sequence_parallel = sp
        module.return_layernorm_output_gathered = gathered
        module.gemm_bias_unfused_add = module.apply_bias
        module.fc2_bias.term = ".bias"
        x.shape = (M, "k")
        output = forward(module, x)
        y, *rest = output if isinstance(output, tuple) else (output,)
        path["y"] = y.term
        path["aux"] = layer.option(rest[-1] if aux else None)
        if aux:
            path["shape"] = rest[-1].shape
        return output

    def back(ctx, grad, residual, *work):
        grad.shape, grad.term = (M, "k"), ".grad"
        if residual is not None:
            residual.shape, residual.term = path["shape"], ".residual"
        native = "rmsnorm_bwd" if rms else "layernorm_bwd"
        kernel = getattr(tex, native)

        def norm_back(g, *args):
            path["leading"] = g.shape[0]
            dx, *parameters = kernel(g, *args)
            dx.norm_argument = g.term
            return dx, *parameters

        with patch.object(tex, native, norm_back):
            result = backward(ctx, grad, residual, *work)
        path["dx"] = result[0].norm_argument
        return result

    with patch.object(cls, "forward", start), patch.object(auto, "backward", back), patch.object(
        tex, "generic_gemm", generic
    ), patch.object(Value, "__add__", add), patch.object(Value, "sum", bias_sum), patch.dict(
        env, apply_normalization=normalization
    ), patch.dict(
        env["_ACT_FUNCS"], {act: (activate, pull, None)}
    ):
        real, fake = metadata(env, rms, bias, aux, dw1, dw2, act, False)
    fields = [path[name] for name in ("x", "y", "aux", "dy", "dx", "leading")]
    fields += [f"(some {path[k]})" if k in path else "none" for k in ("w1", "w2")]
    return (*fields, *real, *fake)


def emit(env, metadata, column):
    install_parallel(env)
    for name, tag in [
        ("gather_along_first_dim", "gather"),
        ("reduce_scatter_along_first_dim", "scatter"),
        ("allreduce", "reduce"),
    ]:
        env[name] = connect(env[name], tag)
    rows = {}
    for key in product((False, True), repeat=7):
        for bias in layer.BIAS:
            rows[(*key, bias != "off", bias == "applied")] = trace(env, metadata, *key, bias)
        rows[(*key, False, True)] = rows[(*key, False, False)]
    flags = ["c." + s for s in "sp aux gathered rms gated dw₁ dw₂".split()]
    flags += ["c.bias ≠ .off", "c.bias = .applied"]
    terms = [column(rows, i, flags) for i in range(58)]
    out = """
namespace Parallel
structure Dims extends Dimensions where
  r : Nat

structure Profile where
  sp : Bool
  aux : Bool
  gathered : Bool
  rms : Bool
  gated : Bool
  dw₁ : Bool
  dw₂ : Bool
  bias : Bias

inductive Expr where
  | norm | projected | grad | partialGrad | bias | residual
  | plus (x y : Expr)
  | gather (x : Expr)
  | scatter (x : Expr)
  | reduce (x : Expr)

structure Route where
  fc₁ : Expr
  out : Expr
  norm : Option Expr
  fc₂Back : Expr
  normBack : Expr
  rows : Nat
  w₁ : Option Expr
  w₂ : Option Expr

def routed (c : Profile) (d : Dims) : Route :=
"""
    out += "  ⟨" + ",\n   ".join(terms[:8]) + "⟩\n"
    for name, start in [("real", 8), ("fake", 33)]:
        out += f"\ndef {name} (c : Profile) (d : Dims) : List Slot :=\n"
        out += "  [" + ",\n   ".join(terms[start : start + 25]) + "]\n"
    print("LayerNormMLP: 384 TP/SP forward, backward and fake profiles")
    return out + "\nend Parallel\n"
