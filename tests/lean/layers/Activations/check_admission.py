# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Classify activation constructors and trace public fuser calls."""

import ast
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import ROOT, Tensor, discard, load
from layers.Activations.correctness import Native, reshape
from layers.Activations.ops_public import BITS, environment, run, table


class Operand(Tensor):
    def elem(self, *_):
        return Operand(self.shape, self.dtype)

    __mul__ = __rmul__ = __rsub__ = __radd__ = __truediv__ = square = elem

    def float(self):
        return self if self.dtype == "fp32" else Operand(self.shape, "fp32")

    def to(self, dtype):
        return self if self.dtype == dtype else Operand(self.shape, dtype)

    def unsqueeze(self, dim):
        assert dim == -1
        return Operand((*self.shape, 1), self.dtype)

    def sum(self, dim):
        assert dim == -1
        return Operand(self.shape[:-1], self.dtype)

    def contiguous(self):
        return self if self.is_contiguous() else self.elem()


class Cached(Operand):
    def dequantize(self, dtype):
        return Operand(self.shape, dtype)


class Cache:
    def __init__(self, dtype, device):
        assert dtype == "e4m3" and device == "gpu"

    def set_usage(self, *, rowwise, columnwise):
        assert rowwise and not columnwise

    def __call__(self, value):
        assert self.internal
        return Cached(value.shape, value.dtype)


class Kernels(Native):
    def __getattr__(self, name):
        if not name.startswith("scaled_"):
            return super().__getattr__(name)

        def backward(g, x, r, *args):
            return x.elem(), r.elem() if args[-1] else None

        def forward(x, r, *args):
            assert r.shape == x.shape[:-1]
            return x.elem() if name == "scaled_srelu" else Operand((2, 6), x.dtype)

        return backward if name.startswith("scaled_d") or "_d" in name else forward


def configure():
    env = environment()
    Tensor.reshape = reshape
    env.update(
        tex=Kernels(),
        mark_activation_offload=discard,
        _compile_safe_warn=discard,
        QuantizedTensorStorage=Cached,
        Float8CurrentScalingQuantizer=Cache,
        DType=NS(kFloat8E4M3="e4m3"),
    )
    torch = env["torch"]
    torch.tanh = torch.relu = torch.sigmoid = Operand.elem
    torch.nn.functional = NS(silu=Operand.elem)
    exports = ast.parse((ROOT / "ops/basic/__init__.py").read_text()).body
    kinds = []
    for module in ("activation", "swiglu", "silu_gate"):
        file = f"ops/basic/{module}.py"
        names = [
            s.name
            for s in ast.parse((ROOT / file).read_text()).body
            if isinstance(s, (ast.FunctionDef, ast.ClassDef))
        ]
        load(env, file, names)
        kinds.extend(
            a.name
            for s in exports
            if isinstance(s, ast.ImportFrom) and s.module == module
            for a in s.names
        )
    return env, tuple(kinds)


def build(
    env, kind, *, cache=False, blocks=False, recompute=False, beta1=1.0, beta2=1.0, scale=1.0
):
    cls = env[kind]
    kwargs = {}
    if issubclass(cls, env["_ActivationOperation"]):
        kwargs["cache_quantized_input"] = cache
    if issubclass(cls, (env["_ScaledUnary"], env["_ScaledGLU"])):
        kwargs["activation_recompute_in_mlp"] = recompute
    if issubclass(cls, (env["_ScaledGLU"], env["SwiGLU"])):
        kwargs["glu_interleave_size"] = 2 if blocks else None
    if kind in ("SiTUGLU", "ScaledSiTUGLU"):
        kwargs.update(beta1=beta1, beta2=beta2)
    if kind == "ScaledTanhSReLU":
        kwargs["tanh_clamp_scale"] = scale
    return cls(**kwargs)


def constructor(env, c):
    accepted = set()
    for bad in (0.0, -1.0, float("inf"), float("nan")):
        try:
            build(
                env,
                c.kind,
                recompute=c.recompute,
                beta1=1.0 if c.firstOK else bad,
                beta2=1.0 if c.secondOK else bad,
                scale=1.0 if c.scaleOK else bad,
            )
            accepted.add(True)
        except ValueError:
            accepted.add(False)
    return tuple(accepted)


def entry(env, c):
    layer = build(env, c.kind)
    plain = isinstance(layer, env["_ActivationOperation"])
    x = Operand((2, 12), "fp32" if c.validType or not plain else "fp64")
    x.requires_grad = True
    x.dense = c.dense
    gate = c.kind == "SiLUGate"
    r = Operand(((2, 12) if c.matching else (2, 11)) if gate else (2,), "fp32")
    r.requires_grad = False
    extras = {"zero": (), "one": (r,), "many": (r, r)}[c.arity]
    try:
        run(env, layer, x, extras, compiling=c.jit, kwargs={"unknown": x} if c.kw else {})
    except (ValueError, RuntimeError) as err:
        assert any(
            token in str(err)
            for token in (
                "extra inputs",
                "keyword arguments",
                "requires contiguous",
                "Unsupported dtype",
                "not compatible",
            )
        ), str(err)
        return (False,)
    return (True,)


def gradients(env, c):
    env["is_cpu_offload_enabled"] = lambda: c.offload
    layer = build(env, c.kind, cache=c.cache, blocks=c.blocks)
    x = Operand((2, 12), "fp32")
    x.requires_grad = c.dx
    r = Operand(x.shape if c.kind == "SiLUGate" else (2,), "fp32")
    r.requires_grad = c.dr
    f = run(env, layer, x, (r,) if layer.num_extra_inputs else (), enabled=c.grad, compiling=c.jit)
    dx = dr = None
    saved = getattr(f.ctx, "saved_tensors", ())
    if f.active:
        assert len(saved) == 1 + layer.num_extra_inputs
        if layer.num_extra_inputs:
            assert saved[1] is r
        dx, *rest = f.backward(Operand(f.y.shape, f.y.dtype))
        assert rest[:4] == [None] * 4 and dx.shape == x.shape
        if layer.num_extra_inputs:
            (dr,) = rest[4:]
            assert dr is None or dr.shape == r.shape
        else:
            assert len(rest) == 4
    return (
        f.active,
        dx is not None,
        dr is not None,
        bool(saved) and saved[0] is x,
        bool(saved) and isinstance(saved[0], Cached),
        getattr(f.ctx, "use_custom_ops", False),
        not hasattr(x, "data") and not hasattr(r, "data"),
    )


def main():
    env, kinds = configure()
    axes = dict.fromkeys("recompute firstOK secondOK scaleOK".split(), BITS)
    ctor = table(
        "Ctor", dict(kind=kinds, **axes), [("constructed", "Bool")], lambda c: constructor(env, c)
    )
    axes = dict.fromkeys("validType dense jit kw matching".split(), BITS)
    calls = table(
        "Call",
        dict(kind=kinds, arity=("zero", "one", "many"), **axes),
        [("allowed", "Bool")],
        lambda c: entry(env, c),
    )
    axes = dict.fromkeys("grad dx dr jit offload cache blocks".split(), BITS)
    names = "active hasDX hasDR aliasesInput cached compiled preserved".split()
    grads = table(
        "Flags", dict(kind=kinds, **axes), [(k, "Bool") for k in names], lambda c: gradients(env, c)
    )
    Path("ExtractedActivationsAdmission.lean").write_text(
        "namespace ActivationPublic\ninductive Kind where\n  | "
        + " | ".join(kinds)
        + """
  deriving DecidableEq
inductive Arity where
  | zero | one | many
  deriving DecidableEq
"""
        + "\n".join((ctor, calls, grads))
        + "\nend ActivationPublic\n"
    )


if __name__ == "__main__":
    main()
