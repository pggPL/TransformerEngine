# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace tensor-parallel MHA through public Linear and LayerNormLinear and their VJPs."""

import ast
import itertools
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import B, F, ROOT, discard
from layers.Linear.memory_support import environment, public_linear
from layers.MHA import extract as mha
from extract import assignment, branch, fragment, function
from symbolic import explore, render
from values import Value, option

FLAGS = ("sp", "cross", "pre", "extra")
H, D, HEADS = 128, 8, 12


class Rows(int):
    def __new__(cls, n, code):
        rows = super().__new__(cls, n)
        rows.code = code
        return rows


def partition(norm):
    name = "LayerNormLinear" if norm else "Linear"
    path = "layernorm_linear" if norm else "linear"
    nodes = ast.parse((ROOT / f"module/{path}.py").read_text()).body
    init = function(
        "__init__", next(n for n in nodes if isinstance(n, ast.ClassDef) and n.name == name)
    )
    return fragment(
        branch(init, "tp_group is None"),
        assignment(init, "self.parallel_mode"),
        next(
            n
            for n in init.body
            if isinstance(n, ast.If) and ast.unparse(n.test) == "self.parallel_mode == 'column'"
        ),
        assignment(init, "self.sequence_parallel"),
    )


env = environment(True)
plain = dict(env, Linear=env["Linear"].__base__)
partitions = {norm: partition(norm) for norm in (False, True)}


def collective(name, ranks):
    def call(x, group, *, async_op=False, quantizer=None):
        assert quantizer is None and group == ranks and x.shape[1] == H
        rows = x.shape[0]
        if name == "gather":
            rows = Rows(rows * group, f"({rows.code} * d.p)")
        elif name == "scatter":
            assert rows % group == 0
            rows = Rows(rows // group, f"({rows.code} / d.p)")
        y = Value((rows, H), f"(n.{name} {x.term})")
        return y, NS(wait=discard) if async_op else None

    return call


def project(role, norm, width, out, kw, saved, *, probe=None):
    cfg = NS(in_features=width, out_features=out, set_tensor_parallel_group=discard)
    env.update(
        divide=mha.env["divide"],
        gather_along_first_dim=collective("gather", kw["tp_size"]),
        reduce_scatter_along_first_dim=collective("scatter", kw["tp_size"]),
        allreduce=collective("reduce", kw["tp_size"]),
    )
    exec(partitions[norm], env, dict(kw, self=cfg))
    w = Value((cfg.out_features, cfg.in_features), role)
    w.requires_grad = True
    c = NS(
        parallel=cfg.parallel_mode,
        sequence=cfg.sequence_parallel,
        group=kw["tp_group"],
        overlap="",
        fsdp_group=None,
        fsdp2=False,
        save=False,
        fp8=False,
        extra=False,
        returnB=False,
        delay=False,
        fuse=False,
    )
    layer = public_linear.module(env if norm else plain, c, w, None, lambda _: None, None)
    if norm:
        layer.layer_norm_weight = Value((H,), "gamma")
        layer.layer_norm_weight.requires_grad = True
        layer.layer_norm_bias = Value((H,), "beta")
        layer.layer_norm_bias.requires_grad = True
        layer.normalization = kw["normalization"]
        layer.eps, layer.zero_centered_gamma = kw["eps"], kw["zero_centered_gamma"]
        layer.return_layernorm_output = kw["return_layernorm_output"]
        layer.return_layernorm_output_gathered = kw.get("return_layernorm_output_gathered", False)
        layer.fwd_ln_sm_margin = layer.bwd_ln_sm_margin = layer.inf_ln_sm_margin = 0

    activations = []

    def gemm(lhs, rhs, *, layout="TN", **opts):
        assert opts.get("bias") is None and opts.get("out") is None and opts["out_dtype"] == B
        if layout == "NT":
            assert lhs.shape[0] == rhs.shape[0] and (rhs.shape[1], lhs.shape[1]) == w.shape
            assert activations == [lhs.term] and not opts.get("accumulate")
            result = Value(w.shape, f"(v.{role} {rhs.term})")
        else:
            assert lhs is w and layout in ("TN", "NN")
            if layout == "TN":
                activations.append(rhs.term)
            src, dst = w.shape if layout == "NN" else w.shape[::-1]
            assert rhs.shape[1] == src
            op = role + "Back" if layout == "NN" else role
            result = Value((rhs.shape[0], dst), f"(k.{op} {rhs.term})")
        return result, None, None, None

    fn = env["_LayerNormLinear" if norm else "_Linear"]
    ctx = NS()
    ctx.save_for_backward = lambda *xs: setattr(ctx, "saved_tensors", xs)

    def apply(*args):
        env["torch"].is_grad_enabled = lambda: False
        return fn.forward(ctx, *args)

    def call(x, **options):
        x.requires_grad = True
        env["torch"].is_grad_enabled = lambda: True
        env["general_gemm"] = gemm
        fn.apply = apply
        if probe:
            probe(layer, x, options)
        result = layer.forward(x, **options)
        y, z = result if isinstance(result, tuple) else (result, None)

        def backward(g, extra=None):
            env["general_gemm"] = gemm
            if norm:
                dx, dw, db, grad, _, _ = fn.backward(ctx, g, extra, None, None)
                assert dw.shape == db.shape == (H,)
                saved["gamma"], saved["beta"] = dw, db
            else:
                assert extra is None
                grad, dx, _, _ = fn.backward(ctx, g, None, None)
            assert grad.shape == w.shape and dx.shape == x.shape
            saved[role + "Weight"] = grad
            return dx

        saved[role] = (x, y, backward)
        if role == "row":
            assert z is None
            return y
        view = mha.View((y.shape[0],), (y.shape[1],), [(y.term, i) for i in range(y.shape[1])])
        return (view, z) if z is not None else view

    call.name = None
    return call


def trace(bits, p, groups, interleave, *, build=project, init=None, mask=None):
    c = NS(**{key: bool(v) for key, v in bits.items()})
    saved = {}
    roles = iter(("first", "kv", "row") if c.cross else ("first", "row"))

    def setup(width, out, norm=False, **kw):
        assert kw["tp_group"] == kw["tp_size"] == p and kw["sequence_parallel"] == c.sp
        assert not kw["bias"] and not kw["return_bias"]
        role = next(roles)
        assert norm == (role == "first" and c.pre)
        assert kw["parallel_mode"] == ("row" if role == "row" else "column")
        return build(role, norm, width, out, kw, saved)

    def norm(x, *args):
        mean, inv = (Value(x.shape[:1], label) for label in ("mean", "inv"))
        mean.dtype = inv.dtype = F
        return Value(x.shape, f"(k.norm {x.term})"), mean, inv

    def norm_back(g, x, mu, inv, w, *args):
        assert x.shape == g.shape and mu.term == "mean" and inv.term == "inv"
        assert x.term == "a.x" and w.term == "gamma"
        saved["dn"] = g
        return (
            Value(x.shape, f"(k.normBack {g.term})"),
            Value(w.shape, f"(v.gamma {g.term})"),
            Value(w.shape, f"(v.beta {g.term})"),
        )

    env["tex"].layernorm_fwd = norm
    env["tex"].rmsnorm_fwd = None
    env["tex"].rmsnorm_bwd = None
    env["tex"].layernorm_bwd = norm_back

    def dpa(heads, dim, **kw):
        assert (heads, dim, kw["num_gqa_groups"]) == (HEADS, D, groups)
        assert kw["tp_size"] == kw["tp_group"] == p and kw["sequence_parallel"] == c.sp

        def call(q, k, v, **args):
            q, k, v, _ = mha.env["_unpack_packed_qkv"](
                args["qkv_layer"],
                args["kv_layer"],
                q,
                k,
                v,
                args["qkv_format"],
                args["qkv_interleave_dim"],
                args["inference_params"],
            )
            first = saved["first"][1]
            kv = saved["kv"][1] if c.cross else first
            for part, src, count in ((q, first, heads), (k, kv, groups), (v, kv, groups)):
                assert part.shape == (src.shape[0], count // p, dim)
            chunks = groups // p if interleave else 1
            nw, gw = heads // p * dim // chunks, groups // p * dim // chunks

            def lanes(src, start, size):
                block = src.shape[1] // chunks
                return [
                    (src.term, j * block + start + i) for j in range(chunks) for i in range(size)
                ]

            offset = 0 if c.cross else nw
            assert q.lanes == lanes(first, 0, nw)
            assert k.lanes == lanes(kv, offset, gw) and v.lanes == lanes(kv, offset + gw, gw)
            y = Value(
                (first.shape[0], heads // p * dim),
                f"(k.attend {first.term} {option(kv if c.cross else None)})",
            )
            return y

        call.name = None
        return call

    mha.env.update(
        is_cpu_offload_enabled=lambda: False,
        get_distributed_world_size=lambda p: p,
        Linear=setup,
        LayerNormLinear=lambda *args, **kw: setup(*args, norm=True, **kw),
        DotProductAttention=dpa,
    )
    module = mha.env["MultiheadAttention"](
        H,
        HEADS,
        kv_channels=D,
        num_gqa_groups=groups,
        params_dtype=B,
        attention_type="cross" if c.cross else "self",
        input_layernorm=c.pre,
        return_layernorm_output=c.extra,
        bias=False,
        qkv_format="thd",
        attn_mask_type="padding_causal",
        fuse_qkv_params=True,
        qkv_weight_interleaved=interleave,
        tp_group=p,
        set_parallel_mode=True,
        sequence_parallel=c.sp,
        **(init or {}),
    )

    def operand(length, name, term):
        rows = Rows(length, f"(d.{name} / d.p)") if c.sp else Rows(length * p, f"d.{name}")
        return Value((rows, H), term)

    x, e = operand(10, "q", "a.x"), operand(14, "kv", "a.enc")
    result = module.forward(
        x, encoder_output=e, cu_seqlens_q="sq", cu_seqlens_kv="sk", attention_mask=mask
    )
    y, z = result if isinstance(result, tuple) else (result, None)
    dy = operand(10, "q", "a.dy")
    assert y.shape == dy.shape
    dctx = saved["row"][2](dy)

    def back(name, extra=None):
        _, projected, run = saved[name]
        return run(Value(projected.shape, f"(k.{name}Grad {dctx.term})"), extra)

    dx = back("first", operand(10, "q", "a.extra") if z is not None else None)
    de = back("kv") if c.cross else None
    tensors = (y, z, dx, de, saved.get("dn"))

    def shape(t):
        if t is None:
            return "none"
        assert t.shape[1] == H and t.dtype == B
        return f"(some ({t.shape[0].code}, d.width))"

    internal = [saved["first"][1], saved["kv"][1] if c.cross else None, dctx]
    return (
        y.term,
        option(z),
        dx.term,
        option(de),
        option(saved.get("dn")),
        *map(shape, tensors),
        *(f"(some {t.shape[0].code})" if t else "none" for t in internal),
        saved["rowWeight"].term,
        saved["firstWeight"].term,
        *(option(saved.get(name)) for name in ("kvWeight", "gamma", "beta")),
    )


def generate():
    terms = None
    for p, groups, interleave in itertools.product((2, 3), (6, 12), (True, False)):
        row, _ = explore(FLAGS, lambda bits: trace(bits, p, groups, interleave))
        assert terms is None or terms == row
        terms = row
    body = list(map(render, terms))
    return (
        HEADER
        + f"""
def observed {{X : Type}} [Add X] (n : Net X) (k : Local X) (c : Mode) (a : Inputs X) : Result X :=
  ⟨{", ".join(body[:5])}⟩

def dimensions (c : Mode) (d : Dims) : Sizes :=
  ⟨[{", ".join(body[5:10])}], [{", ".join(body[10:13])}]⟩

def gradients {{X : Type}} [Add X] (n : Net X) (k : Local X) (v : Pull X) (c : Mode)
    (a : Inputs X) : Gradients X :=
  ⟨{", ".join(body[13:])}⟩

end MHAParallel
"""
    )


HEADER = """
namespace MHAParallel

structure Mode where
  sp : Bool
  cross : Bool
  pre : Bool
  extra : Bool

structure Dims where
  p : Nat
  q : Nat
  kv : Nat
  width : Nat

structure Sizes where
  exposed : List (Option (Nat × Nat))
  internalRows : List (Option Nat)

structure Net (X : Type) where
  gather : X → X
  reduce : X → X
  scatter : X → X

structure Local (X : Type) where
  norm : X → X
  normBack : X → X
  first : X → X
  firstBack : X → X
  kv : X → X
  kvBack : X → X
  attend : X → Option X → X
  firstGrad : X → X
  kvGrad : X → X
  row : X → X
  rowBack : X → X

structure Inputs (X : Type) where
  x : X
  enc : X
  dy : X
  extra : X

structure Result (X : Type) where
  y : X
  z : Option X
  dx : X
  de : Option X
  dn : Option X

structure Pull (X : Type) where
  row : X → X
  first : X → X
  kv : X → X
  gamma : X → X
  beta : X → X

structure Gradients (X : Type) where
  row : X
  first : X
  kv : Option X
  gamma : Option X
  beta : Option X
"""


if __name__ == "__main__":
    with Path("ExtractedMHACorrectness.lean").open("a") as out:
        out.write(generate())
