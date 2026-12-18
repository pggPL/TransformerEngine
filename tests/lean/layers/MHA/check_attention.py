# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Run MHA and pass its packed cross-attention call to the DPA extractor."""

import dataclasses
import json
import sys
from math import prod
from pathlib import Path
from types import SimpleNamespace as NS

from layers.MHA import check_training as tp
from layers.MHA import correctness_parallel as parallel
from layers.MHA import extract as mha
from layers.Linear.memory_support import public_linear
from values import Value

shape = (2, 128, 512)
env = tp.env


class Tensor(Value):
    def __init__(self, sizes, term, dtype="fp16", expr=None):
        super().__init__(sizes, term)
        self.dtype = dtype
        self.expr = expr or "a." + term
        self.requires_grad = True

    def stride(self, index=None):
        sizes = tuple(prod(self.shape[i + 1 :]) for i in range(len(self.shape)))
        return sizes if index is None else sizes[index]

    def view(self, *sizes):
        assert prod(sizes) == prod(self.shape)
        return Tensor(sizes, self.term, self.dtype, self.expr)

    def encode(self):
        return dict(shape=self.shape, stride=self.stride(), term=self.term, dtype=self.dtype)


def projection(role, inside, outside, kwargs, back, metadata, compiling):
    child = tp.init.ordinary["Linear"](inside, outside, **kwargs)
    w = Tensor((outside, inside), role)
    assert child.weight_names == ["weight"] and child.params["weight"].shape == w.shape
    assert child.tp_size == 1 and not child.sequence_parallel and child.parallel_mode is None
    assert not child.use_bias and not child.return_input and not child.fuse_wgrad_accumulation
    assert child.tp_group is None and not child.return_bias and not child.save_original_input
    assert kwargs["params_dtype"] == w.dtype
    cfg = NS(
        parallel=None,
        sequence=False,
        group=1,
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
    layer = public_linear.module(parallel.plain, cfg, w, None, lambda _: None, None)
    layer.activation_dtype = w.dtype
    layer.tp_group = child.tp_group
    layer.ub_name = child.ub_name
    layer.wgrad_store = child.wgrad_store
    ctx = NS()
    ctx.save_for_backward = lambda *xs: setattr(ctx, "saved_tensors", xs)
    fn = env["_Linear"]
    torch = env["torch"]

    def apply(*args):
        torch.is_grad_enabled = lambda: False
        return fn.forward(ctx, *args)

    def gemm(lhs, rhs, *, layout="TN", **kw):
        assert kw["out_dtype"] == "fp16" and kw.get("out") is kw.get("bias") is None
        assert not kw.get("accumulate") and rhs.shape == shape
        if layout == "NT":
            assert lhs.shape == shape
            result = Tensor(w.shape, "dw", expr=f"(m.weight {lhs.expr} {rhs.expr})")
        else:
            assert lhs is w and layout in ("TN", "NN")
            if layout == "TN":
                result = Tensor(shape, role, expr=f"(m.forward {rhs.expr} {w.expr})")
            else:
                result = Tensor(shape, "dx", expr=f"(m.input {w.expr} {rhs.expr})")
        return result, None, None, None

    saved = {}
    b = env["LinearBwdArgs"]()

    def custom(a):
        torch.is_grad_enabled = lambda: False
        names = "inp weight bias weight_workspace".split()
        fake = dataclasses.replace(a, **{k: tp.spec(getattr(a, k)) for k in names})
        shadow = env["_linear_forward_fake"](fake)
        tp.compiled[role] = a, fake, shadow
        y, ws, tensors, _ = env["_linear_forward_impl"](a)
        restored = env["_linear_setup_ctx"](b, a, (y, ws), shadow[-1], tensors)
        b.setup_saved_tensors(NS(saved_tensors=restored))
        for side in ("impl", "fake"):
            saved[role, side] = tp.history[role, side]
        return y, ws

    def backward(g):
        env["general_gemm"] = gemm
        dw, dx, bias, _ = fn.backward(ctx, g, None, None)
        assert bias is None and dx.shape == shape and dw.shape == w.shape
        real = tp.history[role, "impl"]
        shadow = tp.history[role, "fake"]
        tp.history.update(saved)
        b.grad_output = g
        w2, x2, bias2 = env["_linear_backward_impl"](b)
        assert bias2 is None and x2.shape == dx.shape and w2.shape == dw.shape
        assert shadow == tp.history[role, "fake"]
        metadata[role] = real, tp.history[role, "impl"], shadow
        return (x2, w2) if compiling else (dx, dw)

    def call(x, **options):
        assert x.shape == shape and x.dtype == "fp16"
        assert x.term == {"query": "x", "kv": "encoder", "out": "context"}[role]
        env["general_gemm"] = gemm
        env["_linear_op"] = custom
        torch.compiler.is_compiling = lambda: True
        torch.is_grad_enabled = lambda: True
        compiled = layer.forward(x, **options)
        assert role in tp.compiled
        torch.compiler.is_compiling = lambda: False
        torch.is_grad_enabled = lambda: True
        fn.apply = apply
        y = layer.forward(x, **options)
        assert y.shape == compiled.shape
        back[role] = backward
        return compiled if compiling else y

    call.name = None
    return call


def graph(compiling):
    mha.env["torch"].compiler.is_compiling = lambda: compiling
    tp.history.clear()
    tp.compiled.clear()
    edge = {}
    back, metadata = {}, {}
    roles = iter(("query", "kv", "out"))

    def project(inside, outside, **kw):
        role = next(roles)
        assert inside == outside == 512 and not kw["bias"]
        return projection(role, inside, outside, kw, back, metadata, compiling)

    def core(heads, dim, **init):
        edge["ctor"] = (heads, dim, init)

        def call(q, k, v, **kw):
            assert q.shape == (2, 128, 8, 64) and q.term == "query"
            assert k is v is None and kw["qkv_layer"] is None
            packed = kw["kv_layer"]
            assert packed.shape == (2, 128, 4, 2, 64) and packed.term == "kv"
            assert kw["qkv_interleave_dim"] == -2
            assert kw["window_size"] == (-1, -1)
            edge["call"] = (q, k, v, kw)
            return Tensor(shape, "context", expr="dpa.out")

        call.name = None
        return call

    mha.env.update(is_cpu_offload_enabled=lambda: False, Linear=project, DotProductAttention=core)
    m = mha.env["MultiheadAttention"](
        512,
        8,
        kv_channels=64,
        num_gqa_groups=4,
        params_dtype="fp16",
        attention_type="cross",
        qkv_format="bshd",
        attn_mask_type="no_mask",
        bias=False,
        attention_dropout=0.0,
        fuse_qkv_params=True,
        qkv_weight_interleaved=True,
    )
    y = m.forward(
        Tensor(shape, "x"),
        encoder_output=Tensor(shape, "encoder"),
        cu_seqlens_q=Tensor((3,), "sq", "int32"),
        cu_seqlens_kv=Tensor((3,), "sk", "int32"),
        max_seqlen_q=128,
        max_seqlen_kv=128,
    )
    assert y.term == "out"
    dctx, dout = back["out"](Tensor(shape, "g", expr="g"))
    q, _, _, opts = edge["call"]
    kv = opts["kv_layer"]
    dq = Tensor(q.shape, "dq", expr="dpa.dx.q")
    dkv = Tensor(kv.shape, "dkv", expr="(m.join dpa.dx.k dpa.dx.v)")
    dx, dquery = back["query"](dq.view(*shape))
    de, dweight = back["kv"](dkv.view(*shape))
    result = (y, dx, de, dquery, dweight, dout)
    return edge, metadata, (q.expr, kv.expr, dctx.expr, [t.expr for t in result])


def generate(metadata, eager, compiled):
    lines = [
        "import DPAProjection",
        "import NormCorrectnessSupport",
        "namespace AttentionTraining",
        "open NormMeta",
        """
structure Ops (T : Type) where
  forward : T → T → T
  input : T → T → T
  weight : T → T → T
  key : T → T
  value : T → T
  join : T → T → T

structure Args (T : Type) where
  x : T
  encoder : T
  query : T
  kv : T
  out : T

structure Result (T : Type) where
  y : T
  grad : Args T
""",
    ]
    for mode, name, (q, kv, dy, outputs) in (
        ("run", "compiled", compiled),
        ("eager", "eager", eager),
    ):
        lines.append(
            f"""
def {name} {{T : Type}} [Zero T] (m : Ops T) (o : DPAProof.Native T) (a : Args T) (g : T) : Result T :=
  let dpa := DPAProof.Projection.{mode} o ⟨{q}, m.key {kv}, m.value {kv}, 0, 0⟩ {dy}
  ⟨{outputs[0]}, ⟨{", ".join(outputs[1:])}⟩⟩
"""
        )
    for slots, name in tp.layouts.items():
        lines.append(f"def {name} : List Slot := [{', '.join(slots)}]")
    for i, side in enumerate(("actual", "kernel", "fake")):
        slots = [metadata[role][i] for role in ("query", "kv", "out")]
        lines.append(f"def {side} : List (List Slot) := [{', '.join(slots)}]")
    return "\n".join(lines) + "\nend AttentionTraining\n"


if __name__ == "__main__":
    tp.install(False)
    edge, slots, eager = graph(False)
    other, check, compiled = graph(True)
    assert slots == check
    assert json.dumps(edge, default=Tensor.encode) == json.dumps(other, default=Tensor.encode)
    if sys.argv[1:] == ["--edge"]:
        print(json.dumps(edge, default=Tensor.encode))
    else:
        Path("ExtractedMHAAttention.lean").write_text(generate(slots, eager, compiled))
