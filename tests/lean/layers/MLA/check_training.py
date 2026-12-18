# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Lower the MLA Linear adapter to tagged GEMM operands and gradient writes."""

from pathlib import Path
from types import SimpleNamespace as NS

import extract as mla
import metadata
from abstract import B, F, Tensor
from symbolic import explore, render

env = metadata.setup()
cls = mla.env["FusedMLAQUpProjRopeQuant"]
mla.env["QuantizedTensor"] = env["QuantizedTensorStorage"]
mla.linear = lambda args: env["_linear_backward_impl"](env["LinearBwdArgs"](**vars(args)))


class Grad(Tensor):
    def __init__(self, tensor, term):
        super().__init__(tensor.shape, tensor.dtype)
        self.term = term

    def add_(self, other):
        assert self.shape == other.shape and self.dtype == other.dtype
        self.term = f"(add {self.term} {other.term})"

    def to(self, dtype):
        assert self.dtype == dtype
        return self


def trace(bits):
    c = NS(**bits)
    batch = 3 if c.large else 1
    fp8 = bool(c.fp8)
    env["FP8GlobalStateManager"].is_fp8_enabled = lambda: fp8
    store = env["WeightGradStore"](True) if c.delay else None
    x = Tensor((64 * batch, 64), B)
    g = Tensor((64 * batch, 384), B)
    w = Tensor((384, 64), B)
    codes = []

    def make_grad(fp8_dtype, rowwise, columnwise):
        assert fp8_dtype == "fp8" and rowwise and columnwise
        q = metadata.blocks.quantizer(env, "mx8", "gradOutput")
        native = q.quantize_impl

        def encode(t):
            assert q.optimize_for_gemm and t is g
            result = native(t)
            codes.append(result)
            return result

        q.quantize_impl = encode
        return q

    mla.env["MXFP8Quantizer"] = make_grad
    if fp8:
        x = metadata.blocks.quantizer(env, "mx8", "input")(x)
        x.update_usage(rowwise_usage=False, columnwise_usage=True)
        w = metadata.blocks.quantizer(env, "mx8", "weight")(w)
    w.requires_grad = True
    w.overwrite_main_grad = bool(c.overwrite)
    w.grad = Grad(w, "old") if c.prior else None
    w.main_grad = Grad(Tensor(w.shape, F), "main")
    w.grad_added_to_main_grad = False
    calls = []

    def gemm(lhs, rhs, **kw):
        assert kw["grad"] and kw["quantization_params"] is None and kw.get("bias") is None
        assert kw.get("C") is None
        if fp8:
            assert len(codes) == 1 and rhs is codes[0]
            assert rhs._rowwise_data is not None and rhs._columnwise_data is not None
            assert lhs._columnwise_data is not None
        else:
            assert rhs is g
        lhs_name = {id(w): "w", id(x): "x"}[id(lhs)]
        op = {"NN": "dx", "NT": "dw"}[kw["layout"]]
        term = f"(s.{op} {str(fp8).lower()} g {lhs_name})"
        result, *tail = metadata.gemm(lhs, rhs, **kw)
        if kw.get("out") is None:
            assert not kw.get("accumulate") and result.dtype == B
            result = Grad(result, term)
        else:
            assert result is w.main_grad and result.dtype == F
            result.term = f"(add {result.term} {term})" if kw["accumulate"] else term
        calls.append((op, term))
        return result, *tail

    env["general_gemm"] = gemm
    dx, dw, db = cls.backward_linear(g, x, w, B, store, bool(c.fuse), None, bool(c.sequence))
    assert db is None
    pending = store is not None and not store.context.empty()
    if pending:
        assert len(calls) == 1 and store.context.qsize() == 1
        hooks = []
        owner = NS(
            weight_names=("weight",),
            weight=w,
            wgrad_store=store,
            use_bias=False,
            fuse_wgrad_accumulation=bool(c.fuse),
            _trigger_wgrad_accumulation_and_reduce_hooks=lambda: hooks.append(1),
        )
        owner.need_backward_dw = lambda: env["need_backward_dw"](owner)
        env["backward_dw"](owner)
        assert store.context.empty() and hooks == [1]
    assert [op for op, _ in calls] == ["dx", "dw"]
    return (
        dx.term,
        "none" if dw is None else f"(some {dw.term})",
        calls[1][1],
        w.main_grad.term,
        "none" if w.grad is None else f"(some {w.grad.term})",
        str(pending).lower(),
        str(w.grad_added_to_main_grad).lower(),
    )


fields = ("large", "fp8", "fuse", "delay", "sequence", "prior", "overwrite")
terms, _ = explore(fields, trace)
Path("ExtractedMLATraining.lean").write_text(
    """import MLA

namespace MLA.Training
structure Flags where
"""
    + "".join(f"  {field} : Bool\n" for field in fields)
    + """
structure Delivery (T : Type) where
  dx : T
  returned : Option T
  increment : T
  main : T
  grad : Option T
  pending : Bool
  marked : Bool

def observed {T : Type} (s : Model T) (add : T → T → T) (c : Flags)
    (x w g main old : T) : Delivery T :=
"""
    + "  ⟨"
    + ", ".join(map(render, terms))
    + "⟩\n\nend MLA.Training\n"
)
