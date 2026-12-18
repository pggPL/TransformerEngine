# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Follow the fused MLA wrappers through Linear's real and fake backward paths."""

from pathlib import Path
from types import SimpleNamespace as NS

import extract as mla
import metadata
from abstract import B, F, Tensor
from symbolic import explore, render

env = metadata.setup()
cfg = mla.cfg
check_linear = mla.linear
Value = mla.Value
FIELDS = ("large", "fp8", "centered", "sequence", "fuse", "delay")


def slot(v):
    return metadata.slot(env, v).replace("d.device", "device")


init = mla.MX.__init__
native_norm = mla.norm


def norm(*args):
    v, mu, sigma = native_norm(*args)
    sigma.dtype = F
    return v, mu, sigma


def query(q, *args, **kw):
    init(q, *args, **kw)
    if not kw:
        return
    names = ("rowwise_data", "rowwise_scale_inv", "columnwise_data", "columnwise_scale_inv")
    assert kw["fp8_dtype"] == "fp8" and not kw["requires_grad"]
    assert kw["quantizer"].rowwise and kw["quantizer"].columnwise
    buffers = ", ".join(f"⟨.{name}, dense {list(kw[name].shape)}, .u8, device⟩" for name in names)
    q.meta = f".quantized {list(q.shape)} .{q.dtype} device .mxfp8 .output [{buffers}]"


def linear(args):
    check_linear(args)
    a = env["LinearBwdArgs"](**vars(args))
    assert a.activation_dtype == B and a.inp_shape == a.inputmat.shape
    x, w, g = (
        Tensor(t.shape, t.dtype, t.device) for t in (a.inputmat, a.saved_weight, a.grad_output)
    )
    if a.fp8:

        def quantizer(name):
            return metadata.blocks.quantizer(env, "mx8", name)

        x = quantizer("input")(x)
        x.update_usage(rowwise_usage=False, columnwise_usage=True)
        w = quantizer("weight")(w)
        a.grad_output_quantizer = quantizer("gradOutput")
        a.grad_output_quantizer.optimize_for_gemm = True
    args.inputmat.meta, args.saved_weight.meta = slot(x), slot(w)
    w.main_grad = Tensor(w.shape, F)
    if a.fuse_wgrad_accumulation:
        a.main_grad_func = lambda: w.main_grad
        a.origin_weight_ref = lambda: w
    if cfg.fake:
        g, x, w = map(env["to_tensor_spec"], (g, x, w))
    a.inputmat, a.grad_output, a.saved_weight, a.weight_fp8 = x, g, w, w
    calls = []

    def gemm(lhs, rhs, **kw):
        calls.append(kw["layout"])
        if kw["layout"] == "NT":
            assert kw["accumulate"] == cfg.fuse and kw["out"] is (w.main_grad if cfg.fuse else None)
        return metadata.gemm(lhs, rhs, **kw)

    env["general_gemm"] = gemm
    dw, dx, db = env["_linear_backward_fake" if cfg.fake else "_linear_backward_impl"](a)
    assert db is None and dx is not None
    if not cfg.fake:
        if cfg.store:
            assert calls == ["NN"]
            (queued, _), _ = cfg.store.pop()
            assert cfg.store.context.empty() and queued.shape == w.shape
            assert not cfg.fuse or queued is w.main_grad
        assert calls == ["NN", "NT"]
    if cfg.fake:
        assert not dx.is_quantized and (dw is None or not dw.is_quantized)
        slot(dx)
        slot(dw)
    assert dx.device == "gpu" and dx.dtype == B
    if dw is not None:
        assert dw.device == "gpu" and dw.dtype == B
    return None if dw is None else Value("dw", dw.shape), Value("dn", dx.shape), None


mla.MX.__init__ = query
mla.linear = linear
mla.norm = norm


def trace(bits, fake):
    large, fp8, centered, sequence, fuse, delay = map(bool, bits.values())
    s, b = 64, 3 if large else 1
    cfg.tokens, cfg.fp8, cfg.centered = s * b, fp8, centered
    cfg.sequence, cfg.fuse, cfg.fake = sequence, fuse, fake
    cfg.store = env["WeightGradStore"](True) if delay else None
    env["FP8GlobalStateManager"].is_fp8_enabled = lambda: fp8
    ctx = NS()
    ctx.save_for_backward = lambda *xs: setattr(ctx, "saved_tensors", xs)
    x = Value("a.x", (s, b, 64))
    g = Value("a.gamma", (64,))
    w = (mla.MX if fp8 else Value)("a.w", (384, 64))
    cos, sin = [Value(name, (s, 1, 1, 32)) for name in ("a.cos", "a.sin")]
    q = mla.op.forward(
        ctx,
        x,
        g,
        w,
        cos,
        sin,
        cfg.store,
        fuse,
        3,
        128,
        96,
        32,
        s,
        b,
        None,
        sequence,
        1e-5,
        "RMSNorm",
        centered,
    )
    saved = ctx.saved_tensors
    assert [t.term for t in saved] == [
        "a.x",
        "(o.stat a.x)",
        "a.gamma",
        "(o.norm fp8 centered a.x a.gamma)",
        "a.w",
        "a.cos",
        "a.sin",
    ]
    assert saved[1].dtype == F
    dx, dg, dw, *tail = mla.op.backward(ctx, Value("a.dq", q.shape))
    assert tail == [None] * 15
    return (
        q.meta,
        *(v.meta if hasattr(v, "meta") else slot(v) for v in saved),
        slot(dx),
        slot(dg),
        slot(dw),
    )


def emit(fake):
    rows, _ = explore(FIELDS, lambda bits: trace(bits, fake))
    items = list(map(render, rows))
    name = "fake" if fake else "real"
    saved = ", ".join(items[1:8])
    return f"""
def {name} (c : Profile) (device : Nat) : Meta :=
  ⟨{items[0]}, [{saved}], {", ".join(items[8:])}⟩
"""


Path("ExtractedMLACorrectness.lean").write_text(
    """import MLA
import Metadata

namespace MLA
open LinearMeta
structure Profile where
"""
    + "".join(f"  {field} : Bool\n" for field in FIELDS)
    + """
structure Meta where
  query : Slot
  saved : List Slot
  dx : Slot
  dgamma : Slot
  dw : Slot
"""
    + emit(False)
    + emit(True)
    + "\nend MLA\n"
)
